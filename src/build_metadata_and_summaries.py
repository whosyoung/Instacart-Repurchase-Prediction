"""Build product metadata and test-set historical summary tables for downstream visualization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from spark_utils import create_spark_session, save_parquet


def build_product_metadata(
    products_df: DataFrame,
    aisles_df: DataFrame,
    departments_df: DataFrame,
) -> DataFrame:
    """Join products, aisles, and departments into a clean metadata lookup table."""
    meta = (
        products_df.select(
            F.col("product_id").cast("int").alias("product_id"),
            F.col("product_name").cast("string").alias("product_name"),
            F.col("aisle_id").cast("int").alias("aisle_id"),
            F.col("department_id").cast("int").alias("department_id"),
        )
        .join(
            aisles_df.select(
                F.col("aisle_id").cast("int").alias("aisle_id"),
                F.col("aisle").cast("string").alias("aisle"),
            ),
            on="aisle_id",
            how="left",
        )
        .join(
            departments_df.select(
                F.col("department_id").cast("int").alias("department_id"),
                F.col("department").cast("string").alias("department"),
            ),
            on="department_id",
            how="left",
        )
        .select("product_id", "product_name", "aisle_id", "aisle", "department_id", "department")
        .cache()
    )

    bad_rows = meta.filter(
        F.col("product_id").isNull()
        | F.col("product_name").isNull()
        | F.col("aisle").isNull()
        | F.col("department").isNull()
    ).count()
    if bad_rows > 0:
        raise AssertionError(f"Found {bad_rows} product metadata rows with missing attributes!")

    return meta


def build_test_user_summaries(
    user_splits_df: DataFrame,
    orders_df: DataFrame,
    train_items_df: DataFrame,
    features_test_df: DataFrame,
) -> tuple[DataFrame, DataFrame, dict]:
    """Build per-user test summary and actual target-order item table for demo/evaluation."""
    test_users = user_splits_df.filter(F.col("split") == "test").select(
        "user_id",
        "target_order_id",
        "target_order_number",
        "prior_order_count",
    )

    # Prior user-level aggregates for test users
    cand_agg = features_test_df.groupBy("user_id").agg(
        F.count("*").cast("int").alias("distinct_prior_products"),
        F.sum("label").cast("int").alias("target_repurchase_count"),
        F.first("user_avg_basket_size").cast("double").alias("user_avg_basket_size"),
    )

    # Prior total item count and average days between orders
    prior_orders_test = (
        orders_df.filter(F.col("eval_set") == "prior")
        .select(
            F.col("order_id").cast("int").alias("order_id"),
            F.col("user_id").cast("int").alias("user_id"),
            F.col("days_since_prior_order").cast("double").alias("days_since_prior_order"),
        )
        .join(test_users.select("user_id"), on="user_id", how="inner")
    )
    user_days_agg = prior_orders_test.groupBy("user_id").agg(
        F.avg("days_since_prior_order").cast("double").alias("avg_days_between_orders")
    )

    # Actual target order items for test users
    target_items_test = (
        train_items_df.select(
            F.col("order_id").cast("int").alias("target_order_id"),
            F.col("product_id").cast("int").alias("product_id"),
            F.col("add_to_cart_order").cast("int").alias("add_to_cart_order"),
            F.col("reordered").cast("int").alias("reordered"),
        )
        .join(test_users.select("user_id", "target_order_id"), on="target_order_id", how="inner")
        .join(
            features_test_df.select("user_id", "product_id", F.col("label").alias("is_in_candidates")),
            on=["user_id", "product_id"],
            how="left",
        )
        .withColumn("is_in_candidates", F.coalesce(F.col("is_in_candidates"), F.lit(0)).cast("int"))
        .select(
            "user_id",
            "target_order_id",
            "product_id",
            "add_to_cart_order",
            "reordered",
            "is_in_candidates",
        )
        .cache()
    )

    target_agg = target_items_test.groupBy("user_id").agg(
        F.count("*").cast("int").alias("target_basket_size")
    )

    user_summary_test = (
        test_users.join(cand_agg, on="user_id", how="inner")
        .join(user_days_agg, on="user_id", how="inner")
        .join(target_agg, on="user_id", how="inner")
        .withColumn(
            "target_new_count",
            (F.col("target_basket_size") - F.col("target_repurchase_count")).cast("int"),
        )
        .select(
            "user_id",
            "target_order_id",
            "target_order_number",
            F.col("prior_order_count").alias("user_order_count"),
            "user_avg_basket_size",
            "avg_days_between_orders",
            "distinct_prior_products",
            "target_basket_size",
            "target_repurchase_count",
            "target_new_count",
        )
        .cache()
    )

    n_test_users = test_users.count()
    n_summary_users = user_summary_test.count()
    if n_test_users != n_summary_users:
        raise AssertionError(f"Summary user count {n_summary_users} != {n_test_users}")

    bad_counts = user_summary_test.filter(
        (F.col("target_new_count") < 0)
        | (F.col("target_repurchase_count") + F.col("target_new_count") != F.col("target_basket_size"))
    ).count()
    if bad_counts > 0:
        raise AssertionError(f"Found {bad_counts} inconsistent target basket counts!")

    stats = {
        "n_test_users": int(n_summary_users),
        "n_target_items_test": int(target_items_test.count()),
        "n_target_repurchase_items_test": int(
            target_items_test.filter(F.col("is_in_candidates") == 1).count()
        ),
    }
    return user_summary_test, target_items_test, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build product metadata and test summaries.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    spark = create_spark_session(app_name="InstacartMetadataSummaries", driver_memory="4g")
    try:
        q = chr(34)
        products_df = spark.read.csv(
            str(args.data_dir / "products.csv"), header=True, inferSchema=True, quote=q, escape=q
        )
        aisles_df = spark.read.csv(str(args.data_dir / "aisles.csv"), header=True, inferSchema=True)
        departments_df = spark.read.csv(
            str(args.data_dir / "departments.csv"), header=True, inferSchema=True
        )
        orders_df = spark.read.csv(str(args.data_dir / "orders.csv"), header=True, inferSchema=True)
        train_items_df = spark.read.csv(
            str(args.data_dir / "order_products__train.csv"), header=True, inferSchema=True
        )
        user_splits_df = spark.read.parquet(str(args.processed_dir / "user_splits.parquet"))
        features_test_df = spark.read.parquet(str(args.processed_dir / "features_test.parquet"))

        product_meta_df = build_product_metadata(products_df, aisles_df, departments_df)
        user_summary_df, target_items_df, test_stats = build_test_user_summaries(
            user_splits_df=user_splits_df,
            orders_df=orders_df,
            train_items_df=train_items_df,
            features_test_df=features_test_df,
        )

        meta_path = save_parquet(product_meta_df, args.processed_dir / "product_metadata.parquet")
        summary_path = save_parquet(user_summary_df, args.processed_dir / "user_summary_test.parquet")
        target_path = save_parquet(
            target_items_df, args.processed_dir / "target_order_items_test.parquet"
        )

        report = {
            "n_products": int(product_meta_df.count()),
            **test_stats,
        }
        report_path = args.processed_dir / "metadata_summary.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        print(f"Saved: {meta_path}")
        print(f"Saved: {summary_path}")
        print(f"Saved: {target_path}")
        print(json.dumps(report, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
