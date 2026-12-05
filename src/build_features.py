"""Build the 10-column leakage-free feature tables defined in 参数接口.md using PySpark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from spark_utils import create_spark_session, save_parquet

FEATURE_COLUMNS = [
    "user_id",
    "product_id",
    "label",
    "up_purchase_count",
    "up_order_rate",
    "up_orders_since_last",
    "user_order_count",
    "user_avg_basket_size",
    "product_purchase_count",
    "product_reorder_rate",
]


def build_feature_tables(
    user_splits_df: DataFrame,
    orders_df: DataFrame,
    prior_items_df: DataFrame,
    candidates_by_split: dict[str, DataFrame],
) -> tuple[dict[str, DataFrame], dict]:
    """Compute leak-free user, user-product, and train-only product features."""
    # Prior orders strictly before each user's target order
    prior_orders = (
        orders_df.filter(F.col("eval_set") == "prior")
        .select(
            F.col("order_id").cast("int").alias("order_id"),
            F.col("user_id").cast("int").alias("user_id"),
            F.col("order_number").cast("int").alias("order_number"),
        )
        .join(
            user_splits_df.select("user_id", "split", "target_order_number"),
            on="user_id",
            how="inner",
        )
        .filter(F.col("order_number") < F.col("target_order_number"))
    )

    # Prior item rows for split users only (never includes Kaggle unlabeled test users or target orders)
    prior_order_items = (
        prior_orders.join(
            prior_items_df.select(
                F.col("order_id").cast("int").alias("order_id"),
                F.col("product_id").cast("int").alias("product_id"),
                F.col("reordered").cast("int").alias("reordered"),
            ),
            on="order_id",
            how="inner",
        )
        .cache()
    )

    # 1. User-level features (from each user's own prior history)
    user_order_counts = prior_orders.groupBy("user_id").agg(
        F.count("*").cast("int").alias("user_order_count")
    )
    user_item_counts = prior_order_items.groupBy("user_id").agg(
        F.count("*").cast("double").alias("_user_total_items")
    )
    user_features = (
        user_order_counts.join(user_item_counts, on="user_id", how="inner")
        .withColumn(
            "user_avg_basket_size",
            (F.col("_user_total_items") / F.col("user_order_count")).cast("double"),
        )
        .select("user_id", "user_order_count", "user_avg_basket_size")
        .cache()
    )

    # 2. User-Product features (from each user's own prior history)
    up_features = (
        prior_order_items.groupBy("user_id", "product_id")
        .agg(
            F.count("*").cast("int").alias("up_purchase_count"),
            F.max("order_number").cast("int").alias("_last_order_number"),
            F.first("target_order_number").cast("int").alias("_target_order_number"),
        )
        .withColumn(
            "up_orders_since_last",
            (F.col("_target_order_number") - F.col("_last_order_number")).cast("int"),
        )
        .select("user_id", "product_id", "up_purchase_count", "up_orders_since_last")
        .cache()
    )

    # 3. Global product features — STRICTLY from TRAIN split users' prior history only!
    product_features_train_only = (
        prior_order_items.filter(F.col("split") == "train")
        .groupBy("product_id")
        .agg(
            F.count("*").cast("int").alias("product_purchase_count"),
            F.avg("reordered").cast("double").alias("product_reorder_rate"),
        )
        .cache()
    )

    feature_tables: dict[str, DataFrame] = {}
    summary: dict[str, dict] = {"columns": FEATURE_COLUMNS, "splits": {}}

    for split_name, cand_df in candidates_by_split.items():
        feat_df = (
            cand_df.select(
                F.col("user_id").cast("int").alias("user_id"),
                F.col("product_id").cast("int").alias("product_id"),
                F.col("label").cast("int").alias("label"),
            )
            .join(up_features, on=["user_id", "product_id"], how="inner")
            .join(user_features, on="user_id", how="inner")
            .join(product_features_train_only, on="product_id", how="left")
            .withColumn(
                "up_order_rate",
                (F.col("up_purchase_count") / F.col("user_order_count")).cast("double"),
            )
            .withColumn(
                "product_purchase_count",
                F.coalesce(F.col("product_purchase_count"), F.lit(0)).cast("int"),
            )
            .withColumn(
                "product_reorder_rate",
                F.when(F.col("product_purchase_count") == 0, F.lit(None).cast("double")).otherwise(
                    F.col("product_reorder_rate").cast("double")
                ),
            )
            .select(*FEATURE_COLUMNS)
            .cache()
        )

        # Validation & anti-leakage assertions
        n_cand = cand_df.count()
        n_feat = feat_df.count()
        if n_cand != n_feat:
            raise AssertionError(
                f"[{split_name}] Row count mismatch: candidates={n_cand}, features={n_feat}"
            )

        bad_nulls = feat_df.filter(
            F.col("user_id").isNull()
            | F.col("product_id").isNull()
            | F.col("label").isNull()
            | F.col("up_purchase_count").isNull()
            | F.col("up_order_rate").isNull()
            | F.col("up_orders_since_last").isNull()
            | F.col("user_order_count").isNull()
            | F.col("user_avg_basket_size").isNull()
            | F.col("product_purchase_count").isNull()
            | ((F.col("product_purchase_count") > 0) & F.col("product_reorder_rate").isNull())
            | ((F.col("product_purchase_count") == 0) & F.col("product_reorder_rate").isNotNull())
        ).count()
        if bad_nulls > 0:
            raise AssertionError(f"[{split_name}] Unexpected null/NaN rule violation in {bad_nulls} rows!")

        bad_bounds = feat_df.filter(
            (~F.col("label").isin(0, 1))
            | (F.col("up_purchase_count") < 1)
            | (F.col("up_purchase_count") > F.col("user_order_count"))
            | (F.col("up_order_rate") <= 0.0)
            | (F.col("up_order_rate") > 1.0 + 1e-12)
            | (F.col("up_orders_since_last") < 1)
            | (F.col("up_orders_since_last") > F.col("user_order_count"))
            | (F.col("user_order_count") < 1)
            | (F.col("user_avg_basket_size") < 1.0)
            | (F.col("product_purchase_count") < 0)
            | (
                F.col("product_reorder_rate").isNotNull()
                & ((F.col("product_reorder_rate") < 0.0) | (F.col("product_reorder_rate") > 1.0))
            )
        ).count()
        if bad_bounds > 0:
            raise AssertionError(f"[{split_name}] Value bounds violation in {bad_bounds} rows!")

        unseen_rows = feat_df.filter(F.col("product_purchase_count") == 0).count()
        unseen_products = (
            feat_df.filter(F.col("product_purchase_count") == 0)
            .select("product_id")
            .distinct()
            .count()
        )
        if split_name == "train" and unseen_rows != 0:
            raise AssertionError(f"Train split has {unseen_rows} rows with product_purchase_count == 0!")

        agg_row = feat_df.agg(
            F.round(F.avg("up_purchase_count"), 4).alias("avg_up_purchase_count"),
            F.round(F.avg("up_order_rate"), 4).alias("avg_up_order_rate"),
            F.round(F.avg("up_orders_since_last"), 4).alias("avg_up_orders_since_last"),
            F.round(F.avg("user_order_count"), 4).alias("avg_user_order_count"),
            F.round(F.avg("user_avg_basket_size"), 4).alias("avg_user_avg_basket_size"),
            F.round(F.avg("product_purchase_count"), 2).alias("avg_product_purchase_count"),
            F.round(F.avg("product_reorder_rate"), 4).alias("avg_product_reorder_rate"),
        ).collect()[0]

        summary["splits"][split_name] = {
            "n_rows": int(n_feat),
            "unseen_product_rows": int(unseen_rows),
            "unseen_distinct_products": int(unseen_products),
            "means": {
                "up_purchase_count": float(agg_row["avg_up_purchase_count"]),
                "up_order_rate": float(agg_row["avg_up_order_rate"]),
                "up_orders_since_last": float(agg_row["avg_up_orders_since_last"]),
                "user_order_count": float(agg_row["avg_user_order_count"]),
                "user_avg_basket_size": float(agg_row["avg_user_avg_basket_size"]),
                "product_purchase_count": float(agg_row["avg_product_purchase_count"]),
                "product_reorder_rate": float(agg_row["avg_product_reorder_rate"]),
            },
        }
        feature_tables[split_name] = feat_df

    return feature_tables, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 10-column feature tables with PySpark.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    spark = create_spark_session(app_name="InstacartBuildFeatures", driver_memory="6g")
    try:
        user_splits_df = spark.read.parquet(str(args.processed_dir / "user_splits.parquet"))
        orders_df = spark.read.csv(str(args.data_dir / "orders.csv"), header=True, inferSchema=True)
        prior_items_df = spark.read.csv(
            str(args.data_dir / "order_products__prior.csv"), header=True, inferSchema=True
        )
        candidates_by_split = {
            split_name: spark.read.parquet(str(args.processed_dir / f"candidates_{split_name}.parquet"))
            for split_name in ("train", "val", "test")
        }

        feature_tables, summary = build_feature_tables(
            user_splits_df=user_splits_df,
            orders_df=orders_df,
            prior_items_df=prior_items_df,
            candidates_by_split=candidates_by_split,
        )

        for split_name, feat_df in feature_tables.items():
            out_path = save_parquet(feat_df, args.processed_dir / f"features_{split_name}.parquet")
            print(f"Saved {split_name} features to: {out_path}")

        summary_path = args.processed_dir / "features_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved feature summary to: {summary_path}")
        print(json.dumps(summary, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
