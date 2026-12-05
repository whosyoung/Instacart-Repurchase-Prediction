"""Build leakage-free (user_id, product_id) candidates and next-order labels using PySpark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from spark_utils import create_spark_session, save_parquet


def build_candidates_and_labels(
    user_splits_df: DataFrame,
    orders_df: DataFrame,
    prior_items_df: DataFrame,
    train_items_df: DataFrame,
) -> tuple[DataFrame, dict]:
    """Construct distinct prior-history (user_id, product_id) candidates and target labels."""
    # Filter prior orders strictly to split users and strictly before target_order_number
    prior_orders = (
        orders_df.filter(F.col("eval_set") == "prior")
        .select(
            F.col("order_id").cast("int").alias("order_id"),
            F.col("user_id").cast("int").alias("user_id"),
            F.col("order_number").cast("int").alias("order_number"),
        )
        .join(
            user_splits_df.select("user_id", "split", "target_order_id", "target_order_number"),
            on="user_id",
            how="inner",
        )
        .filter(F.col("order_number") < F.col("target_order_number"))
    )

    # Distinct historical (user_id, product_id) pairs per user
    candidates = (
        prior_orders.select("order_id", "user_id", "split", "target_order_id")
        .join(
            prior_items_df.select(
                F.col("order_id").cast("int").alias("order_id"),
                F.col("product_id").cast("int").alias("product_id"),
            ),
            on="order_id",
            how="inner",
        )
        .select("user_id", "product_id", "split", "target_order_id")
        .dropDuplicates(["user_id", "product_id"])
    )

    # Target order positive items
    target_positives = (
        train_items_df.select(
            F.col("order_id").cast("int").alias("target_order_id"),
            F.col("product_id").cast("int").alias("product_id"),
            F.col("reordered").cast("int").alias("target_reordered_flag"),
        )
        .join(
            user_splits_df.select("user_id", "target_order_id"),
            on="target_order_id",
            how="inner",
        )
    )

    labeled = (
        candidates.join(
            target_positives.select("user_id", "product_id", "target_reordered_flag"),
            on=["user_id", "product_id"],
            how="left",
        )
        .withColumn(
            "label",
            F.when(F.col("target_reordered_flag").isNotNull(), F.lit(1)).otherwise(F.lit(0)).cast("int"),
        )
        .select("user_id", "product_id", "label", "split", "target_reordered_flag")
        .cache()
    )

    # Integrity & anti-leakage checks
    total_candidates = labeled.count()
    distinct_pairs = labeled.select("user_id", "product_id").distinct().count()
    if total_candidates != distinct_pairs:
        raise AssertionError(f"Duplicate (user_id, product_id) pairs: {total_candidates} vs {distinct_pairs}")

    distinct_candidate_users = labeled.select("user_id").distinct().count()
    expected_users = user_splits_df.count()
    if distinct_candidate_users != expected_users:
        raise AssertionError(
            f"Candidate user count {distinct_candidate_users} != split user count {expected_users}"
        )

    bad_reorder_flag = labeled.filter(
        (F.col("label") == 1) & (F.col("target_reordered_flag") != 1)
    ).count()
    if bad_reorder_flag > 0:
        raise AssertionError(
            f"Found {bad_reorder_flag} prior-matched target items with reordered != 1!"
        )

    # Check how many target items were first-time purchases (outside repurchase candidate scope)
    total_target_items = target_positives.count()
    matched_positives = labeled.filter(F.col("label") == 1).count()
    new_target_items = total_target_items - matched_positives

    split_rows = (
        labeled.groupBy("split")
        .agg(
            F.countDistinct("user_id").alias("n_users"),
            F.count("*").alias("n_candidates"),
            F.sum("label").alias("n_positives"),
            F.round(F.avg("label"), 6).alias("positive_rate"),
        )
        .orderBy("split")
        .collect()
    )

    summary = {
        "total_candidates": int(total_candidates),
        "total_target_items": int(total_target_items),
        "repurchase_positives_in_candidates": int(matched_positives),
        "first_time_target_items_excluded": int(new_target_items),
        "repurchase_ceiling_recall": round(matched_positives / total_target_items, 6),
        "splits": {
            row["split"]: {
                "n_users": int(row["n_users"]),
                "n_candidates": int(row["n_candidates"]),
                "n_positives": int(row["n_positives"]),
                "n_negatives": int(row["n_candidates"] - row["n_positives"]),
                "positive_rate": float(row["positive_rate"]),
                "avg_candidates_per_user": round(row["n_candidates"] / row["n_users"], 2),
            }
            for row in split_rows
        },
    }

    output_df = labeled.select("user_id", "product_id", "label", "split")
    return output_df, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build (user_id, product_id) candidates & labels.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    spark = create_spark_session(app_name="InstacartBuildCandidates", driver_memory="6g")
    try:
        user_splits_df = spark.read.parquet(str(args.processed_dir / "user_splits.parquet"))
        orders_df = spark.read.csv(str(args.data_dir / "orders.csv"), header=True, inferSchema=True)
        prior_items_df = spark.read.csv(
            str(args.data_dir / "order_products__prior.csv"), header=True, inferSchema=True
        )
        train_items_df = spark.read.csv(
            str(args.data_dir / "order_products__train.csv"), header=True, inferSchema=True
        )

        candidates_df, summary = build_candidates_and_labels(
            user_splits_df=user_splits_df,
            orders_df=orders_df,
            prior_items_df=prior_items_df,
            train_items_df=train_items_df,
        )

        for split_name in ("train", "val", "test"):
            split_df = candidates_df.filter(F.col("split") == split_name).select(
                "user_id", "product_id", "label"
            )
            out_path = save_parquet(split_df, args.processed_dir / f"candidates_{split_name}.parquet")
            print(f"Saved {split_name} candidates to: {out_path}")

        summary_path = args.processed_dir / "candidates_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved candidate summary to: {summary_path}")
        print(json.dumps(summary, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
