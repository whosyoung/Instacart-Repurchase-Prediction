"""Leakage-free user-level Train / Validation / Test split for Instacart using PySpark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from spark_utils import create_spark_session, save_parquet


def build_user_splits(
    orders_df: DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> DataFrame:
    """Partition labeled Instacart users into mutually exclusive train/val/test splits.

    Only users whose final order has ``eval_set == 'train'`` carry ground-truth labels
    in ``order_products__train.csv``. Kaggle's ``eval_set == 'test'`` users have no
    labels and are excluded from both evaluation splits and downstream feature statistics.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

    # Target orders (one per labeled user)
    target_orders = (
        orders_df.filter(F.col("eval_set") == "train")
        .select(
            F.col("user_id").cast("int").alias("user_id"),
            F.col("order_id").cast("int").alias("target_order_id"),
            F.col("order_number").cast("int").alias("target_order_number"),
        )
    )

    # Prior order summary strictly preceding target order
    prior_summary = (
        orders_df.filter(F.col("eval_set") == "prior")
        .groupBy(F.col("user_id").cast("int").alias("user_id"))
        .agg(
            F.count("*").cast("int").alias("prior_order_count"),
            F.min("order_number").cast("int").alias("min_prior_order_number"),
            F.max("order_number").cast("int").alias("max_prior_order_number"),
        )
    )

    eligible_users = target_orders.join(prior_summary, on="user_id", how="inner")

    # Anti-leakage temporal & completeness checks
    n_target_users = target_orders.count()
    n_eligible = eligible_users.count()
    if n_target_users != n_eligible:
        raise AssertionError(
            f"Found {n_target_users - n_eligible} target users without prior history!"
        )

    bad_order_seq = eligible_users.filter(
        (F.col("max_prior_order_number") >= F.col("target_order_number"))
        | (F.col("min_prior_order_number") != 1)
        | (F.col("prior_order_count") != F.col("target_order_number") - 1)
    ).count()
    if bad_order_seq > 0:
        raise AssertionError(
            f"Detected {bad_order_seq} users with inconsistent prior/target order sequence!"
        )

    # Partition-independent deterministic hash ordering on user_id
    n_train = round(n_eligible * train_ratio)
    n_val = round(n_eligible * val_ratio)

    hash_col = F.sha2(
        F.concat_ws(":", F.lit(str(seed)), F.col("user_id").cast("string")),
        256,
    )
    w = Window.orderBy(hash_col, F.col("user_id").asc())

    splits_df = (
        eligible_users.withColumn("_rank", F.row_number().over(w))
        .withColumn(
            "split",
            F.when(F.col("_rank") <= n_train, F.lit("train"))
            .when(F.col("_rank") <= n_train + n_val, F.lit("val"))
            .otherwise(F.lit("test")),
        )
        .select(
            "user_id",
            "split",
            "target_order_id",
            "target_order_number",
            "prior_order_count",
        )
    )
    return splits_df


def verify_splits(splits_df: DataFrame, train_items_df: DataFrame) -> dict:
    """Run disjointness, completeness, and distribution balance checks."""
    total_users = splits_df.count()
    distinct_users = splits_df.select("user_id").distinct().count()
    if total_users != distinct_users:
        raise AssertionError(
            f"Duplicate user_id found in splits: {total_users} rows vs {distinct_users} users"
        )

    # Explicit pairwise overlap check
    train_u = splits_df.filter(F.col("split") == "train").select("user_id")
    val_u = splits_df.filter(F.col("split") == "val").select("user_id")
    test_u = splits_df.filter(F.col("split") == "test").select("user_id")

    overlap_tv = train_u.join(val_u, "user_id", "inner").count()
    overlap_tt = train_u.join(test_u, "user_id", "inner").count()
    overlap_vt = val_u.join(test_u, "user_id", "inner").count()
    if overlap_tv or overlap_tt or overlap_vt:
        raise AssertionError(
            f"User overlap detected: train-val={overlap_tv}, train-test={overlap_tt}, val-test={overlap_vt}"
        )

    # Check target basket sizes per split to verify balanced distributions
    target_basket = train_items_df.groupBy(
        F.col("order_id").cast("int").alias("target_order_id")
    ).agg(F.count("*").alias("target_basket_size"))

    joined = splits_df.join(target_basket, on="target_order_id", how="left")
    missing_baskets = joined.filter(F.col("target_basket_size").isNull()).count()
    if missing_baskets > 0:
        raise AssertionError(f"Found {missing_baskets} target orders with no items!")

    summary_rows = (
        joined.groupBy("split")
        .agg(
            F.count("*").alias("n_users"),
            F.round(F.avg("prior_order_count"), 3).alias("avg_prior_orders"),
            F.expr("percentile_approx(prior_order_count, 0.5)").alias("median_prior_orders"),
            F.round(F.avg("target_basket_size"), 3).alias("avg_target_basket_size"),
        )
        .orderBy("split")
        .collect()
    )

    stats = {
        "total_labeled_users": total_users,
        "overlaps": {"train_val": overlap_tv, "train_test": overlap_tt, "val_test": overlap_vt},
        "splits": {
            row["split"]: {
                "n_users": int(row["n_users"]),
                "ratio": round(row["n_users"] / total_users, 4),
                "avg_prior_orders": float(row["avg_prior_orders"]),
                "median_prior_orders": int(row["median_prior_orders"]),
                "avg_target_basket_size": float(row["avg_target_basket_size"]),
            }
            for row in summary_rows
        },
    }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Split Instacart users with PySpark (leakage-free).")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    spark = create_spark_session(app_name="InstacartUserSplit")
    try:
        orders_df = spark.read.csv(str(args.data_dir / "orders.csv"), header=True, inferSchema=True)
        train_items_df = spark.read.csv(
            str(args.data_dir / "order_products__train.csv"), header=True, inferSchema=True
        )

        splits_df = build_user_splits(
            orders_df=orders_df,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
        ).cache()

        stats = verify_splits(splits_df, train_items_df)
        stats["seed"] = args.seed
        stats["config_ratios"] = {
            "train": args.train_ratio,
            "val": args.val_ratio,
            "test": args.test_ratio,
        }

        out_parquet = save_parquet(splits_df, args.output_dir / "user_splits.parquet")
        summary_path = args.output_dir / "split_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

        print(f"Saved user splits to: {out_parquet}")
        print(f"Saved split summary to: {summary_path}")
        print(json.dumps(stats, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
