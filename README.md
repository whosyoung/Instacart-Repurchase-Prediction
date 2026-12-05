# Personalized Repurchase Prediction and Top-K Recommendation

## Group Member: Huaicheng Huang, Yingchun Yuan, Linke Yu

This project uses historical Instacart orders to predict which previously purchased products a user will buy again in their next order and generate personalized **Top-K recommendations**.

## 1. Project Overview

The central question is:

> Can a model using historical purchasing behavior predict next-order repurchases more accurately than recommending a user's most frequently or recently purchased products?

For each user:

1. Collect products purchased before the target order.
2. Treat each distinct historical product as a candidate.
3. Predict whether each candidate appears in the target order.
4. Rank candidates by their scores and recommend the top K products.

Each sample represents a **user–product pair**:

- **Label 1:** The candidate appears in the target order.
- **Label 0:** The candidate does not appear in the target order.

The project focuses on **repurchasing previously purchased products**. Recommending products a user has never purchased is outside the current scope.

## 2. Dataset

We use the **Instacart Market Basket Analysis** dataset, originally released by Instacart for its Kaggle competition.

Download mirror: [Hugging Face — Instacart Market Basket Analysis](https://huggingface.co/datasets/attik/Instacart-Market-Basket-Analysis/tree/main)

The mirror is a third-party source.

Place the following six CSV files in `data/`:

| File | Purpose |
| --- | --- |
| `orders.csv` | Users, order sequence, order timing, and intervals between orders |
| `order_products__prior.csv` | Historical order items for candidate generation and feature engineering |
| `order_products__train.csv` | Items in labeled final orders for target construction |
| `products.csv` | Product names and category identifiers |
| `aisles.csv` | Aisle names |
| `departments.csv` | Department names |

The dataset contains approximately **200,000 users, 3.4 million orders, 50,000 products, and 32 million historical order-item records**.

## 3. Team Responsibilities

### Member 1: Data Preparation and Feature Engineering - Huaicheng Huang

- Inspect data schemas, missing values, duplicates, and relationships between tables.
- Join and aggregate historical orders using Spark, saving processed data as needed.
- Split users into training, validation, and test sets.
- Generate user–product candidates from previously purchased products and construct labels using the target order.
- Build basic features, including purchase frequency, recency, user order count, average basket size, and product-level statistics.
- Ensure features use only eligible historical information and prevent data leakage.
- Provide feature tables, field definitions, historical summaries, and product metadata for modeling and visualization.

### Member 2: Baselines and Model Training - Yingchun Yuan

- Implement frequency-based and recency-based recommendation baselines.
- Train Logistic Regression and one tree model, using either LightGBM or XGBoost.
- Handle model-specific preprocessing and tune hyperparameters on the validation set.
- Generate candidate scores and Top-K recommendations using the same data splits and candidate sets across methods.
- Export predictions in a consistent format for evaluation.
- Record model configurations, training time, and prediction time.

### Member 3: Evaluation and Visualization

- Implement a consistent evaluation procedure using Precision@K and Recall@K, with NDCG@K as an optional metric.
- Compare the recommendation quality of the baselines and predictive models.
- Create result tables and charts, and summarize runtime measurements.
- Build a simple interface showing user purchase history, recommendations, actual next-order products, and successful predictions.
- Consolidate evaluation results and figures for the final report and presentation.

## 4. Member 1 Deliverables (Data & Features)

All scripts, documentation, and notebooks are tracked in Git; generated datasets in `data/processed/` are git-ignored and can be reproduced locally from `data/` using the scripts below.

### Code, Documentation, and Notebook

| File | Purpose |
| --- | --- |
| `src/spark_utils.py` | Shared Spark session builder (UTF-8 / Arrow configuration) and Parquet writer |
| `src/split_dataset.py` | Deterministic, leakage-free user-level Train / Validation / Test split (`70% / 15% / 15%`) |
| `src/build_candidates.py` | Prior-only `(user_id, product_id)` candidate generation and target-order labeling |
| `src/build_features.py` | 10-column feature table generation with train-only global product statistics |
| `src/build_metadata_and_summaries.py` | Product/category lookup and test-user historical & next-order summary generation |
| `notebooks/01_data_preparation_and_features.ipynb` | End-to-end data inspection, splitting, feature engineering, and verification notebook |
| `docs/DATA_SCHEMA.md` | Field definitions, null/`NaN` conventions, anti-leakage guarantees, and usage examples |
| `requirements.txt` | Python dependencies (`pyspark`, `pandas`, `pyarrow`, etc.) |

### Processed Output Datasets (`data/processed/`)

| File | Rows | Purpose |
| --- | ---: | --- |
| `user_splits.parquet` | 131,209 | Disjoint user-to-split mapping (`train` / `val` / `test`) and target order keys |
| `candidates_train.parquet` | 5,946,794 | Training `(user_id, product_id, label)` candidates from prior orders |
| `candidates_val.parquet` | 1,262,780 | Validation `(user_id, product_id, label)` candidates from prior orders |
| `candidates_test.parquet` | 1,265,087 | Test `(user_id, product_id, label)` candidates from prior orders |
| `features_train.parquet` | 5,946,794 | 10-column training feature table for modeling |
| `features_val.parquet` | 1,262,780 | 10-column validation feature table for hyperparameter tuning |
| `features_test.parquet` | 1,265,087 | 10-column test feature table for scoring and evaluation |
| `product_metadata.parquet` | 49,688 | Product names joined with aisle and department names for UI display |
| `user_summary_test.parquet` | 19,682 | Per-user historical and target-order summary statistics for test users |
| `target_order_items_test.parquet` | 207,492 | Complete next-order item list for test users (`is_in_candidates` flag included) |
| `split_summary.json` / `candidates_summary.json` / `features_summary.json` / `metadata_summary.json` | — | Stage-by-stage verification metrics and distribution summaries |

See `docs/DATA_SCHEMA.md` for full column specifications and reproduction commands.
