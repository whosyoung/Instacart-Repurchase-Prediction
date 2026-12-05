# Data Schema & Downstream Handoff Guide (Member 1)

This document defines all processed datasets, feature schemas, anti-leakage guarantees, and usage guidelines produced by **Member 1 (Data Preparation and Feature Engineering)** for **Member 2 (Baselines & Modeling)** and **Member 3 (Evaluation & Visualization)**.

---

## 1. Output Files Overview (`data/processed/`)

| File | Rows | Primary Consumer | Purpose |
|---|---:|---|---|
| `features_train.parquet` | 5,946,794 | Member 2 | Training set (10 columns: keys, label, 7 features) |
| `features_val.parquet` | 1,262,780 | Member 2 | Validation set for hyperparameter tuning (`Recall@10`) |
| `features_test.parquet` | 1,265,087 | Member 2 & 3 | Held-out test set for scoring, ranking, and evaluation |
| `user_splits.parquet` | 131,209 | Member 2 & 3 | Mutually exclusive user-to-split mapping (`train` / `val` / `test`) |
| `product_metadata.parquet` | 49,688 | Member 3 | Product names joined with aisle and department labels |
| `user_summary_test.parquet` | 19,682 | Member 3 | Per-user historical & next-order summary stats for test users |
| `target_order_items_test.parquet` | 207,492 | Member 3 | Complete next-order item list for test users (repurchase + new) |

> **Git / Sharing Note:** `data/` is ignored in `.gitignore`. Commit code (`src/`), `notebooks/`, `docs/`, and JSON summaries (`data/processed/*.json` if shared separately) rather than pushing raw CSVs or Parquet files to Git. Teammates can reproduce all tables locally by running the scripts in `src/`.

---

## 2. Primary Modeling Interface: `features_{train,val,test}.parquet`

All three splits share the exact 10-column schema specified in the project interface:

| # | Column | Type | Formula / Definition | Null / Edge Case Rule |
|---:|---|---|---|---|
| 1 | `user_id` | `int32` | Integer shopper ID | Never null |
| 2 | `product_id` | `int32` | Integer product ID | Never null |
| 3 | `label` | `int32` | `1` if `(user_id, product_id)` appears in the user's target order (`eval_set == 'train'`), else `0` | Always `0` or `1` |
| 4 | `up_purchase_count` | `int32` | Number of prior orders by `user_id` containing `product_id` | Integer `>= 1` and `<= user_order_count` |
| 5 | `up_order_rate` | `double` | `up_purchase_count / user_order_count` | Float in `(0.0, 1.0]` |
| 6 | `up_orders_since_last` | `int32` | `target_order_number - max(prior order_number with product_id)` (`1` if bought in the immediately preceding order) | Integer in `[1, user_order_count]` |
| 7 | `user_order_count` | `int32` | Number of prior orders by `user_id` strictly before `target_order_number` | Integer `>= 3` |
| 8 | `user_avg_basket_size` | `double` | Total prior order-item rows of `user_id` divided by `user_order_count` | Float `>= 1.0` |
| 9 | `product_purchase_count` | `int32` | Total prior order-item rows of `product_id` computed **strictly across `train` split users only** | `0` if `product_id` never appeared in `train` users' prior history |
| 10 | `product_reorder_rate` | `double` | Mean `reordered` ratio of `product_id` computed **strictly across `train` split users only** | `NaN` (`null` in Parquet) when `product_purchase_count == 0` |

### Modeling Notes for Member 2
* **Rule Baselines** can be computed directly from `features_val.parquet` / `features_test.parquet`:
  * **Frequency Baseline:** rank each user's candidates descending by `up_purchase_count` (or `up_order_rate`, breaking ties consistently).
  * **Recency Baseline:** rank each user's candidates ascending by `up_orders_since_last`.
* **Missing Values (`NaN`):**
  * `val` has `477` rows (`358` distinct products) and `test` has `455` rows (`336` distinct products) with `product_purchase_count == 0` and `product_reorder_rate == NaN`.
  * **LightGBM / XGBoost:** handles `NaN` natively.
  * **Logistic Regression:** fit an imputer (e.g., median or global `train` mean `~0.533`, or `0.0` + missingness indicator) **only on `train`** before transforming `val` / `test`.

---

## 3. Auxiliary Tables Schema

### `user_splits.parquet`
* `user_id` (`int32`), `split` (`string`: `train` | `val` | `test`), `target_order_id` (`int32`), `target_order_number` (`int32`), `prior_order_count` (`int32`)
* Split counts (`seed = 42`): `train = 91,846` (70.0%), `val = 19,681` (15.0%), `test = 19,682` (15.0%).

### `product_metadata.parquet`
* `product_id` (`int32`), `product_name` (`string`), `aisle_id` (`int32`), `aisle` (`string`), `department_id` (`int32`), `department` (`string`)

### `user_summary_test.parquet`
* `user_id` (`int32`), `target_order_id` (`int32`), `target_order_number` (`int32`), `user_order_count` (`int32`), `user_avg_basket_size` (`double`), `avg_days_between_orders` (`double`), `distinct_prior_products` (`int32`), `target_basket_size` (`int32`), `target_repurchase_count` (`int32`), `target_new_count` (`int32`)

### `target_order_items_test.parquet`
* `user_id` (`int32`), `target_order_id` (`int32`), `product_id` (`int32`), `add_to_cart_order` (`int32`), `reordered` (`int32`), `is_in_candidates` (`int32`: `1` if in `features_test.parquet`, `0` if first-time purchase)

---

## 4. Anti-Leakage & Evaluation Notes

1. **Disjoint User Partitioning:** Only the `131,209` users with labeled `eval_set == 'train'` target orders are included. The `75,000` unlabeled Kaggle `eval_set == 'test'` users are excluded everywhere. Users are partitioned mutually exclusively (`train_val = 0`, `train_test = 0`, `val_test = 0`).
2. **Temporal Isolation:** All features use only `eval_set == 'prior'` orders with `order_number < target_order_number`. Target orders are never used in candidate filtering or feature calculation.
3. **Train-Only Global Product Stats:** `product_purchase_count` and `product_reorder_rate` are aggregated solely from `train`-split users' prior orders.
4. **Evaluation Denominator Note for Member 3:** Across all 131,209 target orders, `828,824` / `1,384,617` (`59.86%`) target items are repeat purchases present in prior-history candidates (`40.14%` are first-time items outside project scope). Keep the denominator consistent (`target_repurchase_count` vs `target_basket_size`) across all baselines and models when reporting `Recall@K`.

---

## 5. Quick-Start Example (Python / pandas)

```python
import pandas as pd

train_df = pd.read_parquet("data/processed/features_train.parquet")
val_df = pd.read_parquet("data/processed/features_val.parquet")
test_df = pd.read_parquet("data/processed/features_test.parquet")

product_meta = pd.read_parquet("data/processed/product_metadata.parquet")
test_with_names = test_df.merge(product_meta, on="product_id", how="left")
```

## 6. Reproducing End-to-End from Raw CSVs

```powershell
.\.venv\Scripts\python.exe src\split_dataset.py
.\.venv\Scripts\python.exe src\build_candidates.py
.\.venv\Scripts\python.exe src\build_features.py
.\.venv\Scripts\python.exe src\build_metadata_and_summaries.py
```
