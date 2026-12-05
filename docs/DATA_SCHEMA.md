# Processed Data Schema

This guide describes the processed tables, modeling features, and repurchase evaluation protocol.

---

## 1. Output Files Overview (`data/processed/`)

| File | Rows | Purpose |
|---|---:|---|
| `features_train.parquet` | 5,946,794 | Training set (10 columns: keys, label, 7 features) |
| `features_val.parquet` | 1,262,780 | Validation set for hyperparameter tuning (`Recall@10`) |
| `features_test.parquet` | 1,265,087 | Test set for scoring, ranking, and evaluation |
| `user_splits.parquet` | 131,209 | Unique split assignment for each user (`train` / `val` / `test`) |
| `product_metadata.parquet` | 49,688 | Product names joined with aisle and department labels |
| `user_summary_test.parquet` | 19,682 | Purchase history and next order statistics for each test user |
| `target_order_items_test.parquet` | 207,492 | Complete item list for the next order for test users (repurchase + new) |

> Git ignores `data/`. Place the source CSVs in `data/raw/` and use the scripts below to reproduce the processed tables.

---

## 2. Primary Modeling Interface: `features_{train,val,test}.parquet`

All three splits share the exact schema with ten columns specified in the project interface:

| # | Column | Type | Formula / Definition | Null / Edge Case Rule |
|---:|---|---|---|---|
| 1 | `user_id` | `int32` | Integer shopper ID | Never null |
| 2 | `product_id` | `int32` | Integer product ID | Never null |
| 3 | `label` | `int32` | `1` if `(user_id, product_id)` appears in the user's target order (`eval_set == 'train'`), else `0` | Always `0` or `1` |
| 4 | `up_purchase_count` | `int32` | Number of prior orders by `user_id` containing `product_id` | Integer `>= 1` and `<= user_order_count` |
| 5 | `up_order_rate` | `double` | `up_purchase_count / user_order_count` | Float in `(0.0, 1.0]` |
| 6 | `up_orders_since_last` | `int32` | `target_order_number - max(prior order_number with product_id)` (`1` if bought in the immediately preceding order) | Integer in `[1, user_order_count]` |
| 7 | `user_order_count` | `int32` | Number of prior orders by `user_id` strictly before `target_order_number` | Integer `>= 3` |
| 8 | `user_avg_basket_size` | `double` | Total item rows from prior orders of `user_id` divided by `user_order_count` | Float `>= 1.0` |
| 9 | `product_purchase_count` | `int32` | Total item rows from prior orders of `product_id` computed **strictly across `train` split users only** | `0` if `product_id` never appeared in `train` users' prior history |
| 10 | `product_reorder_rate` | `double` | Mean `reordered` ratio of `product_id` computed **strictly across `train` split users only** | `NaN` (`null` in Parquet) when `product_purchase_count == 0` |

### Modeling Notes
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
* `user_id` (`int32`), `target_order_id` (`int32`), `product_id` (`int32`), `add_to_cart_order` (`int32`), `reordered` (`int32`), `is_in_candidates` (`int32`: `1` if in `features_test.parquet`, `0` if first purchase)

---

## 4. Data Isolation and Evaluation

1. **Disjoint User Partitioning:** Only the `131,209` users with labeled `eval_set == 'train'` target orders are included. The `75,000` unlabeled Kaggle `eval_set == 'test'` users are excluded everywhere. Users are partitioned mutually exclusively (`train_val = 0`, `train_test = 0`, `val_test = 0`).
2. **Temporal Isolation:** All features use only `eval_set == 'prior'` orders with `order_number < target_order_number`. Target orders are never used in candidate filtering or feature calculation.
3. **Global Product Statistics from Training Users:** `product_purchase_count` and `product_reorder_rate` are aggregated solely from the prior orders of users in the training split.
4. **Repurchase evaluation.** Of 1,384,617 items in the target orders, 828,824 are repurchases. Divide each user's Top K hits by their actual repurchase count (`target_repurchase_count`). Average Recall@K over users with at least one actual repurchase.

---

## 5. Reading the Tables (Python / pandas)

```python
import pandas as pd

train_df = pd.read_parquet("data/processed/features_train.parquet")
val_df = pd.read_parquet("data/processed/features_val.parquet")
test_df = pd.read_parquet("data/processed/features_test.parquet")

product_meta = pd.read_parquet("data/processed/product_metadata.parquet")
test_with_names = test_df.merge(product_meta, on="product_id", how="left")
```

## 6. Reproducing the Tables from Raw CSVs

```powershell
.\.venv\Scripts\python.exe src\split_dataset.py
.\.venv\Scripts\python.exe src\build_candidates.py
.\.venv\Scripts\python.exe src\build_features.py
.\.venv\Scripts\python.exe src\build_metadata_and_summaries.py
```
