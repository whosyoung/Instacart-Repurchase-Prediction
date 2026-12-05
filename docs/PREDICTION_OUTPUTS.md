# Prediction Output Format

All four methods use the same candidate sets for each user in validation and testing. Each candidate is a product the user bought before their target order.

## Inputs

The [baselines and models notebook](../notebooks/02_baseline_and_models.ipynb) reads `features_train.parquet`, `features_val.parquet`, and `features_test.parquet` from `data/processed/`. Each table contains `user_id`, `product_id`, `label`, and seven features. The notebook fits models on the training split, selects settings on validation, and then scores the test split. [Processed data schema](DATA_SCHEMA.md)

## Predictions

Both `data/model_results/validation/` and `data/model_results/test/` contain a pair of Parquet files for each method.

| Method in filenames | Score |
|---|---|
| `frequency` | Prior purchase count |
| `recency` | Negative number of orders since the last purchase |
| `logistic_regression` | Predicted probability of repurchase |
| `lightgbm` | Predicted probability of repurchase |

* `{method}_scores.parquet` has one row per candidate with `user_id`, `product_id`, `label`, `score`, and `method`.
* `{method}_topk.parquet` has the same columns plus the cutoff `k` and a `rank` that starts at one. Filter to a single `k` before evaluation because a product with a high rank can appear under multiple cutoffs. Each user contributes up to `k` rows. The ranking sorts by descending score, then ascending product ID.

| Split | Score rows per method | K = 5 | K = 10 | K = 20 |
|---|---:|---:|---:|---:|
| Validation | 1,262,780 | 97,755 | 192,035 | 364,489 |
| Test | 1,265,087 | 97,741 | 191,856 | 363,692 |

## Evaluation

Use the `test/` files to compare Precision@K and Recall@K for K = 5, 10, and 20. A hit is a Top K row with `label = 1`. The Recall@K denominator is the user's actual number of repurchased products in the next order. Sum `label` by user in any one complete test scores file to obtain this count. Exclude users with zero actual repurchases when averaging Recall@K across users.

`tuning_results.csv` records the parameter trials and selected settings. `validation_selection.csv` reports validation Recall@10 for all four methods. `runtime.csv` reports stage times in seconds, and `run_config.json` records the feature order, selected settings, and package versions. The fitted models are in `data/model_results/models/`.
