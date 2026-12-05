# Personalized Repurchase Prediction and Top K Recommendation

This project uses historical Instacart orders to predict which previously purchased products a user will buy again in their next order and generate personalized **Top K recommendations**.

## 1. Project Overview

The central question is:

> Can a model using historical purchasing behavior predict repurchases in the next order more accurately than recommending a user's most frequently or recently purchased products?

For each user:

1. Collect products purchased before the target order.
2. Treat each distinct historical product as a candidate.
3. Predict whether each candidate appears in the target order.
4. Rank candidates by their scores and recommend the top K products.

Each sample represents a **pair of a user and a product**:

A label of **1** marks a product that appears in the target order. A label of **0** marks a candidate that does not appear in that order.

The project focuses on **repurchasing previously purchased products**. Recommending products a user has never purchased is outside the current scope.

## 2. Dataset

We use the **Instacart Market Basket Analysis** dataset, originally released by Instacart for its Kaggle competition.

Download the dataset from the [Instacart Market Basket Analysis mirror on Hugging Face](https://huggingface.co/datasets/attik/Instacart-Market-Basket-Analysis/tree/main)

The mirror is hosted by an independent provider.

Place the following six CSV files in `data/raw/`:

| File | Purpose |
| --- | --- |
| `orders.csv` | Users, order sequence, order timing, and intervals between orders |
| `order_products__prior.csv` | Historical order items for candidate generation and feature engineering |
| `order_products__train.csv` | Items in labeled final orders for target construction |
| `products.csv` | Product names and category identifiers |
| `aisles.csv` | Aisle names |
| `departments.csv` | Department names |

The dataset contains approximately **200,000 users, 3.4 million orders, 50,000 products, and 32 million records of products in historical orders**.

## 3. Project Layout

| Location | Contents |
| --- | --- |
| `notebooks/01_data_preparation_and_features.ipynb` | Spark data preparation, user splits, candidate labels, and feature engineering |
| `notebooks/02_baseline_and_models.ipynb` | Frequency and recency baselines, Logistic Regression, and LightGBM |
| `notebooks/03_feature_extension_experiments.ipynb` | Purchase cycle and basket similarity experiments |
| `src/` | Data preparation and experiment scripts |
| `docs/` | Data schemas and prediction output format |
| `data/raw/` | Six original Instacart CSV files |
| `data/processed/` | Split, candidate, feature, and evaluation input tables |
| `data/model_results/` | Validation and test predictions, fitted models, and run records |

## 4. Run the Pipeline

Install the dependencies with `python -m pip install -r requirements.txt` in a Python 3.12 environment. Select that environment as the Jupyter kernel. The Spark preparation step also uses Java 17.

1. Place the six CSV files in `data/raw/`. Run the [data preparation notebook](notebooks/01_data_preparation_and_features.ipynb) to populate `data/processed/`.
2. Run the [baselines and models notebook](notebooks/02_baseline_and_models.ipynb). It fits on the training split, selects both models by mean validation Recall@10 across users, and scores the test split once the settings are fixed.
3. Use `data/model_results/test/` to compare Precision@K and Recall@K at K = 5, 10, and 20. The predictions, timing records, and fitted models follow the [prediction output format](docs/PREDICTION_OUTPUTS.md).

The [feature extension experiments](notebooks/03_feature_extension_experiments.ipynb) compare each new feature set with the original models. Results and fitted models are saved in `data/feature_extensions/`.

The [Data Schema and Handoff Guide](docs/DATA_SCHEMA.md) describes the processed inputs and the reproducible Spark script sequence. Git ignores the `data/` directory, which contains the local datasets and generated results.
