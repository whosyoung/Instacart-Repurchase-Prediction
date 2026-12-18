# Instacart Repurchase Prediction and Top K Recommendations

This project uses historical Instacart orders to predict which previously purchased products a user will buy again in their next order and generate personalized **Top K recommendations**.

## Live Streamlit Demo

[Open the Streamlit demo](https://eecs6893-repurchase-demo.streamlit.app/)

Compare Precision@K, Recall@K, and prediction and export runtimes for the four recommendation methods. In **User Demo**, choose a test user, a method, and a cutoff of 5, 10, or 20 to see the user's purchase history and compare the recommendations with the actual next order.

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

The [extended evaluation notebook](notebooks/05_extended_evaluation.ipynb) uses the existing test predictions to conduct further analysis:

- User behavior analysis across 12 user groups.
- Fixed recommendation size and ceiling-adjusted recall.
- Recommendation quality and computational cost.
- Ranking scalability across different candidate sizes.

The generated figures are saved in `figures/`.

The [Data Schema and Handoff Guide](docs/DATA_SCHEMA.md) describes the processed inputs and the reproducible Spark script sequence. Git ignores the `data/` directory, which contains the local datasets and generated results.

## 5. Team Responsibilities

### Huaicheng Huang

**Data Preparation and Feature Engineering**

1. Inspect raw table schemas, missing values, duplicate records, and relationships between tables.
2. Join and aggregate historical orders with Spark and save the processed tables.
3. Assign users to separate training, validation, and test sets.
4. Build candidate pairs from products each user previously bought and use the target order to assign repurchase labels.
5. Build features for purchase frequency, orders since the most recent purchase, user order count, average basket size, and product purchase behavior.
6. Construct features from eligible prior orders and compute global product statistics using only training users.
7. Provide the feature tables, field definitions, purchase history summaries, and product metadata for modeling and visualization. [Data Schema and Handoff Guide](docs/DATA_SCHEMA.md)

### Yingchun Yuan

**Baselines and Model Training**

1. Implement recommendation baselines that rank products by purchase frequency and purchase recency.
2. Train Logistic Regression and LightGBM on the prepared features.
3. Fit preprocessing on the training set and select model settings by mean validation Recall@10 across users.
4. Score the same candidate products and generate Top K recommendations using the same user splits for all methods.
5. Export candidate scores and ranked recommendations in a common format for evaluation. [Prediction Output Format](docs/PREDICTION_OUTPUTS.md)
6. Record model settings, training times, and prediction times.
7. Compare the purchase cycle and basket similarity extensions with the base feature set.

### Linke Yu

**Evaluation and Visualization**

1. Evaluate recommendation performance using Precision@K and Recall@K.
2. Compare recommendation quality across four methods on the test set.
3. Analyze recommendation performance across different user behavior groups.
4. Examine the impact of fixed recommendation size using ceiling-adjusted recall.
5. Analyze computational cost, runtime breakdown, and ranking scalability.
6. Build and deploy an interactive Streamlit recommendation dashboard.
7. Consolidate experimental results, tables, and figures for the final report and presentation.
