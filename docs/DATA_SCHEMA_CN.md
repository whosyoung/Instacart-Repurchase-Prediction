# 数据字段说明与下游交接指南（Member 1）

本文档定义由 **Member 1（数据处理与基础特征）** 生成的全部处理后数据集、特征表结构、防信息泄漏保障以及下游使用规范，供 **Member 2（Baseline 与模型训练）** 和 **Member 3（评估与可视化展示）** 直接使用。

---

## 1. 输出文件总览（`data/processed/`）

| 文件名 | 行数 | 主要使用方 | 用途说明 |
|---|---:|---|---|
| `features_train.parquet` | 5,946,794 | Member 2 | 训练集（10 列：主键、标签与 7 个特征） |
| `features_val.parquet` | 1,262,780 | Member 2 | 验证集（用于基于 `Recall@10` 的超参数调优） |
| `features_test.parquet` | 1,265,087 | Member 2 & 3 | 独立测试集（用于打分、排序与最终评估） |
| `user_splits.parquet` | 131,209 | Member 2 & 3 | 互斥的用户划分映射表（`train` / `val` / `test`） |
| `product_metadata.parquet` | 49,688 | Member 3 | 商品名称及关联的过道（aisle）、部门（department）信息 |
| `user_summary_test.parquet` | 19,682 | Member 3 | 测试集每位用户的历史购买与下一单汇总统计 |
| `target_order_items_test.parquet` | 207,492 | Member 3 | 测试集用户实际下一单的完整商品明细（含复购与首购） |

> **Git 与文件共享说明：** `data/` 已加入 `.gitignore`。向 Git 提交时仅提交代码（`src/`）、`notebooks/`、`docs/` 等文件，不要提交原始 CSV 或 Parquet 文件；队友拉取代码后可直接运行 `src/` 下的脚本在本地完整复现所有表。

---

## 2. 核心建模接口：`features_{train,val,test}.parquet`

三个集合严格共享以下 10 列结构（与项目接口定义完全一致）：

| 序号 | 列名 | 类型 | 计算公式 / 定义 | 空值与边界规则 |
|---:|---|---|---|---|
| 1 | `user_id` | `int32` | 整数用户 ID | 永不为空 |
| 2 | `product_id` | `int32` | 整数商品 ID | 永不为空 |
| 3 | `label` | `int32` | 若 `(user_id, product_id)` 出现在该用户目标订单（`eval_set == 'train'`）中为 `1`，否则为 `0` | 恒为 `0` 或 `1` |
| 4 | `up_purchase_count` | `int32` | `user_id` 的历史订单中包含 `product_id` 的订单数 | 整数，`>= 1` 且 `<= user_order_count` |
| 5 | `up_order_rate` | `double` | `up_purchase_count / user_order_count` | 浮点数，范围 `(0.0, 1.0]` |
| 6 | `up_orders_since_last` | `int32` | `target_order_number - 最近一次购买该商品的 prior 订单号`（上一单买过则为 `1`） | 整数，范围 `[1, user_order_count]` |
| 7 | `user_order_count` | `int32` | `user_id` 在 `target_order_number` 之前的历史订单总数 | 整数，`>= 3` |
| 8 | `user_avg_basket_size` | `double` | `user_id` 历史订单商品明细总行数 ÷ `user_order_count` | 浮点数，`>= 1.0` |
| 9 | `product_purchase_count` | `int32` | **仅使用 `train` 划分用户的历史订单**统计该商品的购买明细行数 | 若商品未在 `train` 用户历史中出现，则为 `0` |
| 10 | `product_reorder_rate` | `double` | **仅使用 `train` 划分用户的历史订单**计算该商品 `reordered` 平均值 | 当 `product_purchase_count == 0` 时为 `NaN`（Parquet 中为 `null`） |

### 给 Member 2 的建模注意事项
* **规则基线（Baselines）** 可直接基于 `features_val.parquet` / `features_test.parquet` 计算：
  * **频次基线（Frequency Baseline）：** 对每个用户的候选商品按 `up_purchase_count`（或 `up_order_rate`）降序排列（并保持一致的平局处理规则）。
  * **新近度基线（Recency Baseline）：** 对每个用户的候选商品按 `up_orders_since_last` 升序排列。
* **缺失值（`NaN`）处理：**
  * 在 `val` 中有 `477` 行（`358` 个去重商品）、在 `test` 中有 `455` 行（`336` 个去重商品）满足 `product_purchase_count == 0` 且 `product_reorder_rate == NaN`。
  * **LightGBM / XGBoost：** 可原生处理 `NaN`，无需额外填充。
  * **Logistic Regression：** 必须在**仅使用 `train` 集**拟合缺失值填充器（例如用训练集均值 `~0.533`、中位数或 `0.0` + 缺失指示列）后，再应用到 `val` 和 `test`。

---

## 3. 辅助表结构说明

### `user_splits.parquet`
* 字段：`user_id` (`int32`)、`split` (`string`: `train` | `val` | `test`)、`target_order_id` (`int32`)、`target_order_number` (`int32`)、`prior_order_count` (`int32`)
* 划分规模（`seed = 42`）：`train = 91,846`（70.0%）、`val = 19,681`（15.0%）、`test = 19,682`（15.0%）。

### `product_metadata.parquet`
* 字段：`product_id` (`int32`)、`product_name` (`string`)、`aisle_id` (`int32`)、`aisle` (`string`)、`department_id` (`int32`)、`department` (`string`)

### `user_summary_test.parquet`
* 字段：`user_id` (`int32`)、`target_order_id` (`int32`)、`target_order_number` (`int32`)、`user_order_count` (`int32`)、`user_avg_basket_size` (`double`)、`avg_days_between_orders` (`double`)、`distinct_prior_products` (`int32`)、`target_basket_size` (`int32`)、`target_repurchase_count` (`int32`)、`target_new_count` (`int32`)

### `target_order_items_test.parquet`
* 字段：`user_id` (`int32`)、`target_order_id` (`int32`)、`product_id` (`int32`)、`add_to_cart_order` (`int32`)、`reordered` (`int32`)、`is_in_candidates` (`int32`：`1` 表示在 `features_test.parquet` 候选中，`0` 表示目标订单中的首次购买商品)

---

## 4. 防信息泄漏保障与评估口径说明

1. **按用户互斥划分：** 仅纳入带有真实目标标签（`eval_set == 'train'`）的 `131,209` 名用户；Kaggle 数据集中无标签的 `75,000` 名 `eval_set == 'test'` 用户已全部排除。各集合间用户零重叠（`train_val = 0`、`train_test = 0`、`val_test = 0`）。
2. **严格时序隔离：** 所有特征均只使用 `eval_set == 'prior'` 且 `order_number < target_order_number` 的历史订单，目标订单信息绝不进入候选筛选或特征计算。
3. **全局商品统计仅限训练集：** `product_purchase_count` 与 `product_reorder_rate` 仅聚合自 `train` 集用户的历史订单。
4. **给 Member 3 的 `Recall@K` 分母口径提示：** 在全部 131,209 笔目标订单的 `1,384,617` 条商品记录中，有 `828,824` 条（`59.86%`）为历史上买过的复购商品（其余 `40.14%` 为首次购买的新品，超出纯复购任务范围）。计算 `Recall@K` 时，请确保所有基线和模型使用完全一致的分母口径（按候选集复购正例 `target_repurchase_count` 或按目标订单全量商品 `target_basket_size`）。

---

## 5. 快速读取示例（Python / pandas）

```python
import pandas as pd

train_df = pd.read_parquet("data/processed/features_train.parquet")
val_df = pd.read_parquet("data/processed/features_val.parquet")
test_df = pd.read_parquet("data/processed/features_test.parquet")

product_meta = pd.read_parquet("data/processed/product_metadata.parquet")
test_with_names = test_df.merge(product_meta, on="product_id", how="left")
```

## 6. 从原始 CSV 一键端到端复现

```powershell
.\.venv\Scripts\python.exe src\split_dataset.py
.\.venv\Scripts\python.exe src\build_candidates.py
.\.venv\Scripts\python.exe src\build_features.py
.\.venv\Scripts\python.exe src\build_metadata_and_summaries.py
```
