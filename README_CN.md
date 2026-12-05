# 个性化复购预测与 Top-K 商品推荐

## 小组成员：Huaicheng Huang, Yingchun Yuan, Linke Yu

本项目利用 Instacart 历史订单数据，预测用户在下一笔订单中可能会再次购买哪些之前买过的商品，并生成个性化的 **Top-K 推荐列表**。

## 1. 项目概述

核心研究问题是：

> 基于历史购买行为构建的模型，能否比“推荐用户最常购买或最近购买的商品”更准确地预测下一单复购？

对于每位用户：

1. 收集目标订单之前购买过的商品。
2. 将每件去重的历史购买商品作为候选商品。
3. 预测每个候选商品是否会出现在目标订单中。
4. 按预测得分对候选商品排序，并推荐排名最高的 Top-K 个商品。

每个样本代表一个**用户—商品对（user–product pair）**：

- **Label 1：** 该候选商品出现在目标订单中。
- **Label 0：** 该候选商品未出现在目标订单中。

本项目聚焦于**预测用户对曾购买过商品的复购行为**，推荐用户从未购买过的新商品不在当前范围内。

## 2. 数据集

本项目使用 **Instacart Market Basket Analysis** 数据集，最初由 Instacart 为其 Kaggle 竞赛发布。

下载镜像：[Hugging Face — Instacart Market Basket Analysis](https://huggingface.co/datasets/attik/Instacart-Market-Basket-Analysis/tree/main)

该镜像为第三方数据源。

请将以下六个 CSV 文件放置在 `data/` 目录下：

| 文件名 | 用途 |
| --- | --- |
| `orders.csv` | 用户信息、订单序号、下单时间及相邻订单间隔天数 |
| `order_products__prior.csv` | 历史订单商品明细，用于构建候选集与特征工程 |
| `order_products__train.csv` | 带标签的最终订单商品明细，用于构建目标标签 |
| `products.csv` | 商品名称及品类标识 |
| `aisles.csv` | 货架过道（Aisle）名称 |
| `departments.csv` | 商品部门（Department）名称 |

该数据集包含约 **20 万名用户、340 万笔订单、5 万种商品以及 3,200 万条历史订单商品明细记录**。

## 3. 团队分工

### Member 1：数据处理与基础特征 - Huaicheng Huang

- 检查数据表结构、缺失值、重复值以及表间关联关系。
- 使用 Spark 关联并聚合历史订单，按需保存处理后的数据。
- 按用户将数据划分为训练集、验证集和测试集。
- 从历史已购商品生成用户—商品候选集，并利用目标订单构建标签。
- 构建基础特征，包括购买频次、最近购买间隔、用户历史订单数、平均篮子大小及商品级统计特征。
- 确保特征仅使用合法的历史信息，严格防止数据泄漏。
- 为下游建模与可视化提供特征表、字段说明、历史摘要及商品元数据（详见 [Data Schema & Handoff Guide](docs/DATA_SCHEMA.md) / [中文字段说明](docs/DATA_SCHEMA_CN.md)）。

### Member 2：基线方法与模型训练 - Yingchun Yuan

- 实现基于购买频次（frequency-based）和基于新近度（recency-based）的推荐基线。
- 训练逻辑回归（Logistic Regression）以及一种树模型（LightGBM 或 XGBoost 二选一）。
- 处理模型特定的预处理并在验证集上进行超参数调优。
- 在各方法间使用完全一致的数据划分与候选集，生成候选得分与 Top-K 推荐列表。
- 按统一格式导出预测结果以供评估。
- 记录模型配置、训练耗时与预测耗时。

### Member 3：评估与可视化展示

- 使用 Precision@K 与 Recall@K 实现统一的评估流程，NDCG@K 作为可选指标。
- 对比基线方法与预测模型的推荐质量。
- 生成结果对比表格与图表，并汇总运行耗时指标。
- 搭建一个简洁的展示页面，呈现用户购买历史、推荐商品、实际下一单商品及命中情况。
- 整理评估结果与图表，用于最终报告与答辩展示。
