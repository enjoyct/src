# 第 3 步：模型搭建、统一训练框架与新版划分基线结果

## 本步目标

把 `PLSR`、`SVR`、`CNN1D`、`CNN1D + Attention` 四个模型统一到同一套数据划分、训练流程和评估口径下，并基于新版划分重新得到可比较的基线结果。

## 为什么这一步必须统一框架

1. 当前数据集只有 `278` 个样本，划分方式会显著影响结果。
2. 传统模型和深度学习模型如果不共用同一份 `train / val / test`，最终对比结论不可靠。
3. 当前样本的 `A/B/D` 目标三元组全部唯一，因此数据泄漏和标签覆盖不平衡会直接扭曲结果。

## 当前数据划分策略

使用脚本：

`scripts/create_data_split.py`

当前采用的策略是：

`multilabel_iterative_balance_v1`

同时平衡以下四类离散标签：

1. `sample_prefix`
2. `cod_code`
3. `no3_code`
4. `turbidity_code`

默认比例为 `70% / 15% / 15%`，当前划分结果为：

1. `train = 194`
2. `val = 42`
3. `test = 42`

覆盖情况：

1. `sample_prefix` 在验证集和测试集都完整覆盖。
2. `COD` 的 11 个 level 在验证集和测试集都完整覆盖。
3. `NO3` 的 12 个 level 在验证集和测试集都完整覆盖。
4. `浊度` 的 11 个 level 中，验证集完整覆盖，测试集仍缺 `D5` 和 `D8` 两个 level。

## 统一训练脚本

### 1. 传统模型

`scripts/train_traditional_models.py`

包含：

1. `PLSR`
2. `SVR`

规则：

1. 只使用 `processed/water_quality_200_800.npz`
2. 只在训练集上做超参数搜索
3. `PLSR` 使用 `StandardScaler + PLSRegression`
4. `SVR` 使用 `StandardScaler + MultiOutputRegressor(SVR)`，并对目标值做训练集标准化

### 2. 深度学习模型

`scripts/train_deep_models.py`

包含：

1. `CNN1D`
2. `CNN1D + Attention`

规则：

1. 使用同一份 `processed/splits/split_seed42.csv`
2. 输入标准化和目标标准化都只基于训练集统计量
3. 数据增强只进入训练集，不进入验证集和测试集
4. 使用早停、学习率调度和最佳权重保存

## 新版划分下的四模型基线结果

以下结果均来自新版 `split_seed42.csv` 重跑：

| 模型 | 验证集 RMSE均值 | 验证集 R²均值 | 测试集 RMSE均值 | 测试集 R²均值 |
|---|---:|---:|---:|---:|
| CNN1D | 9.1346 | 0.4792 | 9.9872 | 0.5289 |
| SVR | 9.3050 | 0.3790 | 10.1693 | 0.4113 |
| CNN1D + Attention | 10.2968 | -0.0217 | 11.7904 | 0.2527 |
| PLSR | 10.7322 | 0.2673 | 12.9977 | 0.0182 |

## 新版结果说明

1. `CNN1D` 仍然是当前四个模型中表现最好的模型。
2. `SVR` 是当前最强的传统方法，但整体仍弱于 `CNN1D`。
3. `CNN1D + Attention` 在这版划分下并没有超过基础 `CNN1D`，说明注意力结构在当前小样本设定下没有带来稳定收益。
4. `PLSR` 依然可以作为经典光谱基线保留，但整体表现最弱。

## 本步结论

基于新版划分重跑后，当前最合理的模型排序仍然是：

1. `CNN1D`
2. `SVR`
3. `CNN1D + Attention`
4. `PLSR`

也就是说，深度学习相对传统方法仍然存在提升，但提升幅度比旧版划分下更保守，这说明新版划分更严格，更适合作为正式论文结果基线。
