# 第 4 步：新版划分下的深度学习系统化调参结果

## 本步目标

在新版 `split_seed42.csv` 划分下，对 `CNN1D` 和 `CNN1D + Attention` 重新进行系统化调参，确认哪个深度学习模型更适合作为最终候选模型，并尽量把 `CNN1D` 的性能再往上推一轮。

## 本轮调参设置

使用脚本：

`scripts/tune_deep_models.py`

本轮实际运行参数为：

```powershell
python scripts/tune_deep_models.py --split-csv processed/splits/split_seed42.csv --max-trials-per-model 12 --epochs 100 --patience 15 --seed 42
```

含义是：

1. 基于新版划分重跑调参
2. 每个模型家族抽取 `12` 个 trial
3. 每个 trial 最多训练 `100` 个 epoch
4. 早停 patience 为 `15`

## 为什么这一轮调参有必要

1. 新版划分比旧版更严格，因此旧调参结果不能直接沿用。
2. 基线重跑后，`CNN1D` 虽然仍然最好，但整体 `R²` 明显下降，需要重新寻找更适合新版划分的超参数。
3. 这一轮的目标不是换课题路线，而是在相同数据设定下，看看 `CNN1D` 能否进一步缩小误差。

## 本轮调参结果总览

`results/deep_tuning/deep_tuning_overview.csv`

结果如下：

| 模型 | 最优 trial | 最优验证集 RMSE均值 | 最优测试集 RMSE均值 | 最优测试集 R²均值 |
|---|---:|---:|---:|---:|
| CNN1D | 5 | 8.6616 | 9.7348 | 0.6550 |
| CNN1D + Attention | 8 | 8.9987 | 11.1507 | 0.3734 |

说明：

1. `CNN1D` 仍然是更优的深度学习模型。
2. `CNN1D + Attention` 虽然验证集较基线有所改善，但整体仍未超过 `CNN1D`。

## 当前选中的最佳 CNN1D 配置

选中的 `CNN1D` 最优 trial 为 `trial_005`，配置为：

1. `conv_channels = [32, 64, 128]`
2. `kernel_sizes = [11, 7, 5]`
3. `hidden_dim = 256`
4. `input_dropout = 0.35`
5. `head_dropout = 0.10`
6. `batch_size = 32`
7. `lr = 0.001`
8. `weight_decay = 1e-05`
9. `grad_clip_norm = 1.0`

对应文件：

1. `results/deep_tuning/cnn1d/cnn1d_best_config.json`
2. `results/deep_tuning/cnn1d/best_run/cnn1d_summary.json`

## 调参后 CNN1D 的正式复训结果

最佳 trial 选出后，脚本会自动再做一次完整复训并保存完整产物。当前 `best_run` 结果为：

1. 验证集平均 `RMSE = 8.7023`
2. 验证集平均 `R² = 0.5879`
3. 测试集平均 `RMSE = 9.4141`
4. 测试集平均 `R² = 0.6359`

与新版基线 `CNN1D` 相比：

1. 测试集平均 `RMSE` 从 `9.9872` 下降到 `9.4141`
2. 测试集平均 `R²` 从 `0.5289` 提升到 `0.6359`

说明这一轮调参对 `CNN1D` 是有效的。

## 本轮结论

在新版划分下重新调参后，可以得到三个明确结论：

1. `CNN1D` 依然是当前最优深度学习模型。
2. 重新调参后，`CNN1D` 相比新版基线又有一轮可观提升。
3. `CNN1D + Attention` 仍然没有显示出超过 `CNN1D` 的优势。

因此，当前最合理的下一步已经不是继续在两个深度学习家族之间摇摆，而是围绕这版最优 `CNN1D` 配置做多随机种子稳定性复验。
