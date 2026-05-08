# src_best 文档索引

这组文档按实验流程组织，适合直接作为论文实验章节、答辩说明和项目复盘材料的基础。

## 推荐阅读顺序

1. [step_00_dataset_audit.md](step_00_dataset_audit.md)
   数据集结构审计：样本数量、标签完整性、波段范围、A/B/D 标签组合特点。

2. [step_01_preprocessing.md](step_01_preprocessing.md)
   光谱预处理：截取 200-800 nm，有效波段输出，生成训练用 `processed/` 数据。

3. [step_02_data_augmentation.md](step_02_data_augmentation.md)
   数据增强：小样本条件下扩充训练集，增强只用于训练集样本。

4. [step_03_modeling.md](step_03_modeling.md)
   基础建模：传统模型与深度学习模型的初始对比。

5. [step_04_deep_tuning.md](step_04_deep_tuning.md)
   深度模型调参：CNN1D 与 CNN1D+Attention 的参数搜索。

6. [step_05_cnn1d_refinement.md](step_05_cnn1d_refinement.md)
   CNN1D 细化实验：围绕当前最优结构继续优化。

7. [step_06_final_results.md](step_06_final_results.md)
   最终结果：当前推荐模型、最终指标和正式结论口径。

8. [step_07_accuracy_optimization.md](step_07_accuracy_optimization.md)
   准确率优化实验：预处理、增强强度、损失函数和目标权重筛选。

9. [step_08_low_accuracy_diagnosis.md](step_08_low_accuracy_diagnosis.md)
   低准确率诊断：解释为什么预测值是小数，以及当前结果低的主要原因。

10. [GUI_APP_MANUAL.md](GUI_APP_MANUAL.md)
    GUI 使用说明：单样本预测、批量预测、结果查看与导出。

11. [step_09_multitask_classification_system.md](step_09_multitask_classification_system.md)
    最终系统主线：多任务浓度等级预测，三参数平均准确率达到 86.51%。

## 当前项目结论速记

当前最终系统主线已调整为多任务浓度等级预测。模型输入为 200-800 nm 紫外光谱，输出 `COD / NO3 / 浊度` 三个参数的等级标签，并映射为对应浓度值。

最终推荐模型为 `CNN1D 三头分类 ensemble`，在 `等级误差 <= 2` 的检测口径下，测试集三参数平均准确率为：

| 模型 | COD准确率 | NO3准确率 | 浊度准确率 | 三参数平均准确率 |
|---|---:|---:|---:|---:|
| CNN1D 多任务分类 ensemble | 97.62% | 83.33% | 78.57% | 86.51% |

旧的连续浓度回归实验仍可作为对比和分析保留，但不再作为“准确率 >= 85%”的主指标。
