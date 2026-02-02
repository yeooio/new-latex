# task2 文件说明

本文件夹内容严格对应 task2.md 中的四个子任务与敏感性分析。

- bias_audit_results.csv
  - 子任务 1 机制偏向性对比结果（按赛季、方法输出 Corr_Fan/Corr_Judge/Psi 等）。

- counterfactual_displacement.csv
  - 子任务 2 争议案例一致性分析输出（位移量、是否翻转等）。

- intervention_impact_log.csv
  - 子任务 3 Bottom-2 评委裁决影响评估日志（Bottom2 候选、修正与否）。

- optimization_pareto_front.csv
  - 子任务 4 NSGA-II 的帕累托前沿解集与推荐标记。

- sensitivity_analysis.csv
  - 敏感性分析结果（不同噪声强度 alpha 的 Psi 分布与 S 指数）。

- contestant_name_mapping.csv
  - contestant_id → celebrity_name 映射表（由 data_.ipynb 对应规则从原始数据生成）。

- issues.md
  - 数据缺失/逻辑提示记录。

- run_task2.py
  - 任务2完整实现脚本（严格按 task2.md 步骤，自动生成上述结果）。

- task2.md
  - 任务2原始建模文档。
