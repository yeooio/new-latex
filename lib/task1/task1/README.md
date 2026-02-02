# Task 1（LBI 反演粉丝投票）

本文件夹内容严格按 `task1.md`（GLBI 版本）实现：

- 从 `ms_data(1)/ms_data/week_panel2.csv` 读取两次预处理后的数据。
- 使用 **广义逻辑边界反演 GLBI**：在单纯形上做 Dirichlet(1) 采样（默认 100,000 次/周），按赛季规则自动切换：S3-27 使用百分比制、S1-2/S28-34 使用排名制，并加入 Multi / Bottom-2 等广义约束。
- 最终只输出两份 CSV（字段严格对齐 task1.md）：
  - `Fan_Votes_Stats.csv`
  - `Model_Certainty_Consistency.csv`
  - 另外输出 `issues.md`（数据缺失/逻辑说明）

## 运行

在工作区根目录执行：

- `C:/Users/17354/Desktop/MCM/.venv/Scripts/python.exe task1/run_task1.py`

可选参数：
- `--samples 100000`：每个 (season, week) 采样次数
- `--seed 20260130`：随机种子
- `--bottom-k 2`：仅对 S28+ 的 `Bottom-2` 机制近似生效，可泛化为 Bottom-k（默认 2）

注意：当前预处理数据未包含赛季最终名次 `P_{i,s}`，因此 `elim_cnt=0`（决赛/零淘汰周）的“顺序统计量约束”会被跳过，并在 `issues.md` 中提示。

## 灵敏度分析

生成报告（不修改两份最终 CSV）：

- `C:/Users/17354/Desktop/MCM/.venv/Scripts/python.exe task1/sensitivity_analysis.py --fast`
