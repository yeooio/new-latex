# task1 文件说明（GLBI 反演粉丝投票）

本文件夹实现了 `task1.md` 中的 **广义逻辑边界反演模型（GLBI）**，用于在粉丝投票未知的情况下，利用当周评委评分与实际淘汰结果对粉丝票进行“以果溯因”的反演估计。

## 文件清单与作用

- `run_task1.py`
  - 主程序：读取 `ms_data(1)/ms_data/week_panel2.csv`，按赛季规则自动切换百分比制/排名制，并根据当周淘汰人数与赛季机制选择过滤模式（`Elim_Mode`）。
  - 产出：生成本文件夹下两份最终 CSV：`Fan_Votes_Stats.csv`、`Model_Certainty_Consistency.csv`。
  - 备注：当前数据未包含 `P_{i,s}`（赛季最终名次），因此无法对 `elim_cnt=0`（决赛/零淘汰周）施加顺序统计量约束，脚本会跳过这类周次。

- `Fan_Votes_Stats.csv`
  - 逐选手、逐周的粉丝票估计结果表。
  - 字段：`Season, Week, Contestant, Estimated_V, V_Lower, V_Upper, Elim_Mode`
  - 含义：
    - `Estimated_V`：有效解集 $\Omega_w$ 上粉丝票的点估计（样本均值近似几何质心）。
    - `V_Lower/V_Upper`：粉丝票的 95% 经验区间（2.5%/97.5% 分位）。
    - `Elim_Mode`：该周使用的逻辑模式（Single/Multi/Rank/Bottom-2）。

- `Model_Certainty_Consistency.csv`
  - 逐周的模型评价指标汇总表。
  - 字段：`Season, Week, Avg_Certainty, Consistency_Score, Is_Consistent, Elim_Mode, Min_Certainty, Max_Certainty`
  - 含义：
    - `Consistency_Score`：$K_w = N_{valid} / N_{samples}$，即满足过滤条件的有效样本比例。
    - `Is_Consistent`：是否存在有效样本（$K_w>0$）。
    - `Avg/Min/Max_Certainty`：由 $C_{i,w}=1/\text{IQR}(V_{i,\Omega_w})$ 汇总得到。

- `README.md`
  - 运行说明与输出解释：告诉你从哪里读数据、如何运行脚本、会生成哪些输出、以及当前数据缺口导致的跳过规则。

- `format_outputs.py`
  - 历史遗留的辅助脚本：早期为了对齐输出格式/重命名字段而写。
  - 现状：当前 GLBI 版本的 `run_task1.py` 已直接输出符合 `task1.md` 的两份 CSV，这个脚本一般不再需要。

- `sensitivity_analysis.py`
  - 灵敏度分析脚本：在不改动两份最终 CSV 的前提下，重复运行 GLBI 的若干扰动实验，并输出报告。
  - 输出：生成 `Sensitivity_Report.md`。

- `Sensitivity_Report.md`
  - 灵敏度分析结果报告：汇总不同 `samples/seed/bottom_k` 设置下的一致性指标变化，以及相对基线的 $|\Delta V|$ 统计。

## 是否包含“灵敏度分析”？

当前文件夹 **没有单独的灵敏度分析模块/输出**。

- 已有的指标更偏向：
  - **一致性**（`Consistency_Score`）：约束与历史淘汰事实的匹配强度
  - **确定性**（`Certainty`）：反演区间的“压缩度”（IQR 越小越确定）

如果你需要我补一个严格的“灵敏度分析”章节，通常做法是对以下因素做扰动并观察 `Estimated_V` 与 `Consistency_Score` 的变化：
- 采样规模 `--samples`（例如 20k/50k/100k/200k）
- 随机种子 `--seed`
- Bottom-2 规则的替代约束（例如 Bottom-3/Bottom-2 且要求非唯一并列等）
- 评委分合成方式（百分比制下是否需要再标准化/平滑）

你希望灵敏度分析输出为一个 `Sensitivity_Report.md`（不新增 CSV，避免破坏“只保留两份 CSV”的约束），还是新增一张 `Sensitivity.csv`？
