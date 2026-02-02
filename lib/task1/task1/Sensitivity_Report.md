# 灵敏度分析（Sensitivity Analysis）

本报告在不改变最终两份 CSV 的前提下，对 GLBI 的关键超参数/规则做扰动，观察：
- 周级一致性指标 $K_w$（Consistency_Score）的变化
- 粉丝票点估计 $\hat{V}$ 的稳定性（与基线结果的差异）

## 基线（Baseline）

基线取 task1 文件夹中已有结果（即 `run_task1.py` 默认输出）：
- `Fan_Votes_Stats.csv`（粉丝票估计）
- `Model_Certainty_Consistency.csv`（一致性/确定性汇总）

基线周数：261；mean(K)=0.216001；median(K)=0.202410；min(K)=0.001010；不一致周比例=0.000000

## 实验设置

扰动维度：
- 采样规模 `samples`：检验蒙特卡洛误差对结果的影响
- 随机种子 `seed`：检验随机性导致的波动
- Bottom-k 规则 `bottom_k`：将 S28+ 的 Bottom-2 近似规则泛化为 Bottom-k，检验规则漂移近似的敏感性

## 结果一：周级一致性 K 的敏感性

| Experiment | samples | seed | bottom_k | mean_K | median_K | min_K | p10_K | p90_K | frac_inconsistent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1_samples20k | 20000 | 20260130 | 2 | 0.216165 | 0.2054 | 0.00095 | 0.06345 | 0.3756 | 0.0 |
| E2_bottom3 | 20000 | 20260130 | 3 | 0.236366 | 0.2091 | 0.00095 | 0.06345 | 0.4531 | 0.0 |

## 结果二：粉丝票点估计的敏感性（对比基线）

这里用 `Estimated_V` 的绝对差 $|\Delta V|$ 做总体汇总（按 Season/Week/Contestant 对齐）。

| Experiment | n_rows_compared | MAD(|ΔV|) | P95(|ΔV|) | MAX(|ΔV|) |
| --- | --- | --- | --- | --- |
| E1_samples20k | 2251 | 0.001429 | 0.004143 | 0.047925 |
| E2_bottom3 | 2251 | 0.001958 | 0.005719 | 0.050385 |

## 备注与已知限制

- 当前预处理数据未包含赛季最终名次 $P_{i,s}$，因此 `elim_cnt=0` 的决赛/零淘汰周仍会被跳过。
- Bottom-2/Bottom-k 仅是对 S28+ judges save 机制的近似：真实机制还取决于谁进入 bottom-two、评委如何二选一等信息。

## 运行过程中记录到的提示（Issues）

- season=1 week=6: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=2 week=8: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=3 week=10: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=4 week=10: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=5 week=10: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=6 week=10: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=7 week=10: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=9 week=10: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=10 week=10: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=11 week=10: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=12 week=10: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=13 week=10: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=14 week=10: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=15 week=10: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=16 week=10: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=18 week=10: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=20 week=10: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=22 week=10: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=24 week=10: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=25 week=10: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=26 week=4: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=27 week=9: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=30 week=10: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=31 week=10: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- season=33 week=9: E_w 覆盖全部 active（无幸存者），疑似决赛/赛季结束周；缺少 P_{i,s}，已跳过。
- 存在多淘汰周（double elimination 等）：共 40 个(season,week)；已按文档 Multi 约束处理（淘汰集合严格位于全场底部）。
- 提示：预处理数据未包含赛季最终名次 P_{i,s}，因此无法对 elim_cnt=0（决赛/零淘汰周）施加顺序统计量约束；这些周次已被跳过。
