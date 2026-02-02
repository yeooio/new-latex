
## １.数据预处理

### 1. 选手状态

确定每一周“谁在参与竞争”

- **输入数据**：`results` 列（第 8 列）。

- **处理逻辑**：

  1. **正则提取**：使用 `regex` 提取 "Eliminated Week (\d+)" 中的数字 $W_e$。

  2. **状态赋值**：

     $$A_{i,w} = \begin{cases} 1, & \text{if } w \le W_e \text{ 或选手包含 '1st', '2nd', 'Runner-up' 等名次} \\ 0, & \text{if } w > W_e \text{ 或选手包含 'Withdrew' (退赛)} \end{cases}$$

- **目的**：排除已离场选手。

------

### 2. 评委分量 ($S_{i,w}^{raw}$)

算出该选手在当周总分池里的分量

**输入数据**：当周所有在场选手的原始评分 $S_{i,w}$。

**处理逻辑**：

- **逻辑 ：百分比贡献度 (Share of Points) **

  $$S_{i,w}^{norm} = \frac{S_{i,w}}{\sum_{j \in Active} S_{j,w}}$$

  

------

### ３. 将上述计算结果合并为一个 CSV

Model_Ready_Data.csv

Season (赛季)Week (周次)Contestant (选手)Score_Share (得分占比)Is_Eliminated (是否淘汰)Is_Active (状态)

------

## 

## 2. 模型计算 (Model Calculation)

**模型迭代：** 由于粉丝投票数据 ($V_{fan}$) 属于严格保密的未知变量 ，我摒弃了缺乏真实标签 (Label) 支撑的监督学习回归及解释力不足的启发式搜索。转而采用了 **广义逻辑边界反演模型 (GLBI)**。该模型在基础 LBI 逻辑上进行了扩展，通过引入**动态集合约束**与**顺序统计量约束**，解决了数据审计中发现的“多人淘汰（$elim\_cnt > 1$）”、“零淘汰（$elim\_cnt = 0$）”以及第 28 季起“评委二选一”导致的逻辑漂移问题 。这种“以果溯因”的方法确保了估计值与历史复杂事实的高度一致。

**选用模型：** 广义逻辑边界反演的粉丝投票估算 (GLBI)

**1. 输入数据**

- **核心变量**：
  - $S_{i,w}$：标准化评委得分占比。
  - $R^{judge}_{i,w}$：评委得分排名（S1-2, S28-34 适用）。
  - $E_w$：**淘汰者集合**（基于实测 $elim\_cnt$）。
  - $P_{i,s}$：赛季最终排名（用于激活决赛周数据）。

**2. 处理逻辑**

- **步骤 2.1：候选空间随机采样 (Stochastic Sampling)**：

  在 $N$ 维单位单纯形上进行 100,000 次采样，生成满足 $\sum V_{i,w} = 1$ 的模拟向量 $\vec{V}_{w}$。

- **步骤 2.2：计分制分叉合成 (System Synthesis)**：

  - **百分比制 (S3-27)**：$T_{i,w} = S_{i,w} + V_{i,w}$ 。
  - **排名积分制 (S1-2, S28-34)**：$RankSum_{i,w} = \text{Rank}(S_{i,w}) + \text{Rank}(V_{i,w})$ 。
  - *补充*： 在计分制合成中，我们采用**密集排名 (Dense Ranking)** 处理平局。由于 GLBI 模型具备 10 万次随机采样的统计稀释效应，单一平局节点产生的离散误差不会对全局可行域 $\Omega_w$ 的拓扑结构产生显著影响。

- **步骤 2.3：广义逆向匹配过滤 (Generalized Filtering)**：

  根据当周 $elim\_cnt$ 和赛季规则切换判定逻辑：

  - **单人淘汰周**：淘汰者 $k$ 总分全场最低。
  - **多人淘汰周**：$\max(T_{k \in E_w, w}) < \min(T_{i \notin E_w, w})$。
  - **第 28 季起**：实际淘汰者 $k$ 必须处于总分排名的 **Bottom-2**（适配评委二选一机制） 。
  - **零淘汰/决赛周**：利用排名 $P_{i,s}$ 构建顺序约束，$T_{rank1} > T_{rank2} > T_{rank3} \dots$ 。

- **步骤 2.4：点估计提取**：取有效解集 $\Omega_w$ 的几何质心作为预估均值 $\hat{V}_{i,w}$。

**3.输出文件**

- **文件名**：`Fan_Votes_Stats.csv`
- **结构**：`Season`, `Week`, `Contestant`, `Estimated_V`, `V_Lower`, `V_Upper`, **Elim_Mode** (Single/Multi/Rank/Bottom-2)。

------

## 3. 评价指标与验证 (Evaluation & Validation)

**1. 确定性指标 (Certainty, $C_{i,w}$)**

衡量推测的精准度。

- **计算公式**：$C_{i,w} = 1 / \text{IQR}(V_{i \in \Omega_w})$。
- **注意**：确定性随约束强度动态变化。在争议案例（如 Bobby Bones ）中，为了让低分选手晋级，粉丝分被锁定在极窄的高值区间，此时 $C$ 值会显著升高。

**2. 一致性指标 (Consistency, $K_w$ / $Is\_Consistent$)**

衡量逻辑匹配度。

- **公式**：$K_w = N_{valid} / 100,000$。
- **判定**：若 $K_w > 0$，则 `Is_Consistent = True`；若 $K_w$ 极低，定量揭示了该周存在评委评分与民意投票的剧烈冲突 。

**输出文件**：

Model_Certainty_Consistency.csv

| **字段名称**          | **类型** | **说明**                                                     |                **对应研究价值**                |
| --------------------- | -------- | ------------------------------------------------------------ | :--------------------------------------------: |
| **Season**            | Integer  | 赛季序号 (1-34)                                              |                宏观趋势分析基础                |
| **Week**              | Integer  | 比赛周次                                                     |                赛程阶段分析基础                |
| **Avg_Certainty**     | Float    | 该周在场所有选手 $C_{i,w}$ 的算术平均值                      |       衡量该周粉丝投票区间的整体“压缩度”       |
| **Consistency_Score** | Float    | 即 $K_w$，10万次模拟中满足过滤准则的有效样本比例             | **核心指标**：衡量评委分与淘汰结果的逻辑匹配度 |
| **Is_Consistent**     | Boolean  | 若 $K_w > 0$ 则为 True，否则为 False                         |          快速筛选逻辑冲突（争议）周次          |
| **Elim_Mode**         | String   | 标记该周逻辑：`Single` (单人), `Multi` (多人), `Rank` (排名约束), `Bottom-2` (评委裁决) |            解释一致性波动的背景原因            |
| **Min_Certainty**     | Float    | 该周确定性最低的选手的 $C$ 值                                |          评估该周最“模糊”的投票估算点          |
| **Max_Certainty**     | Float    | 该周确定性最高的选手的 $C$ 值                                |          通常对应争议选手或绝对出局者          |

## 补充：论文

### 模型假设

**假设 1：样本独立性与序值稳定性 (Sample Independence and Ordinal Stability)**

- **描述**：我们将每个“选手-赛季”组合视为独立的随机事件，不考虑跨赛季的人气迁移；同时假设评委平局（Ties）对排名的影响是微扰的。
- **理由**：全明星赛季样本量极小，跨赛季建模会引入显著噪声；且 10 万次随机采样已具备足够的统计鲁棒性来抵消平局波动。

假设２：

**Closed-Loop Deterministic Decision-Making**: We assume that elimination results are determined solely by the mathematical aggregation of judge scores and fan votes. Any unobserved external factors, such as medical withdrawals or administrative interventions, are excluded.

**闭环确定性决策假设**：我们假设淘汰结果仅由评委评分与粉丝投票的数学加权决定。任何未观测到的外部因素（如因伤退赛或行政干预）均不予考虑。

### 遗留的两个问题

跨赛季人物独立性”**和**“排名平局处理的稳健性

**放置位置:**

1. 数据预处理部分 

​     **唯一标识构建 (Unique Indexing)**：为了确保估算的独立性，我们采用 `contestant_id + season` 构建复合唯一键。这种处理方式通过**时域隔离 (Temporal Isolation)** 消除了潜在的人气漂移噪声，确保模型对每周粉丝票数的反演仅基于当季的实时竞争状态。

2. 优缺点分析部分 (Strengths and Weaknesses)

   缺点：

   **跨赛季关联性忽略 (Neglect of Cross-season Correlation)**：本模型目前将不同赛季视为相互独立的统计事件。虽然这大幅提升了计算的鲁棒性，但在处理具有深厚民意基础的“回归选手”时，可能无法捕捉到历史人气积淀带来的先验影响。

３.在2.2计分制分叉合成 (System Synthesis)暴露了排名布局