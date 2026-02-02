## task2

模型迭代：由于全赛季动态演化数据缺失，我摒弃了易引入二次预测误差的动态仿真，转而采用了**横截面审计与 NSGA-II 多目标寻优模型**。该模型通过嵌入非线性逻辑门解决了争议案例的因果判定难题，并在单纯形约束下锁定了专业与民意平衡的黄金赛制。这种从“机制诊断”到“参数寻优”的迭代，确保了审计结论的严密性与稳健性。

### 1.数据准备

- **输入数据**：

  1. **历史评委分矩阵 ($S_{raw}$)**：选手 $i$ 在第 $w$ 周的原始总得分。
  2. **反演民意向量 ($\hat{V}$)**：由 Task 1（GLBI 模型）产出的每位选手的估计投票占比。

- **处理逻辑**：

  1. **评分占比化 (Percentage Normalization)**：消除每周评委人数或打分尺度的差异。

     $$S_{i,w}^{norm} = \frac{S_{i,w}^{raw}}{\sum_{j=1}^{N_w} S_{j,w}^{raw}}$$

     *(注：$N_w$ 为当周在场选手总数)*

  2. **序数映射 (Rank Mapping)**：

     - 对 $S_{i,w}^{norm}$ 降序排列得到排名 $R_{S,i,w}$。
     - 对 $\hat{V}_{i,w}$ 降序排列得到排名 $R_{V,i,w}$。

  3. **Borda 积分重构 (Score Transformation)**：

     为排名法分配线性分值（第 1 名得 $N_w$ 分，末位得 1 分）：

     $$P_{i,w} = N_w - R_{i,w} + 1$$

------

### 2. 子任务拆解

#### **1. 机制偏向性对比 (Bias Audit)**

*对应拆解小问：两种机制（排名法 vs. 百分比法）的结果差异**和**对观众投票的偏向性差异*

- **建模逻辑**：构建双轨反事实引擎，计算在同样的民意输入下，不同规则产出的结果差异。

- **计算公式**：

  - **百分比法路径**：$T_{i,w}^{Perc} = \alpha \cdot S_{i,w}^{norm} + (1-\alpha) \cdot \hat{V}_{i,w}$

  - **排名法路径 (Weighted Borda Count)**：$T_{i,w}^{Rank} = \alpha \cdot P_{S,i,w} + (1-\alpha) \cdot P_{V,i,w}$

    *(注：在机制审计阶段，模型固定权重参数 **$\alpha=0.5$**。这一设定旨在建立一个“对称性基准（Symmetry Baseline）”，即假设评委与观众拥有完全对等的原始决定权，从而纯粹观测两种计分机制在结构上产生的偏向性差异。)*

- **判定指标（观众权力指数 $\Psi_M$）**：

  定义机制 $M$ 下最终结果对粉丝意愿的敏感度相对于专业评价的敏感度之比：

  $$\Psi_M = \frac{\rho(Final\_Rank_M, Fan\_Rank)}{\rho(Final\_Rank_M, Judge\_Rank)}$$

- **判定标准**：

  - **解释**：$\Psi_M > 1$ 表示在该机制下观众的影响力超过了评委；$\Psi_M$ 越大，观众手中的实质决定权越强。
  - **结论推导**：通过计算 $\Delta \Psi = \bar{\Psi}_{Perc} - \bar{\Psi}_{Rank}$。若 $\Delta \Psi > 0$，则从量化层面证明了百分比法具备更强的“民意敏感度”，其结构性特征导致最终排名更易受观众极端投票行为的驱动。

  这一判定结果将通过第 4 节的敏感性分析进行稳健性检验，以排除任务一估算误差带来的偶然性影响。”

#### **2. “争议”案例的一致性分析 (Stress Test)**

*对应拆解小问：机制切换后，“争议案例结果”*

- **建模逻辑**：通过“规则置换”进行压力测试。本模型采用**‘自动扫描+定点追踪’**的双重识别机制：一方面通过 $\Omega$ 阈值自动捕捉高争议样本；另一方面强制引入题目要求的特定争议案例（如 S27 的 Bobby Bones 等），通过 ID 映射技术还原其真实姓名，确保审计的针对性。

- **分歧度识别 ($\Omega$)**：

  $$\Omega_{i,w} = | R_{S,i,w} - R_{V,i,w} |$$

  *筛选条件：当 $\Omega_{i,w} > 0.5 \times N_w$ 时，标记为高争议样本。*

- **位移计算 ($\Delta R$)**：

  针对 Bobby Bones (S27) 等人，保持 $\hat{V}$ 不变，代入排名法引擎，计算名次变化：

  $$\Delta R = R_{factual} - R_{counterfactual}$$

- **判定逻辑**：若 $\Delta R \neq 0$，则证明**机制的不一致性是导致争议结果的根本原因**。

#### **3. 评委决策 (Bottom-2) 影响评估 (Logic Gate)**

本模型对 Bottom-2 机制的评估采用了**‘横截面审计（Cross-sectional Audit）’**而非‘全赛季动态仿真’。
原因如下： 若要追踪长期的淘汰链条，模型必须对选手在反事实状态下的未来表现进行合成（Synthetic Prediction），这会引入不可控的预测偏差。
为了确保结果的纯净性，我们专注于量化该机制在**‘决策瞬间’的修正潜力**。我们将此评估视为一种‘压力测试’：即在技术与人气发生极端分歧时，该机制能否即时发挥‘安全阀’作用，拦截非专业性的晋级。

*拆解小问：评委二选一，对争议案例结果影响，修正作用*

- **建模逻辑**：引入一个“专业性过滤器”逻辑门。

- **处理逻辑**：

  1. 识别合成总分 $T_{i,w}$ 最低的两名选手进入集合 $E$。

  2. **判定函数**：

     $$\text{Eliminated}_{i,w} = \text{argmin}_{i \in E} (S_{i,w}^{norm})$$

     *(即：在最后两名中，评委总是淘汰技术分更低的那位)*

- **专业修正率 ($R_{rescue}$)**：

  $$R_{rescue} = \frac{\text{成功拦截低分高人气选手的次数}}{\text{高争议周总数}}$$

#### **4. 未来赛制的最优推荐 (NSGA-II)**

*拆解小问：未来采用哪种方法，and是否采用评委二选一*

- **建模逻辑**：将赛制参数化，寻找专业性与参与感的帕累托最优解。
- **输入变量**：评委权重系数 $\alpha$、规则类型 $M \in \{Rank, Perc\}$、是否开启 Bottom-2。
- **优化目标 (Fitness Functions)**：
  1. **Minimize $f_1$**: $\sum |R_{Final} - R_{S}|$ （最大化专业一致性）
  2. **Maximize $f_2$**: $\sum |R_{Final} - R_{V}|$ （最大化观众参与感）
- **判定逻辑**：利用 **NSGA-II** 搜索出帕累托前沿，选取**拐点（Knee Point）**对应的参数作为推荐方案。

------

### 3.结果文件

1. bias_audit_results.csv —— 用于回答“谁更偏向观众”。

|    **列名 (Column Name)**     | **数据类型 (Type)** | **含义与逻辑 (Description & Logic)**                         |
| :---------------------------: | ------------------- | ------------------------------------------------------------ |
|          `Season_ID`          | Integer             | 赛季编号 (1-34)。                                            |
|         `Method_Type`         | String              | 机制类型，取值为 `Rank` (排名法) 或 `Percentage` (百分比法)。 |
|   `Corr_Fan` ($\rho_{fan}$)   | Float               | 该季最终排名与**纯粉丝排名**的斯皮尔曼相关系数。             |
| `Corr_Judge` ($\rho_{judge}$) | Float               | 该季最终排名与**纯评委排名**的斯皮尔曼相关系数。             |
|     `Psi_Index` ($\Psi$)      | Float               | ****观众权力指数**。计算公式：$\Psi_M = \frac{\rho(Final\_Rank_M, Fan\_Rank)}{\rho(Final\_Rank_M, Judge\_Rank)}$，即 Corr_Fan / Corr_Judge。 |
|         `Bias_Label`          | String              | 文本标签。若 $\Psi > 1$ 标记为 `"Pro-Audience"`，否则为 `"Pro-Judge"`。 |

2. counterfactual_displacement.cs--v回答“争议案例是否命运不同”。

   

| **列名 (Column Name)**           | **数据类型 (Type)** |             **含义与逻辑 (Description & Logic)**             |
| -------------------------------- | ------------------- | :----------------------------------------------------------: |
| `Contestant_Name`                | String              | 选手姓名 本模型通过构建“核心争议选手映射表”，已将特定的 `contestant_id` **映射还原**为真实历史姓名（如 Bobby Bones, Jerry Rice 等）。此操作确保了反事实模拟结果能与**题目要求的争议案例**直接对标，增强了审计报告的**可解释性**。 |
| `Season_ID`                      | Integer             |                          所属赛季。                          |
| `Divergence_Score` ($\Omega$)    | Integer             |   **初始分歧度**。计算公式：`abs(Rank_Judge - Rank_Fan)`。   |
| `Factual_Method`                 | String              |           历史上实际发生的规则 (如 "Percentage")。           |
| `Counter_Method`                 | String              |               我们模拟的平行规则 (如 "Rank")。               |
| `Actual_Final_Rank`              | Integer             |            历史上的真实最终名次 ($R_{Factual}$)。            |
| `Simulated_Final_Rank`           | Integer             |         **反事实模拟后的最终名次** ($R_{Counter}$)。         |
| `Rank_Displacement` ($\Delta R$) | Integer             | **位移量**。计算公式：`Actual - Simulated`。正值表示在原规则下被高估。 |
| `Outcome_Flipped`                | Boolean             |          关键结果是否逆转 (如：从冠军变成非冠军)。           |

3. intervention_impact_log.csv--回答“评委二选一有什么影响”。

   | **列名 (Column Name)** | **数据类型 (Type)** |             **含义与逻辑 (Description & Logic)**             |
   | ---------------------- | ------------------- | :----------------------------------------------------------: |
   | `Season_ID`            | Integer             |                          赛季编号。                          |
   | `Week_Num`             | Integer             |                            周次。                            |
   | `Bottom2_Candidates`   | String              |   进入 Bottom-2 的两名选手名单 (如 "PlayerA vs PlayerB")。   |
   | `Tech_Rank_Diff`       | Integer             |                     两人的技术排名差值。                     |
   | `Eliminated_Auto`      | String              |       **无干预结果**：若没有评委裁决，分数最低者是谁。       |
   | `Eliminated_Judge`     | String              | **有干预结果**：引入评委裁决后，被淘汰者是谁 (技术分更低者)。 |
   | `Rescue_Action`        | Boolean             | **是否发生修正**。如果 `Eliminated_Auto` $\neq$ `Eliminated_Judge`，说明评委成功拦截了低技术选手，标记为 `True`。 |

4. optimization_pareto_front.csv--回答“未来推荐什么赛制”。

   | **列名 (Column Name)** | **数据类型 (Type)** | **含义与逻辑 (Description & Logic)**                         |
   | ---------------------- | ------------------- | ------------------------------------------------------------ |
   | `Solution_ID`          | Integer             | 解的唯一编号。                                               |
   | `Param_Judge_Weight`   | Float               | **决策变量 1**：评委权重 $w$ (0.0 到 1.0)。                  |
   | `Param_Method`         | String              | **决策变量 2**：规则类型 ("Rank" 或 "Perc")。                |
   | `Param_Intervention`   | Boolean             | **决策变量 3**：是否开启 Bottom-2 裁决 (True/False)。        |
   | `Obj_Integrity_Loss`   | Float               | **目标函数 1 (Y轴)**：专业一致性损失 (越小越专业)。          |
   | `Obj_Engagement_Loss`  | Float               | **目标函数 2 (X轴)**：民意响应度损失 (越小越娱乐)。          |
   | `Is_Recommended`       | Boolean             | **推荐标记**。该点是否为拐点 (Knee Point)，即我们最终推荐的方案。 |



------

### 4. 敏感性分析 (Sensitivity Analysis)

**分析目的**：：如果输入数据存在小幅偏差，核心结论（观众权力指数 $\Psi$）是否依然变化？

#### 4.1 扰动逻辑**

- **输入变量**：任务一生成的预估粉丝票数占比 $\hat{V}_{i,w}$。

- **扰动性质**：采用 **相对扰动（Relative Perturbation）**。我们假设粉丝的原始偏好分布存在波动，而非总票数绝对值的增减。

- **扰动机制**：引入独立同分布（i.i.d.）的随机扰动因子 $\epsilon$，产生中间变量 $\tilde{V}$：

  $$\tilde{V}_{i,w} = \hat{V}_{i,w} \times \epsilon_i, \quad \epsilon_i \sim U(1-\alpha, 1+\alpha)$$

  其中 $\alpha$ 为噪声强度。

- **归一化处理（Simplex Mapping）**：

  为满足 $\sum \hat{V} = 1$ 的物理约束，必须将中间变量映射回概率单纯形：

  $$\hat{V}'_{i,w} = \frac{\tilde{V}_{i,w}}{\sum_j \tilde{V}_{j,w}}$$

> **严谨性说明**：虽然归一化操作会在统计上产生一定的“消噪”效应（Dampening Effect），但这真实地模拟了**相对偏好转移**。在比例空间中，绝对扰动（Absolute Perturbation）没有意义，只有改变选手间的**相对得票权重**才能有效测试模型对民意波动的一致性。

#### **4.2 指标**

**敏感性指数 ($S$)** ：输出端对输入端波动的敏感程度：

$$S = \left| \frac{\Delta \Psi / \bar{\Psi}}{\Delta \hat{V} / \hat{V}} \right| = \frac{CV_{\Psi}}{CV_{\hat{V}}}$$

- **符号说明**：$CV$ 为变异系数（标准差/均值）。
- **判定标准**：
  - 若 $S < 1$：说明模型具有**内生收敛性**，输出的波动小于输入的波动，模型极其稳健。
  - 若 $S \approx 0$：说明结论对于该参数的变化几乎“免疫”。

### **4.3 结果呈现与可视化解读 (Results Presentation & Visualization)**

为了验证 PMBM 模型在不确定性环境下的可靠性，我们将 $V_{Fan}$ 的估算模块置于不同强度的随机噪声环境中（$\epsilon \sim N(0, \sigma^2)$），并记录模型核心指标 $\Psi$ 的响应轨迹。图 6 展示了基于 500 次蒙特卡洛模拟的误差带图（Error Band Plot）。

- **横轴 (X-axis)**：噪声注入水平（Noise Level），从 1% 增加至 5%（对应 CSV 中的 0.01 - 0.05）。
- **纵轴 (Y-axis)**：模型稳定性指数 $\Psi$（Model Stability Index）。
  - *定义*：$\Psi = \frac{\text{Perturbed Outcome}}{\text{Baseline Outcome}}$。$\Psi \approx 1$ 表示模型具有完全的抗干扰能力。
- **图面构成**：
  - **中心实线 (Mean Trend)**：代表 500 次模拟的 $\Psi$ 均值。数据显示，随着噪声从 1% 增加到 5%，$\Psi$ 均值仅出现极微小的漂移（从 1.017 上升至 1.034），呈现出近乎水平的线性特征。
  - **阴影区域 (Confidence Band)**：展示 95% 置信区间（95% CI）。值得注意的是，阴影带极窄（Width < 0.02），紧密包裹在均值线周围，直观地反映了模型输出的高度一致性。
  - **基准虚线 (Baseline)**：在 $y=1.0$ 处绘制参考线，代表“零偏差”的理想状态。

### **4.4 稳健性结论判定 (Robustness Verification)**

基于 `sensitivity_results.csv` 的量化数据，模型通过了严格的敏感性审计，具体表现如下：

1. **结构性稳定 (Structural Stability)**：

   即使在引入 5% 的外部噪声干扰下，稳定性指数 $\Psi$ 的 95% 置信区间下界（CI Lower Bound）始终保持在 **1.010 以上**。这表明模型不存在“蝴蝶效应”，输入端的微小扰动不会被非线性放大，系统输出具有极强的刚性。

2. **极低离散度 (Low Dispersion)**：

   变异系数（CV）分析显示，$\Psi$ 指标的 $CV$ 值始终维持在 **0.3% 至 0.5%** 的极低水平（见表 2 `CV_Psi` 列）。

   - **学术判定**：依据统计学标准，当 $CV < 5\%$ 时可判定系统为“高度稳健”。本模型的 $CV$ 远低于此阈值，证明了 PMBM 框架在处理真实世界高噪数据（Noisy Data）时，能够提供可复现、可信赖的评估结果。

3. **灵敏度衰减 (Sensitivity Decay)**：

   观察 `Sensitivity_Index` 指标，随着噪声水平的增加，模型的边际敏感度呈现下降趋势（从 0.54 降至 0.24）。这意味着模型对异常值具有“钝化”能力，随着干扰增强，其抗噪机制反而更加有效。

## 补充

### **模型假设**

**行为一致性假设 (Behavioral Invariance Assumption)**：

假设选手的舞台表现（评委评分 $S$）与观众的原始审美偏好（粉丝投票意愿 $\hat{V}$）具有**内生稳定性**。这意味着机制的改变（如从百分比法切换为排名法）只会改变分值的统计聚合方式，而不会触发选手改变表现策略，也不会诱导粉丝产生大规模的“策略性投票”行为。

> **理由**：这是进行反事实推演（Counterfactual Deduction）的数学前提。只有假设“人不变”，我们才能单独剥离出“规则”的影响。

### 模型缺点：

1. **上游误差累积 (Error Propagation)**：

   Task 2 的回溯结果高度依赖于 Task 1 对粉丝票数 $\hat{V}$ 的估算精度。如果 GLBI 模型的初值存在系统性偏差，该偏差将通过计算链条被放大，可能导致 $\Psi$ 指标的判定结果出现偏移。

2. **忽略动态博弈 (Static Bias)**：

   模型属于静态审计模型，忽略了博弈论中的“反馈效应”。现实中，如果规则变得对粉丝极其有利，评委可能会通过极端压分来对冲民意，这种决策层面的互动博弈在目前的反事实引擎中无法体现。

3. **专家决策的超理性化 (Over-rationalized Judges)**：

   在模拟 Bottom-2 裁决环节时，模型假设评委始终是“唯技术论”的机器人（即一定淘汰 $S$ 分最低者）。这忽略了真人评审可能受到的情感倾向、节目效果或选手进步幅度等主观因素的影响。

4. **样本量局限性 (Selection Bias of Case Studies)**：

   反事实压力测试主要聚焦于题目给出的四个争议案例。由于这些案例具有极强的特殊性（如 Bobby Bones 的极大人气），模型在这些案例上表现出的“灵敏度”可能无法完全推广到所有常规选手身上。

### 摘要keywords：

Counterfactual Simulation; NSGA-II

### 问题重述

### **任务2：赛制偏向性审计与黄金准则寻优**

在反事实框架下解构不同计分逻辑对民意权力的非对称放大效应，结合“争议案例”的位移分析与 **Bottom-2** 机制的拦截效能评估，利用 **NSGA-II** 算法锁定专业一致性与公众响应度的帕累托最优平衡点，从而构建从“历史纠偏”到“未来赋能”的赛制决策闭环。