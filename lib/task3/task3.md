# ｔａｓｋ３

## 建模思路

### **建模解决的重要问题**：

问题	根本原因　　解决位置
1. 数据粒度不匹配		评委是赛季级，粉丝是周度级　建模　
2. Logit 变换错误		不适用于相对比例数据　　建模
3. 排名变换无意义	排名是有序分类，不是连续　　建模
4. 标准化误导		不能让不可比的变量变可比建模
5. 测量误差未处理		忽略了 Task 1 的不确定性　建模
6. 嵌套结构未处理		随机效应设定过于简单　灵敏度
7. 边界处理是作弊		掩盖了 Logit 变换不适用　灵敏度

# 



### **１. 数据处理**

评委评价 ($Y_{Judge}$) 与粉丝投票 ($Y_{Fan}$) 的数据分布不同（前者赛季，后者周），存在**时域粒度错配 (Granularity Mismatch)**，需进行以下转换。

*转换如下：*

**1. 因变量构造与粒度对齐 (Target Construction & Alignment)**

- **轨道 A：评委评价 ($Y_{Judge}$)**

  - **原始数据**：赛季最终排名 `placement` (Ordinal Variable)。

  - **转换逻辑 (Scale Transformation)**：

    由于排名属于定序变量，间距不具有物理意义（非等距），直接线性归一化会导致统计偏差。我们采用 **正态分位变换 (Normal Quantile Transformation / Van der Waerden Score)**，假设潜在能力服从正态分布，将排名映射为连续的潜在能力 Z 值：

    $$Y_{Judge, i} = \Phi^{-1}\left(1 - \frac{\text{placement}_i - 0.5}{N_{season}}\right)$$

    *(其中 $\Phi^{-1}$ 为标准正态分布的逆累积分布函数。此变换将离散的序数映射为连续的正态分布变量，完美适配线性混合模型的正态性假设。)*

  - **粒度**：单点/赛季 (Season-Level)。

- **轨道 B：粉丝偏好 ($Y_{Fan}$)**

  - **原始数据**：Task 1 输出的周度 `Estimated_V` ($V_{i,w}$)。

  - **逻辑 (Granularity Fix)**：

    1. **加权赛季聚合 (Weighted Season Aggregation)**：

       为了消除 Task 1 估算不确定性的影响，我们摒弃简单算术平均，采用**逆方差加权 (Inverse-Variance Weighting)**。利用 Task 1 输出的置信区间宽度 ($CI_w = V_{Upper} - V_{Lower}$) 构建权重 $w_w = 1 / CI_w^2$，计算加权均值：

       $$\bar{V}_i = \frac{\sum_{w} w_w \cdot V_{i,w}}{\sum_{w} w_w}$$

       *(此步骤赋予高置信度的估算值更高权重，有效阻断了测量误差的向下游传播。)*

    2. **Logit 变换 (Logit Transformation)**：**随后**针对聚合后的赛季均值进行空间拉伸，使其符合线性模型的正态分布假设：

       $$Y_{Fan, raw} = \ln\left(\frac{\bar{V}_i}{1 - \bar{V}_i}\right)$$

       *虽然粉丝投票本质上属于成分数据 (Compositional Data)，理论上应采用 **Aitchison 几何变换 (如 CLR)** 以消除闭合约束。然而，考虑到归因分析对**系数可解释性 (Interpretability)** 的高要求，且在多人赛季中 ($N \ge 10$) 单一选手的协方差扰动被显著稀释，我们采用此 Logit 变换作为**“独立性近似” (Independence Approximation)**。这在保留 Odds Ratio 直观含义的同时，有效满足了 LMM 的正态性前提。（这段话写进论文）*

  - **粒度**：降维至单点/赛季 (Season-Level)，与评委数据实现 1:1 对齐。

**2. 自变量映射 (Independent Variables)**

- **固定效应 (Fixed Effects)**：

  - `Age` 
  - `Industry`
  - **Region**：七大洲
  - **Partner (名义变量，经降维处理)**：职业舞伴是关键影响因子，但考虑到其类别过多 (40+) 且存在长尾分布，直接建模会导致自由度耗损与过拟合。我们实施 **频次截断 (Frequency Thresholding)** 策略：仅保留带队次数 $\ge 3$ 次的“资深舞伴”作为独立固定效应，将其余低频舞伴归并为基准组 `"Partner_Other"`。

  **随机效应 (Random Effects)**：

  - `Season` (ID)：吸收不同赛季评分标准（如“分数通胀”或“评委换届”）带来的系统性偏差。

**3. 双重 Z-Score 标准化**

为了使回归系数 ($\beta$) 具有直接的可比性（即 $\beta$ 代表标准差变化率），我们对最终对齐后的 $Y$ 进行标准化：

$$Y^*_{Judge} = \text{Z-Score}(S_{raw}), \quad Y^*_{Fan} = \text{Z-Score}(Y_{Fan, raw})$$

------

### ２.模型构建

鉴于样本量 ($N=421$) 与特征模维度的平衡约束，我们构建了 **带有特征优化的线性混合模型 (LMM with Feature Optimization)**。该模型通过固定效应捕捉核心特征的边际贡献，通过随机效应剥离赛季异质性，实现了对“成败归因”的稳健估计。

**1. 模型方程 (Model Specifications)**

我们建立两个同构的线性方程，分别解构评委 ($Y^*_{Judge}$) 与粉丝 ($Y^*_{Fan}$) 的决策逻辑：

$$Y^*_{ij} = \beta_{0} + \underbrace{\beta_{Age} Age_i + \mathbf{\beta}_{Ind} \mathbf{X}_{Ind} + \mathbf{\beta}_{Reg} \mathbf{X}_{Reg}}_{\text{选手自身特征}} + \underbrace{\mathbf{\beta}_{Partner\_Top} \mathbf{X}_{Partner}}_{\text{舞伴效应}} + \underbrace{u_{Season}}_{\text{随机效应}} + \epsilon_{ij}$$

**2. 结构释义 (Structural Interpretation)**

- **固定效应 ($\beta$)**：
  - **选手特征**：量化年龄、行业及地域背景对最终成绩的净影响 (Net Effect)。
  - **舞伴效应 ($\mathbf{\beta}_{Partner\_Top}$)**：通过前述的筛选策略，我们仅对 Top 级舞伴的“带飞能力” (Value Added) 进行独立估算。相比于完全忽略舞伴效应（导致遗漏变量偏差）或全量纳入（导致过拟合），此策略在偏差与方差之间取得了最佳平衡。
- **随机效应 ($u_{Season}$)**：
  - 设定 $u_{Season} \sim N(0, \sigma^2_{Season})$ 为 **随机截距 (Random Intercept)**。此项专门用于捕捉“赛季间的不可观测异质性”，即承认不同赛季的竞争难度和评分基准存在客观差异，从而实现跨赛季数据的公平可比。

**3. 模型求解 (Estimation)**

采用 **限制最大似然法 (REML)** 进行参数估计，以确保在有限样本下对方差分量 ($\sigma^2_{Season}, \sigma^2_{\epsilon}$) 的估计是无偏的。

### 3.　求解与异质性

**1. 参数求解**

采用 **限制最大似然法 (REML)** 求解，确保在样本量有限的情况下对方差分量进行无偏估计。

**2. 异质性检验 (Heterogeneity Test)**

为回答题目“是否以相同方式影响”，我们对每一对系数构建 **Wald Z-Test**：

- **统计量**：

  $$Z_{diff} = \frac{\hat{\beta}_{k}^J - \hat{\beta}_{k}^F}{\sqrt{SE(\hat{\beta}_{k}^J)^2 + SE(\hat{\beta}_{k}^F)^2}}$$

- **判定法则**：

  - 若 $|Z_{diff}| > 1.96$ ($p<0.05$)：判定该因素存在**评价机制异质性 (Divergent Mechanism)**。
  - 反之：判定为**评价机制同质性 (Consistent Mechanism)**。

------

### ４. 输出文件

模型运行结束后，生成以下结果文件以支撑可视化：

- **attribution_results.csv**：包含所有因子的 $\beta^J$ 和 $\beta^F$ 系数，用于回答“贡献度”。
- **heterogeneity_check.csv**：包含 $Z_{diff}$ 和 P值，用于回答“是否不同”。



## 鲁棒性与灵敏度分析

注意，这一部分等ｔａｓｋ３结果跑出后再进行

**任务一：鲁棒性检验— 改变舞伴筛选阈值**

**目标**：证明我们的结论不依赖于“3次”这个主观设定的门槛。

1. **修改预处理逻辑**：
   - 找到处理 `Partner` 变量的代码块。
   - 将原本的筛选条件 `count >= 3` 修改为 **count >= 5**。
   - 这意味着更多的小众舞伴会被归类到 `"Partner_Other"` 组。
2. **重跑模型**：
   - 用这个新数据跑一遍 `DS-LMM`（评委和粉丝都要跑，或者只跑粉丝模型也行）。
3. **输出对比**：
   - 提取核心变量（主要是 `Age`, `Region_Europe`）的回归系数 ($\beta$)。
   - 计算变化率：$\frac{|\beta_{new} - \beta_{old}|}{|\beta_{old}|}$。
   - **预期结果**：变化率应该很小（例如 < 5%），且显著性（P值星星的数量）不变。

**任务二：灵敏度分析 (Sensitivity Analysis) —— Task 1 误差压力测试**

**目标**：证明 Task 1 的估算误差不会导致 Task 3 结果翻车。

1. **准备替代数据**：
   - 我们主模型用的是 `Estimated_V` (均值)。
   - 现在请分别用 Task 1 输出的 **下界 (V_Lower)** 和 **上界 (V_Upper)** 作为输入。
   - *注意：要对 Lower 和 Upper 同样执行“赛季加权聚合”和“Logit 变换”，生成对应的 $Y_{Fan\_Lower}$ 和 $Y_{Fan\_Upper}$。*
2. **重跑模型**：
   - 用 $Y_{Fan\_Lower}$ 跑一次模型。
   - 用 $Y_{Fan\_Upper}$ 跑一次模型。
3. **输出对比**：
   - 把 **[主模型, 下界模型, 上界模型]** 的核心系数放在一张表里对比。
   - **预期结果**：系数虽然会有数值波动，但**符号方向**（正/负）必须一致，**显著性**不能由显著变成不显著。

**最终交付物 (Deliverables)**

请给我生成一个简单的 CSV 或 Excel，长这样（举例）：

| **变量 (Variable)** | **主模型系数 (Main)** | **鲁棒性模型系数 (Threshold=5)** | **灵敏度模型-下界 (Lower Bound)** |
| ------------------- | --------------------- | -------------------------------- | --------------------------------- |
| Age                 |                       |                                  |                                   |
| Region_Europe       |                       |                                  |                                   |





# 论文补充：

### １.模型迭代

> 在构建归因框架时，我们初探了**普通多元回归 (OLS)**，但其忽略了赛季间的异质性干扰，无法处理嵌套数据结构；随后，我们尝试了**全交互项混合模型 (Full-Interaction LMM)**，虽能实现统合分析，但高维交互项引发了显著的多重共线性风险与解释性黑箱问题。最终，我们收敛至 **双源线性混合效应模型 (DS-LMM)**。该模型在引入赛季随机效应消除噪音的同时，采用了**“正交双轨架构”**分别拟合评委与观众逻辑。这种策略有效规避了过拟合陷阱，在保证统计效力 (Statistical Power) 的前提下，为“评价机制异质性”提供了最清晰且稳健的线性归因证据。



### ２.模型假设

- > **核心假设：系统的线性可加性与结构稳定性 (System Linearity & Structural Stability)** 我们假设参赛表现是由各特征因子（如年龄、舞伴、行业）线性叠加驱动的，且这种评价逻辑在 34 个赛季中保持结构性稳定。这使得我们能够构建统一的线性方程来量化各因子的独立边际贡献 (Marginal Contribution)。

### ３.模型优缺点

**优势 (Strengths)**：

1. **正交双轨架构**：DS-LMM 创新性地构建了双通道线性方程，首次实现了评委逻辑与粉丝偏好的同构对比，量化了评价机制的结构性差异。
2. **稳健的特征工程**：通过“舞伴频次截断”与“逆方差加权”，有效规避了高维稀疏数据的过拟合风险及测量误差传播，确保了归因结果的鲁棒性。

**局限 (Limitations)**：

1. **忽略非线性交互**：模型假设因子间线性叠加，未能捕捉“大龄选手+顶级舞伴”可能存在的非线性化学反应 ($1+1>2$)，可能低估特定组合的爆发力。
2. **缺失社交资本维度**：限于数据，模型仅用行业标签代理选手背景，未能直接量化选手在社交媒体上的动员能力（Social Capital），可能导致对“流量明星”的预测残差偏大。
3. **幸存者偏差**：分析基于已有数据，早期被淘汰选手的观测样本稀疏，导致模型对“失败机制”的刻画不如“成功机制”精准。

### ４.参考文献

1. **Van der Waerden (1952)**: "Order tests for the two-sample problem and their power"
2. **Conover & Iman (1981)**: "Rank transformations as a bridge between parametric and nonparametric statistics"
3. **Beasley et al. (2009)**: "Rank-based inverse normal transformations are increasingly used"



