# 4×4 Sudoku：CRAM + CIM 全局 Boltzmann 训练与推理实验方案

**版本：** 1.0（概念验证）\
**路线：** Full categorical CRAM → One-hot QUBO → Ising → CIM\
**规模：** 64 个二值自旋

## 1. 研究目标

验证三个问题：

1.  CRAM 的多状态 pairwise energy 能否精确转换为 CIM 可执行的
    QUBO/Ising？
2.  CIM 输出经 One-hot 解码后，能否恢复目标 categorical Boltzmann 分布？
3.  CIM 产生的全局负相样本，能否用于 CRAM 的最大似然训练，并支持后续条件
    Sudoku 推理？

本实验不预设 CIM 一定优于软件 MCMC，也不把低能量搜索自动等同于准确
Boltzmann 采样。

## 2. 数据集与任务

采用标准 4×4 Sudoku：

-   数字为 1、2、3、4；
-   每行、每列、每个 2×2 宫数字各出现一次；
-   全部完整合法解共 288 个。

先枚举并独立验证全部 288 个完整解，保存为 `solutions.npy`，形状为
`(288, 16)`，数字编码为 `0,1,2,3`。

第一轮受控实验使用全部 288
个解，并从中均匀抽样作为正相数据。若目标是均匀合法解分布，每个不同解应具有相同权重。之后再划分训练、验证、测试解，并基于未参与训练的完整解生成带
clues 的测试题。

**训练与推理区分：**

-   训练：完整解、无 clues，学习完整棋盘联合分布。
-   推理：固定题目 clues，对剩余格子进行条件采样。

## 3. Full categorical CRAM 模型

令 (M=16)，每格 (C=4) 个候选状态。

参数为：

\[
K\_{ij}`\in`{=tex}`\mathbb `{=tex}R\^{4`\times4`{=tex}},`\quad `{=tex}i\<j,
`\qquad `{=tex}B_i`\in`{=tex}`\mathbb `{=tex}R\^4. \]

无序格子对数量：

\[ `\binom{16}{2}`{=tex}=120. \]

PyTorch 参数形状：

``` python
K = nn.Parameter(torch.zeros(120, 4, 4))
B = nn.Parameter(torch.zeros(16, 4))
```

总参数量：

\[ 120`\times16`{=tex}+16`\times4`{=tex}=`\boxed{1984}`{=tex}. \]

离散能量：

\[ E\_`\theta`{=tex}(x)= `\sum`{=tex}*i B_i(x_i)+
`\sum`{=tex}*{i\<j}K\_{ij}(x_i,x_j). \]

第一版保留完整 (4`\times4`{=tex}) pairwise table，不先简化为 Potts
模型。这样可以单独比较训练方法的影响，而不同时改变模型表达能力。

## 4. One-hot → QUBO

对每个格子 (i) 和候选 (a)，定义：

\[ y\_{i,a}`\in`{=tex}{0,1},`\qquad`{=tex}
`\sum`{=tex}*{a=0}\^{3}y*{i,a}=1. \]

总自旋数：

\[ 16`\times4`{=tex}=`\boxed{64}`{=tex}. \]

将 CRAM 能量写成：

\[ E\_{`\rm CRAM`{=tex}}(y)= `\sum`{=tex}*{i,a}B_i(a)y*{i,a}
+`\sum`{=tex}*{i\<j}`\sum`{=tex}*{a,b} K\_{ij}(a,b)y\_{i,a}y\_{j,b}. \]

加入 One-hot penalty：

\[ E\_{`\rm 1hot`{=tex}}(y)= `\lambda`{=tex}`\sum`{=tex}\_i
`\left`{=tex}(`\sum`{=tex}*a y*{i,a}-1`\right`{=tex})\^2. \]

最终：

\[ `\boxed{E_{\rm QUBO}=E_{\rm CRAM}+E_{\rm 1hot}}`{=tex}. \]

对有效 One-hot 状态，penalty 为零，故：

\[ E\_{`\rm QUBO`{=tex}}(y(x))=E\_{`\rm CRAM`{=tex}}(x). \]

每个格子的 penalty 展开为：

\[ `\lambda`{=tex}`\left[
1-\sum_a y_{i,a}
+2\sum_{a<b}y_{i,a}y_{i,b}
\right]`{=tex}. \]

QUBO 规模：

-   64 个 binary variables；
-   跨格子项：(120`\times4`{=tex}`\times4`{=tex}=1920)；
-   One-hot 约束项：(16`\times`{=tex}`\binom42`{=tex}=96)；
-   二次项总数：2016，即 64 个节点完全图的边数。

Penalty (`\lambda`{=tex})
需要扫描。过小会产生较多非法编码；过大则扩大耦合动态范围、压缩有效 CRAM
耦合的精度。

## 5. QUBO → Ising

采用：

\[ y_u=`\frac{1+s_u}{2}`{=tex},`\qquad `{=tex}s_u`\in`{=tex}{-1,+1}. \]

将 QUBO 写成：

\[ E\_{`\rm QUBO`{=tex}} =C+`\sum`{=tex}*u q_u
y_u+`\sum`{=tex}*{u\<v}Q\_{uv}y_uy_v. \]

代入后：

\[ E\_{`\rm Ising`{=tex}} =C'+`\sum`{=tex}*u
H_us_u+`\sum`{=tex}*{u\<v}G\_{uv}s_us_v, \]

其中：

\[ G\_{uv}=`\frac{Q_{uv}}`{=tex}4, `\qquad`{=tex}
H_u=`\frac{q_u}{2}`{=tex}+`\frac14`{=tex}`\sum`{=tex}*{v`\ne `{=tex}u}Q*{uv}.
\]

若 CIM 接口使用：

\[ E\_{`\rm CIM`{=tex}}=-`\sum`{=tex}*u
h_us_u-`\sum`{=tex}*{u\<v}J\_{uv}s_us_v, \]

则：

\[ h_u=-H_u,`\qquad `{=tex}J\_{uv}=-G\_{uv}. \]

实际写入前，必须用手算小例子核对符号、是否重复计数、对角线和 (1/2)
因子。

若输入前整体缩放能量：

\[ E\_{`\rm CIM`{=tex}}(s(x))=`\alpha `{=tex}E\_{`\rm CRAM`{=tex}}(x)+C,
\]

则温度关系为：

\[ T\_{`\rm CRAM`{=tex}}=T\_{`\rm CIM`{=tex}}/`\alpha`{=tex}. \]

必须校准 CIM 有效温度，不能直接假设软件温度等于硬件温度。

## 6. 阶段 A：软件精确转换验证

先不接真机。

1.  随机生成小规模 categorical pairwise energy。
2.  将其转换成 One-hot QUBO 和 Ising。
3.  随机生成有效 categorical 状态并编码。
4.  比较原始能量与 Ising 能量。

要求：

\[ `\max`{=tex}*x`\left`{=tex}\|
E*{`\rm Ising`{=tex}}(s(x))-`\alpha `{=tex}E\_{`\rm CRAM`{=tex}}(x)-C
`\right`{=tex}\|\<`\epsilon`{=tex}. \]

FP64 软件验证可先以 (10\^{-8}) 为数值误差目标。

64-spin 全空间 (2\^{64}) 不可穷举。应另建 2～4 个 categorical variables
的小模型，穷举其全部状态；对 16 格模型则随机抽取大量有效 One-hot
状态验证能量恒等式，并检查非法编码 penalty。

**验收：** 能量映射通过独立单元测试后才进入 CIM。

## 7. 阶段 B：验证 CIM categorical Boltzmann 分布

先构造 2～4 个 categorical variables 的小模型。例如 3 个变量、每个 4
个状态，原始状态空间只有 (4\^3=64)，可以精确枚举。

软件目标分布：

\[ P\_{`\rm CRAM`{=tex}}(x)= `\frac{\exp[-E_{\rm CRAM}(x)/T]}`{=tex}
{`\sum`{=tex}\_{x'}`\exp[-E_{\rm CRAM}(x')/T]`{=tex}}. \]

将相同能量转换成 One-hot Ising，送入 CIM。采样后：

1.  Ising spins 转成 0/1；
2.  检查 One-hot 合法性；
3.  只拒绝 One-hot 非法状态；
4.  解码 categorical variables；
5.  统计状态频率。

**不要在分布验证阶段过滤 Sudoku 规则错误状态。** 这些状态属于
categorical 状态空间，必须保留。

比较指标：

-   Total Variation Distance（TVD）；
-   KL divergence（需说明有限样本估计方法）；
-   单变量 marginal error；
-   pairwise joint probability error；
-   energy histogram；
-   One-hot valid rate；
-   ESS、自相关和有效样本吞吐量。

在多个目标温度下重复，并区分能量映射误差、温度校准误差和硬件采样偏差。

有限 One-hot penalty 不会改变有效编码之间的条件 Boltzmann
权重：只要有效编码能量映射精确，按有效编码条件筛选后的理论分布仍正确。但
penalty 会影响非法样本率和有效样本接受率。

## 8. 阶段 C：CIM 全局最大似然训练

最大似然梯度为：

\[ `\nabla`{=tex}*`\theta`{=tex}`\mathcal `{=tex}L*{`\rm ML`{=tex}} =
`\frac`{=tex}1T`\left[
\mathbb E_{\rm data}[\nabla_\theta E_\theta(x)]`{=tex}-
`\mathbb `{=tex}E\_{`\rm model`{=tex}}\[`\nabla`{=tex}*`\theta `{=tex}E*`\theta`{=tex}(x)\]
`\right`{=tex}\]. \]

### 8.1 正相

从 288 个完整合法解中均匀抽样，计算：

\[ `\mu`{=tex}\^+*{ijab}
=`\mathbb `{=tex}E*{`\rm data`{=tex}}\[`\mathbf1`{=tex}(x_i=a,x_j=b)\],
\]

\[ `\nu`{=tex}\^+*{ia}
=`\mathbb `{=tex}E*{`\rm data`{=tex}}\[`\mathbf1`{=tex}(x_i=a)\]. \]

若目标是均匀合法解分布，也可以直接对 288 个解计算精确平均统计量。

### 8.2 负相

将当前 (K,B) 转成 QUBO/Ising，由 CIM 采样完整棋盘。只过滤 One-hot
非法编码，不过滤 Sudoku 规则错误状态。

计算：

\[ `\mu`{=tex}\^-*{ijab}
=`\mathbb `{=tex}E*{`\rm model`{=tex}}\[`\mathbf1`{=tex}(x_i=a,x_j=b)\],
\]

\[ `\nu`{=tex}\^-*{ia}
=`\mathbb `{=tex}E*{`\rm model`{=tex}}\[`\mathbf1`{=tex}(x_i=a)\]. \]

### 8.3 梯度

\[ `\frac{\partial\mathcal L}{\partial K_{ij}(a,b)}`{=tex}
=`\frac`{=tex}1T(`\mu`{=tex}\^+*{ijab}-`\mu`{=tex}\^-*{ijab}), \]

\[ `\frac{\partial\mathcal L}{\partial B_i(a)}`{=tex}
=`\frac`{=tex}1T(`\nu`{=tex}\^+*{ia}-`\nu`{=tex}\^-*{ia}). \]

然后用 SGD 或 Adam 更新。

### 8.4 训练伪代码

``` python
for step in range(num_steps):
    # Positive phase
    x_pos = sample_uniform_solutions(batch_size)

    # Rebuild current Ising Hamiltonian
    h, J = cram_to_ising(K, B, onehot_penalty)

    # Negative phase: CIM global samples
    spins = cim.sample(h, J, num_samples)

    # Reject only invalid one-hot encodings
    x_neg = decode_valid_onehot(spins)

    # Sufficient statistics
    grad_K = (pair_stats(x_pos) - pair_stats(x_neg)) / temperature
    grad_B = (unary_stats(x_pos) - unary_stats(x_neg)) / temperature

    optimizer_step(K, B, grad_K, grad_B)
```

这只是算法结构示意，不是可直接运行的 CIM 驱动代码。

每次参数更新后都要重新配置对应的 Ising
系数。负相样本应代表当前参数下的目标模型分布；若使用旧参数样本或有限链近似，应明确标注为近似负相估计。

### 8.5 正则化和训练稳定性

只用合法解训练时，模型可能倾向于不断提高非法状态能量。有限参数模型通常不能让非法状态概率严格为零。

应比较无正则化和 L2 正则化，记录：

-   参数范数；
-   能量范围；
-   合法解概率质量；
-   负相样本质量；
-   CIM 重配置和采样耗时。

不能把有限参数、有限样本的训练结果声称为精确硬约束模型。

## 9. 阶段 D：条件 Sudoku 推理

训练完成后冻结 (K,B)。

给定 clues，目标是：

\[
P\_`\theta`{=tex}(x\_{`\rm free`{=tex}}`\mid `{=tex}x\_{`\rm clue`{=tex}})
`\propto`{=tex} `\exp[-E_\theta(x_{\rm free},x_{\rm clue})/T]`{=tex}. \]

固定格子的 One-hot spins 中，对应数字固定为 (+1)，其余三个固定为
(-1)。若 CIM 不支持 clamp，就将固定变量代入
QUBO，把它们与自由变量的耦合合并到自由变量的线性项，再删除固定变量。

CIM 输出多个候选棋盘，进行 One-hot 解码和独立 Sudoku 规则验证。

应分别报告：

-   原始条件采样中的 Sudoku 合法率；
-   经过 Sudoku 合法性筛选后的解；
-   唯一解题目的准确率；
-   采样次数和 time-to-solution。

不能把 Sudoku 规则过滤后的样本分布称为原始 CRAM 条件 Boltzmann 分布。

## 10. 对照实验

  组别   训练方式                           推理方式
  ------ ---------------------------------- ---------------
  A      Pseudolikelihood                   Focused Gibbs
  B      Pseudolikelihood                   CIM
  C      CIM Maximum Likelihood             Focused Gibbs
  D      CIM Maximum Likelihood             CIM
  E      Software MCMC Maximum Likelihood   对照采样器

比较：

-   A vs B：推理器变化的影响；
-   A vs C：训练目标变化的影响；
-   B vs D：全局训练对 CIM 推理的影响；
-   Software MCMC ML vs CIM ML：硬件负相采样的统计质量和速度。

所有比较尽可能保持模型参数化、目标温度、数据分布和训练预算一致。

## 11. 评价指标

### 分布与映射

-   Energy reconstruction error；
-   TVD / KL；
-   Marginal error；
-   Pairwise correlation error；
-   One-hot valid rate；
-   ESS 和自相关。

### 训练

-   Held-out log likelihood；
-   合法解集合总概率质量
    (P\_`\theta`{=tex}(x`\in`{=tex}`\mathcal `{=tex}S\_{`\rm valid`{=tex}}))；
-   Invalid Sudoku rate；
-   参数范数；
-   端到端训练时间，包括重配置、传输、采样和统计计算。

### 推理

-   Solve success rate；
-   Unique-solution accuracy；
-   Time-to-solution；
-   Samples-to-solution；
-   Clue preservation。

## 12. 里程碑与验收

### M1：数据和模型

-   [ ] 枚举并验证 288 个完整解。
-   [ ] 实现 16×4 categorical energy。
-   [ ] 验证能量直接求和与模型实现一致。

**验收：** 数据和模型单元测试通过。

### M2：QUBO / Ising

-   [ ] 实现 One-hot 编码、解码和 penalty。
-   [ ] 实现 QUBO 构造。
-   [ ] 实现 QUBO → Ising。
-   [ ] 核对 CIM 符号和系数 convention。

**验收：** 有效编码能量恒等式通过。

### M3：CIM 分布验证

-   [ ] 小模型精确枚举。
-   [ ] CIM 采样。
-   [ ] 比较 TVD、KL、marginal 和 pairwise statistics。
-   [ ] 扫描温度和 penalty。

**验收：** CIM 样本在预先设定的统计误差范围内匹配目标 categorical
Boltzmann 分布。

### M4：全局训练

-   [ ] 正相统计量。
-   [ ] CIM 负相统计量。
-   [ ] (K,B) 梯度和更新。
-   [ ] 正则化与采样诊断。
-   [ ] 端到端时间记录。

**验收：** 训练稳定，合法解概率质量有可重复改善。

### M5：条件推理

-   [ ] 生成带 clues 的测试题。
-   [ ] 实现 clamp 或固定变量消元。
-   [ ] CIM 条件采样。
-   [ ] Sudoku 独立验证。
-   [ ] 与 Focused Gibbs 比较。

**验收：** 报告求解率、采样质量、样本数和时间。

## 13. 第一版固定配置

  项目                    配置
  ----------------------- ---------------------------------------
  Sudoku                  4×4，2×2 宫
  完整解                  288
  categorical variables   16
  每变量状态数            4
  模型                    Full categorical pairwise CRAM
  \(K\) 参数              1,920
  \(B\) 参数              64
  总参数                  1,984
  编码                    One-hot
  CIM spins               64
  训练                    CIM negative-phase maximum likelihood
  推理                    Clamped CIM Boltzmann sampling
  主要基线                Pseudolikelihood + Focused Gibbs

## 14. 硬件条件确认

正式训练前确认：

1.  CIM 是否支持 64 个节点间任意二阶耦合。
2.  是否支持外场。
3.  是否支持固定自旋，或可通过变量消元实现 clues。
4.  耦合精度、动态范围和量化方式。
5.  有效温度校准方式。
6.  批量采样能力。
7.  重配置、数据传输和采样的端到端时间。

1000×1000
的矩阵维度上限不自动意味着任意稠密耦合都能以足够精度实现；实际拓扑和系数精度需单独确认。

------------------------------------------------------------------------

## 15. 第一阶段最重要的成功标准

\[ `\boxed{
\text{同一个 CRAM energy}
\Rightarrow
\text{软件精确 categorical Boltzmann 分布}
\approx
\text{CIM 解码后的采样分布}
}`{=tex} \]

先证明能量映射和分布恢复，再推进全局最大似然训练与完整 Sudoku 条件推理。

**实验边界：** 4×4 Sudoku
是概念验证。它可以验证方法链路，但不能单独证明该方法能扩展到大型推理任务，也不能仅凭求解率证明
CIM 的采样效率优于软件 MCMC。
