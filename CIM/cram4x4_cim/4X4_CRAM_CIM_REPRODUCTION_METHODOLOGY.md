# 4×4 数独 CRAM + CIM：方法复现协议

## 1. 目的与复现边界

本说明给出一个不依赖特定代码仓库的复现协议，目标是用真实 CIM 提供能量模型
训练所需的负相样本，并用训练后的能量完成 4×4 数独条件推理。

复现的核心问题有三个：

1. categorical CRAM 能量能否无损转换为 one-hot QUBO、Ising 和 CIM 整数矩阵；
2. CIM Sampling 返回的经验频率能否作为近似负相统计量；
3. 只从 288 个合法终盘学习的能量，能否在给定 clues 后把正确完整棋盘排到最低能量。

本方案不预先写入数独的行、列和 2×2 宫冲突规则。唯一固定约束是每个格子必须
且只能选择一个数字的 one-hot 表示约束。行、列、宫结构由模型从合法终盘数据中
学习。

参考实验的最终协议为：

- 训练负相：保留真实 CIM Sampling 返回的全部可解码行及其重复频数；
- 推理：关闭扰动，生成多个 CIM 候选，只按训练得到的浮点能量选择输出；
- 不使用 Gibbs 矫正、局部搜索、repair 或数独合法性 oracle 挑选结果。

## 2. 问题与数据

### 2.1 4×4 数独

棋盘包含 16 个格子，每格取值为：

$$
x_i\in\{0,1,2,3\},\qquad i=0,\ldots,15.
$$

它们分别对应数字 1、2、3、4。合法终盘满足：

- 每行包含 1～4 各一次；
- 每列包含 1～4 各一次；
- 每个 2×2 宫包含 1～4 各一次。

标准 4×4 数独共有 288 个完整合法终盘。复现时应通过回溯或约束枚举得到全部
288 个终盘，并用独立验证器检查每个终盘的行、列和宫。

### 2.2 正相分布

训练把 288 个合法终盘视为均匀数据分布：

$$
p_{\rm data}(x)=\frac1{288},\qquad x\in\mathcal S_{4\times4}.
$$

因此正相可以精确计算，不需要 minibatch：

$$
\mu^+_{i,a}
=
\mathbb E_{p_{\rm data}}[\mathbf 1(x_i=a)],
$$

$$
\mu^+_{ij,a,b}
=
\mathbb E_{p_{\rm data}}
[\mathbf 1(x_i=a,x_j=b)].
$$

全部 288 个终盘都参与训练，所以这里不是传统意义上的“未见终盘泛化”。推理
测试检验的是：模型冻结后，面对预先固定、未用于调参的 clue mask，能否恢复相应
条件分布中的唯一解。

## 3. CRAM 能量模型

使用完全可见的 categorical pairwise energy：

$$
E_\theta(x)
=
\sum_{i=1}^{16}B_i(x_i)
+
\sum_{1\le i<j\le16}K_{ij}(x_i,x_j).
$$

参数包括：

- 16 张长度为 4 的一元表 $B_i$；
- $\binom{16}{2}=120$ 张 $4\times4$ 两两能量表 $K_{ij}$；
- 总参数量为
  $16\times4+120\times4\times4=1984$。

K、B 和 Adam 状态均从 0 初始化，不加载软件 Gibbs checkpoint。

## 4. 最大似然矩匹配

对能量模型

$$
p_\theta(x)=\frac{e^{-E_\theta(x)}}{Z_\theta},
$$

负对数似然梯度是正相矩与模型负相矩之差：

$$
\frac{\partial\mathcal L}{\partial B_i(a)}
=
\mu^+_{i,a}-\mu^-_{i,a},
$$

$$
\frac{\partial\mathcal L}{\partial K_{ij}(a,b)}
=
\mu^+_{ij,a,b}-\mu^-_{ij,a,b}.
$$

正相由 288 个终盘精确计算；负相由真实 CIM 返回状态形成的经验分布近似。

梯度下降会降低数据中更常见特征的能量，并提高负相中更常见特征的能量。CIM
不执行反向传播；它只产生负相候选。矩统计、梯度和 Adam 更新均由经典计算机完成。

## 5. categorical 能量转换为 CIM 问题

### 5.1 one-hot 展开

为格子 $i$ 的候选数字 $a$ 定义：

$$
y_{i,a}\in\{0,1\}.
$$

每个格子满足：

$$
\sum_{a=0}^{3}y_{i,a}=1.
$$

完整棋盘共有：

$$
16\times4=64
$$

个逻辑 binary bit。

categorical 能量展开为：

$$
E_{\rm CRAM}(y)
=
\sum_{i,a}B_i(a)y_{i,a}
+
\sum_{i<j}\sum_{a,b}
K_{ij}(a,b)y_{i,a}y_{j,b}.
$$

加入 one-hot penalty：

$$
E_{\rm 1hot}(y)
=
P\sum_i
\left(\sum_a y_{i,a}-1\right)^2.
$$

最终 QUBO 为：

$$
E_{\rm QUBO}=E_{\rm CRAM}+E_{\rm 1hot}.
$$

one-hot penalty 只是表示约束，不包含数独行、列、宫规则。

### 5.2 QUBO、Ising 与参考自旋

使用

$$
y=\frac{1+s}{2},\qquad s\in\{-1,+1\}
$$

把 QUBO 转成 Ising。若 CIM 接口只接受耦合矩阵，则增加一个参考自旋，把线性场
写成逻辑自旋与参考自旋的耦合。完整训练 block 因而包含：

$$
64+1=65
$$

个物理自旋。

解码时必须先按照参考自旋做 gauge 对齐，再把逻辑自旋转换回 binary one-hot。

### 5.3 必须做的能量恒等验证

在提交真实 CIM 前，应随机生成参数和状态，逐层验证：

$$
E_{\rm categorical}(x)
=
E_{\rm QUBO}(y(x))
=
E_{\rm Ising}(s(x))
=
E_{\rm matrix}(s_{\rm physical})+C.
$$

这里 $C$ 是与状态无关的常数。所有层之间的能量差必须只相差同一个常数，随机
状态上的最大误差应处于浮点舍入范围内。

### 5.4 整数化

CIM 接收整数耦合矩阵时，使用统一尺度：

$$
M_{\rm int}=\operatorname{round}(S M_{\rm float}).
$$

参考训练取 $S=16$，参考推理取 $S=24$。整数化必须满足：

- 浮点零映射为整数零；
- 矩阵保持严格对称；
- 不允许 clipping 或静默 saturation；
- 记录量化前后能量误差和整数范围；
- 若扰动矩阵超出硬件整数范围，应整份重抽该扰动并记录次数，不能裁剪单个系数。

参考协议最多允许 20 次量化重抽；超过预算则当前任务失败关闭。也可以采用不重抽
的自适应安全尺度，但训练和推理必须预先固定同一种策略，不能看到结果后切换。

## 6. 因子级 Gumbel 扰动

每个训练 block 使用一份独立扰动。对 Ising 一元因子的两个状态和两两因子的
四种状态分别生成 Gumbel reward，构成：

$$
\widetilde E^{(b)}(s)
=
E_\theta(s)-G^{(b)}_{\rm unary}(s)-G^{(b)}_{\rm pair}(s).
$$

参考实验使用：

- unary scale：0.2；
- pairwise scale：0.9；
- 温度：1.0。

若对每条 Ising 边归一化，pair factor 的单边尺度取：

$$
\frac{0.9}{\sqrt{64-1}}.
$$

必须说明：因子级 perturb-and-sample 不是对所有完整棋盘分别添加独立 Gumbel，
因此它一般不等于精确 Boltzmann 采样。该实验估计的是 CIM 在因子扰动条件下的
经验混合分布。

## 7. 真实 CIM 负相训练协议

### 7.1 block 打包

若硬件矩阵上限为 1000 spins，一个任务最多打包：

$$
B
=
\left\lfloor\frac{1000}{65}\right\rfloor
=15
$$

个相互独立的扰动 block，总尺寸为：

$$
15\times65=975.
$$

各 block 位于一个 block-diagonal 矩阵中，彼此没有耦合。

### 7.2 Sampling 返回行的展开

每个训练 step：

1. 对当前 K、B 生成 15 份独立因子扰动；
2. 编译并打包成一个 975-spin 整数矩阵；
3. 使用 CIM Sampling 模式请求约 2000 行；
4. 将每条 975-spin 返回行切分成 15 个 65-spin block-row；
5. 对每个 block-row 做参考自旋对齐和 one-hot 解码；
6. 只拒绝 zero-hot 或 multi-hot 等无法表示 categorical 棋盘的编码；
7. 所有可解码状态连同重复频数一起进入负相统计。

特别注意：

- 不按整数能量排序；
- 不只保留每个扰动 block 的最低能量状态；
- 不对重复状态去重；
- one-hot 合法但违反数独规则的棋盘必须保留，它们正是有效负例；
- 不使用数独合法性筛选负相；
- 不使用软件样本补齐失败任务。

设第 $b$ 个扰动 block 的第 $r$ 条返回状态为 $x_{b,r}$，one-hot 可解码指示量为
$v_{b,r}$，则经验负相为：

$$
\widehat q(x)
=
\frac{
\sum_b\sum_r v_{b,r}\mathbf 1[x_{b,r}=x]
}{
\sum_b\sum_r v_{b,r}
}.
$$

充分统计量按所有有效 block-row 池化：

$$
\widehat{\mathbb E}_{q}[f(x)]
=
\frac{
\sum_b\sum_r v_{b,r}f(x_{b,r})
}{
\sum_b\sum_r v_{b,r}
}.
$$

同一状态返回 100 次，就贡献 100 次。这正是保留 Sampling 经验频率的含义。

### 7.3 相关性与独立性

一个训练 step 虽然最多产生约

$$
15\times2000=30,000
$$

个 block-row，但独立因子扰动只有 15 份。同一 block 的约 2000 行共享同一份
扰动，硬件轨迹之间也可能相关。因此不能把所有 block-row 宣称为同等数量的独立
Boltzmann 样本。

更准确的负相目标是：

$$
\mathbb E_g
\left[
q_{\rm CIM}(x\mid g,\text{one-hot valid})
\right].
$$

### 7.4 训练超参数

参考主实验使用：

| 项目 | 数值 |
|---|---:|
| 训练 step | 20 |
| 每 step 独立扰动 block | 15 |
| CIM 任务 | 1 个/step |
| Sampling 请求行数 | 2000 |
| one-hot penalty | 8 |
| 整数矩阵 scale | 16 |
| unary Gumbel scale | 0.2 |
| pairwise Gumbel scale | 0.9 |
| 温度 | 1.0 |
| Adam learning rate | 0.03 |
| L2 | 0.001 |
| gradient clip | 5 |
| parameter clip | 8 |
| 固定随机种子 | 2026112901 |

20 个 step 共生成 300 份独立因子扰动，并消耗 20 个真实 CIM 任务。

## 8. 训练算法伪代码

```text
enumerate all 288 valid Sudoku boards
compute exact positive unary/pair moments

initialize K = 0, B = 0, Adam state = 0

for step = 0 ... 19:
    draw 15 independent factor-Gumbel perturbations
    compile 15 one-hot QUBO/Ising blocks
    quantize and pack them into one block-diagonal CIM matrix
    submit one real CIM Sampling task requesting about 2000 rows

    negative_pool = []
    for every returned hardware row:
        split it into 15 block-rows
        gauge-decode each block-row
        if every cell is exactly one-hot:
            append decoded categorical board to negative_pool
        else:
            reject only this encoding-invalid block-row

    compute negative unary/pair moments from every row in negative_pool
    gradient = positive moments - negative moments + L2 term
    apply gradient clipping
    update K and B with Adam
    apply parameter clipping

    atomically save checkpoint, raw-task evidence and metrics
```

远端任务失败、返回证据不完整或没有足够的 one-hot 可解码状态时，应停止当前
step，不得切换到 Gibbs、模拟退火或其他软件 fallback。

## 9. 条件推理

### 9.1 clue 消元

设固定线索集合为 $C$，自由格集合为 $F$。若线索格 $j$ 固定为 $c_j$，则自由格
$i$ 的新一元能量是：

$$
B'_i(a)
=
B_i(a)
+
\sum_{j\in C}K_{ij}(a,c_j).
$$

固定格与固定格之间的能量进入常数项；自由格之间的 K 保持不变。这样无需把固定
格继续交给 CIM，clue 信息已经精确折叠进自由变量的条件能量。

### 9.2 零扰动候选生成

参考评测每题固定 8 个 clues，因此剩余 8 个自由格：

$$
8\times4=32
$$

个逻辑 one-hot bit，加 1 个参考自旋后每个条件 block 为 33 spins。

推理配置为：

| 项目 | 数值 |
|---|---:|
| 固定 clues | 8 |
| 自由格 | 8 |
| 候选 replica | 30 |
| 每任务 Sampling 行数 | 100 |
| unary/pairwise 扰动 | 0 / 0 |
| one-hot penalty | 8 |
| 整数矩阵 scale | 24 |

30 个条件 block 可一次打包为：

$$
30\times33=990
$$

spins。因此一个数独题消耗一个真实 CIM 任务。

每个 block 在其返回行中选择最低整数能量状态，得到 30 个候选；然后使用未量化
的原始浮点条件 CRAM 能量重排，选择首个最低能量候选：

$$
\hat x
=
\operatorname*{arg\,min}_{x\in\mathcal C}
E_{\theta}(x\mid\text{clues}).
$$

数独合法性和目标答案不能参与候选选择，只能在输出固定后用于评价。

## 10. 固定评测协议

为了避免挑题，应在查看推理结果之前冻结测试题：

1. 从 288 个合法终盘中按固定 seed 选择目标；
2. 每题按固定 seed 选择 8 个 clue 位置；
3. 只保留在完整 288 解集合中具有唯一匹配终盘的题；
4. 冻结 16 道题及其 clue mask；
5. 模型、量化参数、候选数和选择规则冻结后再运行真实 CIM。

参考评测使用：

- 题目套件 seed：20261201；
- 评测 seed：91400；
- 16 道唯一解题；
- 每题 8 个 clues；
- 每题 30 个候选；
- 共 16 个真实 CIM 推理任务。

至少报告：

- exact accuracy；
- Sudoku valid rate；
- 目标答案是否至少进入一次候选；
- 候选唯一状态数和重复率；
- 最终浮点能量；
- 每题远端时间和端到端时间；
- 任务矩阵、原始返回和结果摘要的哈希。

## 11. 参考实验结果

下列数字用于核对复现是否处于同一量级，不应作为硬件随机实验必须逐位相同的
断言。

### 11.1 训练

| 项目 | 参考结果 |
|---|---:|
| 训练 step | 20 |
| 真实 CIM 训练任务 | 20 |
| 独立 factor-Gumbel block | 300 |
| 实际 CIM 全局返回行 | 40,002 |
| 展开 block-row | 600,030 |
| one-hot 可解码并进入负相 | 438,375 |
| one-hot 不可解码并拒绝 | 161,655 |
| 总 one-hot 接受率 | 73.0588% |
| 丢弃的 one-hot 合法行 | 0 |
| 训练活跃墙钟 | 1,561.18 秒 |
| 最终单格条件严格最小 | 4,588/4,608 |
| 10 万随机棋盘不高于最差合法终盘 | 28/100,000 |

### 11.2 推理

| 项目 | 参考结果 |
|---|---:|
| 固定测试题 | 16 |
| 完全正确 | 15/16 |
| Sudoku 合法 | 15/16 |
| 目标至少进入一次候选 | 15/16 |
| 真实 CIM 推理任务 | 16 |
| 总端到端时间 | 457.68 秒 |
| 远端任务累计时间 | 426.45 秒 |

真实 CIM 和网络服务具有随机性与时延波动。成功复现应优先检查协议、证据完整性
和统计趋势，而不是要求每个状态频数、耗时或最终 15/16 完全相同。

## 12. 验收标准

### 12.1 编码层

- categorical、QUBO、Ising 和矩阵能量在随机状态上保持恒等；
- 参考自旋 gauge 解码无歧义；
- 没有量化 clipping 或静默饱和；
- 每个 packed block 之间不存在非零交叉耦合。

### 12.2 训练层

- K、B 和 Adam 从零开始；
- 全部 20 个 step 的负相都来自真实 CIM；
- 每 step 恰好 15 份独立扰动；
- 所有 one-hot 可解码返回行连同重复频数都进入负相；
- 不使用 Sudoku 合法性过滤负相；
- 不使用软件 Gibbs、局部修复或 fallback；
- 正相平均能量应逐渐低于负相平均能量；
- 单格条件排序与随机棋盘能量分离指标应总体改善。

### 12.3 推理层

- clues 通过能量消元精确进入自由格一元项；
- 推理扰动严格为 0；
- 只用模型能量选择最终候选；
- 合法性 oracle 只在选择后评分；
- 固定题集、seed 和超参数在运行前冻结。

## 13. 必须公开的复现证据

为了让第三方判断“真实 CIM 负相”是否成立，应公开：

1. 288 个终盘及其确定性哈希；
2. 完整训练超参数和随机 seed；
3. 每 step 的 packed 整数矩阵 shape 与哈希；
4. 每个真实 CIM 任务的原始返回 shape 与哈希；
5. 每 block 的 one-hot 接受数、重复率和状态频率；
6. 每 step 的正负相能量、矩误差、梯度范数和参数范数；
7. 逐 step checkpoint 与最终模型；
8. 固定 16 题、clue mask、目标答案和逐题候选；
9. 最终选择规则及“未使用 Sudoku oracle”的审计字段；
10. 软件与 SDK 版本、硬件容量上限和远端任务预算。

不能仅公布最终准确率。没有原始返回、矩阵哈希和候选选择证据，就无法区分真实
CIM 训练、缓存重放、软件 fallback 或事后合法性筛选。

## 14. 常见误解与失败模式

### 14.1 “2000 行等于 2000 个独立扰动”

不等于。同一个 block 的约 2000 行共享一份扰动。每 step 的独立扰动数是 15，
不是 30,000。

### 14.2 “只取每个 block 最低能量更接近分布”

只取最低能量会把每个扰动压缩成一个 MAP winner，丢失硬件 Sampling 返回的频率
信息。最终主实验使用全部可解码行；blockwise-min 只能作为另一种历史对照协议。

### 14.3 “one-hot 非法行和 Sudoku 非法行一样”

不一样。one-hot 非法行不能解码为 16 个 categorical 变量，可以拒绝；Sudoku
非法但 one-hot 合法的棋盘是模型必须学会抬高能量的负例，不能拒绝。

### 14.4 “15/16 等于对未见终盘泛化”

不等于。全部 288 个终盘都参与正相。15/16 表示模型在冻结 clue mask 下的条件
推理成功率，不是对未见完整解的数据集泛化准确率。

### 14.5 “真实 CIM Sampling 就是精确 Boltzmann”

不能这样声称。CIM 没有在本实验中提供可验证的 $T=1$ 精确 Boltzmann 保证，
factor-Gumbel 与硬件返回也可能有系统偏差和相关性。必须通过小规模可枚举实验另外
测量 TV、JS、边缘误差和任务间波动。

## 15. 最小复现清单

```text
[ ] 枚举并验证全部 288 个合法终盘
[ ] 实现 1,984 参数 categorical CRAM
[ ] 验证 categorical→QUBO→Ising→矩阵能量恒等
[ ] 验证 64 逻辑自旋 + 1 参考自旋编码
[ ] 固定 one-hot penalty、量化尺度和 Gumbel 尺度
[ ] 每 step 生成 15 个独立扰动并打包成 975 spins
[ ] 每任务请求约 2000 行 Sampling
[ ] 展开所有 block-row，只拒绝 one-hot 编码非法行
[ ] 保留重复频数，不取最低能量、不去重
[ ] 用全部有效返回行计算负相矩并更新 K、B
[ ] 完成 20 step、20 个真实 CIM 任务
[ ] 冻结模型与 16 道唯一解题
[ ] clue 消元后使用零扰动 CIM 生成 30 个候选
[ ] 仅按原始浮点条件能量选择最终输出
[ ] 发布训练、任务、候选和结果证据
```

这套协议复现的是“真实 CIM 全返回行负相训练 + 零扰动条件 MAP 推理”的方法。
若改变为每个扰动只保留一个 winner、使用软件 Gibbs 补样或按数独合法性筛选，
就已经是另一种实验，结果不能直接与上述参考数字比较。
