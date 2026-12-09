# 4×4 CRAM + 真实 CIM：方法、训练、推理与代码架构

本文把 `CIM/cram4x4_cim` 当前实现整理成一条完整、可核对的技术链路。重点回答五个问题：

1. 学习到的能量模型到底是什么；
2. 正相、负相和真实 CIM 分别在训练中做什么；
3. categorical 能量如何变成 CIM 接收的整数耦合矩阵；
4. 一张带线索的数独如何经过条件消元并由 CIM 求解；
5. 每个源码文件、实验脚本和产物在整个系统中的位置。

本文以最新的真实 CIM `all_returned` 实验为准。旧的 blockwise-min 训练、软件 Gibbs
基线和 CPU 模拟器仍保留在仓库中，但不代表当前最终方案。最新实验数字与完整证据见
[`PURE_CIM_ALL_ROWS_EXPERIMENT_REPORT.md`](PURE_CIM_ALL_ROWS_EXPERIMENT_REPORT.md)。

---

## 1. 一页看懂整个方法

### 1.1 训练

```text
全部 288 个合法 4×4 终盘                         学习参数 K、B
          │                                           │
          ├── 精确统计正相矩                          │
          │                                           ▼
          │                              categorical CRAM 能量 Eθ(x)
          │                                           │
          │                         gauge → QUBO → Ising → factor-Gumbel 扰动
          │                                           │
          │                              参考自旋 → 整数量化
          │                                           │
          │                              15 个 65-spin block 打包
          │                                           ▼
          │                                真实 Kaiwu CIM Sampling
          │                                           │
          │                        全部返回行按 block 拆分并 one-hot 解码
          │                                           │
          └──────────── 正相矩 − CIM 负相矩 ◀─────────┘
                                      │
                                      ▼
                           Adam 更新 K、B，进入下一步
```

当前“纯 CIM 训练”的准确含义是：每一步用于负相统计的 categorical 状态全部来自
真实 CIM；正相枚举、扰动生成、编码、解码、矩统计和 Adam 更新仍由 CPU 完成。
CIM 不是反向传播设备，也没有在设备内更新 `K/B`。

### 1.2 零扰动 MAP 推理

```text
带 8 个 clues 的 4×4 题面
          │
          ▼
在 categorical 能量中精确代入 clues
          │
          ▼
只剩 8 个自由格：8×4=32 个逻辑自旋
          │
          ▼
加参考自旋：每个条件问题 33 spins
          │
          ▼
30 个相同的零扰动副本打包为 30×33=990 spins
          │
          ▼
真实 CIM 一次返回 (100, 990)
          │
          ▼
每个 block 从 100 行中选整数能量最低者：3000 → 30
          │
          ▼
补回 clues，用原始浮点 CRAM 能量重排 30 张完整棋盘
          │
          ▼
输出这 30 个返回 winner 中浮点 CRAM 能量最低者；validator 只做事后评价
```

这里的“一次性出结果”是接口层含义：CIM 完成后整批返回候选，不是像 focused
Gibbs 那样把逐格更新轨迹暴露给调用方。它不表示 CIM 内部没有连续动力学。

### 1.3 三种协议不要混在一起

| 用途 | 扰动 | 候选策略 | 一个 block 的贡献 | 最终回答的问题 |
|---|---:|---|---:|---|
| 正式负相训练 | `0.2 / 0.9` | `all_returned` | 所有 one-hot 合法返回行 | 负相矩如何估计 |
| 最终解题 | `0 / 0` | `blockwise_map` | 1 个整数能量 winner | 能否找到条件低能解 |
| 概率实验 | `0.2 / 0.9` | `blockwise_map` | 1 个独立扰动 winner、1 票 | 扰动 MAP 经验分布如何 |

训练的 438,375 个状态、解题的 15/16 和概率实验的 3,000 票来自三个不同统计协议，
不能互相替代。

---

## 2. 从深度学习视角理解这个项目

这个模型不是“输入题面、网络前向、直接输出答案”的普通神经网络。它更接近一个只有
可见变量的 Boltzmann machine / pairwise Markov random field：模型给每个完整棋盘
定义一个标量能量，低能状态更可能。

| 深度学习常见概念 | 本项目中的对应物 |
|---|---|
| 训练样本 | 完整合法终盘 `x`，形状 `(N,16)` |
| 可学习参数 | `K:(120,4,4)` 与 `B:(16,4)` |
| 网络输出 | 完整棋盘能量 `Eθ(x)`，或每格四个候选的局部代价 |
| 标签 | 没有额外类别标签；数据本身就是希望降能的状态 |
| loss 梯度 | 数据正相矩减模型负相矩 |
| 反向传播 | 当前主训练直接写入 `K.grad/B.grad`，不调用标量 `loss.backward()` |
| 生成/负相 | 真实 CIM 返回的状态 |
| 带 clues 的题面 | 推理时对已学能量做条件化，不是重新训练 |

因此训练阶段的主要输入是 288 张完整答案，而不是带 `-1` 空格的题面。题面在推理阶段
才出现：固定 clues 被精确代入能量，只对剩余自由格求低能状态。

还有一个重要数据边界：标准 4×4 数独总共只有 288 个合法完整终盘，训练正相使用了
全部 288 个。因此测试题的“未见”是指新的 clue mask / 条件问题，不是一个训练时从未
出现过的完整终盘。

---

## 3. 数独和数据表示

实现入口是 [`src/cram4x4_cim/sudoku.py`](src/cram4x4_cim/sudoku.py)。

### 3.1 基本常量

```text
棋盘：4×4
宫：2×2
格子数：16
每格候选：4
代码内部数字：0,1,2,3
人类显示数字：1,2,3,4
题面空格：-1
```

完整棋盘是一个 `(16,)` 整数数组，按行展开。例如人类棋盘：

```text
1 2 3 4
3 4 1 2
2 1 4 3
4 3 2 1
```

在代码内部表示为：

```python
[0, 1, 2, 3,
 2, 3, 0, 1,
 1, 0, 3, 2,
 3, 2, 1, 0]
```

### 3.2 288 个完整终盘

`enumerate_solutions()` 枚举全部 288 个合法终盘，返回：

```text
positive_samples.shape == (288, 16)
```

它们在正相中等权：每个终盘权重都是 `1/288`。

### 3.3 peer 图和全部格子对不是一回事

数独规则图中，每个格子有 7 个不同 peer；无向 peer 边共有：

\[
\frac{16\times7}{2}=56.
\]

规则 oracle 只在这 56 条边上惩罚相同数字。但学习模型没有把结构限制成 56 条边，而是
为全部无序格子对保存参数：

\[
\binom{16}{2}=120.
\]

这样模型可以自己学出哪些位置关系重要。`56-peer oracle` 是显式规则基线；`120-pair
CRAM` 才是训练模型。

---

## 4. categorical CRAM 能量模型

核心实现位于 [`src/cram4x4_cim/energy.py`](src/cram4x4_cim/energy.py)。

### 4.1 参数

对完整棋盘

\[
x=(x_0,\ldots,x_{15}),\qquad x_i\in\{0,1,2,3\},
\]

模型学习：

- `B[i,a]`：格子 `i` 填候选 `a` 的单点能量；
- `K[e,a,b]`：第 `e=(i,j)` 个格子对分别取 `a,b` 时的二体能量。

形状为：

```text
pairs : (120, 2)
K     : (120, 4, 4) = 1,920 个参数
B     : (16, 4)     =    64 个参数
合计  :                  1,984 个 FP64 参数
```

所以 `K` 不是 `16×16`，也不是 `16×4`。它是 120 张独立的 `4×4` 候选组合表。

### 4.2 总能量

\[
E_\theta(x)
=C+\sum_{i=0}^{15}B_i(x_i)
+\sum_{e=(i,j)}K_e(x_i,x_j).
\]

默认 PyTorch 模型不单独学习 `C`。编译和条件消元时出现的 `offset` 是由代数变换得到的
固定常数，不影响同一个问题内的状态排序或归一化概率。

`CRAM4x4.board_energy(labels)` 接受 `(batch,16)` 完整棋盘，先 one-hot 为
`(batch,16,4)`，再返回 `(batch,)` 能量。

`CategoricalEnergy.evaluate(states)` 是等价的 NumPy 快照，用于硬件编译、采样和推理。

### 4.3 局部候选代价 fields

给定其他格子的当前状态，格子 `i` 填候选 `a` 的局部代价是：

\[
\ell_i(a;x_{-i})
=B_i(a)+\sum_{j<i}K_{ji}(x_j,a)+\sum_{j>i}K_{ij}(a,x_j).
\]

`fields(state)` 同时返回所有格子、所有候选：

```text
fields.shape == (16, 4)
fields[i, :]  == 格子 i 填内部数字 0..3 的四个能量代价
```

条件概率为：

\[
p_\theta(x_i=a\mid x_{-i})
=\operatorname{softmax}_a\!\left(-\frac{\ell_i(a;x_{-i})}{T}\right).
\]

这里没有真的写一个 Python `for a in range(4)` 来“逐个试数字”。张量最后一维本身就是
四个候选；矩阵收缩一次并行得到四个代价。

### 4.4 `CRAM4x4` 与 `CategoricalEnergy`

| 类 | 数据类型 | 主要用途 |
|---|---|---|
| `CRAM4x4` | PyTorch `nn.Parameter` | 保存和更新可训练 `K/B` |
| `CategoricalEnergy` | 不可变 NumPy 数组 | 形成某一步稳定快照，供 CIM 编译与推理 |

`model.to_categorical()` 会复制参数，而不是共享底层存储。这样远程采样期间即使后续优化器
更新模型，也不会改变已经提交问题所对应的能量。

---

## 5. 最大似然训练：正相与负相

训练实现位于 [`src/cram4x4_cim/training.py`](src/cram4x4_cim/training.py)，主入口为
`fit_maximum_likelihood()`。

### 5.1 目标分布

模型定义 Boltzmann 分布：

\[
p_\theta(x)=\frac{\exp[-E_\theta(x)/T]}{Z_\theta},
\qquad
Z_\theta=\sum_x\exp[-E_\theta(x)/T].
\]

负对数似然梯度为：

\[
\nabla_\theta\mathcal L
=\frac1T\left(
\mathbb E_{p_{\rm data}}[\nabla_\theta E_\theta]
-\mathbb E_{p_\theta}[\nabla_\theta E_\theta]
\right).
\]

- 第一项是正相：真实终盘的特征频率；
- 第二项是负相：模型自己偏好的状态特征频率；
- 训练让真实终盘降能，同时把模型错误偏好的状态推高。

### 5.2 充分统计量是什么

因为能量对 `B/K` 是线性的，梯度只需要 one-hot 频率。

单格统计：

\[
S_B(i,a)=\frac1N\sum_{n=1}^N\mathbf 1[x_i^{(n)}=a],
\]

形状为 `(16,4)`。

格子对统计：

\[
S_K(e,a,b)=\frac1N\sum_{n=1}^N
\mathbf 1[x_i^{(n)}=a,x_j^{(n)}=b],
\]

形状为 `(120,4,4)`。

`sufficient_statistics()` 直接对样本 batch 计算这两组平均频率。

“真实单格频率”不是把棋盘乘耦合矩阵得到能量。例如在 288 个终盘中，如果格子 0
有 72 次为内部数字 0，那么：

\[
S_B^{\rm data}(0,0)=72/288=0.25.
\]

它只是数据计数。能量只在采样分布和诊断指标中起作用。

### 5.3 手工梯度，不是没有参数更新

代码每一步构造：

```python
pair_gradient  = (positive_pair  - negative_pair)  / temperature
unary_gradient = (positive_unary - negative_unary) / temperature

model.K.grad = torch.as_tensor(pair_gradient)
model.B.grad = torch.as_tensor(unary_gradient)
optimizer.step()
```

随后依次执行：

1. L2 梯度项；
2. 全局梯度范数裁剪；
3. Adam 梯度下降；
4. 可选参数范围裁剪；
5. 原子写入 step checkpoint。

所以当前主训练确实更新参数，只是无需先构造一个标量 loss 再调用 `backward()`。梯度已有
解析形式，直接写 `K.grad/B.grad` 更清楚。

### 5.4 梯度符号的直觉

假设某个特征在真实数据中频率为 `0.8`，在 CIM 负相中为 `0.3`：

```text
gradient = 0.8 - 0.3 = +0.5
Adam 梯度下降：parameter ← parameter - lr × gradient
```

对应能量参数被减小，因此拥有该特征的真实状态能量下降。反过来，如果负相频率过高，
梯度为负，下降步骤会增大该能量参数，压低这些错误状态的概率。

### 5.5 一步训练的真实调用链

```text
fit_maximum_likelihood()
├── positive_pair, positive_unary = sufficient_statistics(288 个终盘)
├── energy_before = model.to_categorical()
├── sample_batch = negative_sampler.sample(energy_before, ...)
│   └── 当前正式路径：真实 CIM all_returned
├── negative_pair, negative_unary = sufficient_statistics(CIM 状态)
├── 构造 K.grad / B.grad
├── L2 + clip_grad_norm_
├── Adam.step()
├── parameter clamp
├── 记录正/负能量、矩误差、样本多样性和 CIM 证据
└── 写入 step_XXXX.pt 与 latest.pt
```

### 5.6 正式 20-step 配置

| 参数 | 值 |
|---|---:|
| steps | 20 |
| temperature | 1.0 |
| learning rate | 0.03 |
| L2 | 0.001 |
| gradient clip | 5.0 |
| parameter clip | 8.0 |
| seed | 2026112901 |
| one-hot penalty | 8.0 |
| integer matrix scale | 16.0 |
| unary / pairwise Gumbel scale | 0.2 / 0.9 |
| Sampling requested rows | 2000 |
| max spins / blocks per task | 1000 / 15 |

`negative_samples=1` 在该严格运行中只是触发至少一项满载任务的下限，不表示每步只用
一个负样本。`all_returned + fill_device_capacity` 会使用任务返回的全部 one-hot 合法行。

---

## 6. 从 categorical 能量编译到 CIM 矩阵

表示转换实现位于
[`src/cram4x4_cim/encoding.py`](src/cram4x4_cim/encoding.py)，扰动和 block 打包实现位于
[`src/cram4x4_cim/kaiwu_backend.py`](src/cram4x4_cim/kaiwu_backend.py)。完整链路是：

```text
CategoricalEnergy
    → canonical gauge
    → one-hot QUBO
    → Ising
    → factor perturbation（若 scale 非零）
    → 参考自旋矩阵
    → signed-8-bit 整数量化
    → block-diagonal 打包
```

### 6.1 canonical gauge

categorical pair table 存在冗余：一张 `4×4` 表的行均值、列均值可以移入 unary，而不
改变任何合法 categorical 状态的总能量。

对一张表定义行均值 `r(a)`、列均值 `c(b)` 和全表均值 `m`。
`CategoricalEnergy.canonicalized()` 对每条边执行：

\[
K'_{ij}(a,b)=K_{ij}(a,b)-r(a)-c(b)+m,
\]

\[
B'_i(a)=B_i(a)+r(a),\qquad
B'_j(b)=B_j(b)+c(b),\qquad
C'=C-m.
\]

随后，对每个变量把 unary 的四个候选均值从 `B_i` 中减掉，并把同一个均值加回
`offset`。`+m/-m` 和 unary/offset 的配对补偿都不能省略；正是这些项保证下面的能量恒等。

变换后，对每个 categorical 棋盘都有：

\[
E_{\rm before}(x)=E_{\rm after}(x).
\]

它的作用是减少冗余公共系数和硬件动态范围，不是改变模型。注意，它只保证合法
categorical / one-hot 状态等价；非法 zero-hot、multi-hot 的能量可能变化，因此仍需要
one-hot penalty。

### 6.2 每格 4 个 one-hot bit

对格子 `i` 引入：

\[
y_{i,a}\in\{0,1\},\qquad a\in\{0,1,2,3\}.
\]

合法编码满足：

\[
\sum_{a=0}^3y_{i,a}=1.
\]

因此完整 16 格棋盘需要：

\[
16\times4=64\text{ binary bits/spins}.
\]

“一个格子用 4 个自旋表示”是对的。它不是用 2 bit 做二进制编码，因为 one-hot 更容易
把任意 `4×4` categorical pair table 写成二次能量。

### 6.3 one-hot penalty

加入固定惩罚：

\[
A\sum_i\left(\sum_a y_{i,a}-1\right)^2.
\]

展开一格：

\[
A\left(\sum_a y_a-1\right)^2
=A- A\sum_a y_a+2A\sum_{a<b}y_ay_b,
\]

其中使用了 binary 恒等式 `y_a²=y_a`。因此：

- 每个 bit 的线性项减 `A`；
- 同一格不同候选之间的二次项加 `2A`；
- 常数项加 `A`。

当前正式实验使用 `A=8`。它是固定超参数，不由训练学习，也不是绝对硬约束；硬件仍可能
返回 zero-hot 或 multi-hot，所以解码前必须检查。

### 6.4 QUBO 的 `q` 和 `Q`

代码约定：

\[
E_Q(y)=c_Q+q^\top y+\frac12y^\top Qy,
\]

其中 `Q` 对称、对角为 0。完整模型：

```text
q.shape == (64,)
Q.shape == (64,64)
```

令 bit 索引 `u=(i,a)`，则：

\[
q_{i,a}=B_i(a)-A,
\]

\[
Q_{(i,a),(i,b)}=2A\quad(a\ne b),
\]

\[
Q_{(i,a),(j,b)}=K_{ij}(a,b)\quad(i\ne j).
\]

所以 `Q` 看起来天然是一个 `16×16` 的 block 矩阵，每个 block 为 `4×4`：

- 对角 block 保存同一格内部的 one-hot 冲突惩罚；
- 非对角 block 保存格子对 `K_ij`；
- 单独的 `q` 保存 `B` 和 penalty 展开的线性项。

`q` 此时不在 `Q` 中，但下一步会通过参考自旋把线性项也编码进设备矩阵。

### 6.5 QUBO 到 Ising

用：

\[
y=\frac{1+s}{2},\qquad s\in\{-1,+1\}^{64},
\]

得到：

\[
E_I(s)=c_I-b^\top s-\frac12s^\top Js.
\]

对应关系为：

\[
b=-\left(\frac q2+\frac{Q\mathbf 1}{4}\right),
\qquad
J=-\frac Q4,
\]

\[
c_I=c_Q+\frac12\mathbf1^\top q
+\frac14\sum_{u<v}Q_{uv}.
\]

这里出现常数项是变量替换展开的必然结果，不是新增可训练参数。对同一个问题所有状态都
加相同常数，不影响 argmin 或归一化概率，但代码保留它用于离线能量恒等验证。

### 6.6 用参考自旋表示线性项

CIM 接口接收二次矩阵，设备能量约定为：

\[
E_M(z)=-z^\top Mz.
\]

加入参考自旋 `r∈{-1,+1}`，令物理自旋为 `z=[t;r]`，逻辑自旋为：

\[
s=t\,r.
\]

构造：

\[
M=
\begin{bmatrix}
J/2 & b/2\\
b^\top/2 & 0
\end{bmatrix}.
\]

于是：

\[
-z^\top Mz=E_I(s)-c_I.
\]

完整模型从 64 个逻辑自旋变成 65 个物理自旋。返回后用：

```python
logical = physical[:, :-1] * physical[:, -1:]
```

消去参考自旋 gauge。全局翻转 `(t,r)→(-t,-r)` 不改变逻辑 `s`，所以参考自旋矩阵有
天然的全局翻转对称性。

### 6.7 整数量化

设备矩阵为：

\[
M_{\rm int}=\operatorname{round}(\text{matrix_scale}\cdot M).
\]

实现要求：

- 矩阵严格对称；
- 对角为 0；
- 系数落在 `[-128,127]`；
- 保存最大量化误差、RMS 误差和矩阵 SHA-256。

`matrix_scale` 是浮点系数到整数系数的缩放，不是物理温度。训练使用 16，最终零扰动
推理使用 24。scale 更大通常减少相对舍入误差，但也更容易溢出 signed-8-bit 范围。

### 6.8 四层能量恒等关系

对合法 one-hot 状态，离线测试核对：

```text
categorical E(x)
  == QUBO E(y)
  == Ising E(s)
  == reference matrix energy + tracked offset
```

报告中 `1e-13` 左右的“误差”是这些代数等价实现之间的浮点最大绝对差，不是训练误差、
测试误差或 CIM 采样误差。

---

## 7. factor-Gumbel 扰动到底做了什么

实现位于 [`src/cram4x4_cim/kaiwu_backend.py`](src/cram4x4_cim/kaiwu_backend.py) 的
`perturb_ising_factors()`。

### 7.1 当前代码扰动的是 Ising factor

当前实现不是直接给 categorical `B/K` 加噪声，而是：

```text
categorical → QUBO → Ising → 扰动 Ising unary/pair factors → 参考自旋矩阵
```

对每个逻辑自旋 `i` 生成两个 Gumbel reward：

\[
g_i(+),g_i(-),
\]

并把：

\[
\Delta b_i=\frac{g_i(+)-g_i(-)}{2}
\]

加到 Ising bias。

对每个逻辑自旋对 `(i,j)` 生成四个 reward：

\[
g_{++},g_{+-},g_{-+},g_{--},
\]

再用 Walsh 展开分解为：

\[
\Delta b_i=\frac{g_{++}+g_{+-}-g_{-+}-g_{--}}4,
\]

\[
\Delta b_j=\frac{g_{++}-g_{+-}+g_{-+}-g_{--}}4,
\]

\[
\Delta J_{ij}=\frac{g_{++}-g_{+-}-g_{-+}+g_{--}}4.
\]

pair 扰动会遍历全部逻辑自旋对，包括原始耦合为 0 的 pair。

### 7.2 scale 的实际含义

实际尺度为：

```text
unary Gumbel scale = unary_scale × temperature
pair Gumbel scale  = pairwise_scale × temperature / sqrt(n_spins - 1)
```

除以 `sqrt(n_spins-1)` 是为了避免每个自旋收到的 pair 扰动总量随系统规模线性爆炸。

### 7.3 为什么它只能称为近似概率采样

经典 Gumbel-max 定理要求给每个完整状态一个独立 Gumbel 扰动。这里为了保持二次 Ising
形式，只给低阶 unary/pair factor 加扰动，所以不同完整状态的总扰动彼此相关。

再加上：

- signed-8-bit 量化；
- CIM 对扰动问题的近似 MAP；
- 同一远程任务内 block 可能存在相关；

当前输出不能宣称为精确 Boltzmann 样本。更准确的名字是
`factorized perturb-and-MAP empirical distribution`。

### 7.4 零 scale 不等于确定性返回

当：

```text
unary_scale = 0
pairwise_scale = 0
```

代码不会显式加入 Gumbel 扰动，但 CIM Sampling 本身仍可能返回不同状态。因此零扰动
推理中的 30 个副本是同一 Hamiltonian 的并行 replicas，不是 30 个独立 Gumbel 问题，
也不保证 30 个结果完全相同。

---

## 8. block 打包、真机调用与结果解码

### 8.1 为什么要 block-diagonal 打包

若单个问题矩阵为 `M_b`，多个独立问题合并为：

\[
M_{\rm packed}=\operatorname{diag}(M_1,M_2,\ldots,M_B).
\]

不同 block 之间的系数全为 0，所以一个大任务可以并行承载多个互不耦合的 Hamiltonian。

### 8.2 完整模型训练的尺寸

```text
16 格 × 4 one-hot spins = 64 logical spins
参考自旋                 =  1
每个 block               = 65 physical spins
1000-spin 上限            = floor(1000/65)=15 blocks
提交矩阵                  = 975×975
```

每个训练 step 生成 15 份独立 factor-Gumbel 扰动，再打包成一项真实 CIM 任务。

### 8.3 8-clue 条件推理的尺寸

```text
8 个自由格 × 4 spins = 32 logical spins
参考自旋             =  1
每个 block           = 33 physical spins
1000-spin 上限        = floor(1000/33)=30 blocks
提交矩阵              = 990×990
```

### 8.4 `KaiwuBackend` 的职责

`KaiwuBackend.solve()` 负责：

1. 延迟读取许可环境变量；
2. 校验整数、对称、零对角、spin 上限和 Sampling 参数；
3. 调用 `kaiwu.cim.CIMOptimizer.solve`；
4. 轮询、重试和 checkpoint；
5. 把返回值规范化成 `±1`；
6. 记录 task name、矩阵 hash、结果 hash、返回 shape、由 checkpoint 文件名提取的平台
   task ID 和墙钟时间。

SDK 当前没有提供可独立核实硬件具体型号的返回字段。因此 `--cim-max-spins 1000` 精确
表示本地允许编译/打包到 1000 spins；实际成功返回 975/990 宽结果证明服务接受了该宽度，
但不能仅凭此宣称设备内部型号标签。

### 8.5 解码

一行原始物理结果的解码链路：

```text
physical ±1 spins
→ 乘参考自旋，得到 logical ±1 spins
→ (s+1)/2，得到 binary bits
→ reshape 为 (variables,4)
→ 检查每格 bit 和是否恰好为 1
→ argmax，得到 categorical 0..3
```

`one-hot valid` 只说明每格恰好选了一个值，不说明行、列、宫合法。训练负相必须保留
one-hot 合法但违反 Sudoku 规则的状态，因为它们正是模型需要抬高能量的负例。

---

## 9. 两种候选保留策略

`KaiwuPerturbAndMapSampler` 明确实现两个策略。

### 9.1 `all_returned`：正式训练负相

假设一个任务打包 `B` 个 block，真机返回 `R` 行：

\[
R\times(B\cdot d)\longrightarrow B\times R\text{ 个 block-row}.
\]

对每个 block 的每一行：

1. 解参考自旋；
2. 转 binary；
3. 检查 one-hot；
4. 所有合法行全部解码；
5. 连同重复次数一起进入负相。

它不会：

- 按能量只选一行；
- 去重；
- 根据数独规则过滤；
- 用 Gibbs 或局部搜索修正；
- 用软件样本补齐远程失败。

本次 20-step 训练中：

```text
20 个任务
→ 40,002 个原始 CIM rows
→ 600,030 个 block-rows
→ 438,375 个 one-hot 合法 categorical 状态全部使用
→ 161,655 个 zero-hot/multi-hot 状态拒绝
→ 丢弃的 one-hot 合法状态为 0
```

同一 block 内约 2,000 行共享同一份扰动，因此 438,375 不是 438,375 个独立扰动样本。
真正独立生成的扰动 block 为 `20×15=300`。当前负相是按每个 block 的合法返回行数池化，
不是每个扰动 block 等权。

### 9.2 `blockwise_map`：MAP 推理和概率 winner

对每个 block 的 `R` 行，用该 block 的整数矩阵计算：

\[
E_{\rm int}(z)=-z^\top M_{\rm int}z,
\]

只保留本批返回行中整数能量最低者。若最低能量并列，RNG 在并列返回行中选择一个。

它选择的是“返回批次内最低”，不是对全部 `2^d` 状态证明的全局基态。

两种使用方式：

- 零扰动解题：每 block 一个 winner，随后跨 block 做浮点 CRAM 重排；
- 非零扰动概率：每个独立扰动 block 的 winner 直接投一票，不做全局重排。

---

## 10. 带 clues 的条件消元

条件推理核心位于 [`src/cram4x4_cim/inference.py`](src/cram4x4_cim/inference.py) 和
`CategoricalEnergy.reduce_clues()`。

设固定格集合为 `C`，自由格集合为 `F`。把 clue 值直接代入原能量后，所有项分三类。

### 10.1 所有只含固定格的项：加入常数 offset

固定格自己的 unary 和固定—固定 pair 都已经是常数：

\[
C'(c)=C+\sum_{i\in C}B_i(c_i)
+\sum_{\substack{i<j\\i,j\in C}}K_{ij}(c_i,c_j).
\]

它们全部加入 `offset`。这不会影响自由变量之间的排序，但为了完整能量恒等仍被记录；
固定格的 `B_i(c_i)` 并没有丢失。

### 10.2 固定—自由：加入新的 unary

若格子 0 固定为内部值 2，格子 5 自由，则：

\[
K_{0,5}(x_0,x_5)\xrightarrow{x_0=2}K_{0,5}(2,x_5).
\]

它原本依赖两个变量；代入固定 `x_0=2` 后，只剩 `x_5` 一个变量，所以数学上已经是 unary：

\[
B'_5(a)=B_5(a)+K_{0,5}(2,a).
\]

若格子 5 还连接其他 clues，就全部累加：

\[
B'_5(a)=B_5(a)+\sum_{j\in C}K_{5j}(a,c_j),
\]

其中根据 `j<5` 或 `j>5` 选择 pair table 的正确轴。

这就是 clues 如何影响自由格：不是把题面再喂进一个网络，而是把训练学到的 `K` 切出对应
行/列，精确折叠到条件 unary `B'` 中。

### 10.3 自由—自由：保留为 pair

若 `i,j∈F`，`K_ij(x_i,x_j)` 保持不变，只把原格子编号重映射到条件问题的局部编号。

### 10.4 8 clues 的具体尺寸

当 16 格中固定 8 格、自由 8 格：

```text
reduced unary      : (8,4)
reduced pairs      : (28,2)，因为 C(8,2)=28
reduced pair_costs : (28,4,4)
one-hot bits       : 32
reference matrix   : (33,33)
```

这是精确条件化，不是重新训练，也没有丢掉 clue 信息。

---

## 11. 最终零扰动 MAP 推理

正式入口是 [`scripts/run_pure_cim_inference.py`](scripts/run_pure_cim_inference.py)，核心
函数是 `solve_conditionally(..., selection_policy="energy_only")`。

### 11.1 完整步骤

对一张 8-clue 题：

1. 审计并加载冻结的 step-20 `K/B`；
2. 精确代入 8 个 clues，形成 8-variable 条件能量；
3. 使用 `unary_scale=0`、`pairwise_scale=0`；
4. 编译 30 个相同的 `(33,33)` 条件矩阵；
5. block-diagonal 打包为 `(990,990)`；
6. 一次真实任务返回通常为 `(100,990)`；
7. 每个 block 在自己的 100 行中选最低整数能量行，得到 30 个 winner；
8. one-hot 解码自由格并补回 clues，得到 30 张完整棋盘；
9. 用未量化、未消元前的原始浮点 `K/B` 计算 30 个 `Eθ(x)`；
10. 选择浮点能量最低者作为输出；
11. 选择结束后才调用 Sudoku validator 统计是否正确。

### 11.2 为什么还要用浮点 CRAM 重排

block 内 winner 来自不同 CIM 返回集合，而且量化矩阵只近似原始浮点能量。用原始浮点
CRAM 再评价 30 个 winner，可以在已返回候选之间恢复训练模型本身的排序。

它不能：

- 找回 CIM 从未返回的目标状态；
- 修复训练模型本身的错误排序；
- 证明所选状态是全状态空间的全局最小值。

### 11.3 `energy_only` 与 `valid_then_energy`

通用 `inference.py` 为历史兼容保留两种策略：

- `valid_then_energy`：先让合法数独候选进入选择池；
- `energy_only`：完全按模型能量选择，Sudoku validator 只做事后诊断。

最新严格实验明确使用 `energy_only`，避免用已知数独规则 oracle 偷偷帮助训练模型。
通用 CLI 的默认值与严格实验脚本不完全相同，复现报告结果应以专用脚本为准。

### 11.4 当前结果

冻结配置后的固定 16 题 test：

```text
最终正确：15/16 = 93.75%
目标至少进入一次候选：15/16
目标候选数：417/480
真实 CIM 任务：16
每题一次 (100,990) 返回
```

唯一失败题中，目标没有进入 30 个候选，而且学得浮点能量把单错棋盘评得比目标低
`0.2878`。因此它同时暴露了候选覆盖和残余能量排序问题，不能简单归因于真机随机性。

---

## 12. 非零扰动概率估计

概率分析实现位于
[`src/cram4x4_cim/probability_estimation.py`](src/cram4x4_cim/probability_estimation.py)，
离线分析入口是
[`scripts/analyze_perturbed_probability.py`](scripts/analyze_perturbed_probability.py)。

### 12.1 一票怎么定义

对每个独立 factor-Gumbel 扰动 block：

1. 真机返回 100 个内部搜索行；
2. 用该 block 的整数能量选 1 个 winner；
3. 一个 one-hot 合法 winner 投 1 票；
4. 不把 100 行当作 100 个概率样本；
5. 不从所有 winner 中再挑一个全局浮点最低者。

因此经验分布为：

\[
\widehat q_R(x)=\frac1R\sum_{r=1}^R\mathbf1[\widehat x_r=x].
\]

它估计的是：

\[
q_{\rm perturb\text{-}MAP}
(x\mid\text{winner one-hot valid}),
\]

不是已经证明精确的 `T=1` Boltzmann 分布。

### 12.2 为什么精确分布包含非法数独状态

8 个自由格有：

\[
4^8=65,536
\]

个 categorical 状态。精确条件 Boltzmann 分母要在全部 65,536 个状态上求和，包括
违反行列宫但 one-hot 合法的状态：

\[
p_\theta(x_F\mid c)
=\frac{e^{-E_\theta(x_F,c)/T}}
{\sum_{x'_F\in\{0,1,2,3\}^8}e^{-E_\theta(x'_F,c)/T}}.
\]

如果只在合法终盘上归一化，就改变了模型真正定义的分布。

### 12.3 当前 3,000-winner 结果

```text
1 道题
100 个真实 CIM 任务
每任务 30 个独立扰动 block
3,000 个 winner 全部 one-hot 合法
1,792 个不同状态
目标命中 29/3000 = 0.9667%
精确条件概率 2.1287%
目标同时是经验众数和精确众数
TV = 0.549583
JS = 0.264709 nats
```

这说明低能众数排序有效，但概率尚未校准。报告中的“100 个任务均成功”只表示 100 次
远程任务都返回了可审计的预期数据，不是解了 100 道题；该概率实验只使用一张题。

---

## 13. 关键张量和矩阵维度总表

### 13.1 完整模型训练

| 变量 | 形状 | 含义 |
|---|---:|---|
| `positive_samples` | `(288,16)` | 全部合法终盘 |
| `model.pairs.T` | `(120,2)` | 全部无序格子对 |
| `K` | `(120,4,4)` | pair 能量表 |
| `B` | `(16,4)` | unary 能量表 |
| one-hot batch | `(N,16,4)` | categorical 棋盘的 one-hot |
| unary moments | `(16,4)` | 单格候选频率 |
| pair moments | `(120,4,4)` | 格子对候选联合频率 |
| QUBO `q` | `(64,)` | 线性项 |
| QUBO `Q` | `(64,64)` | 二次项 |
| Ising `b` | `(64,)` | bias |
| Ising `J` | `(64,64)` | coupling |
| reference matrix | `(65,65)` | 单个完整模型 block |
| packed matrix | `(975,975)` | 15 个训练 block |
| raw CIM result | 通常 `(2000,975)` | 一项训练任务返回 |
| 单 block raw | `(2000,65)` | 切分后的物理自旋 |
| 单 block logical | `(2000,64)` | 去参考自旋 |
| decoded states | `(N_valid,16)` | 进入负相的 categorical 状态 |

### 13.2 8-clue 推理

| 变量 | 形状 | 含义 |
|---|---:|---|
| puzzle | `(16,)` | clue 为 0..3，空格为 -1 |
| reduced unary | `(8,4)` | clues 折叠后的自由格 unary |
| reduced pairs | `(28,2)` | 自由格 pair 索引 |
| reduced pair costs | `(28,4,4)` | 自由格 pair 表 |
| QUBO | `(32,)`, `(32,32)` | 条件二进制能量 |
| Ising | `(32,)`, `(32,32)` | 条件自旋能量 |
| reference matrix | `(33,33)` | 单个条件问题 |
| packed matrix | `(990,990)` | 30 个 replicas |
| raw result | `(100,990)` | 一题一次返回 |
| blockwise winners | `(30,33)` | 每 block 选 1 行 |
| decoded free states | `(30,8)` | 30 个自由格候选 |
| reconstructed boards | `(30,16)` | 补回 clues |
| float energies | `(30,)` | 原始 CRAM 重排 |

---

## 14. 整体代码架构

项目源码位于 `CIM/cram4x4_cim/src/cram4x4_cim/`。

```text
src/cram4x4_cim/
├── __init__.py
├── __main__.py
├── sudoku.py
├── energy.py
├── encoding.py
├── sampling.py
├── kaiwu_backend.py
├── training.py
├── inference.py
├── focused_search.py
├── simulator.py
├── probability_estimation.py
├── toy_calibration.py
├── evaluation.py
├── experiment.py
├── reporting.py
└── cli.py
```

### 14.1 分层关系

```text
┌────────────────────────────────────────────────────────────┐
│ 实验入口：scripts/*.py、cli.py                             │
├────────────────────────────────────────────────────────────┤
│ 任务层：training.py、inference.py、evaluation.py           │
├────────────────────────────────────────────────────────────┤
│ 采样层：kaiwu_backend.py、sampling.py、focused_search.py   │
├────────────────────────────────────────────────────────────┤
│ 编译层：encoding.py                                       │
├────────────────────────────────────────────────────────────┤
│ 模型层：energy.py                                         │
├────────────────────────────────────────────────────────────┤
│ 领域层：sudoku.py                                         │
└────────────────────────────────────────────────────────────┘
```

高层只能通过明确接口依赖低层。真实 CIM SDK 被封装在后端层，训练器只依赖
`NegativePhaseSampler` 协议，因此软件 Gibbs、假后端和真机后端可用相同训练接口测试。

### 14.2 各模块职责

#### `sudoku.py`：领域和数据

- 解析、格式化 4×4 题面；
- 校验 partial board 和完整解；
- 生成 56-edge peer 图；
- 计算冲突数；
- 枚举全部 288 个终盘；
- 根据 clues 查找匹配解。

#### `energy.py`：模型定义

- `CRAM4x4`：可训练 PyTorch `K/B`；
- `CategoricalEnergy`：不可变 NumPy 能量快照；
- `evaluate()`：完整状态总能量；
- `fields()`：每变量每候选局部代价；
- `canonicalized()`：等价 gauge；
- `reduce_clues()`：精确条件消元；
- `make_rule_model()`：显式 56-peer 冲突 oracle；
- `sufficient_statistics()`：正负相矩。

#### `encoding.py`：硬件编译

- categorical → one-hot QUBO；
- QUBO → Ising；
- 参考自旋编译与解码；
- binary/spin/one-hot 转换；
- signed-8-bit 量化；
- 映射能量恒等检查所需对象；
- 固定 binary bit 消元工具。

#### `sampling.py`：统一负相接口和软件基线

- `NegativePhaseSampler` 协议；
- `SampleBatch` 状态与 diagnostics；
- `CategoricalGibbsSampler` 软件 Gibbs；
- `ExactCategoricalSampler` 小模型精确枚举采样。

软件 sampler 用于测试和历史基线，不属于最新纯 CIM 负相证据。

#### `kaiwu_backend.py`：真机边界

- `CIMRequest` 与输入约束；
- `KaiwuBackend` 真 SDK adapter；
- `FakeCIMBackend` 单元测试替身；
- block-diagonal 打包；
- Gumbel factor 扰动；
- `all_returned` 和 `blockwise_map`；
- one-hot 检查、解码、候选统计；
- task/hash/checkpoint 审计记录。

#### `training.py`：最大似然优化

- 预计算正相矩；
- 调 sampler 获取负相；
- 手工构造矩匹配梯度；
- L2、gradient clip、Adam、parameter clip；
- checkpoint/resume；
- 验证负相来源和 `all_returned` 证据。

#### `inference.py`：条件求解

- 校验题面；
- 对 clues 做 categorical 精确消元；
- 采样自由格；
- 重建完整棋盘；
- `energy_only` 或历史 `valid_then_energy` 选择；
- 输出候选、能量和 validity diagnostics。

#### `focused_search.py`：经典软件搜索对照

- 增量维护 fields 与能量；
- focused cell 选择；
- 多链和温度调度；
- 用于与全局 CIM 条件求解做机制/时间对照。

它不是最新真机负相训练的一部分。

#### `simulator.py`：CPU CIM 接口替身

- 用 simulated annealing 实现相同整数矩阵接口；
- 用于离线集成测试和早期实验；
- 输出不能标记为真实 CIM 证据。

#### `probability_estimation.py`：概率校准分析

- 构造每个扰动 winner 一票的直方图；
- 精确枚举条件分布；
- TV、Jensen–Shannon、边缘矩误差和平均能量；
- 理想 multinomial 有限样本基线；
- 按远程 task 做 cluster bootstrap。

#### `toy_calibration.py`：小模型精确校准

- 3 个变量、每变量 4 值，共 64 个状态；
- 可精确算 Boltzmann 分布；
- 检查 TVD、KL、边缘和 ground-state 命中。

#### `evaluation.py`、`experiment.py`、`reporting.py`

- 构造确定性的唯一解题集；
- 独立校验 solver 输出；
- 编排 Focused Gibbs/CIM 同题 A/B；
- 标记 `software`、`real-cim`、`cim-simulator` 证据来源；
- 写 JSON、CSV 和 Markdown 报告。

#### `cli.py`

通用命令行入口，包含：

```text
generate-data
build-oracle
verify-mapping
train
kaiwu-dry-run
solve
```

通用 CLI 方便探索，但严格论文实验应引用专用脚本，因为专用脚本增加了 lineage、hash、
远程任务预算、fail-closed 和固定 protocol 检查。

---

## 15. 专用脚本与调用关系

### 15.1 当前正式主链路

| 脚本 | 作用 | 是否提交真机任务 |
|---|---|---|
| `run_real_cim_from_scratch.py` | 从全零 `K/B/Adam` 开始的真实 CIM `all_returned` 训练 | 是 |
| `audit_pure_cim_model.py` | 审计 checkpoint、映射恒等、训练谱系和随机低能率 | 否 |
| `analyze_allrows_runs.py` | 比较学习率、步数和 all-rows 训练轨迹 | 否 |
| `run_pure_cim_inference.py` | 严格真实 CIM 条件推理/扰动 winner 采集 | 是 |
| `analyze_perturbed_probability.py` | 精确条件分布、有限样本和 bootstrap 分析 | 否 |
| `render_pure_cim_inference_flow_gif.py` | 离线重放零扰动推理 GIF | 否 |

### 15.2 历史/基线脚本

| 脚本 | 定位 |
|---|---|
| `run_simulated_cim_finetune.py` | CPU 模拟器微调，非真机证据 |
| `run_real_cim_finetune.py` | 从软件 checkpoint 出发的历史真机微调 |
| `run_final_ab.py` | 软件/模拟接口历史 A/B |
| `run_real_ab_smoke.py` | 小预算真机连通性 A/B |
| `run_toy_calibration.py` | 软件 toy 校准 |
| `run_toy_calibration_real.py` | 真机 toy 校准 |

这些脚本仍有测试价值，但不能把它们的 checkpoint 或结果当成当前“从零纯 CIM 负相训练”。

### 15.3 当前训练调用树

```text
scripts/run_real_cim_from_scratch.py
├── enumerate_solutions()                         # (288,16)
├── CRAM4x4()                                     # 全零 K/B
├── KaiwuBackend(...)
├── KaiwuPerturbAndMapSampler(
│     candidate_policy="all_returned",
│     fill_device_capacity=True,
│   )
└── fit_maximum_likelihood(...)
    └── 每个 step:
        ├── CategoricalEnergy.canonicalized()
        ├── categorical_to_qubo()
        ├── qubo_to_ising()
        ├── perturb_ising_factors() × 15
        ├── compile_reference_matrix()
        ├── quantize_matrix()
        ├── pack_blocks()                         # (975,975)
        ├── KaiwuBackend.solve()                  # ~ (2000,975)
        ├── decode_reference_spin()
        ├── onehot_valid_mask()
        ├── decode_onehot()
        ├── sufficient_statistics(negative)
        ├── K.grad / B.grad
        ├── Adam.step()
        └── atomic checkpoint
```

### 15.4 当前推理调用树

```text
scripts/run_pure_cim_inference.py
├── 严格检查训练 checkpoint lineage/hash/signature
├── _build_unique_suite()                         # 严格 runner 的本地题集构造器
└── 对每道题 solve_conditionally(..., selection_policy="energy_only")
    ├── CategoricalEnergy.reduce_clues()
    ├── conditional energy → QUBO → Ising → reference
    ├── 30 blocks → pack (990,990)
    ├── KaiwuBackend.solve()                      # (100,990)
    ├── 每 block 整数能量 argmin                  # 30 winners
    ├── 解码并补回 clues                          # (30,16)
    ├── 原始浮点 CRAM energy argmin               # 1 board
    └── Sudoku validator 事后评价
```

---

## 16. checkpoint、审计和产物

### 16.1 训练目录

```text
outputs/<training-run>/
├── model.pt
├── metrics.json
├── run_summary.json
├── audit*.json
├── checkpoints/
│   ├── initial.pt
│   ├── latest.pt
│   └── step_XXXX.pt
└── kaiwu_checkpoints/
    └── *_results.pkl
```

`initial.pt` 在第一次远程请求前写入，保存模型、Adam、RNG、配置和任务 namespace。中断后
必须显式 `--resume`，并验证除总 steps 外的训练配置、sampler signature 和 lineage 一致。

### 16.2 推理目录

```text
outputs/<inference-run>/
├── run_manifest.json
├── progress.json
├── results.json
├── results.csv
├── REPORT.md
└── kaiwu_checkpoints/
```

概率实验还会生成：

```text
probability_estimate.json
probabilities.csv
PROBABILITY_REPORT.md
```

`probabilities.csv` 包含全部 65,536 个条件 categorical 状态，包括经验计数为 0 的状态。

### 16.3 fail-closed 原则

严格脚本遇到以下情况会停止，而不是静默回退：

- 远程任务失败或任务预算耗尽；
- task name、矩阵 hash、返回 hash 或 SDK 记录不一致；
- checkpoint 与最终模型参数不绑定；
- 训练 sampler 不是精确的真实 `KaiwuBackend`；
- 负相证据不是 `real-cim-all-returned`；
- 有 one-hot 合法候选被截断；
- 配置、RNG 或 run metadata 与恢复点不一致。

---

## 17. 测试架构

在 `CIM/cram4x4_cim` 下运行：

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

测试文件按职责划分：

| 测试 | 主要覆盖 |
|---|---|
| `test_sudoku.py` | 288 解、56 peer、题面和终盘 validator |
| `test_energy.py` | 参数布局、fields 差分、总能量、clue 消元、充分统计量、gauge |
| `test_encoding.py` | one-hot、QUBO/Ising/reference 恒等、量化、固定 bit 消元 |
| `test_sampling_training.py` | all-returned、重复频率、blockwise MAP、梯度、resume、真机证据拒绝 |
| `test_conditional_cim.py` | 条件消元、棋盘重建、energy-only 不使用 Sudoku oracle |
| `test_focused_search.py` | 增量 fields/能量一致性和软件求解 |
| `test_simulator.py` | CPU 替身接口和可复现性 |
| `test_probability_estimation.py` | 一 block 一票、精确分布、有限样本和 cluster bootstrap |
| `test_evaluation_reporting.py` | 唯一题集、独立验证和证据标签 |
| `test_experiment.py` | 同题 A/B 和 provenance |
| `test_toy_calibration.py` | 精确 Boltzmann、KL/TVD |
| `test_analyze_allrows_runs.py` | block-row 数量守恒和离线训练分析 |
| `test_pure_cim_inference_script.py` | 严格 lineage、hash、resume、candidate audit |
| `test_pure_model_audit_script.py` | 历史 blockwise 与当前 all-returned 审计 |

这些测试把“代数映射正确”“软件接口正确”“确实使用真机证据”分开验证。单元测试通过并不
等于真机概率分布已经校准；真实实验报告负责后一个统计问题。

---

## 18. 按变量跟一次训练 step

下面用类似 debugger 的方式跟踪一次正式训练。

### 18.1 进入训练器

```text
positives.shape = (288,16)
pairs.shape     = (120,2)
K.shape         = (120,4,4)
B.shape         = (16,4)
```

正相统计：

```text
positive_unary.shape = (16,4)
positive_pair.shape  = (120,4,4)
```

### 18.2 形成稳定模型快照

```text
energy_before.unary.shape     = (16,4)
energy_before.pair_costs.shape= (120,4,4)
energy_before.pairs.shape     = (120,2)
```

### 18.3 编译和打包

```text
QUBO q/Q          = (64,), (64,64)
Ising b/J         = (64,), (64,64)
single reference  = (65,65)
15 perturbed blocks
packed matrix     = (975,975)
```

### 18.4 真机返回和拆分

假设本任务返回：

```text
raw.shape = (2000,975)
```

第 `b` 个 block 的切片：

```text
block_raw.shape     = (2000,65)
block_logical.shape = (2000,64)
block_binary.shape  = (2000,64)
```

reshape 后：

```text
(2000,16,4)
```

对每个 `(16,4)` 检查最后一维和是否全为 1。合法行解码为 `(N_b,16)`，15 个 block 的
合法行按行连接，得到本 step 的负相 batch：

```text
negatives.shape = (N_valid_total,16)
```

重复棋盘保持重复，不去重。

### 18.5 矩匹配和参数更新

```text
negative_unary.shape = (16,4)
negative_pair.shape  = (120,4,4)

B.grad.shape = (16,4)
K.grad.shape = (120,4,4)
```

Adam 更新以后，下一 step 重新从新的 `K/B` 编译一个 CIM 问题。CIM 不是只在训练开始时
调用一次；正式运行每个 step 都提交一个新矩阵任务。

---

## 19. 按变量跟一张题的推理

假设输入 16 格题面，8 个 clues、8 个 `-1`：

```text
puzzle.shape = (16,)
```

### 19.1 clue 消元

```text
free_cells.shape         = (8,)
reduced.unary.shape      = (8,4)
reduced.pairs.shape      = (28,2)
reduced.pair_costs.shape = (28,4,4)
```

### 19.2 编译和真机返回

```text
single block = (33,33)
30 replicas  → packed = (990,990)
raw          = (100,990)
```

### 19.3 每 block 选 winner

```text
30 blocks × 100 raw rows = 3000 个 block-row
每 block 整数能量 argmin → 30 个 physical winners
去参考自旋             → (30,32)
one-hot 解码            → (30,8)
```

### 19.4 补回 clues 和最终选择

```text
boards.shape   = (30,16)
energies.shape = (30,)
selected       = argmin(energies)
output.shape   = (16,)
```

这里 `energies` 来自完整、原始浮点 `CategoricalEnergy.evaluate(boards)`。选择后再计算：

```text
is_valid_solution(output, puzzle)
```

它只影响报告中的 `valid`，不反过来改变 `selected`。

---

## 20. 常见疑问与容易混淆的点

### 20.1 这是 BM 只有可见层吗？

可以这样类比。当前模型只有 16 个可见 categorical 变量和 pair/unary 能量，没有隐藏层。
它更精确的描述是 fully connected categorical pairwise EBM / MRF。

### 20.2 `K` 是 `16×16` 吗？

不是。每个无序格子对有一张 `4×4` 表，所以是 `(120,4,4)`。编译到 one-hot 后才形成
一个具有 `16×16` block 结构的 `(64,64)` QUBO 矩阵。

### 20.3 训练时棋盘哪里“输入网络”？

完整终盘 batch 进入 `sufficient_statistics()` 统计正相；在能量诊断或条件 logits 中也可进入
`board_energy()/fields()`。主最大似然训练没有普通的 `forward(input)→prediction→label` 结构。

### 20.4 clues 是否每一步重新输入网络？

推理时 clues 只需在开始时精确代入 `K/B`，形成条件能量。随后 CIM 对固定的条件矩阵求解。
不是每个搜索小步都重新跑一次完整神经网络前向。

### 20.5 为什么固定—自由 pair 能加到偏置？

因为固定一个自变量以后，二元函数变成一元函数：

\[
K(c,x)=f(x).
\]

所有只依赖一个自由变量的能量项，按定义都可以合并进该变量的 unary。

### 20.6 常数 `C` 需要训练吗？

不需要。给所有状态同时加同一个常数既不改变 argmin，也会在 Boltzmann 归一化中抵消。
代码只为代数恒等和跨表示核对保存 offset。

### 20.7 one-hot 合法等于数独合法吗？

不等于。one-hot 合法只保证 16 个格子各选一个数字；行、列、宫仍可能冲突。

### 20.8 为什么训练要保留重复返回行？

`all_returned` 用返回频率估计经验矩。一个状态返回 100 次就应贡献 100 次，否则去重会把
频率分布错误地变成“出现过哪些状态”的集合统计。

### 20.9 438,375 个负样本都是独立样本吗？

不是。独立生成的 factor-Gumbel block 只有 300 个；同一 block 内约 2,000 行共享扰动，
还可能有硬件相关。438,375 是用于矩统计的带重复合法行数。

### 20.10 `minimum_energy_hit_rate` 是全局基态命中率吗？

不是。它表示原始返回行命中“该 block 本批观察到的最低整数能量”的频率，不能证明这就是
完整状态空间的全局最低能量。

### 20.11 30 个推理副本为什么存在？

为了利用 1000-spin 容量并行运行 30 个相同条件 Hamiltonian，提高返回候选覆盖。零扰动时
它们不是 30 份不同 Gumbel 问题；差异来自 CIM Sampling。

### 20.12 3000 个原始候选最后只输出一个吗？

是。每 block 的 100 行先压成 1 个整数能量 winner，30 个 block 得到 30 张棋盘，再由原始
浮点 CRAM 能量选择 1 张输出。

### 20.13 “用学得的浮点 CRAM 能量”是什么意思？

就是直接代回训练 checkpoint 的 `K/B`：

\[
E_\theta(x)=\sum_iB_i(x_i)+\sum_{i<j}K_{ij}(x_i,x_j).
\]

它不加 one-hot penalty、不用整数矩阵，也不调用 Sudoku 规则；候选已经解码成 categorical
棋盘，直接算训练模型定义的原始能量。

### 20.14 100 个任务均成功是 100 道题都做对吗？

不是。概率实验只有一张题。100 成功表示 100 个远程任务均成功返回并通过 shape/hash/
one-hot 审计，每个任务贡献 30 个独立扰动 winner。

### 20.15 `unary_scale/pairwise_scale` 是温度吗？

不是。它们控制显式 factor-Gumbel reward 的尺度；代码再乘训练 `temperature`。CIM Sampling
接口本身没有被证明实现目标温度的精确 Boltzmann 分布。

### 20.16 当前方法能直接解 9×9 吗？

当前实现固定为 4×4。9×9 one-hot 需要 `81×9=729` 个逻辑自旋，加参考自旋为 730；完整
全连接 pair 参数和编译成本也大幅增加。虽然 1000-spin 容量理论上能放一个完整 730-spin
block，但训练负相接受率、量化动态范围、采样预算、条件化和统计校准都需要重新设计，不能
把当前脚本简单改一个常量就视为完成 9×9 方案。

---

## 21. 当前结果和方法边界

### 21.1 已经证明的

- categorical → QUBO → Ising → 参考自旋的离线能量映射在浮点误差内一致；
- 正式模型从全零 `K/B/Adam` 开始，20 步负相全部来自真实 CIM；
- 所有 one-hot 合法返回行连同重复频率进入负相，未做软件修正或 Sudoku 过滤；
- 4×4 固定 test 的零扰动、energy-only 条件推理达到 15/16；
- 非零扰动 winner 链路已用 3,000 个独立扰动实际运行，并与精确条件分布比较。

### 21.2 还没有证明的

- `all_returned` 的行频率等于精确 `T=1` Boltzmann 分布；
- factor-Gumbel perturb-and-MAP 是精确概率采样；
- 每个 CIM 返回行或同任务 block 统计独立；
- 20 步已经优化收敛；
- 当前扰动 scale 已完成概率校准；
- 15/16 可以外推到 9×9；
- blockwise winner 是全状态空间的证明性 global MAP。

### 21.3 当前最合理的后续工作

1. 用 validation 而非已查看的 test 扫描 Gumbel scale，使 unary/pair 边缘矩和平均能量接近
   精确条件分布；
2. 比较“按合法行池化”和“每个扰动 block 等权”的负相估计；
3. 增加独立硬件轨迹，给学习率、penalty 和推理成功率置信区间；
4. 用新 validation 决定是否训练到 30/40 steps，再冻结一次新的未触碰 test；
5. 在扩展 9×9 前，先研究稀疏 pair、clue 条件化后的 spin 数和 one-hot 约束实现。

---

## 22. 阅读代码的推荐顺序

如果按“数据准备 → 网络结构 → 损失 → 硬件 → 推理”的深度学习习惯阅读，建议顺序是：

1. [`src/cram4x4_cim/sudoku.py`](src/cram4x4_cim/sudoku.py)：看数据是什么；
2. [`src/cram4x4_cim/energy.py`](src/cram4x4_cim/energy.py)：看 `K/B` 和能量；
3. [`src/cram4x4_cim/training.py`](src/cram4x4_cim/training.py)：看正负相梯度和 Adam；
4. [`src/cram4x4_cim/encoding.py`](src/cram4x4_cim/encoding.py)：看硬件表示变换；
5. [`src/cram4x4_cim/kaiwu_backend.py`](src/cram4x4_cim/kaiwu_backend.py)：看扰动、打包和真机返回；
6. [`src/cram4x4_cim/inference.py`](src/cram4x4_cim/inference.py)：看 clues 怎样条件化；
7. [`scripts/run_real_cim_from_scratch.py`](scripts/run_real_cim_from_scratch.py)：看正式训练如何组装；
8. [`scripts/run_pure_cim_inference.py`](scripts/run_pure_cim_inference.py)：看严格推理和审计；
9. [`PURE_CIM_ALL_ROWS_EXPERIMENT_REPORT.md`](PURE_CIM_ALL_ROWS_EXPERIMENT_REPORT.md)：看真实实验结果与证据。

最简洁的心智模型是：

\[
\boxed{
\text{完整终盘学习 }K,B
\;\longrightarrow\;
\text{clues 精确条件化}
\;\longrightarrow\;
\text{QUBO/Ising/CIM 求低能候选}
\;\longrightarrow\;
\text{原始 CRAM 能量选最终棋盘}
}
\]
