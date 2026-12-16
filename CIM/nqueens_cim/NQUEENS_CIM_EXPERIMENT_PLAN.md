# N 皇后：真实 CIM 训练与推理方案（成功版本）

## 1. 文档状态

本文记录当前仓库已经完成并验证成功的 N=8 真实 CIM 方案。它同时是方法说明、
复现实验入口和结果索引，不再把早期失败实验写成当前主流程。

截至 2026-12-15，当前结论如下：

- 模型是没有隐藏层、没有人工 N 皇后 penalty 的全可见二值能量模型；
- 正相数据是全部 92 个有标号八皇后合法终局；
- 负相使用 1000-spin 真实 CIM 的 `all_returned` 原始频率统计；
- 相同状态的重复返回被保留，不执行逐扰动去重；
- 先训练 60 轮，再从完整 checkpoint 续训至 80 轮；
- 80 轮模型通过 118,969 个无冲突部分棋盘的精确基数探针；
- 空棋盘零线索真实 CIM 推理得到 101/104 个合法候选；
- 固定两个线索时得到 104/104 个合法候选；
- 固定 0～7 个线索的嵌套和非嵌套两组实验均为 8/8 成功；
- 所有推理均没有 Gibbs 后处理、局部搜索修复或合法性 oracle 选解。

当前最终权重位于：

```text
outputs/n8-rawfreq-p50-r2000-x80-1000-real-20261215/model.pt
```

## 2. 实验目标与成功标准

实验目标是只从合法终局学习八皇后的能量结构，使合法终局的能量低于空棋盘、
少皇后无冲突棋盘以及典型冲突棋盘，而不是预先写入如下规则 penalty：

$$
\left(\sum_i x_i-8\right)^2.
$$

训练是否成功不能只看伪似然或正负相平均能量，至少必须满足：

1. 合法八皇后最低能量低于空棋盘；
2. 合法八皇后最低能量低于所有 0～7 皇后的无冲突部分棋盘；
3. 零扰动真实 CIM 能返回合法终局；
4. 加入线索后，所有线索保持不变且自由位置被补全；
5. 规则只用于报告，不参与负相筛选或最终候选选择。

## 3. 数据与模型

### 3.1 正相数据

N=8 不需要外部数据集。代码通过回溯精确枚举全部 92 个有标号合法终局：

```text
data/nqueens_n8_all.npz
```

训练正相对 92 个终局等权平均。这里没有传统的 train/test 划分，因为目标不是
监督预测某一个标签，而是学习合法棋盘的整体能量分布。

### 3.2 二值状态

每个棋盘格使用一个二值变量：

$$
x_{r,c}\in\{0,1\},
\qquad
V=8\times8=64.
$$

其中 1 表示该格放置皇后，0 表示不放置皇后。完整状态空间大小为：

$$
2^{64}.
$$

### 3.3 可学习能量

模型是 dense visible Boltzmann machine：

$$
E_\theta(x)
=
\sum_{i=0}^{63}B_i x_i
+
\sum_{0\le i<j<64}K_{ij}x_i x_j.
$$

参数量为：

| 参数 | 数量 | 含义 |
|---|---:|---|
| $B_i$ | 64 | 每个格子激活时的一元能量 |
| $K_{ij}$ | $\binom{64}{2}=2016$ | 任意两个不同格子的二元耦合 |
| 总参数 | 2080 | 全部从精确零初始化 |

代码只保存 $K$ 的严格上三角 2016 个元素。还原为矩阵后，它是对角线为 0 的
对称 $64\times64$ 矩阵。

## 4. 正相、负相与参数更新

### 4.1 正相矩

对全部合法终局计算：

$$
\mu_i^+
=
\mathbb E_{p_{\rm data}}[x_i],
$$

$$
\mu_{ij}^+
=
\mathbb E_{p_{\rm data}}[x_i x_j].
$$

### 4.2 成功方案的真实 CIM 负相

每轮生成 50 个相互独立的因子级 Gumbel 扰动 Hamiltonian。每个扰动 block
请求返回 2000 行。成功方案不再只保留每个 block 的 winner，也不做去重，而是：

1. 对每一行检查 4 个参考自旋是否对齐；
2. 只拒绝无法完成参考规范解码的行；
3. 保留所有可解码的 64-bit 棋盘；
4. 保留相同棋盘的重复次数；
5. 所有保留行按原始出现频率进入负相矩统计。

若一轮保留了 $N_-$ 行，则：

$$
\mu_i^-
=
\frac{1}{N_-}\sum_{n=1}^{N_-}x_i^{(n)},
$$

$$
\mu_{ij}^-
=
\frac{1}{N_-}\sum_{n=1}^{N_-}x_i^{(n)}x_j^{(n)}.
$$

名义返回行数为：

$$
50\times2000=100,000\text{ 行/轮}.
$$

SDK 偶尔返回 2001 行；程序保留实际返回且参考自旋对齐的全部行，因此实际行数
可能略高于名义值。

### 4.3 为什么必须保留原始频率

真实 CIM 在同一个扰动矩阵下重复返回状态 A，本身就是硬件经验分布认为 A
概率较高的证据。成功方案使用：

```text
A A A A A A A A B B
```

对应：

$$
\widehat p(A)=0.8,
\qquad
\widehat p(B)=0.2.
$$

早期逐扰动去重会把它改成 $0.5/0.5$，破坏真实频率并导致正样本能量持续升高。
因此当前正式方案固定为：

```text
candidate_policy = all_returned
duplicates_preserved = true
```

### 4.4 梯度与优化器

在温度 $T=1$ 时：

$$
\nabla_{B_i}\mathcal L
=
\mu_i^+-\mu_i^-,
$$

$$
\nabla_{K_{ij}}\mathcal L
=
\mu_{ij}^+-\mu_{ij}^-.
$$

代码将上述值写入参数梯度并执行 Adam 梯度下降。负相中过度出现的特征会获得
更高的正能量代价，正相中过度出现的特征会被降低能量。

## 5. 从 $K,B$ 到 CIM 矩阵

### 5.1 Binary 到 Ising

令：

$$
x_i=\frac{1+s_i}{2},
\qquad s_i\in\{-1,+1\}.
$$

二值能量可精确写成：

$$
E_I(s)
=
c-b^\top s-\frac12s^\top Ws.
$$

其中 Ising 场 $b_i$ 同时包含原始 $B_i$ 与 $K$ 展开产生的线性贡献：

$$
b_i
=
-\left(
\frac{B_i}{2}
+
\frac14\sum_{j\ne i}K_{ij}
\right).
$$

### 5.2 参考自旋编码偏置

CIM 接收零对角、对称的耦合矩阵，不能直接把线性场放在矩阵对角线上。因此使用
$R=4$ 个同步参考自旋承载 $b$。单个零线索 N=8 block 的结构为：

$$
M
=
\begin{bmatrix}
M_K & M_b\\
M_b^\top & M_{\rm ref}
\end{bmatrix},
$$

其中：

| 区域 | 尺寸 | 内容 |
|---|---:|---|
| $M_K$ | $64\times64$ | $K$ 转换后的 Ising 二元耦合 |
| $M_b$ | $64\times4$ | $B$ 与 $K$ 线性贡献形成的 Ising 场 |
| $M_b^\top$ | $4\times64$ | 对称区域 |
| $M_{\rm ref}$ | $4\times4$ | 参考自旋同步耦合 |

每个逻辑自旋到每个参考自旋的矩阵元素为：

$$
M_{i,r_k}=\frac{b_i}{2R}=\frac{b_i}{8}.
$$

当 4 个参考自旋同步时，矩阵能量恢复原始线性场。单题总自旋数为：

$$
64+4=68.
$$

### 5.3 线索条件化

若格子 $c$ 固定为皇后，即 $x_c=1$，则与自由变量 $x_i$ 的二元项变为：

$$
K_{ic}x_i x_c=K_{ic}x_i.
$$

因此固定线索被精确吸收到新的偏置：

$$
B_i'
=
B_i+
\sum_{c\in C}K_{ic}.
$$

固定变量之间的项只进入常数 offset。固定 $k$ 个线索后，自由逻辑变量数为
$64-k$，单个 CIM block 的尺寸为：

$$
(68-k)\times(68-k).
$$

这不是把线索当作额外 penalty，而是对原始学得能量做精确变量消元。

### 5.4 零点保持 int8 量化

浮点 CIM 矩阵使用一个正尺度映射到有符号 int8：

$$
M_{\rm int}=\operatorname{round}(S M_{\rm float}),
$$

$$
S=\min(128,S_{\rm safe}).
$$

量化满足：

- 浮点精确零仍为整数零；
- 不 clipping，不 saturation；
- 超界时降低统一尺度，而不是逐元素裁剪；
- 记录 learned-$K$ 存活率、非零变零率和重建误差。

训练一轮内 50 个扰动 block 共享同一个安全尺度。条件推理的不同 block 可分别
计算安全尺度，再组成块对角大矩阵。

## 6. 1000-spin 打包与真实任务预算

### 6.1 训练打包

零线索训练 block 为 68 spins。一个 1000-spin 任务最多容纳：

$$
\left\lfloor\frac{1000}{68}\right\rfloor=14
$$

个 block。每轮 50 个扰动拆为：

$$
14+14+14+8=50,
$$

即每轮 4 个真实 CIM 任务。

### 6.2 条件推理打包

固定 $k=0,1,\ldots,7$ 个线索时，八个 block 的尺寸依次为：

$$
68,67,66,65,64,63,62,61.
$$

它们可以一次性打包为：

$$
68+67+66+65+64+63+62+61=516
$$

spins，所以一次 1000-spin 真实任务能够并行求解 8 个不同条件问题。打包矩阵为
块对角结构，各问题之间的交叉耦合严格为零。

## 7. 成功训练的冻结配置

| 配置 | 数值 |
|---|---:|
| 棋盘规模 | N=8，64 bits |
| 正相样本 | 全部 92 个合法终局 |
| 总训练轮数 | 80 |
| 第一阶段 | 从零训练 60 轮 |
| 第二阶段 | 从第 60 轮 checkpoint 续训至 80 轮 |
| 每轮独立扰动 | 50 |
| 每个扰动请求返回 | 2000 行 |
| 候选策略 | `all_returned` |
| 重复状态 | 保留原始次数 |
| CIM task mode | sampling |
| unary Gumbel scale | 0.2 |
| pairwise Gumbel scale | 1.2 |
| 温度 | 1.0 |
| reference spins | 4 |
| synchronization penalty | 1.984375 |
| quantization ceiling | 128 |
| 学习率 | 0.03 |
| 优化器 | Adam |
| L2 | 0 |
| gradient clip | 5 |
| parameter clip | $[-4,4]$ |
| seed | 20261214 |
| W&B project | `CIM-NP` |

任务预算：

- 前 60 轮：$60\times4=240$ 个真实 CIM 任务；
- 后 20 轮：$20\times4=80$ 个真实 CIM 任务；
- 合计：320 个真实 CIM 训练任务。

80 轮历史累计记录到 8,000,134 个 block-row，其中 7,771,446 行参考自旋对齐，
228,688 行因参考自旋不一致而不可解码。拒绝与 N 皇后合法性无关。

## 8. 训练成功结果

### 8.1 最终训练指标

| 指标 | 第 80 轮结果 |
|---|---:|
| 正相伪似然 NLL | 0.0833668 |
| 正样本平均能量 | -1.1008753 |
| 更新前负样本平均能量 | 3.9443454 |
| 负样本平均皇后数 | 7.3258599 |
| 负样本平均攻击对 | 3.6507093 |
| unary moment MAE | 0.0321546 |
| pair moment MAE | 0.0094756 |
| $\lVert K\rVert_2$ | 34.5201191 |
| $\lVert B\rVert_2$ | 3.5646986 |
| learned-$K$ 量化存活率 | 0.9548611 |
| 末轮对齐负样本 | 99,954 |
| 末轮唯一负状态 | 986 |
| 末轮 inverse-Simpson | 99.8906 |

空棋盘能量固定为：

$$
E_\theta(\mathbf 0)=0.
$$

第 80 轮合法终局最低能量为：

$$
E_{\min,q8}=-4.1542598<0.
$$

### 8.2 精确无冲突部分棋盘探针

程序精确枚举了全部 118,969 个无行、列、对角线冲突的部分棋盘，并分别计算
0～8 个皇后下的最低能量：

| 皇后数 | 最低能量 |
|---:|---:|
| 0 | 0.0000000 |
| 1 | 0.0377136 |
| 2 | -0.6217744 |
| 3 | -1.5948193 |
| 4 | -2.4941571 |
| 5 | -3.2717174 |
| 6 | -3.6771389 |
| 7 | -3.9065274 |
| 8 | -4.1542598 |

因此：

$$
E_{\min,q8}-\min_{0\le q\le7}E_{\min,q}
=
-0.2477324<0.
$$

这证明在全部无冲突部分棋盘中，合法 8 皇后终局已经严格低于所有 0～7 皇后
状态。它不是对 $2^{64}$ 完整空间的穷举，因此还需要真实 CIM 推理作为最终验证。

## 9. 成功推理方案与结果

### 9.1 零线索、零扰动真实 CIM 推理

正式推理关闭所有训练扰动：

$$
\texttt{unary\_scale}=0,
\qquad
\texttt{pairwise\_scale}=0.
$$

同一个 $68\times68$ 整数 Hamiltonian 复制为 104 个 replica。每任务最多放
14 个 replica，因此使用 8 个真实 CIM 任务。每个任务请求 2000 行；每个 block
按提交的整数能量选择首个最低行，再将 104 个候选按原始浮点模型能量选择首个
最低者。N 皇后规则不参与选择。

结果为：

| 指标 | 结果 |
|---|---:|
| replicas / 候选数 | 104 |
| 唯一候选 | 3 |
| 合法候选 | 101/104 |
| 合法率 | 97.1154% |
| 覆盖有标号合法模式 | 2/92 |
| 最终候选能量 | -4.1542598 |
| 最终候选冲突数 | 0 |

输出目录：

```text
outputs/n8-rawfreq-x80-zero104-r2000-1000-real-20261215/
```

### 9.2 固定两个线索

固定一基坐标 $(1,5)$ 与 $(2,3)$，即零基 flat indices 4 和 10。精确消元后：

$$
64-2+4=66\text{ spins/block}.
$$

1000-spin 任务每次可容纳 15 个 block，104 个 replica 共需 7 个真实任务。

结果为：

| 指标 | 结果 |
|---|---:|
| 候选数 | 104 |
| 合法候选 | 104/104 |
| 唯一候选 | 1 |
| 保留全部线索 | 是 |
| 最终能量 | -4.1542598 |

输出目录：

```text
outputs/n8-x80-two-clue-zero104-r2000-1000-real-20261215/
```

### 9.3 固定 0～7 个嵌套线索

从同一合法终局逐步增加线索，八个条件 block 一次打包为 516 spins，只提交一个
真实 CIM 任务并请求 2000 行。每个 block 独立按自身整数能量选择首个最低行。

结果为：

```text
8/8 合法；8/8 保留全部线索。
```

输出目录：

```text
outputs/n8-clues0to7-packed-1000-real-20261215/
```

### 9.4 固定 0～7 个非嵌套线索

为排除“后一题只是包含前一题全部线索”的影响，又执行了独立的非嵌套实验。
线索使用同一合法终局中的皇后，但相邻组都不是包含关系：

| 线索数 | 固定 flat indices |
|---:|---|
| 0 | `[]` |
| 1 | `[4]` |
| 2 | `[16, 41]` |
| 3 | `[4, 39, 62]` |
| 4 | `[10, 16, 41, 51]` |
| 5 | `[4, 16, 29, 51, 62]` |
| 6 | `[10, 16, 29, 39, 41, 62]` |
| 7 | `[4, 16, 29, 39, 41, 51, 62]` |

这些问题同样组成一个 $516\times516$ 块对角矩阵，并在第二次独立真实 CIM
任务中一起求解。结果仍为：

```text
8/8 合法；8/8 保留全部线索。
```

输出目录：

```text
outputs/n8-clues0to7-nonnested-packed-1000-real-20261215/
```

### 9.5 推理边界

以上结果证明当前模型和编译流程能够处理这两组 0～7 线索实例，但不能据此声称
“所有任意线索组合的准确率为 100%”。若要估计泛化准确率，应从 92 个合法终局
随机生成更多不同线索子集，冻结采样规则后批量统计。

### 9.6 本地 Gibbs 推理基线

仓库还保留了一个独立的 60 轮本地 Gibbs 训练模型：

```text
outputs/n8-gibbs-pcd15-r2000-x60-local-20261214/model.pt
```

它不是当前 80 轮真实 CIM 权重，而是用于研究浮点 Boltzmann 采样与退火搜索的
对照模型。对任意格子 $i$，固定其他 63 个格子时定义：

$$
\Delta_i(x_{-i})
=
E(x_i=1,x_{-i})-E(x_i=0,x_{-i})
=
B_i+\sum_{j\ne i}K_{ij}x_j.
$$

单点 Gibbs 条件概率为：

$$
P(x_i=1\mid x_{-i})
=
\frac{1}{1+\exp(\Delta_i/T)}
=
\operatorname{sigmoid}\left(-\frac{\Delta_i}{T}\right).
$$

一次 sweep 的定义是：每条链独立随机打乱全部 64 个格子，然后依次更新每个
格子一次。后更新的格子使用该 sweep 中已经更新过的最新棋盘状态。因此 1 sweep
等于每条链执行 64 次单格条件采样，不是把 64 个格子并行同步更新。

#### 9.6.1 固定温度 Gibbs 分布推理

固定温度实验用于评价模型在 $T=1$ 下的经验 Boltzmann 分布，而不是专门寻找
MAP 解。冻结配置为：

| 配置 | 数值 |
|---|---:|
| 独立链 | 104 |
| 初始状态 | 独立 Bernoulli(0.5) |
| 温度 | 1.0 |
| burn-in | 5000 sweeps |
| 每链保留状态 | 2000 |
| thinning | 每 5 sweeps 保存一次 |
| 总保留状态 | 208,000 |
| 合法性筛选 | 无 |
| CIM 任务 | 0 |

burn-in 后，每条链继续维护自己的当前 64-bit 状态；每运行 5 个完整 sweeps
保存一次，直到每链得到 2000 个状态。全部 208,000 个状态按出现次数统计，不
去重。为了给出一个确定棋盘，程序另外从全部保存状态中按原始浮点能量选择首个
最低者，但 N 皇后合法性不参与选择。

已完成结果：

| 指标 | 结果 |
|---|---:|
| 总状态数 | 208,000 |
| 合法状态 | 426 |
| 经验合法率 | 0.2048% |
| 空棋盘 | 0 |
| 最低样本能量 | -6.7059590 |
| 最低能量样本是否合法 | 是 |

结果目录：

```text
outputs/n8-gibbs-x60-local-t1-c104-r2000-20261214/
```

#### 9.6.2 退火 Gibbs 求解推理

退火实验用于寻找模型低能解，不能解释为 $T=1$ 分布样本。使用 104 条新的随机
初态链，温度序列为：

$$
1.0
\rightarrow0.8
\rightarrow0.6
\rightarrow0.4
\rightarrow0.25
\rightarrow0.15
\rightarrow0.10
\rightarrow0.05.
$$

每个温度运行 500 sweeps，因此每条链总计：

$$
8\times500=4000\text{ sweeps}.
$$

温度切换时继续使用该链的当前状态，不会从历史最低能量状态重新启动。与此同时，
每条链从开始到结束持续保存自己见过的最低能量棋盘。全部温度结束后，从 104 个
链历史最优状态中按浮点能量选择最低者。

已完成结果：

| 指标 | 结果 |
|---|---:|
| 链数 | 104 |
| 历史最低候选 | 104 |
| 合法候选 | 104/104 |
| 最终最低能量 | -6.7059590 |
| 合法性筛选或修复 | 无 |

结果目录：

```text
outputs/n8-gibbs-x60-local-anneal-c104-20261214/
```

固定温度和退火推理回答的问题不同：

| 推理方式 | 回答的问题 |
|---|---|
| 固定温度 $T=1$ | 模型分布为合法棋盘分配了多少经验概率质量 |
| 退火 Gibbs | 随机搜索能否到达模型的合法低能区域 |

## 10. 推理 GIF 与可视化证据

### 10.1 Gibbs 与 CIM 状态更新方式对比

空棋盘和两个线索版本都使用同一个 80 轮真实 CIM 训练模型。这里的 Gibbs 只是
为了可视化状态更新过程，与 9.6 节的 104 链正式基线不是同一实验：

- 左侧是真实单链、随机扫描、单点退火 Gibbs 轨迹；
- 右侧是真实 CIM 已返回结果的离线重放；
- CIM API 不公开内部连续动力学，因此右侧只显示一次输入到终局的状态跳变；
- 对比的是状态更新方式，不是同步墙钟速度。

```text
outputs/n8-inference-gifs-20261215/
  n8-empty-board-gibbs-vs-real-cim.gif
  n8-two-clue-board-gibbs-vs-real-cim.gif
```

其中空棋盘 Gibbs 用 112 sweeps、7168 次单格更新首次到达合法终局；两个线索
版本用 144 sweeps、8928 次单格更新首次到达合法终局。右侧 CIM 都只显示一个
可见状态跳变。GIF 左侧使用单链、seed 0、从输入棋盘开始的退火轨迹，温度按
单格更新次数从 1.2 几何下降到 0.03，并在每个完整 sweep 后检查是否首次到达
合法终局。该提前停止仅用于结束动画，不属于 9.6.2 节的正式退火评估协议。

### 10.2 0～7 线索 2×4 GIF

```text
outputs/n8-inference-gifs-20261215/
  n8-clues-0-to-7-real-cim.gif
  n8-clues-0-to-7-nonnested-real-cim.gif
```

黄色皇后表示固定线索，绿色皇后表示 CIM 补全。两张 GIF 都来自真实 CIM
结果文件，不是把已知答案直接绘制成推理结果。

## 11. 为什么当前方案成功

### 11.1 早期 winner-only 方案的问题

早期 20 轮方案每个扰动只保留一个 MAP winner，总计每轮只有 104 个负样本。
它没有稳定覆盖空棋盘和少皇后状态，最终学得：

$$
E(\mathbf 0)=0
<
\min_{x\in\mathcal S_8}E(x),
$$

所以零扰动推理稳定返回空棋盘。这说明“训练负相中的 winner 看起来接近 8 个
皇后”并不等于整个低能区域已经正确。

### 11.2 逐扰动去重的问题

逐扰动去重把高频状态和低频状态都改成该 block 支持集上的均匀权重，实际改变了
硬件经验分布。该实验中正样本平均能量持续升高，训练方向与本地 Gibbs 基线明显
不一致，因此被停止，不作为最终模型。

### 11.3 原始频率方案的关键变化

当前方案同时做到：

1. 每轮使用约 100,000 个原始返回行，而不是 104 个 winner；
2. 重复次数直接决定经验概率质量；
3. 空棋盘和不同皇后数量状态能够实际进入负相梯度；
4. 训练到 80 轮，并逐轮监控各皇后数量的精确最低能量；
5. 直到 $q8$ 严格低于所有 $q0$～$q7$ 才认定能量排序成功；
6. 最终再用零扰动真实 CIM 验证，而不是只看训练曲线。

## 12. 代码架构

| 文件 | 职责 |
|---|---|
| `src/nqueens_cim/problem.py` | 枚举合法终局、冲突统计和合法性报告 |
| `src/nqueens_cim/energy.py` | `BinaryBM`、`BinaryEnergy`、$K/B$ 与充分统计量 |
| `src/nqueens_cim/encoding.py` | binary→Ising→多参考自旋编码 |
| `src/nqueens_cim/sampling.py` | 扰动、零点保持量化、打包、真实 CIM 返回解码 |
| `src/nqueens_cim/training.py` | 正负相矩匹配、Adam、checkpoint 与指标 |
| `src/nqueens_cim/cardinality_probe.py` | 精确枚举 118,969 个无冲突部分棋盘 |
| `src/nqueens_cim/inference.py` | 零扰动正式推理契约与候选选择 |
| `src/nqueens_cim/gibbs_sampling.py` | 随机扫描单点 Gibbs kernel 与 persistent chains |
| `src/nqueens_cim/local_gibbs_inference.py` | 固定温度和退火 Gibbs 推理 |
| `scripts/run_real_cim_training.py` | 通用真实 CIM 训练入口 |
| `scripts/continue_rawfreq_to_80.py` | 60→80 轮精确续训 |
| `scripts/run_rawfreq80_cim_inference.py` | 80 轮模型零线索正式推理 |
| `scripts/run_two_clue_cim_inference.py` | 固定两个线索的条件推理 |
| `scripts/run_clue_sweep_cim_inference.py` | 0～7 嵌套线索打包推理 |
| `scripts/run_nonnested_clue_sweep_cim_inference.py` | 0～7 非嵌套线索打包推理 |
| `scripts/run_local_gibbs_inference.py` | 本地 Gibbs 推理通用 CLI |
| `scripts/run_n8_local_gibbs_x60_inference.sh` | 60 轮 Gibbs 模型正式推理命令 |
| `scripts/render_nqueens_inference_gifs.py` | Gibbs 与 CIM 对比 GIF |
| `scripts/render_clue_sweep_cim_gif.py` | 嵌套线索 2×4 GIF |
| `scripts/render_nonnested_clue_sweep_cim_gif.py` | 非嵌套线索 2×4 GIF |

## 13. 复现命令

所有命令都从项目目录执行：

```bash
cd /home/aaa/EBM/NP/CIM/nqueens_cim
```

### 13.1 从零训练 60 轮

先生成不提交任务的预检：

```bash
bash scripts/run_n8_1000_rawfreq_50x2000_x60.sh preflight
```

确认计划后正式训练：

```bash
bash scripts/run_n8_1000_rawfreq_50x2000_x60.sh train-run
```

训练输出：

```text
outputs/n8-rawfreq-p50-r2000-x60-1000-real-20261214/
```

脚本保存每个任务的整数输入矩阵、原始 spins、逐 block 统计和远程任务证据。
网络中断后重新执行同一 `train-run` 命令，会复用完整证据并从最近 checkpoint
继续。

### 13.2 从 60 轮续训至 80 轮

```bash
bash scripts/run_n8_rawfreq_x80_continuation.sh preflight
bash scripts/run_n8_rawfreq_x80_continuation.sh train-run
```

最终输出：

```text
outputs/n8-rawfreq-p50-r2000-x80-1000-real-20261215/
```

### 13.3 零线索真实 CIM 推理

```bash
bash scripts/run_n8_rawfreq_x80_1000_inference.sh preflight
bash scripts/run_n8_rawfreq_x80_1000_inference.sh inference-run
```

### 13.4 两个线索真实 CIM 推理

```bash
bash scripts/run_n8_x80_two_clue_inference.sh preflight
bash scripts/run_n8_x80_two_clue_inference.sh inference-run
```

### 13.5 0～7 个嵌套线索

```bash
bash scripts/run_n8_clue_sweep_1000.sh preflight
bash scripts/run_n8_clue_sweep_1000.sh inference-run
```

### 13.6 0～7 个非嵌套线索

```bash
bash scripts/run_n8_nonnested_clue_sweep_1000.sh preflight
bash scripts/run_n8_nonnested_clue_sweep_1000.sh inference-run
```

### 13.7 本地 Gibbs 固定温度和退火推理

固定温度 $T=1$ 分布推理：

```bash
bash scripts/run_n8_local_gibbs_x60_inference.sh distribution-run
```

退火 Gibbs 求解推理：

```bash
bash scripts/run_n8_local_gibbs_x60_inference.sh anneal-run
```

两项实验都只使用本地 CPU 浮点计算，不读取 Kaiwu 凭据，也不消耗真实 CIM
任务。若结果目录已经完整存在，脚本会读取并输出已有结果，不会重复运行。

### 13.8 重新渲染 GIF

```bash
export PYTHONPATH=.:src:../cram4x4_cim/src:../cram9x9_cim/src

/home/aaa/EBM/BM/.venv-kaiwu/bin/python \
  scripts/render_nqueens_inference_gifs.py

/home/aaa/EBM/BM/.venv-kaiwu/bin/python \
  scripts/render_clue_sweep_cim_gif.py

/home/aaa/EBM/BM/.venv-kaiwu/bin/python \
  scripts/render_nonnested_clue_sweep_cim_gif.py
```

## 14. 最终模型与产物索引

### 14.1 权重

```text
outputs/n8-rawfreq-p50-r2000-x80-1000-real-20261215/model.pt
```

checkpoint 中直接保存：

```python
checkpoint["K"]  # shape: (2016,)
checkpoint["B"]  # shape: (64,)
checkpoint["step"]  # 79，表示已完成 80 轮
checkpoint["history"]  # 80 轮完整指标
```

加载方式：

```python
from nqueens_cim.inference import load_trained_model

model, metadata = load_trained_model(
    "outputs/n8-rawfreq-p50-r2000-x80-1000-real-20261215/model.pt"
)
```

### 14.2 主要证据目录

```text
outputs/n8-rawfreq-p50-r2000-x60-1000-real-20261214/
outputs/n8-rawfreq-p50-r2000-x80-1000-real-20261215/
outputs/n8-rawfreq-x80-zero104-r2000-1000-real-20261215/
outputs/n8-x80-two-clue-zero104-r2000-1000-real-20261215/
outputs/n8-clues0to7-packed-1000-real-20261215/
outputs/n8-clues0to7-nonnested-packed-1000-real-20261215/
outputs/n8-gibbs-pcd15-r2000-x60-local-20261214/
outputs/n8-gibbs-x60-local-t1-c104-r2000-20261214/
outputs/n8-gibbs-x60-local-anneal-c104-20261214/
outputs/n8-inference-gifs-20261215/
```

## 15. 历史实验的定位

以下实验仍保留在仓库中作为方法演进证据，但不再代表当前推荐方案：

| 实验 | 结果 | 保留的教训 |
|---|---|---|
| 20 轮、104 个扰动 winner/轮 | 零扰动推理全部为空棋盘 | winner 数太少且存在覆盖盲区 |
| 15×2000×20 `all_returned` | 尚不足以完成正确能量排序 | 训练轮数仍不足 |
| 50×2000×60 逐扰动去重 | 正相能量方向异常，提前停止 | 不能抹掉硬件重复频率 |
| 本地 Gibbs 60 轮 | 可作为浮点采样基线 | 证明模型表达能力本身可行 |
| 50×2000×60 原始频率 | 已接近成功并能合法推理 | 继续训练仍能扩大基数间隔 |
| 50×2000×80 原始频率 | 当前正式成功模型 | 作为全部推理与 GIF 的权重来源 |

当前主结论不是“CIM 天然保证 N 皇后合法”，而是：在不加入显式规则 penalty
的前提下，使用真实 CIM 原始返回频率做足够轮数的负相训练，可以学到使合法
八皇后终局成为低能解的 $K,B$；同一模型经过精确条件化后，也能在真实 CIM 上
完成已验证的 0～7 线索实例。
