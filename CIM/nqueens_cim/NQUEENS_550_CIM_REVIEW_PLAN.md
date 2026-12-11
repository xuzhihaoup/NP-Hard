# N 皇后 1000-bit CIM 能量模型训练方案（含 550-bit 校准历史）

## 0. 本次评审要决定什么

本方案研究一个明确问题：

> 能否只给模型合法 N 皇后终局，不显式写入行、列、对角线规则，让一个全可见
> 二值能量模型通过真实 CIM 负相采样学出 N 皇后的组合约束，并在零扰动推理时
> 一次性生成合法终局？

建议采用两级验证：

1. N=4：完整枚举 65,536 个状态，精确验证概率、梯度、编码和采样偏差；
2. N=8：使用全部 92 个合法终局训练，在 1000-bit CIM 上验证真实负相与生成能力。

### 正式训练轮数与任务总量

N=8 正式训练确定运行 **20 轮**。这里“一轮”表示完成一次完整的正相/负相统计，
随后执行一次 Adam 参数更新：

| 每轮内容 | 数量 |
|---|---:|
| 正相合法终局 | 全部 92 个 |
| 独立 Gumbel 扰动 | 104 个 |
| 每个扰动保留的 MAP winner | 1 个 |
| 负相样本 | 104 个 |
| 1000-bit 真机任务 | 8 个 |
| Adam 参数更新 | 1 次 |

因此完整训练为：

$$
20\times8=160.
$$

即 20 轮乘以每轮 8 个任务，共 160 个真实 CIM 训练任务，并总共执行
20 次参数更新。每轮结束后保存一个完整 checkpoint。

正式训练前需要评审确认第 14 节中的 9 项配置。评审完成前不继续提交真机任务。

---

## 1. 为什么 N 皇后适合验证这条路线

数独的每个格子有 9 个候选值，需要 9-way one-hot 展开。N 皇后的每个格子只有
两个状态。每个 bit 满足：

$$
x_{r,c}\in\{0,1\}.
$$

其中：

- $x_{r,c}=1$：该格放置皇后；
- $x_{r,c}=0$：该格为空。

因此 N×N 棋盘只需要 N² 个逻辑 bit。模型和 CIM 之间不存在类别 one-hot 解码，
实验可以集中检验三件事：

- 真实 CIM Perturb-and-MAP 能否提供有效的负相方向；
- pairwise energy 能否从数据中学出攻击关系与全局皇后数量；
- 零点保持 int8 量化是否保留学得的耦合结构。

N=8 同时具有足够清晰的组合结构和可控的模型规模：

$$
V=64,\qquad
|B|=64,\qquad
|K|=\binom{64}{2}=2016,
$$

总参数量为 2080。

---

## 2. 数据：直接生成，不依赖第三方数据集

### 2.1 正样本生成

标准 N 皇后不需要下载数据集。使用确定性回溯枚举全部带坐标合法终局：

| N | 合法终局数 |
|---:|---:|
| 4 | 2 |
| 5 | 10 |
| 6 | 4 |
| 7 | 40 |
| 8 | 92 |

每个终局保存为长度 N² 的二值向量。生成器同时检查：

- 每行恰好一个皇后；
- 每列恰好一个皇后；
- 两组对角线均无冲突；
- 无重复棋盘。

### 2.2 N=8 的训练分布

N=8 使用全部 92 个带位置标号终局，并令它们等概率：

$$
p_{\mathrm{data}}(x)=\frac{1}{92},\qquad x\in\mathcal{S}_8.
$$

旋转与镜像后的棋盘保留为不同带坐标样本。按 D4 对称合并时，92 个终局对应
12 个 fundamental classes；主训练使用完整 92 个，确保每个棋盘位置的统计对称。

### 2.3 可精确计算的范围

N=8 的合法集合可以精确枚举，但完整模型状态空间仍为：

$$
2^{64}.
$$

因此：

- N=8 的正相矩、合法集合条件分布和 92-mode 覆盖可以精确计算；
- N=8 的完整配分函数不能直接枚举；
- 完整 Boltzmann 分布与精确梯度放在 N=4 上验证，因为
  $2^{16}=65,536$ 可完全枚举。

数据文件必须同时保存 manifest，绑定：

- N；
- 样本数量；
- 生成器 SHA-256；
- solutions 数组 SHA-256；
- NPZ 文件 SHA-256。

---

## 3. 学习模型

采用无隐藏层、全可见二值 Boltzmann energy：

$$
E_\theta(x)
=
\sum_i B_i x_i
+
\sum_{i<j}K_{ij}x_i x_j.
$$

其中：

- $B_i$ 控制某个位置放皇后的基础代价；
- $K_{ij}$ 控制两个位置同时放皇后的联合代价；
- 初始化时 $K=0,B=0$；
- 不加入手工行、列、对角线 penalty。

模型应该从数据中形成以下结构：

- 攻击位置对的 $K_{ij}$ 变为较高的联合能量代价；
- 非攻击位置对保留形成合法排列所需的相关性；
- unary 与 pairwise 项共同把皇后总数集中到 N。

N 皇后规则只用于：

1. 生成正样本；
2. 训练后计算合法率和冲突指标。

规则不得用于：

- 过滤负样本；
- 从 CIM 返回结果中挑选“更合法”的次优状态；
- Gibbs 修正；
- 局部搜索修复；
- 最终候选选择。

---

## 4. 训练目标与梯度

正相充分统计：

$$
\mu_i^+
=
\mathbb{E}_{p_{\mathrm{data}}}[x_i],
\qquad
\mu_{ij}^+
=
\mathbb{E}_{p_{\mathrm{data}}}[x_i x_j].
$$

若每轮有 M 个独立 CIM winner，负相统计为：

$$
\mu_i^-
=
\frac{1}{M}\sum_{m=1}^{M}x_i^{(m)},
\qquad
\mu_{ij}^-
=
\frac{1}{M}\sum_{m=1}^{M}x_i^{(m)}x_j^{(m)}.
$$

负对数似然的矩匹配梯度：

$$
\nabla_{B_i}\mathcal L
=
\mu_i^+-\mu_i^-,
\qquad
\nabla_{K_{ij}}\mathcal L
=
\mu_{ij}^+-\mu_{ij}^-.
$$

每个独立扰动只贡献一个等权 winner。CIM 返回的 1000 行是该扰动下寻找整数
MAP 的候选集合，不是 1000 个独立负相样本。

在 N=8 正式训练中，上述正相与负相统计每轮各计算一次，然后更新一次参数；
计划共执行 20 轮，即 20 次 Adam 更新。

---

## 5. Perturb-and-MAP 负相

### 5.1 Unary Gumbel

每个 bit 的 0/1 状态分别采样独立 Gumbel reward：

$$
\widetilde E^{(m)}(x)
=
E_\theta(x)
-
\sum_i g_i^{(m)}(x_i).
$$

每个 perturbation 使用独立随机数流和独立整数 Hamiltonian。

### 5.2 Pair-factor Gumbel

实现包含可选的 2×2 pair-factor Gumbel。先在 N=4 精确环境中比较：

- unary-only；
- unary + pair-factor；
- 不同扰动尺度。

选择标准是完整分布的 TV/JS，而不是单纯最低能量。
N=4 软件与真实 CIM 校准完成后，N=8 正式配置已启用
`pair-factor scale=1.2`。

### 5.3 每个 block 的 winner 规则

对每个独立扰动：

1. CIM Sampling 返回 1000 行；
2. 用实际提交的 int8 矩阵重新计算全部行的整数能量；
3. 找到绝对最低整数能量；
4. 若并列，保留返回顺序中的第一行；
5. 不用 N 皇后 oracle 替换 winner；
6. 不做任何后处理。

---

## 6. Binary → QUBO → Ising → CIM

二值能量写为：

$$
E(x)
=
B^\top x
+
\sum_{i<j}K_{ij}x_i x_j.
$$

使用：

$$
x_i=\frac{1+s_i}{2}.
$$

转换成 Ising：

$$
E(s)
=
c-h^\top s-\frac{1}{2}s^\top Ws.
$$

为承载 Ising 线性场，主配置使用 4 个同步参考自旋。每个逻辑场均匀分摊到
4 个 reference 上，reference 之间使用全连接铁磁同步项。只有所有 reference
一致时才解码；若某个整数 MAP winner 的 reference 不一致，则整轮在更新前
fail closed，不用更高能量候选替换。

---

## 7. 1000-bit 容量与打包

N=8 主配置包含 64 个逻辑自旋和 4 个参考自旋，因此每个 block 为：

$$
64+4=68.
$$

1000-bit 真机一次可放：

$$
\left\lfloor\frac{1000}{68}\right\rfloor=14
$$

个独立 block：

$$
14\times68=952.
$$

每轮 104 个扰动需要：

$$
104=7\times14+6,
\qquad
\left\lceil\frac{104}{14}\right\rceil=8.
$$

即前 7 个任务各放 14 个 block，最后一个任务放 6 个 block。104 沿用 N=4
分布校准与正式负相统计口径；切换到 1000-bit 只改变打包效率，不改变每个 block
的 Hamiltonian、winner 规则或负样本权重。

在 4-reference 编码下可扩展的最大单块规模：

$$
31^2+4=965\le1000,
\qquad
32^2+4=1028>1000.
$$

因此此硬件配置的单 block 上限为 N=31。

---

## 8. 零点保持 int8 量化

所有同一训练轮的扰动共享一个有效尺度：

$$
S_t
=
\min\left(
S_{\mathrm{ceiling}},
S_{\mathrm{safe},t}
\right).
$$

其中 $S_{\mathrm{safe},t}$ 是使该轮全部浮点矩阵舍入后都落在 [-128,127] 的最大
公共尺度。

量化必须满足：

- 浮点精确零映射为整数零；
- 不 clipping；
- 不 saturation；
- 不因极端 Gumbel 重抽；
- 同一轮全部 perturbation 共用同一尺度；
- 每轮记录 common scale、int8 最小/最大值、非零变零率；
- 分别记录 learned-K、unary 扰动、pairwise 扰动的量化存活率。

评审建议初值：

| 参数 | 建议值 |
|---|---:|
| scale ceiling | 128 |
| reference spins | 4 |
| synchronization penalty | 1.984375 |
| ceiling 下参考同步整数边 | 127 |

N=4 软件精确枚举和 4-task 真实 CIM 校准后，正式配置冻结为：

- scale ceiling：128；
- unary Gumbel scale：0.2；
- pair-factor Gumbel scale：1.2；
- reference spins：4。

---

## 9. 实验阶段与验收门槛

### 阶段 A：N=4 精确基线

远程任务：0。

职责：

- 枚举全部 65,536 个状态；
- 精确计算配分函数、NLL 和梯度；
- 验证 autograd/手工矩梯度；
- 验证 Binary、QUBO、Ising、reference-matrix 能量恒等；
- 建立扰动分布的精确比较基准。

验收门槛：

- 能量恒等最大误差不高于 1e-10；
- 精确梯度有限差分误差不高于 1e-5；
- 生成器解数为 2；
- exact 训练使合法解概率质量显著集中；
- 两个对称合法解的条件概率保持一致。

### 阶段 B：N=4 扰动校准

先软件、后最小真机预算。

比较维度：

- unary Gumbel scale；
- pair-factor Gumbel scale；
- scale ceiling；
- 返回行数；
- 单 reference 与 4 references。

核心指标：

- TV；
- JS；
- 合法状态概率质量；
- exact zero；
- learned coefficient 存活率；
- reference alignment。

该阶段输出 N=8 正式配置，不用经验拍定扰动参数。

### 阶段 C：已有 N=8 550-bit smoke（历史链路验证）

配置：

- 16 个独立扰动；
- 8 blocks/task；
- 2 个真实任务；
- 每任务返回 1000 行。

验收门槛：

- 2/2 任务完整返回；
- 16/16 perturbations 各有一个 winner；
- reference alignment 为 100%；
- exact-zero 泄漏为 0；
- 所有输入和返回均有 SHA-256；
- 缓存重放不重复提交；
- 负样本不经过合法性筛选。

smoke 的目标是验证端到端证据链，不要求零初始化模型直接产生合法 N=8 终局。
该历史 smoke 不作为 1000-bit 正式训练的性能结果；1000-bit 正式运行使用相同的
单 block 编码，仅将每任务打包数从 8 提升到 14。

### 阶段 D：N=8 正式训练

建议配置：

| 项目 | 建议值 |
|---|---:|
| 训练轮数 | 20 |
| 独立扰动/轮 | 104 |
| CIM 容量 | 1000 spins |
| blocks/task | 最多 14 |
| 真机任务/轮 | 8 |
| 总训练任务 | 160 |
| 返回行/task | 1000 |
| 负样本/轮 | 104 |
| optimizer | Adam |
| learning rate | 0.03 |
| temperature | 1.0 |
| unary Gumbel scale | 0.2 |
| pair-factor Gumbel scale | 1.2 |

每轮结束后原子保存：

- K/B；
- Adam state；
- NumPy RNG state；
- accepted step；
- history；
- remote task counter；
- 任务、矩阵和原始返回证据。

中断恢复必须用同一 RNG、同一矩阵哈希与同一 task name。完整缓存经重算验证后
复用；任何哈希不一致均 fail closed。

### 阶段 E：零扰动推理

建议先使用 104 个零扰动 replicas，对应 8 个 1000-bit 任务。候选处理：

1. 每个 block 保留整数 MAP；
2. 解码所有候选；
3. 用训练所得的原始浮点能量评价候选；
4. 选择浮点能量最低者；
5. N 皇后合法性只用于最终报告。

推理不得使用规则 oracle 选解。

---

## 10. 训练指标

### 10.1 优化指标

- positive/negative mean energy；
- unary moment MAE；
- pairwise moment MAE；
- gradient norm；
- K/B 范数和最大绝对值。

### 10.2 结构学习指标

N=8 的 2016 个格子对分为：

- 攻击 pair：728；
- 非攻击 pair：1288。

报告：

- attack-K mean/median；
- nonattack-K mean/median；
- 两类分布间隔；
- attack/nonattack AUROC；
- learned energy 与显式冲突能量的秩相关。

### 10.3 生成指标

- 每轮 winner 合法率；
- 皇后数量分布；
- 行冲突、列冲突、对角冲突；
- 唯一状态数；
- 重复率；
- entropy；
- inverse-Simpson；
- 92 个合法 mode 覆盖数；
- 12 个 fundamental class 覆盖数。

合法率是报告指标，不参与训练样本筛选。

### 10.4 分布指标

对模型在 92 个合法终局上的浮点能量精确归一化：

$$
p_\theta(x\mid x\in\mathcal{S}_8).
$$

与均匀正相比较：

- TV；
- JS；
- KL；
- entropy；
- inverse-Simpson。

真实 CIM winner 使用 93 类直方图：

- 92 个合法终局各一类；
- 所有非法状态合并为 other。

该口径会直接惩罚非法概率质量，不会因只统计合法样本而掩盖失败。

### 10.5 W&B 可选在线监控

W&B 的角色仅是显示训练标量，不是实验事实来源。正式 20 轮训练对应同一个
W&B run；稳定 W&B id 使用已有 run-id，轮次使用显式的 train/step=0…19。
每轮子进程断点续训时使用 resume=allow 续写同一个 run，不能每轮新建 run。

训练入口配置为：

- --wandb-mode {disabled,online,offline}，默认 disabled；
- --wandb-project，默认 CIM-NP；
- --wandb-entity，可选；
- 正式 shell 显式传入 online。

建议记录：

- positive/negative mean energy；
- unary/pairwise moment MAE；
- positive-data binary pseudolikelihood NLL；
- gradient norm、K/B norm 与最大绝对值；
- winner 合法率、皇后数量与三类冲突；
- unique winners、entropy、inverse-Simpson；
- common effective scale、int8 范围、非零变零率和 learned-K 存活率；
- 本轮真实任务数、累计任务数与墙钟时间。

需要严格区分：

$$
\operatorname{PL}_{\mathrm{binary}}
\ne
\operatorname{NLL}_{\mathrm{exact}}.
$$

伪似然逐 bit 计算条件概率 $p_\theta(x_i\mid x_{-i})$，可在 N=8 每轮作为稳定
诊断；它不需要配分函数，但也不能代替完整似然。N=8 有 $2^{64}$ 个状态，因此
正式训练不报告 exact NLL。只有 N=4 的 65,536 全状态枚举可以报告 exact NLL、
精确配分函数和精确梯度。

W&B 只允许上传标量与不含凭据的汇总。以下产物仍只以本地文件为权威：

- K/B 与 optimizer checkpoint；
- NumPy RNG state；
- CIM 输入矩阵与原始返回；
- task record、选择记录和 SHA-256；
- resume/fail-closed 证据。

W&B API key 必须通过运行时环境变量 WANDB_API_KEY 或 secret manager 注入，
不得写入代码、Markdown、shell 脚本、JSON manifest 或 Git。未启用 W&B 时，
训练与恢复语义必须完全不变。

---

## 11. 对照实验

只保留能解释核心机制的对照：

1. 精确 N=4 Boltzmann：概率与梯度金标准；
2. 软件 Perturb-and-MAP：隔离真机效应；
3. 真实 CIM：N=4/早期 smoke 使用 550-bit，N=8 正式负相使用 1000-bit；
4. unary-only vs unary+pair-factor：确认分布精度来自哪类扰动；
5. 单 reference vs 4 references：确认同步参考设计的作用；
6. zero initialization vs trained model：证明结构来自学习；
7. 显式规则 QUBO：作为求解上界，不与“从数据学习规则”的主任务混淆。

---

## 12. 任务预算

### 12.1 最小 smoke

| 阶段 | 任务数 |
|---|---:|
| N=8 smoke | 2 |

### 12.2 正式主实验

| 阶段 | 计算 |
|---|---:|
| 训练 | 20×8 = 160 |
| 零扰动推理 | 8 |
| 合计 | 168 |

N=4 真机扰动校准预算单独评审，不自动包含在 168 个主实验任务中。

1000-bit 将正式训练调用数由 260 降为 160；实际墙钟时间仍取决于平台排队和单次
Sampling 时长。训练脚本按轮 checkpoint，可在轮边界安全暂停。

---

## 13. 代码与产物结构

    CIM/nqueens_cim/
    ├── README.md
    ├── NQUEENS_550_CIM_REVIEW_PLAN.md
    ├── data/
    │   ├── nqueens_n4_all.npz
    │   ├── nqueens_n4_all.manifest.json
    │   ├── nqueens_n8_all.npz
    │   └── nqueens_n8_all.manifest.json
    ├── src/nqueens_cim/
    │   ├── problem.py
    │   ├── energy.py
    │   ├── exact.py
    │   ├── encoding.py
    │   ├── calibration.py
    │   ├── evaluation.py
    │   ├── inference.py
    │   ├── sampling.py
    │   └── training.py
    ├── scripts/
    │   ├── prepare_dataset.py
    │   ├── run_exact_n4_calibration.py
    │   ├── run_n4_perturbation_calibration.py
    │   ├── run_n4_real_cim_calibration.py
    │   ├── run_real_cim_training.py
    │   ├── run_real_cim_inference.py
    │   ├── build_nqueens_experiment_report.py
    │   ├── run_n8_1000_experiment.sh
    │   └── run_n8_550_experiment.sh
    ├── tests/
    └── outputs/

正式报告至少包含：

- 数据 manifest；
- preflight；
- 每轮 checkpoint；
- 每个 task 的输入矩阵、原始返回、选择记录；
- 训练 metrics；
- 推理结果；
- 图表与最终 Markdown 报告。

---

## 14. 已评审冻结的配置

| 编号 | 决策项 | 冻结值 |
|---:|---|---|
| 1 | 主任务规模 | N=8 |
| 2 | 正相数据 | 全部 92 个终局，均匀权重 |
| 3 | reference 数 | 4 |
| 4 | 每轮独立扰动 | 104 |
| 5 | 每任务返回行数 | 1000 |
| 6 | scale ceiling | 128，已由 N=4 软件与真机校准确认 |
| 7 | Gumbel | unary=0.2、pair-factor=1.2，已冻结 |
| 8 | 正式训练硬件与预算 | 1000 spins；20 轮、160 个训练任务 |
| 9 | 在线监控 | 可选 W&B；20 轮同一 run；仅标量；本地证据权威 |

评审采用的顺序：

1. 先确认“纯学习、不加显式 N 皇后 penalty”的研究目标；
2. 确认 N=4 精确校准是正式配置的前置门槛；
3. 确认 4-reference、104 perturbations 与 1000 rows/task；
4. 最后确认 160-task 正式训练预算。

1000-bit 正式配置已经形成新的带哈希 preflight：
outputs/n8-map104x20-1000-plan-20261209/preflight.json。其状态为
`passed-no-remote-submission`，远程提交数为 0。旧的 550-bit/x15/x20 preflight
均不得用于新的正式训练。preflight 只在本地编译矩阵，不提交真机任务。

---

## 15. 当前状态说明

N=4 精确基线、软件扰动网格和 4-task 真实 CIM 校准已经完成。真机校准使用
104 个独立扰动，104/104 reference 对齐、零泄漏为 0，101/104 winner 合法；
相对精确 Boltzmann 分布的 TV 为 0.0339、JS 为 0.0173，处于 104 样本的有限
采样波动区间内。N=8 正式设备已从 550-bit 切换为 1000-bit；正式训练尚未完成。
新的 1000-bit、20×104 preflight 已生成并审核通过；下一步执行 train-run，并在
20 轮训练完成后运行 8-task 零扰动推理和最终报告审计。

在该指令到达前，最小 2-task N=8 smoke 已完成。它只用于验证 550-bit 编码与
证据链，不作为正式训练结果，也不会自动触发后续任务。其产物单独保存在
outputs/n8-smoke-real-20261209。

