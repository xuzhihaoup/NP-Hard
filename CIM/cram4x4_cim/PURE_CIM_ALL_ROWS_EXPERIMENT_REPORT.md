# 4×4 CRAM：真实 CIM 全返回行负相训练与条件推理实验

**实验日期：** 2026-11-29 至 2026-12-01

**训练运行：** `allrows_lr030_sweep_20261129a`

**扰动概率推理运行：** `allrows_pertprob_val1_r3000_20261201a`

**最终模型 SHA-256：** `a3b401500275522f415877d05c69d2c8a3db101607450809ff1d43ce75eef169`

> 本报告记录新的 `all_returned` 实验。旧的
> [`PURE_CIM_EXPERIMENT_REPORT.md`](PURE_CIM_EXPERIMENT_REPORT.md) 使用
> `blockwise-min`：每个扰动块只留下一个最低整数能量候选；两份报告不是同一次实验，
> 旧报告中的 14/16 也不是这里的最终结果。

## 1. 结论先行

本实验已经完成用户要求的核心改动：负相不再从每个扰动问题中只挑一个最低能量
状态，而是请求 Kaiwu Sampling 的最大示例规模 `sample_number=2000`，把每个扰动块
返回的所有 **one-hot 合法 block-row** 连同重复频数一起纳入负相统计。20 步训练的
所有负相状态都来自真实 `kaiwu.cim.CIMOptimizer.solve`；没有 Gibbs、模拟退火、
局部修复或软件 fallback。

| 项目 | 结果 |
|---|---:|
| 从全零 `K/B/Adam` 开始训练 | 20 steps |
| 真实 CIM 训练任务 | 20 |
| 独立生成的 factor-Gumbel 扰动块 | 300 |
| CIM 实际返回行 | 40,002 |
| 展开后的 block-row 候选 | 600,030 |
| one-hot 合法并进入负相 | **438,375** |
| one-hot 非法并拒绝 | 161,655 |
| 被丢弃的 one-hot 合法行 | **0** |
| 汇总 one-hot 接受率 | 73.0588% |
| 累计活跃训练墙钟 | 1,561.182 s（26:01.18） |
| 远程 SDK 任务累计时间 | 1,497.520 s（24:57.52） |
| 最终单格条件严格最小 | 4,588 / 4,608（99.566%） |
| 单格破坏后能量升高 | 13,804 / 13,824（99.855%） |
| 10 万随机棋盘能量不高于最差合法终盘 | 28 / 100,000（0.028%） |
| 4 题 validation | **4 / 4** |
| 16 题固定 test | **15 / 16（93.75%）** |
| test 中目标至少进入一次候选 | **15 / 16** |
| 扰动概率实验 | 1 题，3,000 个独立扰动 winner |
| 扰动概率实验真实 CIM 任务 | 100 |
| 扰动概率实验目标频率 / 精确条件概率 | **0.9667% / 2.1287%** |

结论是：`all_returned` 的真实 CIM 负相足以在这个 4×4 proof-of-concept 上学出
有效的数独能量，并通过真实 CIM 条件推理达到 15/16。新增的扰动概率实验表明，
factor perturb-and-MAP 能把目标解排成经验众数，但当前尺度下的概率校准仍与精确
条件 Boltzmann 分布有明显差距。20 步已经足够形成一个可用
的冻结评测 checkpoint，但还没有达到数值收敛平台；第 20 步后相对更新仍为
4.596%，离线 pseudo-NLL 仍在明显下降，且仍有 20/4,608 个单格条件排序错误。

学习率方面，在一次 5 步探索中，`0.03` 在测试的 `0.003/0.01/0.03` 三个值中
表现最好，并且没有发生梯度裁剪或参数截断。它是这次实验的合理选择，但由于每个
学习率只有一条随机硬件轨迹，不能把它称为全局最优学习率。

## 2. 参考指南到底返回多少行

根目录的
[`Kaiwu_SDK使用指南_从优化采样到Boltzmann扰动.md`](../../Kaiwu_SDK使用指南_从优化采样到Boltzmann扰动.md)
描述了两种容易混淆的用法：

1. 第 9 节“原始 Sampling 频率”示例设置 `sample_number=2000`，并要求
   `sort_solutions=False`，因为重复次数本身就是经验分布信息；
2. 第 15 节“扰动后 MAP”示例内部只请求 10 行，但为每个外层扰动只取其中整数
   能量最低的一行，最终分布来自 5,000 个外层独立扰动，而不是那 10 行。

本实验采用第一种“保留 Sampling 返回频率”的思想，同时保留训练原有的 factor
Gumbel 扰动：

```text
一个训练 step
  → 生成 15 个相互独立的 factor-Gumbel 扰动问题
  → 打包成一个 975-spin CIM 任务
  → 每个任务请求 2000 行 Sampling 结果
  → 对每一行分别拆出 15 个 block-row
  → 只拒绝无法解码的 zero-hot / multi-hot
  → 所有 one-hot 合法行（含重复）一起统计负相矩
```

Kaiwu SDK 实际返回数量不保证严格等于请求值。本次 20 个训练任务中，18 个返回
`(2000, 975)`，第 15 和第 20 个任务返回 `(2001, 975)`。实现按实际 shape 处理，
额外两行也全部展开并使用，因此总数为：

\[
18\times2000+2\times2001=40002\ \text{CIM rows},
\]

\[
40002\times15=600030\ \text{block-row candidates}.
\]

这回答了“10 个是否太少”：训练没有使用 10，而是每个真实任务请求 2000 行；
10 只是指南 perturb-and-MAP 示例的内部候选数。

## 3. “完整统计分布”在代码中的精确定义

令扰动块编号为 \(b\)，该块的返回行编号为 \(r\)，解码状态为 \(x_{br}\)，
one-hot 合法指示量为 \(v_{br}\in\{0,1\}\)。本实验的经验频率为：

\[
\hat q(x)=
\frac{\sum_b\sum_r v_{br}\,\mathbf 1[x_{br}=x]}
     {\sum_b\sum_r v_{br}}.
\]

对任意充分统计量 \(f(x)\)，负相矩为：

\[
\widehat{\mathbb E}_{q}[f]
=
\frac{\sum_b\sum_r v_{br}f(x_{br})}
     {\sum_b\sum_r v_{br}}.
\]

因此：

- 同一个状态返回 100 次，就贡献 100 次，不去重；
- 不按能量排序，不只取最低能量，不截断最后一个任务；
- one-hot 合法但违反数独行、列、宫约束的状态仍是有效负例，必须保留；
- 只有无法表示 16 个 categorical 变量的 zero-hot/multi-hot 编码被拒绝；
- 各 block 按其 one-hot 合法行数进入池化统计，不是每个 block 等权。

这里的“完整”指 **所有可解码返回行都被统计**，并不代表 438,375 个状态彼此独立。
真实的独立 factor 扰动只有 300 个；同一个 block 内约 2000 行共享同一份扰动，
硬件演化也可能相关。更准确地说，本实验估计的是按有效行数加权的
\(\mathbb E_g[q_{\rm CIM}(x\mid g,\text{one-hot valid})]\)，不是指南第 15 节的
\(\mathbb E_g[\delta_{\arg\min E_g}]\)。

Kaiwu Sampling 没有显式目标温度参数，因此这些经验频率也没有证明等于精确
\(T=1\) Boltzmann 分布。最终审计明确记录
`boltzmann_distribution_validated=false`。

## 4. 模型、数据和训练目标

### 4.1 正相数据

标准 4×4 数独共有 288 个完整合法终盘。本实验将全部 288 个终盘作为均匀正相，
typed-array SHA-256 为：

```text
d93107809b01a8711569f7de332e28854e4cb9b3bc81cf06571d553cadccceb7
```

### 4.2 CRAM 能量

完整棋盘 \(x\in\{0,1,2,3\}^{16}\)，能量为：

\[
E_\theta(x)
=\sum_{i=1}^{16}B_i(x_i)
+\sum_{1\le i<j\le16}K_{ij}(x_i,x_j).
\]

`K` 的形状是 `(120, 4, 4)`，`B` 的形状是 `(16, 4)`，一共 1,984 个 FP64
参数。这里保存全部格子对，而不只保存数独 peer；训练自行决定哪些关系重要。

### 4.3 每步如何更新

对 \(p_\theta(x)\propto\exp[-E_\theta(x)/T]\)，负对数似然梯度为：

\[
\nabla_\theta\mathcal L
=\frac{1}{T}
\left(
\mathbb E_{p_{\rm data}}[\nabla_\theta E_\theta]
-\mathbb E_{p_\theta}[\nabla_\theta E_\theta]
\right).
\]

实现中正相对 288 个终盘精确平均；第二项用上面的 CIM 全返回行经验分布近似。
CPU 计算充分统计量差、L2、梯度裁剪，并由 Adam 更新 `K/B`。CIM 的职责是产生
负相状态，不负责反向传播。

训练配置里的 `negative_samples=1` 只是“至少收集一个状态、从而触发一个满载任务”
的下限。由于 `fill_device_capacity=True` 且 `candidate_policy=all_returned`，任务返回
后不会只取一个，也不会截成固定 batch；每步实际使用 7,953 至 30,000 个以上的
one-hot 合法状态。

### 4.4 “纯 CIM”的边界

本报告中的“纯 CIM 训练”严格限定为：

- `K/B/Adam` 从全零开始；
- 所有负相 categorical 状态均来自真实 Kaiwu CIM；
- CIM 前后没有软件 Gibbs、模拟退火、局部 move、repair 或 fallback；
- Sudoku validator 不参与负相筛选。

正相枚举、Gumbel 扰动生成、QUBO/Ising 编码、one-hot 解码、充分统计量和 Adam
仍由经典 CPU 完成。因此不能说“整套训练计算都在 CIM 上执行”。

## 5. 编码与 1000-spin 打包

每个格子有 4 个 one-hot bit，完整棋盘共 64 个逻辑自旋；加入参考自旋后，一个
扰动块占 65 个物理自旋。`--cim-max-spins 1000` 下：

\[
\left\lfloor\frac{1000}{65}\right\rfloor=15,
\qquad 15\times65=975.
\]

所以每个训练任务打包 15 个扰动块。`sample_number=2000` 时，一个正常任务展开为
约 30,000 个 block-row。

最终模型的离线映射审计最大绝对误差为：
Categorical：
x_i = 3

QUBO：
y_i = [0, 0, 1, 0]

Ising：
s_i = [-1, -1, +1, -1]

参考自旋取 r=+1：
[t_i, r] = [-1, -1, +1, -1, +1]

| 恒等关系 | 最大绝对误差 |
|---|---:|
| categorical vs QUBO（288 个合法 one-hot） | `4.97e-14` |
| QUBO vs Ising（288 个合法 one-hot） | `2.24e-13` |
| Ising vs 参考自旋矩阵（合法 one-hot） | `9.27e-13` |
| QUBO vs Ising（任意 binary） | `2.10e-12` |
| 参考自旋全局翻转 | `0` |

`requested_device_profile=spqc-1000` 是本地请求/审计标签。成功返回 975-spin 训练
矩阵和 990-spin 推理矩阵证明实际任务容量大于 550 spins；当前 SDK 结果没有返回
可独立核实的硬件资源型号，所以不能进一步宣称平台元数据确认了某个具体 1000-bit
设备标签。

## 6. 超参数怎么选

### 6.1 最终训练配置

| 参数 | 值 |
|---|---:|
| steps | 20（按 5 → 10 → 20 分段恢复） |
| temperature | 1.0 |
| learning rate | 0.03 |
| L2 | 0.001 |
| gradient clip | 5.0 |
| parameter clip | 8.0 |
| seed | 2026112901 |
| one-hot penalty | 8.0 |
| integer matrix scale | 16.0 |
| unary Gumbel scale | 0.2 |
| pairwise Gumbel scale | 0.9 |
| Sampling requested rows | 2000 |
| max spins / blocks per task | 1000 / 15 |
| maximum submission factor | 1 |

当前最终 checkpoint 的 `sampler_signature` 保存了 penalty、两个扰动 scale、矩阵
scale、请求行数和打包策略；离线审计和推理入口都会将 compact model 与最终
`step_0019.pt` 的参数、配置、谱系、history、真实 CIM 证据及 sampler signature
精确绑定，防止只保留 journal 却替换 `K/B` 的情况。

### 6.2 one-hot penalty 探索

在正式训练前对 penalty 做了小预算真机探测：

| penalty | block-row 数 | one-hot 合法数 | 合法率 | 梯度范数 |
|---:|---:|---:|---:|---:|
| 6 | 30,000 | 7,160 | 23.87% | 2.0004 |
| 8 | 60,000 | 42,542 | 70.90% | 1.8996 |
| 10 | 30,000 | 17,896 | 59.65% | 2.1509 |
| 12 | 30,000 | 10,788 | 35.96% | 1.9260 |

这些结果不单调，同一 penalty=8 的两个任务之间也有很大波动。因此这里不能据此
宣布 8 是统计最优值。选择 8 的理由是：它在探测中提供了足够的 one-hot 接受量，
量化没有溢出，又与此前推理配置一致。更严格的 penalty 选择需要对每个值重复多条
真实硬件轨迹。

### 6.3 学习率探索

三个运行都从全零模型开始、使用相同软件 seed，比较第 5 次更新后的离线指标。
硬件输出本身具有随机性，因此这是探索性比较，而不是严格配对实验。

| 学习率 | pseudo-NLL ↓ | 条件严格最小率 ↑ | 单格破坏升能率 ↑ | 随机低能率 ↓ | margin 中位数 ↑ |
|---:|---:|---:|---:|---:|---:|
| 0.003 | 1.326741 | 71.94% | 86.74% | 32.975% | 0.0360 |
| 0.01 | 1.213901 | 73.68% | 87.04% | 27.361% | 0.1180 |
| **0.03** | **0.906994** | **84.66%** | **92.94%** | **3.618%** | **0.4498** |

`0.03` 在测试的三个值中同时给出最低 NLL、最高条件排序和最强合法/随机能量分离，
所以主运行继续使用它。20 步全程最大梯度范数为 2.7244，小于 clip=5；最终参数
最大绝对值 0.5687，远小于 parameter clip=8，说明没有依靠裁剪掩盖发散。

**评估：** `0.03` 对这次短程实验是合适的，证据不支持“已经找到全局最优学习率”。
下一轮若要做正式超参数结论，应对每个学习率至少重复若干硬件轨迹，并使用独立
validation 指标选择，而不是查看 test 后再调参。

## 7. 20 步训练过程与轮次评估

下面的 step 5/10/15/20 分别指完成 5/10/15/20 次参数更新后的冻结模型：

| 更新数 | pseudo-NLL ↓ | 条件严格最小率 ↑ | 单格破坏升能率 ↑ | 随机低能率 ↓ | margin 中位数 | 末次相对更新 |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0.906994 | 84.657% | 92.940% | 3.618% | 0.4498 | 19.36% |
| 10 | 0.587742 | 96.289% | 98.199% | 0.333% | 1.0451 | 9.40% |
| 15 | 0.374240 | 98.915% | 99.573% | 0.040% | 1.5625 | 6.21% |
| 20 | **0.245045** | **99.566%** | **99.855%** | **0.028%** | **2.0586** | **4.60%** |

同一 4 题 validation 对 step 10 和 step 20 的真实 CIM 推理结果是：

| checkpoint | 正确题数 | 目标进入候选 | 合法目标候选 / 全部候选 |
|---|---:|---:|---:|
| step 10 | 2 / 4 | 2 / 4 | 2 / 120（1.67%） |
| step 20 | **4 / 4** | **4 / 4** | 106 / 120（88.33%） |

这说明 10 步对当前推理协议明确不足，而 20 步带来了实质性提升。另一方面，20 步
仍不能称为“已经收敛”：

- pseudo-NLL 从 15 到 20 步仍由 0.3742 降到 0.2450；
- 最后一次相对参数更新仍为 4.596%，高于常见的稳定平台量级；
- 4,608 个单格条件中仍有 20 个正确数字不是最低能候选；
- 最小 conditional margin 仍为 `-0.5523`；
- 最终 test 仍有 1 道未解出。

**轮次结论：** 20 步足以支持本次 4×4 proof-of-concept 和冻结测试，但不足以证明
优化收敛。由于 16 题 test 已经使用，不应继续训练后反复查看同一 test；若扩展到
30/40 步，应保留新的 validation 作为 early stopping，并重新生成一次未触碰的 test。

训练记录的 1,561.182 s 是三段 `fit` 调用累计的活跃墙钟，不含 5→10→20 阶段间
验证、人工暂停和重启间隔。SDK 任务累计 1,497.520 s；单任务记录均值 74.876 s、
中位数 75.958 s、范围 17.928–96.072 s。这里的 SDK 时间包含远程提交、排队、
轮询和结果下载，不能解释成纯光学核心计算时间。

## 8. 返回分布中观察到的现象

### 8.1 one-hot 接受率高度波动

20 个 step 的汇总接受率范围是 26.51% 至 100%，并不随训练轮次单调变化。300 个
扰动块的无权统计为：

| per-block 指标 | 最小 | P25 | 中位数 | 均值 | P75 | 最大 |
|---|---:|---:|---:|---:|---:|---:|
| one-hot 合法率 | 0.2630 | 0.3985 | 0.9170 | 0.7306 | 0.9985 | 1.0000 |
| 重复率 `1-U/N` | 0.0195 | 0.2106 | 0.4350 | 0.4191 | 0.6216 | 0.7797 |
| 最大状态频率 | 0.0042 | 0.0398 | 0.0801 | 0.1270 | 0.1791 | 0.6609 |
| inverse-Simpson 状态数 | 2.28 | 20.52 | 71.73 | 131.80 | 186.68 | 677.32 |
| 返回批次最小整数能量频率 | 0.00050 | 0.0010 | 0.0025 | 0.0237 | 0.0111 | 0.4770 |

重复行不是垃圾：在频率估计中它们正是经验概率的一部分，所以全部保留。但上表的
`frequency_effective_states` 是

\[
N_{\rm eff,state}=\frac{1}{\sum_x \hat p(x)^2},
\]

即 inverse-Simpson 多样性，不是考虑自相关后的统计 ESS，也不是独立样本数。

`minimum_energy_hit_rate` 更准确的解释是“原始返回行命中该 block **本批观测到的**
最小整数能量的频率”。它不是精确全局基态命中率；这些能量统计还包含 one-hot
非法原始行。本报告因此将它称为“返回批次最小整数能量频率”。

### 8.2 全返回行显著增加了负相信息量

旧 blockwise-min 训练每个扰动只留一个 winner；新实验每步使用 7,953–30,000 个
one-hot 合法 block-row，总计 438,375 个带重复状态。它更忠实地保留了硬件 Sampling
输出中的频率结构，也让负相矩不再由每步几十个 winner 决定。

同时必须保留统计边界：438,375 不是 438,375 个独立扰动样本；真正独立生成的
factor-Gumbel 扰动是 300 个。若未来需要“每个扰动等权”，应另做
\(\frac1B\sum_b\frac1{N_b}\sum_r f(x_{br})\) 的消融，而不是把当前按有效行数池化的
结果误称为等权估计。

## 9. 推理到底怎么做

训练使用 `all_returned` 估计分布；推理目标是找到条件低能状态，因此使用不同的
`blockwise_map` 协议。对一张 8 条线索的题：

1. 在 categorical 能量中精确代入 8 个固定 clues；
2. 只保留 8 个自由格，即 32 个 one-hot 逻辑 bit；
3. 加 1 个参考自旋，每个条件问题占 33 spins；
4. 在 1000-spin 上限内打包 30 个副本：`30×33=990`；
5. 每个 990-spin 任务请求 100 条真实 CIM Sampling 返回行；
6. 对每个 33-spin block，从它的 100 行中选提交后整数能量最低者；
7. 得到 30 个完整棋盘候选，再用学得的浮点 CRAM 能量选最低者作为输出；
8. 最后才用 Sudoku validator 统计是否正确，validator 不参与候选选择。

第 11 节最终 test 的推理设置 `unary_scale=0`、`pairwise_scale=0`，所以 30 个 block 是同一条件能量
问题的 30 个零扰动并行 MAP replicas，不应称作 30 个独立 Gumbel 扰动。候选差异
来自 CIM 返回差异。每个副本内部仍利用全部 100 行寻找其最低整数能量状态。

第 12 节另外运行了非零扰动概率实验：每个 block 独立生成 factor-Gumbel 扰动，
每个 block 的 MAP winner 只投一票，不再对全部 winner 做最终能量重排。两种推理
协议回答的问题不同，不能混用 15/16 的 MAP 准确率与扰动 winner 的经验频率。

推理的完整配置为：

| 参数 | 值 |
|---|---:|
| clues / free cells | 8 / 8 |
| candidates per puzzle | 30 |
| Sampling rows per task | 100 |
| physical spins per block | 33 |
| packed spins per task | 990 |
| one-hot penalty | 8 |
| matrix scale | 24 |
| Gumbel scales | 0 / 0 |
| final selection | learned energy only |
| Sudoku oracle in selection | false |

### 9.1 零扰动单批推理 GIF

![零扰动真实 CIM 单批推理流程](artifacts/pure-cim-zero-perturbation-inference-flow.gif)

GIF 使用最终 test 的 case 8 离线重放真实证据：题面为
`21../.31./32.1/.4..`，一次真实任务返回 `(100,990)`，远程任务耗时
`28.676 s`。30 个 block winner 中有 7 种棋盘；正确棋盘出现 12 次、浮点
CRAM 能量为 `-19.335919`，最常见的错误棋盘出现 13 次、能量为
`-18.982218`。所以本例清楚展示了最终结果来自浮点能量 `argmin`，而不是多数投票
或 Sudoku validator。

动画严格保持真实接口边界：等待期间棋盘不逐格变化，`(100,990)` 在任务结束后整批
出现；播放时间经过压缩，不代表 CIM 内部连续动力学。渲染脚本只读取已保存的模型、
`results.json` 和原始真机 checkpoint，校验模型能量、原始返回 shape 与哈希，不调用
SDK 或网络。可复现命令为：

```bash
cd CIM/cram4x4_cim
PYTHONPATH=src python scripts/render_pure_cim_inference_flow_gif.py
```

对应文件：

- `artifacts/pure-cim-zero-perturbation-inference-flow.gif`：完整流程动画；
- `artifacts/pure-cim-zero-perturbation-inference-flow.png`：最终画面；
- `artifacts/pure-cim-zero-perturbation-inference-flow.json`：数据来源、候选能量和哈希；
- `scripts/render_pure_cim_inference_flow_gif.py`：fail-closed 离线渲染脚本。

## 10. 验证集和测试集如何构造

每道题先从 288 个终盘中选一个目标，再保留 8 个 clue cells；只有穷举确认恰好一个
匹配终盘的题才进入 suite。

| 集合 | 题数 | suite seed | evaluation seed | 唯一解检查 |
|---|---:|---:|---:|---:|
| validation | 4 | 20261128 | 91200 | 4 / 4 |
| test | 16 | 20261201 | 91400 | 16 / 16 |

两套数据的 puzzle、target、clue mask 和 `(puzzle,target)` 对均无重叠。typed-array
哈希如下：

| 集合 | puzzles SHA-256 | targets SHA-256 | masks SHA-256 |
|---|---|---|---|
| validation | `ecbcc3f779909d45438336f09660e54bcd019d3d5b322c183fb2248ba553eb02` | `86179b10d882593ff1c835992fae9447cd72277756e027803834ff1fec9f80a1` | `9bd742a9d1174544cde20023a76c75fd52a03e63f99d36c9caaf8d8bb0866095` |
| test | `cc1e11c580b091575c2852f8a686f2442ccc9b5d6c5f697277f3afb1e6ac3626` | `21fda2203b45a94e9f001ef511bc179d0f5058d94045a1ac4548a184c70cafbd` | `3cd39232ed747ebc774a2c261ff6a1d243f2c577a115c3d908e4b6ca144f54bd` |

必须注意：训练正相包含全部 288 个终盘，所以 validation/test 的目标终盘都在正相
语料中。这里测的是**新的 clue mask 下的条件推理**，不是未见终盘泛化。

## 11. 最终测试结果

step 20 在 4 题 validation 达到 4/4 后冻结所有参数和推理配置，在独立的 16 题
test 上运行一次：

| 指标 | 结果 |
|---|---:|
| 最终输出精确正确 | **15 / 16（93.75%）** |
| 最终输出为合法解 | **15 / 16** |
| 目标至少进入一个候选 | **15 / 16** |
| 目标候选 / 全部候选 | 417 / 480（86.875%） |
| 真实 CIM 推理任务 | 16 |
| 返回 shape | 16 × `(100, 990)` |
| 累计逐题活跃墙钟 | 457.677 s（7:37.68） |
| 远程 SDK 任务累计 | 426.451 s（7:06.45） |

417/480 是这批零扰动并行副本中目标出现的经验占比，不是 480 个独立 Bernoulli
试验，也不是测试准确率。核心测试指标仍是固定 suite 上的 15/16。

test artifact 从创建到完成的时间跨度为 811.658 s，其中有 353.981 s 没有计入逐题
活跃计时；文件时间线与 case 0 后的中断/恢复一致，但 JSON 没有编码这个间隔的确切
原因。恢复过程沿用稳定 task name 和已完成题进度，没有软件 fallback，也没有把同一
已完成任务重新当成新证据。

### 11.1 唯一失败题

```text
puzzle : .3.442.....331.2
target : 1324423124133142
output : 3324423124133142
```

输出只在 cell 0 错一位（人类数字 1 变成 3），并造成第一行、第一列和左上宫冲突。
该题的 30 个候选全部 one-hot 合法，但 Sudoku-valid 为 0，目标也没有进入候选；
29/30 个候选都是上面的单错状态。

进一步检查浮点 CRAM 能量：

```text
target energy     = -19.39401054
wrong-board energy= -19.68183743
difference        = -0.28782689
```

模型把错误板评得比目标低 0.2878，因此失败不能简单归因于“真机随机没抽到”；残余
能量排序错误会直接引导 MAP 副本落到错误板。量化和 CIM 近似仍可能共同影响候选，
所以证据也不支持把模型称为唯一原因。15 道目标命中的题都由 energy-only selector
正确选出，因此本次 test 没有“目标已在候选、最后排序却选错”的案例。

## 12. 扰动推理的概率估计

### 12.1 估计对象和“一票”的定义

为补上零扰动 MAP test 没有回答的概率问题，本实验固定 validation case 0，使用
冻结的 step-20 模型，重新运行 \(R=3000\) 个非零 factor-Gumbel 扰动问题。经验
分布定义为：

\[
\widehat q_R(x)
=
\frac1R\sum_{r=1}^{R}\mathbf 1[\widehat x_r=x].
\]

这里一个概率样本 \(\widehat x_r\) 的完整口径是：

1. 为一个 33-spin 条件问题独立生成一份 factor-Gumbel 扰动；
2. 真实 CIM 对该 block 返回 100 个内部搜索行；
3. 只取该 block 中整数 Ising 能量最低的行作为 winner；
4. 一个 one-hot 合法 winner 投一票，重复 winner 保留重复票数；
5. one-hot 非法 winner 会被拒绝，并提交新的独立扰动补足票数；
6. 概率直方图直接统计全部 winner，不再从 3000 个 winner 中挑浮点 CRAM 能量
   最低者。

若同一个 block 的返回行出现并列最低整数能量，实现会在这些最低行中随机选择一行；
重复返回行会影响并列时的抽中权重。这是当前 winner 定义的一部分。

因此，100 个内部返回行只是寻找一个扰动问题 MAP 的搜索预算，不是 100 个概率
样本；概率样本数是独立扰动 block 数 3000。现有 runner 仍会为了兼容普通推理而
写出一个 `energy_only` 最终 `output`，但该输出没有参与概率直方图。

严格地说，本节估计的是：

\[
q_{\text{perturb-MAP}}
\bigl(x\mid \text{winner 的 one-hot 编码合法}\bigr),
\]

而不是已经证明精确的 Boltzmann 采样分布。

| 参数 | 值 |
|---|---:|
| puzzle / target | `2....1.21.3.43.1` / `2413314212344321` |
| clues / free cells | 8 / 8 |
| 独立扰动 winner | 3,000 |
| 每个 block 的内部 Sampling 行 | 100 |
| 每任务 block 数 / spins | 30 / 990 |
| 真实 CIM 任务 | 100 |
| temperature | 1 |
| one-hot penalty | 8 |
| matrix scale | 16 |
| unary / pairwise Gumbel scale | 0.2 / 0.9 |

### 12.2 精确条件分布

8 个自由格共有 \(4^8=65{,}536\) 个 categorical 状态。本节对它们全部精确枚举：

\[
p_\theta(x_F\mid c)
=
\frac{\exp[-E_\theta(x_F,c)/T]}
{\sum_{x'_F\in\{1,2,3,4\}^8}\exp[-E_\theta(x'_F,c)/T]}.
\]

分母包含所有 65,536 个状态，包括违反数独规则但 one-hot 合法的状态，不能只在
合法数独终盘上归一化。该题只有一个合法终盘，所以“数独合法概率质量”和“目标解
概率”数值相同。

### 12.3 真实 CIM 结果

100 个任务均成功，每个任务贡献 30 个扰动 block；3000 个 winner 全部 one-hot
合法，没有补采、没有丢弃合法 winner。完整直方图中有 1792 个不同状态。

| 指标 | 结果 |
|---|---:|
| 请求 / 返回 winner | 3,000 / 3,000 |
| 提交扰动 block | 3,000 |
| one-hot 合法 / 非法 | 3,000 / 0 |
| 被截断的额外合法 winner | 0 |
| 不同状态数 | 1,792 |
| 经验 entropy（nats） | 7.182837 |
| 经验 inverse-Simpson 状态数 | 793.931 |
| 目标命中 | 29 / 3,000 |
| 目标经验概率 \(\widehat q_R\) | **0.009667（0.9667%）** |
| 目标 task-cluster bootstrap 95% 区间 | **[0.006000, 0.013667]** |
| 目标精确条件概率 \(p_\theta\) | **0.021287（2.1287%）** |
| 目标精确概率排名 | 1 / 65,536 |
| 经验众数 / 精确众数 | 均为目标 `2413314212344321` |
| 经验 / 精确数独合法质量 | 0.009667 / 0.021287 |
| total variation | 0.549583 |
| Jensen-Shannon（nats） | 0.264709 |
| unary / pair marginal MAE | 0.046793 / 0.015782 |
| 经验 / 精确平均能量 | -14.051652 / -14.658039 |
| 平均能量误差 | +0.606387 |
| 活跃墙钟 / SDK 任务累计 | 3397.507 s / 3369.747 s |

由于 65,536 个状态远多于 3000 票，即使从精确 \(p_\theta\) 理想独立采样，有限
样本 TV 和 JS 也不会接近零。为避免把这个不可避免的稀疏误差误判成硬件偏差，下面
用相同 \(R=3000\) 从精确分布做 500 次 multinomial Monte Carlo，给出理想有限样本
的中位数和 95% 区间：

| 指标 | CIM 扰动 winner | 理想有限样本中位数 [95% 区间] |
|---|---:|---:|
| target / valid probability | 0.009667 | 0.021333 [0.016825, 0.026667] |
| unique states | 1,792 | 1,581 [1,539, 1,627.525] |
| inverse-Simpson | 793.931 | 429.389 [383.171, 481.679] |
| entropy（nats） | 7.182837 | 6.876636 [6.825183, 6.927217] |
| total variation | 0.549583 | 0.449356 [0.440058, 0.458722] |
| Jensen-Shannon（nats） | 0.264709 | 0.219086 [0.214240, 0.224280] |
| unary marginal MAE | 0.046793 | 0.005317 [0.003704, 0.007332] |
| pair marginal MAE | 0.015782 | 0.002850 [0.002417, 0.003460] |
| absolute energy-mean error | 0.606387 | 0.024381 [0.001557, 0.090031] |

### 12.4 结果怎么解释

这次新增实验回答了两个不同问题：

- **排序有效：** 目标解同时是经验众数和精确条件分布众数，说明扰动推理保留了
  最重要的低能状态排序；
- **概率尚未校准：** 目标经验概率只有精确概率的约 45.4%，且低于理想有限样本
  95% 区间；TV、JS、边缘矩误差和平均能量误差也全部高于同样样本数的理想基线。

因此不能把当前 `unary_scale=0.2`、`pairwise_scale=0.9` 的 factorized
perturb-and-MAP 输出称为精确 \(T=1\) Boltzmann 样本。误差包含 factorized Gumbel
近似、整数矩阵量化和 CIM 对每个扰动问题的近似 MAP 求解。100 个远程任务各包含
30 个 block，block 之间虽然使用独立扰动，仍可能存在任务内相关；目标概率区间因此
按任务 cluster bootstrap，而不是把 3000 票简单视为完全独立 Bernoulli。

本节只用一题做校准审计，足以证明“非零扰动概率估计”链路已经实际运行，但不能
替代多题、多随机种子和扰动尺度扫描。当前最直接的下一步是用 validation 调整
Gumbel 尺度，使能量均值和 unary/pair 边缘矩接近精确分布，再冻结尺度评测新题。

## 13. 关键审计证据

| 证据 | 路径 | SHA-256 |
|---|---|---|
| 20 步训练明细 | `outputs/train-cim-allrows-lr030-sweep-20261129a/metrics.json` | `65801d743c91d7f93a3ce14d978d9782f11bf04a00382c3c1b0e79357e6639ff` |
| 训练汇总 | `outputs/train-cim-allrows-lr030-sweep-20261129a/run_summary.json` | `4d8cbd7a1ce6c9a4451c136afae8db26fe8382a2210568130bdcc1ffb7b9ba6c` |
| 最终模型 | `outputs/train-cim-allrows-lr030-sweep-20261129a/model.pt` | `a3b401500275522f415877d05c69d2c8a3db101607450809ff1d43ce75eef169` |
| 最终离线审计 | `outputs/train-cim-allrows-lr030-sweep-20261129a/audit-final-step20.json` | `53164aa896daa4e230b5340fa9ab54ca47a763725ab049a3875c9e18387f2c2e` |
| LR/轮次比较 | `outputs/allrows-lr-sweep-20261129a/comparison-final-100k.json` | `01c63625f09207ec8d865aa333009307209c8f244c002e10a7decc9e48cb6584` |
| step 10 validation | `outputs/pure-cim-allrows-val-step10-20261130a/results.json` | `fd8ed73c08d7273502ec461dd42670616537ebfd0f4466f9e46c699e0e03f0bb` |
| step 20 validation | `outputs/pure-cim-allrows-val-step20-20261130a/results.json` | `130da0bc3c2f4c1610ae2dd50f3d36c3223ae7638ef764be518e9eeab6d3a791` |
| 16 题 test | `outputs/pure-cim-allrows-test16-20261130a/results.json` | `d358aef2ad95402fe1bcf08899b67b211fbd9f83accf12c626b3a27e58caa289` |
| 扰动概率推理原始任务证据 | `outputs/pure-cim-allrows-pertprob-val1-r3000-20261201a/results.json` | `969a1ecb4410ea2f230d8d95de6539624482c1080e0b8d6b42f59e054911fc3d` |
| 扰动概率完整统计 | `outputs/pure-cim-allrows-pertprob-val1-r3000-20261201a/probability_estimate.json` | `a455287d213118247d958ff268da45c10b27ac4038ba30bcee2a3d727510ae24` |
| 扰动概率逐状态表 | `outputs/pure-cim-allrows-pertprob-val1-r3000-20261201a/probabilities.csv` | `77c09ccd34837e8f7fe42491c34edf2862772e870f027ebc97d79ccd72066e7c` |
| 扰动概率独立报告 | `outputs/pure-cim-allrows-pertprob-val1-r3000-20261201a/PROBABILITY_REPORT.md` | `0d38c3a646d5db7fc5ebfd8b87aa2f834dd285381cfc3822bb9e9a2e91a63c9b` |

最终 K/B typed-array SHA-256 为：

```text
5a7e0e602272d812f4531d7fd52924675017ba2f5887b6e7493b5266302b1584
```

20 个训练 task name、矩阵 hash、结果 hash、平台 task ID 均唯一；task journal
SHA-256 为：

```text
ebdb20408dd81c50d0c431b70c710dbb8cfdeef054242e78607d0e66fab90d7d
```

审计会验证请求 2000、实际 2001 的情况，逐 block 计数守恒和频数/整数能量统计的
数学可实现性，并将最终 compact/snapshot 与 `checkpoints/step_0019.pt` 精确绑定。

## 14. 复现命令

真实运行需要私密许可环境。不要把许可值写进命令、报告或 Git：

```bash
source /home/aaa/EBM/BM/.env
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export KPP_STATS_ENABLED=false
export PYTHONPATH=src
```

以下给出与主运行等价的一次性 20 步配置；重新运行时必须更换 `run-id` 和空输出目录：

```bash
/home/aaa/EBM/BM/.venv-kaiwu/bin/python \
  scripts/run_real_cim_from_scratch.py \
  --confirm-remote \
  --run-id NEW_ALLROWS_RUN \
  --output outputs/NEW_ALLROWS_RUN \
  --steps 20 \
  --negative-samples 1 \
  --cim-max-spins 1000 \
  --cim-task-mode sampling \
  --cim-sample-number 2000 \
  --max-remote-tasks 20 \
  --maximum-submission-factor 1 \
  --onehot-penalty 8 \
  --matrix-scale 16 \
  --unary-scale 0.2 \
  --pairwise-scale 0.9 \
  --learning-rate 0.03 \
  --l2 0.001 \
  --gradient-clip 5 \
  --parameter-clip 8 \
  --temperature 1 \
  --seed 2026112901
```

离线审计不会提交远程任务：

```bash
PYTHONPATH=src python scripts/audit_pure_cim_model.py \
  --checkpoint outputs/NEW_ALLROWS_RUN/model.pt \
  --output outputs/NEW_ALLROWS_RUN/audit.json \
  --expected-steps 20 \
  --random-states 100000 \
  --random-seed 20261129 \
  --mapping-trials 2000 \
  --mapping-seed 8128 \
  --onehot-penalty 8
```

最终真实 CIM 推理配置：

```bash
/home/aaa/EBM/BM/.venv-kaiwu/bin/python \
  scripts/run_pure_cim_inference.py \
  --confirm-remote \
  --checkpoint outputs/NEW_ALLROWS_RUN/model.pt \
  --run-id NEW_ALLROWS_TEST \
  --output outputs/NEW_ALLROWS_TEST \
  --puzzles 16 --clues 8 \
  --suite-seed 20261201 --evaluation-seed 91400 \
  --samples 30 \
  --cim-max-spins 1000 --cim-sample-number 100 \
  --onehot-penalty 8 --matrix-scale 24 \
  --unary-scale 0 --pairwise-scale 0 \
  --max-remote-tasks 64
```

新增的真实 CIM 扰动概率推理配置如下。1000-spin 每个任务装 30 个 33-spin block，
正常需要 100 个任务；200 是包含 one-hot 非法 winner 补采的显式上限：

```bash
/home/aaa/EBM/BM/.venv-kaiwu/bin/python \
  scripts/run_pure_cim_inference.py \
  --confirm-remote \
  --checkpoint outputs/train-cim-allrows-lr030-sweep-20261129a/model.pt \
  --run-id allrows_pertprob_val1_r3000_20261201a \
  --output outputs/pure-cim-allrows-pertprob-val1-r3000-20261201a \
  --puzzles 1 --clues 8 \
  --suite-seed 20261128 --evaluation-seed 91600 \
  --samples 3000 --temperature 1 \
  --cim-max-spins 1000 --cim-sample-number 100 \
  --onehot-penalty 8 --matrix-scale 16 \
  --unary-scale 0.2 --pairwise-scale 0.9 \
  --maximum-submission-factor 2 \
  --max-remote-tasks 200 \
  --poll-seconds 5 --timeout-seconds 1800 \
  --max-network-attempts 20
```

真机完成后，用下面的离线命令重新计算精确分布、有限样本基线、cluster bootstrap、
JSON、CSV 和 Markdown。该命令不会再提交真机任务：

```bash
PYTHONPATH=src python scripts/analyze_perturbed_probability.py \
  --results outputs/pure-cim-allrows-pertprob-val1-r3000-20261201a/results.json \
  --seed 20261201 \
  --baseline-replicates 500 \
  --cluster-replicates 10000
```

## 15. 最终结论

这次实验完成了从零初始化、真实 CIM 全返回行负相、真实 CIM 条件推理、独立固定
test，以及非零扰动 winner 概率估计的闭环。最重要的训练结果不是“从 10 行改成
更多行”这么简单，而是负相估计器
已经真正保留硬件 Sampling 的经验频率：2000/2001 行全部展开，重复状态保留，
438,375 个 one-hot 合法 block-row 全部进入参数更新，合法行丢弃数为 0。

在这一口径下，模型从零训练 20 步后取得 15/16 的固定条件推理准确率。学习率
0.03 是所测三个值中的最佳短程选择；20 步已足以证明方法可行，但优化还未收敛。
新增概率审计进一步表明：目标解排名正确并成为扰动 winner 的经验众数，但当前
0.2/0.9 扰动尺度的概率分布没有校准到精确条件 Boltzmann 分布。下一阶段最有价值
的实验是：先在 validation 上按能量均值和边缘矩校准扰动尺度，再在不触碰当前
test 的前提下，用新 validation 比较
20/30/40 步和多条硬件重复轨迹，同时对“按有效行池化”与“每扰动块等权”做消融。
这会直接回答继续训练能否修复剩余条件排序错误，以及分布估计对 block 权重的敏感性。
