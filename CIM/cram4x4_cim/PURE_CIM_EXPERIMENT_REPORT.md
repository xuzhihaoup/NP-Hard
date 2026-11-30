# 4×4 CRAM 从零训练与纯真实 CIM 推理实验报告

> **历史口径警告：** 本报告记录的是 2026-11-28 已完成的旧
> `blockwise-min` 训练。该运行对每个扰动 block 的 10 条 CIM 返回行只保留整数
> 能量最低的一条，再从这些 winner 中每步取 60 条更新参数；它**没有**统计全部
> Sampling 返回频率。当前训练实现已改为 `all_returned`：每个 block 的每条合法
> 返回行（包括重复状态）都进入负相统计，默认 `sample_number=2000`。旧 checkpoint、
> 数值和下方训练轨迹不能解释为新口径结果。新的 20-step 全返回行训练、15/16
> 条件推理结果和完整方法说明见
> [`PURE_CIM_ALL_ROWS_EXPERIMENT_REPORT.md`](PURE_CIM_ALL_ROWS_EXPERIMENT_REPORT.md)。

**实验日期：** 2026-11-28  
**任务：** 4×4 标准数独（4 行、4 列、4 个 2×2 宫）  
**训练主运行：** `purecim1000_main_20261128a`  
**最终 checkpoint SHA-256：** `bac0a2cf52bb4b9aed7d5bc271a261e2e8cc43d2ff3c0f5c4c4f15e0ff2dcf98`

## 1. 结论摘要

本实验完成了一条可审计的端到端链路：CRAM 参数 `K/B` 从全零开始，20 个训练
step 的负相候选全部来自 `kaiwu.cim.CIMOptimizer.solve` 的新返回结果；训练中没有
加载软件训练 checkpoint，没有 Gibbs、模拟退火、局部修复或软件 fallback。最终
模型再通过同一真实 CIM 后端完成独立新种子的 16 道 8-clue 唯一解题主评测。

核心结果如下：

| 项目 | 结果 |
|---|---:|
| 从零真实 CIM 负相训练 | 20 steps |
| 真实 CIM 训练任务 | 85 |
| 进入更新的 blockwise-min winner | 1,200 |
| 提交的 factor perturbations | 1,275 |
| one-hot 合法候选 | 1,249 / 1,275（97.96%） |
| 每步负相唯一状态 | 60 / 60 |
| 训练墙钟时间 | 2,354.77 s（39 min 14.77 s） |
| 288 终盘单格条件 top-1 | 4,581 / 4,608（99.41%） |
| 单格破坏能量升高 | 13,797 / 13,824（99.80%） |
| 纯 CIM 推理，T=1 扰动、scale=16、n=10 | 0 / 4 |
| 纯 CIM MAP，scale=16、n=10 | 1 / 4 |
| 纯 CIM MAP，scale=24、n=100（4 题校准 smoke） | **4 / 4** |
| 同一冻结配置、独立 suite seed 的 16 题主评测 | **14 / 16（87.5%）** |
| 16 题目标候选命中 | **15 / 16（93.75%）** |

真实 CIM 已经完整承担这次训练的负相候选生成和最终推理候选生成；
`matrix_scale=24`、每个任务返回 100 行的 MAP 配置先在 4 道校准题上达到 4/4。
冻结全部参数后，在新 `suite_seed=20261129` 的 16 道不同题上取得 14/16；15 道题
的正确终盘进入 CIM 候选集，其中 14 道由 energy-only 规则正确选出。

这里的正相包含全部 288 个合法 4×4 终盘。因此这些推理题检验的是学得联合能量在
clues 条件下能否找回终盘，不是“未见终盘泛化”。

## 2. “全程 CIM”的严格口径

本报告使用“从零训练、全程真实 CIM 负相”时，含义限定为：

1. `K`、`B` 和 Adam 状态从零初始化；
2. 每个训练 step 的所有负相 categorical 状态均由真实 Kaiwu CIM 返回结果解码；
3. 不从软件 Gibbs checkpoint 开始，也不混入任何软件负相状态；
4. CIM 返回后不执行 Gibbs sweep、模拟退火、局部 move、repair 或启发式修正；
5. 远端失败时 fail closed，不切换 mock、simulator 或其他 fallback；
6. 只拒绝无法表示 categorical 状态的 zero-hot/multi-hot 编码；一旦 one-hot 合法，
   即使它违反数独行、列、宫规则，也保留为负相样本。

“纯 CIM”不意味着 CPU 完全不参与。职责边界为：

| 环节 | 执行方 | 是否影响严格口径 |
|---|---|---|
| 枚举 288 个正相终盘、求正相矩 | CPU | 允许 |
| 生成 factor Gumbel 扰动 | CPU | 允许 |
| categorical → QUBO → Ising → 整数矩阵 | CPU | 允许 |
| 对每个扰动问题产生硬件低能量候选 | **真实 CIM** | 纯 CIM 口径的核心 |
| 参考自旋解码、one-hot 检查 | CPU | 允许 |
| 正负相矩、梯度、Adam 更新 `K/B` | CPU | 允许 |
| Sudoku validator | CPU，仅作实验后诊断 | 不参与训练/候选选择 |

这次历史训练负相使用 factor perturb-and-MAP。它对 Ising 的 unary 与 pair factors 施加 Gumbel
扰动，再让 CIM 求每个扰动问题的低能量解。由于不是为每个完整状态独立添加
Gumbel，且硬件返回也不等同于精确数学 MAP，这是一种**近似、有偏的 Boltzmann
负相**。所以“候选全部来自真实 CIM”不能写成“获得了精确 Boltzmann 样本”。

## 3. 设备与证据边界

命令参数 `--cim-max-spins 1000` 控制本地编译器和打包器允许提交的矩阵上限，
`requested_device_profile="spqc-1000"` 是本地审计标签。当前 Kaiwu SDK 调用没有暴露
设备型号选择接口，结果记录也没有返回可独立核实的资源型号字段。因此：

- 可以确认训练成功提交并收到 **975×975** 矩阵的结果；
- 可以确认推理成功提交并收到 **990×990** 矩阵的结果；
- 两者都大于 550 spins，因而真实任务证明确实执行了 `>550-spin` 矩阵；
- 不能据此声称 SDK 已确认某个具体平台型号或“1000-bit 设备标签”；
- `device_resource_verified_from_platform` / `device_resource_verified` 均保持 `false`。

每个任务记录包含 task name、平台 task id、提交矩阵 SHA-256、返回结果 SHA-256、
提交/返回形状和耗时。训练的 85 个 task name、矩阵 hash、结果 hash 和平台 task id
均各自唯一，完整 task journal SHA-256 为：

```text
9886e1aa76920dde17cb804b8500f85132108a687f0caf7ee6aa31147c42a3d7
```

## 4. 数据、模型与训练目标

### 4.1 正相数据

标准 4×4 数独共有 288 个合法终盘。实验精确枚举全部终盘作为均匀正相：

```text
positive dataset: all-288-valid-4x4-solutions
typed-array SHA-256: d93107809b01a8711569f7de332e28854e4cb9b3bc81cf06571d553cadccceb7
```

这不是 train/test 切分。推理题的唯一目标终盘也属于这 288 个正相样本。

### 4.2 CRAM 能量模型

每个格子是一个 4 状态 categorical 变量，完整棋盘 \(x\in\{0,1,2,3\}^{16}\)。
模型对 16 个格子的全部无向对保存自由 pair table：

\[
E_\theta(x)
=\sum_{i=1}^{16}B_i(x_i)
+\sum_{1\le i<j\le16}K_{ij}(x_i,x_j).
\]

| 参数 | 形状 | 数量 |
|---|---:|---:|
| `K` | `(120, 4, 4)` | 1,920 |
| `B` | `(16, 4)` | 64 |
| 合计 |  | 1,984 |

最终参数为 FP64，L2 范数 4.871713，范围 `[-0.197484, 0.198386]`。

### 4.3 正相−负相更新

最大似然梯度使用充分统计量差：

\[
\nabla_\theta \mathcal L
=\mathbb E_{p_{\rm data}}[\nabla_\theta E_\theta(x)]
-\mathbb E_{p_\theta}[\nabla_\theta E_\theta(x)].
\]

正相对 288 个终盘精确平均；负相由当步真实 CIM 候选估计。CPU 计算两个矩、L2、
梯度裁剪并执行 Adam。CIM 不执行反向传播。

## 5. 数学编码与容量打包

### 5.1 categorical → QUBO → Ising

每格用 4 个 one-hot bit \(y_{i,a}\) 表示，并加入 one-hot penalty。固定约定为：

\[
E_Q(y)=c+q^\top y+\frac12y^\top Qy,
\]

\[
E_I(s)=c'-b^\top s-\frac12s^\top Ws,
\qquad y=(1+s)/2.
\]

参考自旋把线性场编入对称矩阵：

\[
E_{\rm device}(z)=-z^\top Mz=E_I(s)-c'.
\]

最终模型的离线映射审计中，288 个合法 one-hot 状态的 categorical→QUBO 最大误差
为 `3.73e-14`，QUBO→Ising 为 `1.30e-13`，Ising→参考自旋为 `7.12e-13`；任意
binary 状态的最大误差为 `2.16e-12`，参考自旋全局翻转误差为 0。

### 5.2 训练为何提交 975 spins

完整训练状态有 16 个格子，每格 4 bit：

\[
64\ \text{logical spins}+1\ \text{reference spin}=65\ \text{physical spins/block}.
\]

在 `--cim-max-spins 1000` 的本地打包约束下：

\[
\left\lfloor\frac{1000}{65}\right\rfloor=15,
\qquad 15\times65=975.
\]

因此每个训练任务打包 15 个扰动块，剩余 25 个位置不用。每步请求 60 个负样本，
理想情况下需要 4 个任务；发生 one-hot 拒绝时再提交完整新任务，故 20 步实际任务
数为 85，而不是理想值 80。

### 5.3 推理为何提交 990 spins

每道推理题固定 8 个 clues，只保留 8 个自由格：

\[
8\times4=32\ \text{logical spins},
\qquad 32+1=33\ \text{physical spins/block}.
\]

每题请求 30 个候选，恰好可打包：

\[
\left\lfloor\frac{1000}{33}\right\rfloor=30,
\qquad 30\times33=990.
\]

所以每道题只用 1 个真实 CIM 任务。三组 4 题校准运行的返回形状分别为
`(10, 990)`、`(10, 990)` 和 `(100, 990)`；16 题主评测的 16 个任务全部返回
`(100, 990)`。

## 6. 从零训练实验

### 6.1 配置

| 参数 | 值 |
|---|---:|
| 初始化 | `K=0, B=0, Adam=0` |
| steps | 20 |
| 每步接受负样本 | 60 |
| temperature | 1.0 |
| learning rate | 0.01 |
| L2 | 0.001 |
| gradient clip | 5.0 |
| parameter clip | 8.0 |
| seed | 20261128 |
| one-hot penalty | 8.0 |
| matrix scale | 16.0 |
| unary / pairwise perturbation scale | 0.2 / 0.9 |
| CIM task mode | Sampling |
| 每个任务返回行数 | 10 |
| 最大提交倍数 | 2 |
| 远端任务硬上限 | 160 |

初始 `K/B` typed-array SHA-256 为
`8d044f5f6e5469dcb68b20a8dc708724f78b24e1dd7b72322c12d93007a95ad4`。

### 6.2 每一步链路

```text
全零/上一步 K、B
  → CPU 精确计算 288 终盘正相矩
  → CPU 将当前模型编译为 QUBO/Ising
  → CPU 为每个 block 生成 factor Gumbel 扰动并量化
  → 15 个 65-spin block 打包成 975×975 整数矩阵
  → 真实 Kaiwu CIM Sampling 返回 10 行 packed spins
  → 每个 block 在 10 行中选择其整数能量最低者
  → 参考自旋解码，只拒绝非法 one-hot
  → CPU 计算负相矩并执行一次 Adam 更新
  → 原子保存 checkpoint 与完整任务证据
```

### 6.3 训练轨迹

| step | 正相均能 | 负相均能 | 正−负能量差 | pair MAE | unary MAE | 参数范数 | 累计任务 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.0000 | 0.0000 | 0.0000 | 0.0350 | 0.0490 | 0.4344 | 4 |
| 4 | -1.5549 | -0.5344 | -1.0205 | 0.0367 | 0.0573 | 1.4726 | 20 |
| 9 | -3.3906 | -0.8590 | -2.5316 | 0.0335 | 0.0453 | 2.6306 | 40 |
| 14 | -5.1563 | -1.6411 | -3.5152 | 0.0365 | 0.0604 | 3.7617 | 62 |
| 19 | -6.8454 | -1.9514 | -4.8939 | 0.0317 | 0.0375 | 4.8717 | 85 |

20 个 step 中，每步 60 个接受状态全部唯一；`negative_sudoku_valid_rate` 每步均为
0%。这些非法 Sudoku 状态没有被过滤，正是能量模型负相所需的反例。最终正相均能
比负相均能低 4.8939，说明训练已把合法终盘整体推向更低能量区域。

### 6.4 one-hot、任务与耗时审计

| 审计项 | 结果 |
|---|---:|
| 接受状态 | 1,200 |
| 提交 perturbations | 1,275 |
| one-hot 合法 | 1,249 |
| one-hot 非法 | 26 |
| 汇总 one-hot 合法率 | 97.96% |
| 真实 CIM 任务 | 85 |
| 每步任务数 | 最小 4，平均 4.25，最大 6 |
| 单任务耗时 | 最小 18.95 s，中位 25.10 s，平均 26.15 s，最大 58.73 s |
| SDK 任务累计耗时 | 2,222.90 s |
| 训练记录墙钟时间 | 2,354.77 s |
| 训练整数矩阵范围 | `[-84, 4]` |
| 最大反量化误差 | 0.03125 |

训练由 checkpoint/resume 跨网络中断继续；恢复时保留同一 run id、模型、Adam、步数、
随机数与累计任务证据，没有重做已完成更新，也没有用软件样本补齐。

## 7. 最终模型离线审计

离线审计不提交新远端任务，只读取冻结 checkpoint：

| 审计 | 结果 |
|---|---:|
| 288 合法终盘能量 | min `-8.8088`，mean `-7.1773`，max `-5.5529` |
| 4,608 个单格条件 top-1 | 4,581（99.41%） |
| 条件正确类 margin | min `-0.1634`，mean `0.7235` |
| 13,824 个单格破坏能量升高 | 13,797（99.80%） |
| 单格破坏能量增量 | mean `1.0154` |
| 100,000 随机棋盘能量 | mean `-1.0895` |
| 随机棋盘低于最低合法能量 | 0 / 100,000 |
| 随机棋盘低于最高合法能量 | 18 / 100,000（0.018%） |

这些结果与训练能量差一致：20 步真实 CIM 负相训练已经形成清晰的数独能量结构。
审计不是对全部 \(4^{16}\) 状态的穷举证明，但单格邻域是穷举检查，随机全局检查
另覆盖了 100,000 个状态。

## 8. 纯真实 CIM 推理：校准与主评测

### 8.1 共用协议

- 全部使用同一冻结 checkpoint，每题 8 clues；三次校准使用同一 4 题，主评测使用
  不同 suite seed 的 16 题；
- 每道题在 288 个终盘中恰有 1 个匹配解；
- clues 精确消元后编译 33-spin 条件问题；
- 每题提交一个 990×990 整数矩阵；
- 每题返回 30 个 one-hot categorical 候选；
- 最终输出严格取**学得浮点能量最低**的候选；
- Sudoku 合法性和目标答案不参与候选筛选、修复或最终选择；
- 无 Gibbs、SA、local search、repair 或 fallback。

### 8.2 三次 4 题校准 smoke

| 运行 | 扰动 | scale | Sampling rows | 准确/合法 | 合法候选 | 真机任务 | 墙钟时间 |
|---|---:|---:|---:|---:|---:|---:|---:|
| T=1 factor perturb-MAP | unary 0.2 / pair 0.9 | 16 | 10 | 0/4 | 0/120 | 4 | 117.52 s |
| 无扰动 MAP | 0 / 0 | 16 | 10 | 1/4 | 10/120 | 4 | 118.35 s |
| 无扰动 MAP | 0 / 0 | 24 | 100 | **4/4** | **67/120** | 4 | 142.53 s |

三组任务的 one-hot 解码率均为 100%，提交宽度均为 990 spins。

### 8.3 校准后配置的 4 题结果

| # | 题面 | 唯一解/输出 | 合法候选 | 该题时间 |
|---:|---|---|---:|---:|
| 0 | `2....1.21.3.43.1` | `2413314212344321` | 3/30 | 49.25 s |
| 1 | `2.14.12.14..3...` | `2314412314323241` | 20/30 | 31.39 s |
| 2 | `.43.3..12...41.3` | `1432324123144123` | 22/30 | 31.25 s |
| 3 | `1342...1.2..3.2.` | `1342243142133124` | 22/30 | 30.64 s |

四题的正确答案都进入候选集，并且都是各自候选集中学得能量最低的状态。因此 4/4
不依赖 Sudoku oracle 选答案。

### 8.4 独立 16 题主评测

为避免把用于确定量化尺度和 Sampling 返回数的 4 道题继续当作最终评测，冻结
`scale=24`、Sampling 100 行、无扰动、energy-only 选择的全部配置，再以
`suite_seed=20261129` 生成 16 道不同的 8-clue 唯一解题。主评测不再调参。

| 主评测指标 | 结果 |
|---|---:|
| 唯一解题数 | 16 |
| 最终输出正确且合法 | **14 / 16（87.5%）** |
| 正确目标进入候选集 | **15 / 16（93.75%）** |
| one-hot 候选 | 480 / 480（100%） |
| Sudoku 合法候选 | 250 / 480（52.08%） |
| 候选去重后状态数（逐题求和） | 121 |
| 真实 CIM 任务 | 16 |
| 提交/返回形状 | 16 × `990×990` / 16 × `(100,990)` |
| 最大反量化误差 | 0.02083 |
| 墙钟时间 | 524.30 s |
| SDK 任务累计时间 | 508.42 s |

逐题结果如下；“命中”只表示正确终盘出现在 30 个候选中，“输出正确”还要求它被
原始浮点 CRAM 能量排在最低：

| # | 题面 | 输出正确 | 目标命中 | 合法候选/30 |
|---:|---|:---:|:---:|---:|
| 0 | `..1..3.4.1..3241` | ✓ | ✓ | 26 |
| 1 | `..4.2.13..3.132.` | ✓ | ✓ | 11 |
| 2 | `3124.21..4..1...` | ✓ | ✓ | 20 |
| 3 | `132..2..2431....` | ✓ | ✓ | 16 |
| 4 | `4.131.4.....243.` | ✓ | ✓ | 13 |
| 5 | `.413..244...1.4.` | ✓ | ✓ | 1 |
| 6 | `..43....231.4.32` | ✓ | ✓ | 23 |
| 7 | `3214.1.2.4.3....` | ✗ | ✗ | 0 |
| 8 | `...4.12.3...1432` | ✓ | ✓ | 13 |
| 9 | `.3422.3...1...23` | ✓ | ✓ | 13 |
| 10 | `134..4..3..4..31` | ✓ | ✓ | 27 |
| 11 | `43...13.3..21..3` | ✓ | ✓ | 30 |
| 12 | `421...2.3.4...31` | ✓ | ✓ | 26 |
| 13 | `4..3321..3.22...` | ✓ | ✓ | 21 |
| 14 | `3..2.2.3.4311...` | ✓ | ✓ | 7 |
| 15 | `.23..41.4..1..43` | ✗ | ✓ | 3 |

两个失败来自不同环节，因而可以把候选生成能力和模型排序能力分开：

- **case 7：硬件搜索/单任务候选预算未命中。** 对 8 个自由格的 \(4^8\) 个条件
  状态事后穷举，目标终盘在原始浮点能量和 scale=24 整数量化目标下都是全局最小；
  其浮点能量为 `-7.03605`，低于本次 30 个候选中的最低值 `-6.58170`，但真实 CIM
  的一个任务没有返回目标，故无法由后续 energy-only 选择恢复。
- **case 15：模型能量排序失败。** 正确终盘已出现 3 次，浮点能量为 `-7.18575`；
  学得模型把非法棋盘 `2234341243211243` 排到 `-7.27193`，整数量化目标也保持这一
  错误次序。energy-only 按预先冻结的规则选出非法棋盘。这不是候选未覆盖，也不是
  Sudoku validator 参与选择造成的。

主评测中的 16 个 task name、提交矩阵 hash、返回结果 hash 和平台 task id 均唯一，
所有任务 `checkpoint_preexisting=false`，one-hot 解码率均为 100%。结果目录为
`outputs/pure-cim-map-scale24-n100-eval16-20261128b/`。

## 9. 4 题校准如何确定最终配置

第一组 T=1 推理沿用了训练时的 factor perturbation。扰动目标是覆盖近似分布，而
不是稳定求条件 MAP；本次 120 个候选均不是合法终盘。去掉扰动后，scale=16 的
MAP 已在第 0 题命中，但其余三题仍没有出现正确候选。

整数化使用：

\[
M_{\rm int}=\operatorname{round}(\text{scale}\cdot M),
\qquad
\widehat M=M_{\rm int}/\text{scale}.
\]

scale=16 时量化步长为 `1/16=0.0625`，单系数最大舍入误差上界约为 `0.03125`；
本次四题实测最大误差为 0.03123。条件消元后的学得相互作用较小，scale=16 的无扰动
矩阵范围为 `[-67, 0]`，部分正向小系数被舍入为 0，细小能量次序会被压缩。

scale=24 时步长降为 `1/24≈0.04167`，四题实测最大误差降到 0.02065；整数矩阵范围
扩大到 `[-101, 1]`，仍在 signed int8 的 `[-128,127]` 内，同时保留了更多小系数和
能量间隔。每个任务的 Sampling 返回行数又从 10 增加到 100，代码会对每个 block
选择整数能量最低的一行，因而更有机会取得该量化问题的低能量解。

这组校准结果与“更细量化 + 更强内部最低能量搜索”一致。不过 scale 和返回行数是
同时改变的，当前对照不能把 1/4→4/4 的提升单独归因给某一个变量。若要做因果
消融，应再补 `scale=24,n=10` 与 `scale=16,n=100` 两组。冻结该配置后的独立 16 题
结果为 14/16，避免了把校准集 4/4 当作最终准确率。

## 10. 最终推理方案

当前 4×4、8-clue 任务采用下面的确定协议：

```text
输入题面 clues
  → 精确代入固定格，得到 8 个自由 categorical 变量
  → 编译 one-hot QUBO / Ising / 参考自旋矩阵
  → one-hot penalty = 8，关闭 factor perturbation
  → matrix scale = 24，signed-int8 量化
  → 30 个相同 33-spin MAP block 打包为 990×990
  → 真实 Kaiwu CIM Sampling，每个任务返回 100 行
  → 每个 block 取整数设备能量最低行
  → 解码 30 个 one-hot 候选
  → 用原始浮点 CRAM 能量选择全局最低候选
  → Sudoku validator 只在输出后报告正确性
```

这是一条纯真实 CIM 候选生成的**条件 MAP 推理**方案，不再将 factor perturbation
解释为必要的推理组件。factor perturb-and-MAP 只描述本报告中的旧训练；后续训练
改为保留每个 perturbation block 的全部合法 Sampling 返回行并按重复频次统计。

## 11. 复现命令

以下命令在 `CIM/cram4x4_cim/` 下执行。许可只通过进程环境提供；不要把凭据写入命令、
Markdown 或 checkpoint。若本机代理干扰 Kaiwu 许可下载，只对当前 Kaiwu 子进程移除
代理环境变量。

### 11.1 从零真实 CIM 负相训练

下面命令记录的是旧 `blockwise-min` 运行参数，只能配合旧 commit/旧 checkpoint
解释，不能复现当前 `all_returned` 训练语义。当前脚本默认
`--cim-sample-number 2000`，且不会再从每个 block 中挑最低能量行。

```bash
PYTHONPATH=src python scripts/run_real_cim_from_scratch.py \
  --confirm-remote \
  --run-id purecim1000_main_20261128a \
  --cim-max-spins 1000 \
  --cim-task-mode sampling \
  --cim-sample-number 10 \
  --steps 20 \
  --negative-samples 60 \
  --onehot-penalty 8 \
  --matrix-scale 16 \
  --unary-scale 0.2 \
  --pairwise-scale 0.9 \
  --learning-rate 0.01 \
  --l2 0.001 \
  --gradient-clip 5 \
  --parameter-clip 8 \
  --temperature 1 \
  --seed 20261128 \
  --maximum-submission-factor 2 \
  --max-remote-tasks 160 \
  --output outputs/train-cim-real-from-scratch-1000-main-20261128a
```

输出目录非空时脚本会拒绝新运行。要从本运行 checkpoint 恢复，需保持训练配置一致，
并增加 `--resume outputs/.../checkpoints/latest.pt`；总 `--steps` 和明确审核后的累计任务
上限可以增加。

### 11.2 独立 16 题纯 CIM MAP 主评测

```bash
PYTHONPATH=src python scripts/run_pure_cim_inference.py \
  --confirm-remote \
  --checkpoint outputs/train-cim-real-from-scratch-1000-main-20261128a/model.pt \
  --run-id purecimmap24n100_eval16_20261128b \
  --puzzles 16 \
  --clues 8 \
  --suite-seed 20261129 \
  --evaluation-seed 91300 \
  --samples 30 \
  --cim-max-spins 1000 \
  --cim-sample-number 100 \
  --onehot-penalty 8 \
  --matrix-scale 24 \
  --unary-scale 0 \
  --pairwise-scale 0 \
  --maximum-submission-factor 4 \
  --max-remote-tasks 64 \
  --output outputs/pure-cim-map-scale24-n100-eval16-20261128b
```

这些命令会创建远端任务并消耗配额。run id 和输出目录必须唯一，避免把旧缓存误当成
新实验。

## 12. 产物索引

### 12.1 训练

- `outputs/train-cim-real-from-scratch-1000-main-20261128a/model.pt`：最终模型；
- `.../metrics.json`：20 步完整训练轨迹与每步任务证据；
- `.../run_summary.json`：谱系、预算、资源证据和最终摘要；
- `.../pure_cim_model_audit.json`：冻结模型、映射、任务唯一性离线审计；
- `.../checkpoints/initial.pt`：更新前全零模型；
- `.../checkpoints/step_0000.pt`～`step_0019.pt`：逐步原子 checkpoint；
- `.../kaiwu_checkpoints/`：85 个任务的原始返回缓存与平台 task id。

### 12.2 推理

- `outputs/pure-cim-inference-1000-main-20261128a/`：T=1、scale=16、n=10；
- `outputs/pure-cim-map-1000-main-20261128a/`：MAP、scale=16、n=10；
- `outputs/pure-cim-map-scale24-n100-main-20261128a/`：4 题校准 smoke，MAP、
  scale=24、n=100；
- `outputs/pure-cim-map-scale24-n100-eval16-20261128b/`：冻结配置后的独立 16 题
  主评测，14/16；
- 每个目录中的 `REPORT.md`、`results.json`、`results.csv`、`run_manifest.json` 和
  `kaiwu_checkpoints/` 共同构成逐题与逐任务证据。

## 13. 可复核主张

本轮证据支持以下精确表述：

> 一个 1,984 参数的 4×4 categorical CRAM 从全零开始完成了 20 步训练；所有 1,200
> 个负相状态均由 85 个真实 Kaiwu CIM 任务产生，未使用软件负相或后处理搜索。冻结
> 模型在 288 个合法终盘上的单格条件 top-1 为 99.41%。使用真实 CIM、990-spin 条件
> 矩阵、scale=24 和每任务 100 行返回进行 MAP 推理时，独立新种子的 16 道 8-clue
> 唯一解题中正确输出 14 道（87.5%），目标候选命中 15 道（93.75%）。

证据不支持把这一结果表述为精确 Boltzmann 训练、未见终盘泛化、1000-bit 平台型号
已由 SDK 确认，或大规模数独上的性能结论。
