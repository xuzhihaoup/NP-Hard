# 9×9 正式真机训练：固定尺度配置审计

## 已执行正式实验的状态

本文件最初用于提交前设计；正式实验后来采用相同的固定量化核心，但把单任务返回
行数改为 `100`，并对每个扰动矩阵做 `3` 次预注册真机重复。实际 run 为：

```text
run_id                  = cram9x9_eqc_s48_r8_p8_n100_r3_20261203a
planned steps           = 30
accepted updates        = 14（step 0..13）
rejected before update  = step 14
observed remote tasks   = 360（15 steps × 8 perturbations × 3 repeats）
sample_number           = 100
```

step 14 的严格 one-hot 率为 `1083/2400=45.125%`，低于预注册的 50% 门，
且保留数低于 1200；因此没有更新参数，也没有继续按质量选择重试。最终模型是 step 13
的最后接受状态，正式终态为 `quality_gated_early_stop`，不是“30 步完成”。完整结果见
`REAL_CIM_9X9_TRAINING_INFERENCE_REPORT.md`。

## 正式配置结论

正式训练建议使用：

```text
reference_spins R       = 8
quantization_scale      = 48（训练全程固定）
onehot_penalty P        = 8
synchronization gamma   = 254 / 48 = 5.291666666666667
unary_scale             = 0.2
pairwise_scale          = 0.9
temperature             = 1
sample_number           = 100
perturbations_per_step  = 8
hardware repeats        = 3 / perturbation
n_train                 = 1000
steps                   = 30
learning_rate           = 0.1
l2                      = 1e-3
gradient_clip           = 5
parameter_clip          = 4
```

这不是把 A/B 胜出的 `scale=16, P=24` 原样拿来训练。两组配置的约束部分提交为
完全相同的整数系数，但 `scale=48` 给学习得到的 `K/B` 和 factor-Gumbel 扰动提供
三倍整数分辨率，避免训练刚开始时 learned `K` 整体消失。

本文件中的尺度重编译只在本地运行，没有提交新的远端任务。

## 1. A/B 真机结果选择哪个 penalty

固定整数 penalty 实验的 24 个任务已经全部完成，每个条件 8 个任务、每个任务 50
行，所有返回行都进入分母：

| 同格 one-hot 整数边 | pooled one-hot 合法率 | pooled reference 对齐率 | 单任务最低合法率 |
|---:|---:|---:|---:|
| -64 | 56.75% | 91.25% | 20% |
| **-96** | **84.50%** | **97.75%** | **20%** |
| -127 | 63.75% | 88.25% | 10% |

因此正式训练采用 `-96`，而不是把 penalty 推到 int8 边界。原始证据位于
`outputs/fixed-integer-penalty-ab-dry-run-20261202a/results.json`。

## 2. 为什么是 P=8、scale=48、gamma=254/48

9 值 one-hot、8 个参考自旋时，三类固定系数为：

\[
M_{\rm onehot}=-\frac P4,
\qquad
M_{\rm bit,ref}=-\frac{P(D-2)}{4R},
\qquad
M_{\rm ref,ref}=\frac\gamma2.
\]

代入 `D=9, R=8, P=8, scale=48, gamma=254/48`：

| 分量 | 浮点矩阵系数 | 提交整数 |
|---|---:|---:|
| 同格 one-hot 边 | -2 | **-96** |
| one-hot 的 logical-reference 基线 | -1.75 | **-84** |
| reference-reference 同步边 | 127/48 | **+127** |

这三项与 A/B 中胜出的 `scale=16, P=24, gamma=15.875` 逐项相同。区别只在学习
项和扰动项：它们在固定 `scale=48` 下有三倍整数分辨率。

对 canonicalized categorical `K`，跨格候选边大致满足：

\[
M_K=-K/8,
\qquad
q_K=\operatorname{round}(-6K).
\]

Adam 第一次更新在旧轨迹中通常把非零 `K` 推到约 `0.1`，所以 `scale=48` 时
`round(0.6)` 已能留下整数边；`scale=16` 时只有 `round(0.2)=0`。

## 3. learned K 存活率的离线代理审计

把旧真机训练 checkpoint 重新 canonicalize 并编译成同样的 `-96/-84/+127` 固定
约束，只改变解释尺度，得到：

| scale | P | gamma | 首次更新后 learned-K 边存活率 | step 3 learned-K 边存活率 |
|---:|---:|---:|---:|---:|
| 16 | 24 | 15.875 | **0.00%** | 15.45% |
| 32 | 12 | 7.9375 | 6.37% | 47.22% |
| 40 | 9.6 | 6.35 | 10.62% | 59.47% |
| **48** | **8** | **5.2916667** | **14.11%** | **68.03%** |
| 56 | 6.8571 | 4.5357 | 16.60% | 74.17% |
| 64 | 6 | 3.96875 | 20.05% | 78.61% |

`56/64` 的分辨率更高，但会更快消耗负方向余量；训练要跑 30 步，固定 `48` 是
分辨率和后续参数增长余量之间更保守的选择。

### 3.1 为什么不采用 scale=96 的“扰动等效”方案

另审计了下面的候选：

```text
scale=96, P=4, gamma=254/96, unary=0.1, pairwise=0.45
```

在零模型上，它与推荐的 `scale=48, P=8, gamma=254/48, unary=0.2,
pairwise=0.9` 生成相同强度的整数约束和整数扰动。8 个 seed 的零模型统计也完全一致：
跨格边存活率均值 30.876%，reference-field 扰动存活率均值 78.09%，整数范围约
`-99…127`。

学习参数出现后，scale=96 确实提高分辨率，但快速耗尽 int8 余量：

| checkpoint 代理 | 配置 | 整数范围（8 seeds） | cross 存活率均值 | 全矩阵 nonzero→zero 均值 | learned-K 专项存活率 |
|---|---|---:|---:|---:|---:|
| 首次更新后 | scale 48 | -99…127 | 39.20% | 58.83% | 14.11% |
| 首次更新后 | scale 96 | -105…127 | 49.82% | 48.55% | 33.03% |
| step 3 | scale 48 | -102…127 | 68.02% | 30.95% | 68.03% |
| step 3 | scale 96 | **-118…127** | 85.16% | 14.36% | 87.98% |

scale=96 在旧 step 3 已只剩 10 个负向整数档位；其无扰动矩阵在旧 step 1/2/3 的
最小值也已经依次达到 `-110/-115/-116`。因此它很可能在后续几步内溢出，不能作为
30 步训练全程固定尺度。最终仍选 scale=48；scale=96 只适合短期量化诊断。

## 4. 带 0.2/0.9 factor-Gumbel 时的范围

使用固定 seed 对零模型、旧 step-0、旧 step-3 checkpoint 编译一份扰动矩阵：

| 模型代理 | 整数范围 | 跨格浮点非零边的整数存活率 | 全矩阵 nonzero→zero 率 |
|---|---:|---:|---:|
| K=B=0 | -98…127 | 30.74% | 67.02% |
| 首次更新后 | -98…127 | 39.24% | 58.80% |
| step 3 | -101…127 | 67.94% | 31.03% |

零模型的 8 个独立扰动块中，扰动相对固定约束的整数增量为：

- logical-reference：约 `[-6,+7]`；
- logical-logical：约 `[-3,+4]`。

所以初始矩阵没有 int8 溢出，而且扰动确实进入整数矩阵。大量
`nonzero→zero` 主要是极小的 dense pair-factor 扰动，不应与 learned-K 全部消失混为
一谈；两者必须分别记录。

## 5. 训练预算

每个完整扰动块占：

\[
729+8=737\text{ spins}.
\]

1000-spin 真机每个任务只能放 1 个 block。因此：

```text
8 perturbations × 3 repeats / step = 24 remote tasks / step
30 planned steps                    = 720 planned remote tasks
100 rows / task                     = 72,000 planned raw returned rows
```

72,000 行不是 72,000 个独立 Gumbel 扰动；若 30 步全部执行，独立扰动矩阵只有
`30×8=240` 份，每份矩阵预注册重复提交 3 次。一次任务的 100 行共享同一份扰动，
但其重复频率全部保留，用于该扰动 Hamiltonian 的经验分布。

实际运行在 step 14 门控终止，因此共观察 `15×24=360` 个任务、36,000 行；其中
接受的 step 0..13 占 336 个任务、33,600 行，拒绝的 step 14 占 24 个任务、2,400 行。

`n_train=1000` 本身只占很小内存和 CPU 时间，不是瓶颈。每一步还会做独立数字置换
增强，所以没有必要为了省真机时间继续缩小正相；真机预算由扰动任务数决定。

## 6. 提交前和更新前门控

### 6.1 矩阵门控（任何远端提交之前）

- 固定 scale 必须精确等于 48；
- exact zero→nonzero 必须为 0；
- 所有整数必须落在 `[-128,127]`；
- one-hot 边和 reference 同步边存活率必须为 1；
- logical-pair 扰动存活率至少 0.25；
- submitted cross-variable（learned K + pairwise 扰动）边存活率仅作诊断，不作为
  learned-K 门控；
- reference-field 扰动存活率至少 0.70；
- 全矩阵 nonzero→zero 率不得超过 0.75；
- learned-K 专项存活率使用“加扰动前的 base encoded K”计算：K 全零时非零边数为 0、
  存活率按 1.0 处理；量化 warmup 的前 4 步至少 0.10，warmup 后至少 0.60。不能
  只用“扰动+模型”的 submitted cross 指标冒充 learned-K 存活。

### 6.2 真机返回门控（optimizer 更新之前）

- whole-step 严格 one-hot 合法率至少 0.50；
- 每个 block 合法率至少 0.10；
- whole-step reference 对齐率至少 0.90；
- 每个 block reference 对齐率至少 0.70；
- 24 个任务共返回 2,400 行，至少保留 1,200 个严格合法负相状态；
- 每个扰动簇（同一扰动的 3 次预注册重复）至少保留 30 行；
- 仍然禁止 post-CIM Gibbs、局部修复、Sudoku oracle 筛选和 best-of-N；
- 任一门控失败，整步在更新前终止，不挑走坏任务后只保留好任务，也不在同一 run 中
  选择性重抽。

这些阈值兼顾 A/B 中 `-96` 的 pooled 84.5% 与单任务最低 20%：允许已观察到的硬件
波动，但不允许一次明显退化的整步更新污染 checkpoint。

## 7. 运行策略

训练仍按一次只新增 1 个 step 的方式执行并 checkpoint：

1. 对下一步的精确矩阵做 `--preflight-only`；
2. preflight 通过后按 randomized complete-block 顺序提交该步 24 个任务（8 个扰动
   × 3 次预注册重复，同一扰动的 3 次重复使用完全相同的整数矩阵）；
3. 真机证据门控通过后更新一次 Adam；
4. 保存 checkpoint、完整 raw rows、矩阵和 task record；
5. 用 `--resume --steps-this-invocation 1` 进入下一步。

原设计计划在 step 1、5、10、20、30 做固定验证集离线诊断；本次 run 在 step 14
已经由预注册质量门终止，因此没有 step 20/30。后续实验即使 learned-K 存活率或
peer/non-peer 分类看似平台化，也必须额外通过 held-out 真解/负样本能量分离门；不能
只凭训练 loss、peer 分类或某一个数独推理成功宣称训练完成。
