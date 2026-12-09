# 9×9 CRAM 结构化真机 CIM 继续训练报告

> 实验日期：2026-12-03  
> 正式 run：`cram9x9_cont_s48_l1_lr001_20261203a`  
> 状态：10 个预注册训练 step 全部接受，240 个计划真机任务全部形成可审计证据，冻结开发集选择 `step 9`

## 1. 结论摘要

本轮 9×9 训练已经完整结束，主要结论如下。

1. 这不是从随机参数开始的 **from-zero 训练**，也不是对旧 run 原地追加 step。它是一个新的、独立编号的 **structure-informed continuation**：从已冻结父模型只读取 `K/B`，重置优化器、随机数、step、history 和任务计数，然后利用第一阶段已经识别出的 Sudoku peer 拓扑清除有害的 nonpeer 因子。
2. 训练正相使用 `2997` 个去重、合法的 9×9 完整终盘。负相完全来自真实 Kaiwu CIM：没有 Gibbs 矫正、局部修复或 Sudoku oracle 过滤，也没有从每批样本中只挑最低能量者。
3. 正式配置完成 `10` 个接受 step；每步 `8` 个扰动、每个扰动 `3` 次真机重复，共 `24` 个任务；总计 `240` 个任务。没有质量重试。
4. 冻结的 1000 个 `dev10k` 终盘是**开发/模型选择集**，不是最终 test。它只用于比较 `initial.pt` 与 10 个 step checkpoint；旧正式推理使用的 5 个索引在选择阶段被排除。
5. 开发集条件 top-1 准确率从初始化的 `54.3062%` 单调提高到 `61.2358%`；条件 NLL 从 `1.372416` 单调下降到 `1.140610`；平均真值 margin 从 `+0.202244` 单调提高到 `+0.577203`。因此按预注册规则选择 `step 9`，推理准备门 `accuracy >= 0.50` 且 `mean margin >= 0` 通过。
6. 训练中报告的 one-hot 合法率是 **CIM 负相样本的编码质量指标**，不是数独解题准确率。本轮每步总体 one-hot 合法率为 `63.9583%` 至 `88.3750%`，所有 step 均通过 `50%` 总体门和 `10%` 单扰动块门。
7. step 3 发生过一次 Kaiwu SDK 结果下载/交付停滞。恢复从最后持久化的 step 2 精确继续：两个 slot 读取本地 SDK checkpoint，一个 slot 取回已经远端完成的结果，没有二次提交。最终审计仍是 `240` 个唯一任务、`0` 次质量重试。
8. 最终开发集选择模型为 `selected_model.pt`，文件 SHA-256 为 `b550bc3456bb4dcfa0244deb16902ea91a85de3cee736b48eed62eb2b9f5c0bf`，参数摘要为 `dccb2acd641c1dd39f05ea63852e520ea83dcd0f84bc44e2a1624aecae9bdb0d`。

正式训练证据位于 [`outputs/train-cont-s48-r8-p8-n100-r3-lr001-l1-2-20261203a/`](outputs/train-cont-s48-r8-p8-n100-r3-lr001-l1-2-20261203a/)。

## 2. 实验性质：为什么叫结构化继续训练

### 2.1 父模型与新 run 的关系

父 run 是：

```text
cram9x9_eqc_s48_r8_p8_n100_r3_20261203a
```

父模型最后接受到 step 13；旧 step 14 在参数更新前因为 `1083/2400 = 45.125%` 的 one-hot 合法率未过质量门而被拒绝。父模型文件与参数摘要分别为：

```text
parent model SHA-256     d397d0597c3a149cd9ad43c77c59b3600d381bf35a7520b35788643f0039b4ea
parent parameter SHA-256 820db91ea923345be620f2ee78626004b769c4ec282e674db7a3542dd353e1fd
```

新 run 只加载父模型的 `K` 与 `B`。以下状态全部重新开始：

- Adam optimizer：不加载父状态；
- RNG：重置为子 run seed `20261205`；
- history：清空；
- step：重置到 `-1`，随后从新 step 0 开始；
- 远端任务计数：重置为 0。

所以它不是旧 run 的普通 `--resume`，也不能将两段 step 拼成一次不间断训练。

### 2.2 为什么引入 Sudoku peer 结构

父 step 13 在冻结开发集上的局部条件预测表现是：

| 模型状态 | 条件 top-1 | 条件 NLL | 平均 margin | nonpeer `mean(abs(K))` |
|---|---:|---:|---:|---:|
| 原父模型 | 31.10% | 3.7610 | -2.5021 | 0.4371 |
| nonpeer `K` 清零 | 54.31% | 1.3724 | +0.2022 | 0 |

父模型自身的 pair-table 分数最大断层恰好将全部 `3240` 个无序格子对分成 `810` 个强 pair 和 `2430` 个弱 pair；这 `810` 个强 pair 与标准 9×9 数独同行、同列或同宫的 peer 图完全一致。这表明第一阶段实际上学到了正确拓扑，但稠密 nonpeer 参数随后累积成了有害能量项。

因此新 run 采用的不是“已知规则直接替代学习”，而是：

1. 保留父模型已经学出的 `810` 个 peer pair table 与全部 `B`；
2. 对 `2430` 个 nonpeer pair table 的 `196830` 个元素执行一次阈值 `1.5` 的 soft-threshold；
3. 因父 nonpeer 最大绝对值只有 `1.4065364`，该操作将其全部精确清零；
4. 每个已接受 Adam 更新后，再对 nonpeer 元素执行 `lambda=2.0` 的 proximal L1，单步阈值为 `0.01 × 2.0 = 0.02`。

整个模型仍保留 `3240 × 9 × 9` 的 `K` 参数化，但训练过程中 nonpeer 权重被结构先验约束为零。因此，正式口径必须是 **structure-informed continuation/fine-tuning**，不能写成“从零开始的稠密 CRAM 学习结果”。

离线决策依据见：

- [继续训练方案](CONTINUATION_TRAINING_PLAN.md)
- [离线校准报告](CONTINUATION_OFFLINE_CALIBRATION.md)

## 3. 数据划分

### 3.1 训练数据

训练数据由三个官方训练分片稳定拼接后，按完整答案去重：

| 项目 | 数值 |
|---|---:|
| 原始行数 | 3000 |
| 重复终盘 | 3 |
| 去重后训练终盘 | 2997 |
| 合法完整终盘 | 2997/2997 |

训练文件：

```text
data/frm/continuation/train-s012-unique.npz
SHA-256: 39b1ac8f3c5eb3febbb7f289690cb9d11a1006237b8b50b37d2cc6ae14cad4a9
```

稳定来源行映射和源文件哈希见 [CONTINUATION_DATASET_MANIFEST.json](CONTINUATION_DATASET_MANIFEST.json)。训练时还执行数字标签随机置换增强；它只重命名 1～9，不改变行、列、宫约束结构。

### 3.2 冻结开发集

checkpoint 选择使用 `data/frm/dev10k/dev.npz` 中按 seed `20261205` 冻结的 1000 个完整终盘：

```text
dev10k file SHA-256       a2a215547ed74ff013db09841392c55472a113713f1484235af3e14a4ed45a35
validation indices SHA-256 03ac4f7be3e6ae9752167825bf49acbd38a80ceb49d707aee3d6586a29c97ad7
```

冻结时明确排除旧正式推理的 5 个索引：

```text
[3522, 5921, 6133, 8014, 9750]
```

这 1000 个终盘属于开发集，因为它们参与了 checkpoint 排名和模型选择；不能把本报告的 `61.2358%` 写成最终 test 准确率。

## 4. 模型与训练目标

9×9 categorical CRAM 的离散能量为：

\[
E_\theta(x)
=
\sum_{i<j}K_{ij}(x_i,x_j)
+
\sum_i B_i(x_i).
\]

其中：

- `81` 个格子，每格 `9` 个类别；
- `3240 = 81×80/2` 个无序格子对；
- `K` 形状为 `(3240, 9, 9)`；
- `B` 形状为 `(81, 9)`；
- 参数总数为 `263169`。

负对数似然的梯度需要比较数据正相与模型负相的统计矩：

\[
\nabla_\theta \mathcal L
=
\mathbb E_{p_{data}}[\nabla_\theta E_\theta]
-
\mathbb E_{p_\theta}[\nabla_\theta E_\theta].
\]

本轮的正相来自 2997 个真实终盘，负相由真实 CIM 近似采样。对 `B_i(a)`，比较真实棋盘与 CIM 样本中“格子 `i` 取值 `a`”的频率；对 `K_ij(a,b)`，比较两类样本中“格子对 `(i,j)` 同时取 `(a,b)`”的频率。

## 5. 真机负相到底怎么生成

### 5.1 从 categorical 能量到 CIM

完整 9×9 状态使用 `81×9 = 729` 个 one-hot logical bit。每个真机 block 再加入 `8` 个同步 reference spin，所以：

```text
729 logical spins + 8 reference spins = 737 physical spins
```

它小于 `spqc-1000` 的 1000-spin 上限，但一项任务不能再放入第二个完整 block，因此每个任务提交一个扰动 block。

正式量化固定为：

| 配置 | 值 |
|---|---:|
| fixed zero-preserving scale | 48 |
| one-hot penalty | 8 |
| one-hot 整数耦合 | -96 |
| reference spins | 8 |
| synchronization penalty | 5.291666666666667 |
| 整数矩阵范围 | `[-96, 127]` |
| unary Gumbel scale | 0.2 |
| pairwise Gumbel scale | 0.9 |
| CIM task mode | sampling |

正式 step 0 前执行了与训练相同编译路径的离线预检，没有远端提交。结果为：

| 预检量 | 结果 |
|---|---:|
| 8 个扰动块 | 通过 |
| int8 范围 | `[-96,127]` |
| 精确零泄漏 `0→nonzero` | 0 |
| one-hot edge survival | 1.0 |
| reference-sync survival | 1.0 |
| learned-K survival 最小值 | 0.882472 |
| pair perturbation survival 最小值 | 0.327115 |
| reference-field survival 最小值 | 0.779150 |
| 最大 `nonzero→zero` 比例 | 0.531108 |

预检证据见 [`preflight.json`](outputs/preflight-cont-s48-r8-p8-n100-r3-lr001-l1-2-step0000-20261203a/preflight.json)。

### 5.2 每一个训练 step

每个 step 的过程是：

1. 对 2997 个真实终盘做数字置换增强，并计算正相矩；
2. 用当前 `K/B` 编译 8 个独立 Gumbel 扰动矩阵；
3. 每个扰动执行 3 次预注册真机重复，每次返回 100 行；
4. 因此每步得到 `8×3×100 = 2400` 个候选行，使用 24 个远端任务；
5. 先严格拒绝 reference spins 不一致的行，再拒绝非法 one-hot 编码；
6. 每个扰动 cluster 内保留**全部**合法返回行及其经验重复次数；
7. 先在 cluster 内归一化，再让 8 个扰动各占总负相质量的 `1/8`；
8. 用加权负相矩与正相矩形成梯度；
9. 只有本 step 的全部质量门通过后，才执行 Adam、gradient clip、parameter clip 和 nonpeer proximal；
10. 保存 step checkpoint、任务记录、原始返回与样本来源 sidecar。

这个估计器是 `equal-perturbation nested Monte Carlo`。它不是把所有行简单池化，也不是每个扰动只取一个最低能量态的 Perturb-and-MAP。

### 5.3 “纯真实 CIM 负相”的准确含义

本轮满足：

- `all_returned_samples_used = true`：满足 reference 和 one-hot 编码门的所有行都进入统计；
- `post_cim_gibbs_sweeps = 0`；
- `post_cim_local_moves = 0`；
- `sudoku_oracle_filtering = false`；
- 不按 Sudoku 行列宫合法性筛掉负样本；
- 不按返回质量选择性重试某个 task。

所以这里“纯”指负相统计没有被软件采样器或规则求解器修改。编码非法行仍必须拒绝，否则无法还原为 81 个 categorical 变量；这种编码检查不等于 Sudoku oracle。

## 6. 正式配置与质量门

### 6.1 优化配置

| 项目 | 值 |
|---|---:|
| steps | 10 |
| learning rate | 0.01 |
| L2 on `K/B` | 0.001 |
| nonpeer proximal L1 | 2.0 |
| nonpeer 单步 soft-threshold | 0.02 |
| gradient clip | 5 |
| parameter clip | 4 |
| perturbations/step | 8 |
| repeats/perturbation | 3 |
| returned rows/task | 100 |
| tasks/step | 24 |
| planned total tasks | 240 |

`10 steps + lr=0.01` 是正式提交前预注册的结果。旧真机梯度离线重放显示更高学习率或盲目增加 step 会使 margin 再次转负，因此不能把“训练更久”直接等同于“模型更好”。

### 6.2 关键质量门

| 质量门 | 阈值 |
|---|---:|
| 全 step one-hot 合法率 | ≥ 0.50 |
| 单扰动 block one-hot 合法率 | ≥ 0.10 |
| 全 step reference alignment | ≥ 0.90 |
| 单 block reference alignment | ≥ 0.70 |
| 每 step 负样本数 | ≥ 1200 |
| 每扰动 cluster 合法样本数 | ≥ 30 |
| pair perturbation survival | ≥ 0.25 |
| reference perturbation survival | ≥ 0.70 |
| learned-K survival | ≥ 0.60 |
| 最大 `nonzero→zero` | ≤ 0.75 |
| one-hot edge survival | = 1.0 |
| reference-sync survival | = 1.0 |

任一门失败时必须在 `optimizer.step()` 之前拒绝整个 step，不能让失败 step 改变 `K/B`。

## 7. 十个真机训练 step

下表中的 one-hot 率是保留的编码合法行占每步 2400 个候选行的比例；reference 率是 reference spins 一致的比例。`neg` 是最终进入负相的样本行数，保留原始重复次数。

| step | neg | unique | one-hot | reference | pair moment MAE | unary moment MAE | grad norm（clip 前） | 累计任务 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2101 | 2101 | 87.5417% | 99.0833% | 0.012231 | 0.061930 | 9.8012 | 24 |
| 1 | 1676 | 1676 | 69.8333% | 94.1667% | 0.012075 | 0.059022 | 9.5745 | 48 |
| 2 | 1535 | 1535 | 63.9583% | 91.8333% | 0.010459 | 0.052575 | 8.2670 | 72 |
| 3 | 2121 | 2121 | 88.3750% | 97.3333% | 0.010049 | 0.049826 | 7.8153 | 96 |
| 4 | 1704 | 1704 | 71.0000% | 93.1250% | 0.011440 | 0.058161 | 9.2952 | 120 |
| 5 | 1797 | 1797 | 74.8750% | 94.3750% | 0.010989 | 0.055385 | 8.6944 | 144 |
| 6 | 1994 | 1993 | 83.0833% | 95.8333% | 0.010019 | 0.051193 | 7.8536 | 168 |
| 7 | 1878 | 1878 | 78.2500% | 95.0417% | 0.010482 | 0.050334 | 8.1273 | 192 |
| 8 | 1640 | 1640 | 68.3333% | 92.5417% | 0.009744 | 0.047933 | 7.4580 | 216 |
| 9 | 1969 | 1969 | 82.0417% | 96.2500% | 0.010807 | 0.052540 | 8.4570 | 240 |

十步合计保留 `18415` 个负相行，平均每步 `1841.5` 个；所有 step 均超过 1200 行门。one-hot 率不会随训练单调变化，因为每步使用不同的 Gumbel 扰动和真机随机返回；它的作用是判断当前批次是否足以形成可信负相，而不是直接衡量模型解题能力。

尤其要区分三个概念：

- **one-hot 合法**：每个格子的 9 个 bit 中恰好一个为 1；
- **reference aligned**：8 个 reference spin 对同一 gauge 达成一致；
- **Sudoku 合法解**：还必须满足全部行、列、宫约束。

训练门检查前两项。第三项只做 reporting，不作为负相过滤条件；本轮 `negative_sudoku_valid_rate_reporting_only` 为 0 并不表示训练失败，而是说明无条件负相样本通常不是完整合法终盘。若用 Sudoku oracle 只保留合法解，反而会改变需要学习的模型负相分布。

## 8. 冻结开发集结果与 checkpoint 选择

评价每个完整终盘时，对 81 个格子分别计算精确单格条件分布，固定其他 80 个真实格子。因而表中的准确率统计的是 `1000×81 = 81000` 个单格条件预测，也不是“1000 道题完整解出多少道”。

预注册选择顺序为：

1. 条件 top-1 accuracy 最高；
2. 若相同，条件 NLL 最低；
3. 若仍相同，平均真值 margin 最大；
4. 若仍相同，取更早 step。

| checkpoint | 条件 top-1 | 条件 NLL | 平均真值 margin | peer `mean(abs(K))` | nonpeer `mean(abs(K))` |
|---|---:|---:|---:|---:|---:|
| initial | 54.3062% | 1.372416 | +0.202244 | 0.518430 | 0 |
| step 0 | 55.1000% | 1.345276 | +0.244831 | 0.520744 | 0 |
| step 1 | 55.8753% | 1.318840 | +0.286621 | 0.522680 | 0 |
| step 2 | 56.6630% | 1.292298 | +0.328829 | 0.524314 | 0 |
| step 3 | 57.3988% | 1.266943 | +0.369366 | 0.525719 | 0 |
| step 4 | 58.1049% | 1.243034 | +0.407884 | 0.527035 | 0 |
| step 5 | 58.7642% | 1.220598 | +0.444374 | 0.528244 | 0 |
| step 6 | 59.4037% | 1.199161 | +0.479466 | 0.529342 | 0 |
| step 7 | 60.0333% | 1.178919 | +0.512916 | 0.530368 | 0 |
| step 8 | 60.6593% | 1.159386 | +0.545558 | 0.531307 | 0 |
| **step 9** | **61.2358%** | **1.140610** | **+0.577203** | **0.532187** | **0** |

从 initial 到 step 9，三个选择指标逐 step 同向改善：accuracy 单调上升，NLL 单调下降，margin 单调上升。总变化为：

```text
accuracy: +6.9296 个百分点
NLL:      -0.231806
margin:   +0.374959
```

每个 checkpoint 的规则诊断都恢复出恰好 `810` 个 peer pair，false positive 和 false negative 均为 0；nonpeer 参数在所有 checkpoint 中保持精确为零。最终按规则选择 step 9，且通过推理准备门。

完整冻结评价见 [CONTINUATION_FINAL_VALIDATION.json](CONTINUATION_FINAL_VALIDATION.json)。该文件 SHA-256 为 `1c4d38c1fcf9713ac5f3eae3b5627b64faeb49e22575ee9e1b4dc552d0fc1351`。

## 9. SDK 下载停滞与 exact resume

### 9.1 发生了什么

step 3、repeat 0、task 2 已在远端完成，但 Kaiwu SDK 调用停滞在结果交付阶段，尚未把结果保存到本地。此时最后一个完整、持久化的优化器/模型/RNG checkpoint 是 step 2：

```text
step_0002.pt SHA-256 c8aed5ebf4766144472d96b5555113e7c3a4367edc208708970aa713379b1b3e
```

这不是 one-hot 质量失败，也不是训练数值失败，而是 SDK 结果下载/交付链路停滞。

### 9.2 如何恢复

进程停止后，从 step 2 做 exact resume，保持：

- 同一个 run ID；
- 相同模型、optimizer、RNG 和 step；
- 相同预注册扰动顺序；
- 相同 task name；
- 相同提交矩阵 SHA；
- 相同 SDK checkpoint 目录。

三个受影响 slot 的处理为：

| slot | 恢复分类 | 行为 |
|---|---|---|
| `step_0003_repeat_000_task_0000` | local-checkpoint-takeover | 从已存在本地 SDK checkpoint 接管 |
| `step_0003_repeat_000_task_0001` | local-checkpoint-takeover | 从已存在本地 SDK checkpoint 接管 |
| `step_0003_repeat_000_task_0002` | remote-completed-result-retrieval | 取回已经远端完成的结果，不二次提交 |

预重启输入、schedule、raw result、task record 与 SDK checkpoint 均以 SHA-256 固定；重建的前两个原始 task record 与重启前捕获的哈希逐字节一致。最终审计得到：

```text
observed remote tasks      240
unique task names          240
quality retries            0
SDK recovery slots         3
duplicate remote submission 0
```

事故说明与完整哈希证据见：

- [incident README](incidents/step3-sdk-result-delivery-stall-20261203/README.md)
- [recovery_attestation.json](incidents/step3-sdk-result-delivery-stall-20261203/recovery_attestation.json)
- [bundle_manifest.json](incidents/step3-sdk-result-delivery-stall-20261203/bundle_manifest.json)

`recovery_attestation.json` SHA-256 为 `070068897ba5dbaece16598318cee1ca40b824bba2539a6b3c28a0d26ba6b1ac`，并被最终 finalization 显式绑定。

### 9.3 源码哈希保护也实际触发过

step 0 后、首次恢复 step 1 前，训练入口出现过一次只影响 manifest 表达方式的语义等价改动。run 的 source-hash guard 在任何 step 1 真机任务提交之前拒绝继续；恢复正式 manifest 记录的精确字节后，12 个冻结源文件哈希重新全部匹配，step 0 证据没有重跑或覆盖。

这一事件说明源哈希不是装饰信息：即使开发者认为改动“等价”，已经开始的正式 run 也不允许带着不同源码继续。训练入口在正式 manifest 中冻结的 SHA-256 为：

```text
d8cc4c0f720c202d137f6f1cad0e69a0cf4218a4e8b4ea40fe7ee340858ac572
```

## 10. 最终冻结产物与证据链

最终状态为 `complete_with_frozen_development_selection`：10 个计划 step 全部接受并保留，最后接受 step 为 9。训练记录的累计运行用时为 `5995.83 s`，约 `99.93 min`；SDK 停滞期间的外部等待不应据此反推为纯真机求解时延。

训练脚本在 step 9 完成后先写进度，再输出完整 `model.pt/metrics.json`，所以保留的 progress record 仍显示 `status=running`，但同时是 `completed_steps=10/configured_steps=10`。最终完成状态应以不可变的 `metrics.json`、`model.pt` 和 continuation finalization 三方审计为准，不能只看 progress 的旧状态字符串。

### 10.1 模型和 checkpoint

| 产物 | 角色 | SHA-256 |
|---|---|---|
| `checkpoints/step_0009.pt` | 被开发集规则选中的原 checkpoint | `b3ab80b9134040a6c598a3e48e57bf5cd671b409af122e282a08de9d441c117f` |
| `selected_model.pt` | 冻结后的开发集选择模型 | `b550bc3456bb4dcfa0244deb16902ea91a85de3cee736b48eed62eb2b9f5c0bf` |
| selected parameter digest | 与容器序列化无关的参数摘要 | `dccb2acd641c1dd39f05ea63852e520ea83dcd0f84bc44e2a1624aecae9bdb0d` |
| `model.pt` | 未修改的最终 step-9 训练输出 | `ec3e6eb64806afad9143ec5da9a27574ae98d3bb1f5245a8d79e9a7860d02e08` |
| `metrics.json` | 未修改的完整训练指标 | `bed9d13e245ef72b5c069e85188b9a171d1367db9607f4d98e0e1d3f26123cbf` |

`selected_model.pt` 和 `step_0009.pt` 的文件 SHA 不必相同，因为二者是不同的序列化产物；正式身份同时由 checkpoint step、文件哈希、参数摘要和 finalization 绑定。

### 10.2 选择与 finalization sidecar

| 产物 | SHA-256 |
|---|---|
| [`continuation_selection.json`](outputs/train-cont-s48-r8-p8-n100-r3-lr001-l1-2-20261203a/continuation_selection.json) | `b17d488d63e8d7fa78a3d003ebb502e15cc18101b767883edc60474d75f04055` |
| `continuation_selection.sha256` | sidecar 固定上述选择文件 |
| [`continuation_finalization.json`](outputs/train-cont-s48-r8-p8-n100-r3-lr001-l1-2-20261203a/continuation_finalization.json) | `14f10b0ef9f6377edcfb6a3b9e381324c70a8743ffdc5898c46f1bc72b1deded` |
| `continuation_finalization.sha256` | sidecar 固定上述 finalization 文件 |
| final evidence statement | `01c9691bbeec7103db11f07cf278445e788cabfc032e7657200a9c953f0f405a` |

finalization 同时绑定父模型、数据、源文件、240 个任务记录、恢复事故、冻结开发集选择和最终模型哈希。

## 11. 推理编译 dry-run

在模型与 checkpoint 完成冻结后，使用旧最终测试索引 `3522` 做了一次**纯离线推理编译 dry-run**。它用于确认 selected model 能通过线索消元、量化、replica 打包和正式证据链检查；`remote_submitted=false`，所以这不是解题实验，也没有成功率或解题答案。

题目有 `34` 个 clues、`47` 个自由格。计划使用 `30` 个 replica，每任务打包 `2` 个 replica，共 `15` 个计划远端任务。预检结果：

| 指标 | 结果 |
|---|---:|
| physical spins/replica | 431 |
| packed matrix shape | `862×862` |
| int range | `[-96,127]` |
| exact zero leak | 0 |
| one-hot survival | 1.0 |
| reference-sync survival | 1.0 |
| learned-K survival | 0.876825 |
| `nonzero→zero` | 0.099368 |
| clue reduction energy identity 最大误差 | `4.26e-13` |
| preflight | passed |

证据见 [`inference_plan.json`](outputs/infer-cont-selected-dryrun-index3522-20261203a/inference_plan.json)，文件 SHA-256 为 `49c86531aff829151f75e989bdc7b56be009445b3dc02a2c434c9ccfa32c79be`。

该 dry-run 的正确解释是“正式推理所需的编译和 provenance 已准备好”，不是“模型已经解出 index 3522”。

## 12. 软件验证

完整 9×9 测试命令：

```bash
PYTHONPATH=.:src:../cram4x4_cim/src \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
/home/aaa/EBM/eb_jepa/.venv/bin/pytest -q
```

结果：

```text
109 passed, 16 subtests passed in 10.10s
```

无 warning；相关 Python 文件的 `py_compile` 也通过。

测试覆盖训练入口、warm-start 约束、数据准备、冻结验证、finalization、推理 provenance、量化与恢复审计等路径。单元测试通过不能替代真实 CIM 证据，但能保证证据生成与消费逻辑符合预期。

## 13. 本轮已经证明与尚未证明的内容

### 已经由本轮证据支持

- 可从已冻结父模型的 `K/B` 建立一个独立、可追溯的新 continuation run；
- 结构化 nonpeer 投影后，真实 CIM 负相能连续通过 10 个 step 的质量门；
- 240 个任务的返回可在无 Gibbs、无 repair、无 Sudoku oracle 的条件下用于矩匹配；
- 冻结开发集上的单格条件指标从 initial 到 step 9 持续改善；
- selected model 的推理裁剪、固定 scale 量化和 1000-spin 打包能够通过离线预检；
- SDK 结果交付停滞后，可依靠确定性 schedule、持久化 checkpoint 和哈希证据精确恢复而不重复提交。

### 本报告没有宣称

- 没有宣称这是从零训练的 dense CRAM；
- 没有把开发集 `61.2358%` 当成完整数独解题率；
- 没有把 one-hot 合法率当成解题准确率；
- 没有宣称 1000 个冻结开发终盘是最终 test；
- 没有根据离线 dry-run 宣称 index 3522 已被真机解出；
- 尚未在本报告中给出冻结 selected model 的独立最终真机解题成功率。

## 14. 关键文件索引

- [正式 run manifest](outputs/train-cont-s48-r8-p8-n100-r3-lr001-l1-2-20261203a/run_manifest.json)
- [完整训练 metrics](outputs/train-cont-s48-r8-p8-n100-r3-lr001-l1-2-20261203a/metrics.json)
- [冻结开发集评价](CONTINUATION_FINAL_VALIDATION.json)
- [checkpoint 选择记录](outputs/train-cont-s48-r8-p8-n100-r3-lr001-l1-2-20261203a/continuation_selection.json)
- [正式 finalization](outputs/train-cont-s48-r8-p8-n100-r3-lr001-l1-2-20261203a/continuation_finalization.json)
- [训练数据 manifest](CONTINUATION_DATASET_MANIFEST.json)
- [继续训练方案](CONTINUATION_TRAINING_PLAN.md)
- [离线校准](CONTINUATION_OFFLINE_CALIBRATION.md)
- [step 3 恢复事故证据](incidents/step3-sdk-result-delivery-stall-20261203/README.md)
- [冻结模型推理 dry-run](outputs/infer-cont-selected-dryrun-index3522-20261203a/inference_plan.json)

