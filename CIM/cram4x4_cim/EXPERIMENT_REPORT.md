# 4×4 CRAM + CIM 历史基线实验报告

> **文档状态（2026-11-28）：历史基线。** 本文保留 2026-11-27 的软件 Gibbs、
> CPU 接口模拟、单步真机微调和早期 4 题 smoke，便于追溯方案演进。它顶部原有的
> “多步真机训练仍未完成”状态已经过期。当前项目已经完成 `K/B` 全零初始化、20 步、
> 85 个真实 CIM 负相任务的训练，并完成不含 Gibbs/SA/局部修复/fallback 的真实 CIM
> 条件推理；冻结推理配置后的独立 16 题主评测为 14/16，目标候选命中 15/16。
> 最新严格口径、最终模型审计、975/990-spin 任务证据和复现命令统一见
> **[PURE_CIM_EXPERIMENT_REPORT.md](PURE_CIM_EXPERIMENT_REPORT.md)**。

**历史实验日期：** 2026-11-27
**任务：** 4×4 标准数独（行、列、2×2 宫）  
**本文覆盖：** 软件训练、Focused Gibbs、QUBO/Ising、条件 CIM 编译、模拟器评测、
Kaiwu toy smoke、1 步真机负相更新与早期 4 题真机 A/B smoke。

## 1. 结论摘要

本轮已经把 4×4 原型从数据、能量模型、训练、编码、两类推理一直贯通到可复核
报告：

1. 精确枚举并验证了全部 288 个合法终盘；
2. 实现了 16 个四状态变量、120 张 `4×4` pair table、16 张 unary table 的
   full categorical CRAM，共 1,984 个可训练参数；
3. categorical → one-hot QUBO → Ising → 参考自旋矩阵的最大数值误差低于
   `1.2e-12`；
4. 使用软件 categorical Gibbs 负相训练 80 步，耗时 280.35 秒；最终一批负相
   样本的 Sudoku 合法率为 81.64%；
5. 学得模型对全部合法终盘的 4,608 个单格条件判断达到 100% top-1，最小正确
   类 margin 为 3.61；
6. 在同一批 32 道严格唯一解、每题 6 条线索的题目上，A Focused Gibbs 为
   32/32；B 的 CIM 整数矩阵链路配合 CPU 退火接口替身也为 32/32；
7. B 的 512 个条件 categorical 样本中有 498 个合法完整解，合法率 97.27%；
8. 3×4 toy 分布校准显示模拟链路的 TVD 为 0.056～0.101，明确证明“能找到
   合法解”不等于“恢复了准确 Boltzmann 分布”；
9. Kaiwu 真机 toy smoke 使用 2 个任务得到 64 个 one-hot 合法样本，验证了真实
   连接、打包、参考自旋和解码链路；
10. 从软件 checkpoint 出发完成 1 步真实 CIM 负相更新：32 个负样本、8 个任务、
    301.42 秒，one-hot 接受率 61.54%；
11. 使用真机更新后的模型，在 4 道 8-clue 唯一解题上，A Focused Gibbs 与 B
    Kaiwu CIM 均为 4/4；B 的 64 个条件样本全部合法。

第 6～8 项中的 B 后端是普通 CPU simulated annealing，只复用了与 Kaiwu 相同的
整数 Ising 请求/响应接口。它不是物理 CIM 仿真，也不代表 Kaiwu 真机速度、噪声、
采样分布或成功率。第 9～11 项才标为 `real-cim`，但它们仍是小预算 smoke，不是
统计充分的硬件性能结论。

## 2. 证据边界

| 部分 | 本轮证据 | 可以得出的结论 |
|---|---|---|
| 数据与规则 | 穷举 + 独立 validator | 288 个终盘与唯一解题集正确 |
| 能量映射 | FP64 随机/穷举单测 | 数学符号、常数、`1/2` 因子正确 |
| 训练 | 软件 categorical Gibbs | ML 代码与软件负相基线可运行 |
| A 推理 | NumPy Focused Gibbs | 原论文风格局部增量搜索可解题 |
| B 编码/推理 | CPU SA 走 CIM 整数矩阵接口 | clue 消元、量化、打包、解码链路正确 |
| 真机连通 | 2-task toy smoke | 真实矩阵提交、返回与解码可工作 |
| 真机训练 | 1 step / 32 negatives / 8 tasks | 真实负相更新链路可工作；分布尚未充分校准 |
| 真机推理 | 4 道题 / 每题 16 samples | 小样本 A/B smoke 成功；不能外推规模性能 |

本轮正相使用全部 288 个合法终盘。因此 32 道题是在同一合法解全集上构造的条件
推理测试，衡量的是 learned joint energy 在 clues 条件下的搜索，不是“未见完整
终盘”的泛化实验。

## 3. 运行环境

- CPU：Intel Core i7-14700；
- GPU：NVIDIA GeForce RTX 5060 Ti，16,311 MiB，驱动 580.178.04；
- 实际训练环境：Python 3.10.20、NumPy 1.26.4、PyTorch 2.12.0+cpu；
- Kaiwu 环境：Python 3.10、`kaiwu==1.4.1`、`kaiwu-community==1.0.7`。

机器确实有 NVIDIA GPU。此次 4×4 训练使用 CPU-only PyTorch 环境，是因为模型
只有 1,984 个参数，负相搜索主要是小规模 NumPy 离散更新；这不表示机器没有
CUDA，也不是 `nvidia-smi` 识别失败。

## 4. 数据与模型

标准 4×4 数独使用编码 `0..3`，空格用 `-1`。完整合法解数量经穷举验证为 288。
每个格子有 7 个 Sudoku peers，共 56 条无向规则边。

训练模型保留所有格子对：

\[
E(x)=\sum_i B_i(x_i)+\sum_{i<j}K_{ij}(x_i,x_j),
\]

其中：

- `K.shape = (120, 4, 4)`，1,920 个参数；
- `B.shape = (16, 4)`，64 个参数；
- 总计 1,984 个参数。

同时实现了一个显式 56-peer 冲突 oracle，用来验证搜索和编码，但最终 A/B 报告
使用的是训练所得模型，而不是 oracle。

## 5. QUBO / Ising 验证

固定约定为：

\[
E_Q(y)=c+q^\top y+\frac12 y^\top Qy,
\]

\[
E_I(s)=c'-b^\top s-\frac12s^\top Ws,
\qquad y=(1+s)/2,
\]

参考自旋矩阵满足：

\[
E_{\rm device}(x)=-x^\top Mx=E_I(s)-c'.
\]

对训练所得模型随机检查 2,000 个状态：

| 恒等关系 | 最大绝对误差 |
|---|---:|
| categorical vs QUBO（合法 one-hot） | `3.20e-14` |
| QUBO vs Ising（合法 one-hot） | `1.24e-13` |
| QUBO vs Ising（任意 binary） | `6.54e-13` |
| Ising vs 参考自旋矩阵 | `3.69e-13` |
| 参考自旋全局翻转 | `0` |

另一次独立 10,000-trial CLI 回归中，全部误差仍低于 `1.2e-12`。因此当前主要
不确定性来自采样器和硬件有效温度，而不是能量映射公式。

## 6. 软件 Gibbs 最大似然训练

### 6.1 配置

| 参数 | 值 |
|---|---:|
| steps | 80 |
| 每步负样本 | 256 |
| chains | 32 |
| burn-in | 20 sweeps |
| thinning | 2 sweeps |
| temperature | 1.0 |
| Adam learning rate | 0.03 |
| L2 | 0.001 |
| gradient clip | 10 |
| parameter clip | 8 |
| seed | 20261127 |
| 总训练时间 | 280.35 s |

正相统计量直接对全部 288 个终盘精确求均值；负相绝不按 Sudoku 合法性过滤，
`negative_sudoku_valid_rate` 只作诊断。

### 6.2 训练轨迹

| step | pair moment MAE | unary moment MAE | 负样本合法率 | 参数范数 |
|---:|---:|---:|---:|---:|
| 0 | 0.0265 | 0.0184 | 0.00% | 1.32 |
| 20 | 0.0220 | 0.0465 | 4.30% | 16.83 |
| 40 | 0.0306 | 0.0746 | 57.81% | 24.54 |
| 60 | 0.0304 | 0.0626 | 69.14% | 27.05 |
| 79 | 0.0376 | 0.0881 | 81.64% | 28.04 |

后期 moment MAE 有明显 Monte Carlo 波动，并且负样本 unique states 在最后一批降到
83，说明固定 20-sweep burn-in 在能垒变高后混合不足。合法率上升说明规则能量已
学出，但不能把最后一步的 Gibbs moments 当作精确模型期望。正式统计训练应使用
persistent chains、更长混合、多个随机种子或硬件校准后的独立全局样本。

### 6.3 冻结模型审计

| 审计 | 结果 |
|---|---:|
| 288 个合法解能量范围 | `[-43.870, -35.566]` |
| 合法解平均能量 | `-39.943` |
| 13,824 个单格破坏全部高于各自原解 | 100% |
| 4,608 个单格条件 top-1 | 100% |
| 最小/平均条件 margin | 3.612 / 5.000 |
| 100,000 个随机棋盘低于“最高合法能量”的比例 | 0% |

随机审计不是全空间证明；完整 categorical 空间有 `4^16` 个状态。但单格穷举破坏
和 100,000 状态审计共同表明该 checkpoint 已形成强且一致的数独能量结构。

## 7. 推理 A：Focused Gibbs

A 保存每条链当前完整棋盘、局部 field 和总能量。每次只更新一个自由格：

1. clues 始终固定；
2. 优先选择当前 own-field 高于阈值的格子；
3. 按 `softmax(-local_cost / T)` 抽取新数字；
4. 只增量更新与该格相连的 fields；
5. 每次 move 后由独立 Sudoku validator 判断是否求解。

测试配置为 8 条链、最多 20,000 个外层 move、训练终盘用于能量尺度校准。32 道
唯一解题全部成功：

- success / exact unique solution / clue preservation：32/32；
- 总单格更新：3,506；
- 每题更新数：最小 41，中位数 85，最大 413；
- 总时间：0.278 s；
- 每题中位时间：0.0072 s。

## 8. 推理 B：条件全局 CIM 编码路径（CPU 接口模拟）

每题有 6 个 clues、10 个自由格。固定 clues 被精确代入 categorical energy，相关
pair 项并入自由格 unary，随后只编译自由变量：

- 40 个逻辑 one-hot spins；
- 1 个参考自旋；
- 每个扰动块 41 个物理 spins；
- 550-spin 请求最多打包 13 个独立块。

配置为 one-hot penalty 4、matrix scale 16、unary/pair perturbation scale
0.2/0.9、温度 0.2、每题 16 个外层扰动。后端为 60-sweep CPU simulated
annealing，并非 Kaiwu：

| 指标 | 结果 |
|---|---:|
| 唯一解成功率 | 32/32 |
| clue preservation | 32/32 |
| categorical 条件样本 | 512 |
| one-hot 接受率 | 100% |
| Sudoku 合法完整样本 | 498/512（97.27%） |
| 模拟请求数 | 64 |
| 总 CPU 时间 | 15.768 s |
| 每题中位 CPU 时间 | 0.487 s |

此处时间只反映 Python CPU 退火，不能与真机 latency 比较。若相同打包和样本数在
真机上执行，理论最低也是 2 个任务/题、共 64 个远端任务，但网络、排队、返回候选
数量和 one-hot 拒绝都会改变实际任务数。

## 9. 3×4 toy Boltzmann 分布校准

toy 模型只有 64 个 categorical 状态，可精确计算目标分布。TVD 和 marginal 使用
未平滑经验频率；KL 使用
`KL(target || empirical + 每状态 0.5 pseudocount)`。

| T | 精确采样 MC TVD（100k） | 模拟链路 TVD（5k） | 模拟 KL | 最大 unary 误差 | 最大 pair 误差 | one-hot 接受率 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.0067 | 0.1008 | 0.0315 | 0.0511 | 0.0390 | 100.0% |
| 1.0 | 0.0109 | 0.0646 | 0.0140 | 0.0218 | 0.0192 | 99.72% |
| 2.0 | 0.0101 | 0.0561 | 0.0123 | 0.0223 | 0.0118 | 78.60% |

因此当前 factor-perturb-and-MAP 后端应继续称为“近似、有偏负相”。低温下即使
one-hot 全部合法，TVD 仍可达到 0.10；高温下 one-hot 接受率又明显下降。正式
多步真机训练前必须联合扫描 penalty、matrix scale、扰动尺度和有效温度。

随后在 Kaiwu 真机上以 `T=1.0` 做了 64 样本连通 smoke：2 个任务、64/64
one-hot 合法、34 个不同 categorical 状态、TVD 0.362、KL 0.210。相同样本量下，
从精确目标分布直接 Monte Carlo 抽 64 个样本，单次 TVD 也达到 0.310；所以这次
真机结果只能验证链路，样本量不足以区分硬件偏差与有限样本噪声。正式分布结论仍
需至少数千样本、多随机种子和置信区间。

## 10. CIM 接口模拟负相微调

为了验证 M4 训练链路而不伪装真机，本轮从 80-step 软件 checkpoint 出发，使用
同一 CIM 整数矩阵接口和 CPU SA 做了 3 个小学习率步骤：

- 每步 64 个负样本；
- learning rate 0.005；
- 13.16 s；
- 共 31 次模拟请求；
- 三步 one-hot 接受率约 79%～81%；
- 三步负样本 Sudoku 合法率为 68.75%、71.88%、67.19%。

这证明 `当前 K/B → QUBO/Ising → 全局扰动采样 → categorical 负相矩 → Adam`
代码链可运行。由于 toy 校准已经测到明显分布偏差，该微调 checkpoint 不作为本轮
主结果，也不能称为 CIM 最大似然训练成果。

## 11. 真实 Kaiwu 负相训练

最初许可初始化报 `License download failed`。进一步检查发现系统代理导致 TLS
`unexpected eof`；只对 Kaiwu 子进程移除 `HTTP_PROXY`、`HTTPS_PROXY` 和
`ALL_PROXY` 后，许可初始化成功。没有修改全局代理设置。

随后从 80-step 软件 checkpoint 出发，完成 1 个真实负相 Adam 更新：

| 指标 | 结果 |
|---|---:|
| 真机负相样本 | 32 |
| 提交扰动 | 52 |
| Kaiwu Sampling 任务 | 8（达到预设硬上限） |
| one-hot 接受率 | 61.54% |
| 负样本不同状态 | 32/32 |
| 负样本 Sudoku 合法率 | 46.88% |
| pair / unary moment MAE | 0.0355 / 0.0742 |
| 梯度裁剪前范数 | 2.1700 |
| 端到端时间 | 301.42 s |

参数使用 one-hot penalty 4、matrix scale 16、unary/pair perturbation
0.2/0.9、每个任务请求 10 个设备候选。52 个扰动只有 32 个通过 one-hot，说明
完整 64-spin 模型的 penalty/量化/扰动联合配置尚未达到高接受率。由于 toy 真机
分布仍未做大样本校准，此处只声称“真实负相训练代码链成功完成一次更新”，不声称
该梯度是准确最大似然梯度，也不据此启动高成本多步训练。

对更新后的最终 checkpoint 重新审计：4,608 个单格条件 top-1 仍为 100%，最小
margin 从 3.612 变为 3.722；13,824 个单格破坏仍全部高于各自原解；100,000 个
随机棋盘仍没有一个低于最高合法解能量。相同 32 题软件回归中，Focused Gibbs
为 32/32，CIM 接口模拟为 32/32，后者 503/512 个条件样本合法。也就是说，这个
真实负相更新没有破坏已学得的数独能量结构。

## 12. 真机 A/B 推理 Smoke

真实负相更新后的 checkpoint 用于 4 道确定性、严格唯一解、每题 8 条 clues 的
同题 A/B：

| 指标 | A Focused Gibbs | B Kaiwu CIM |
|---|---:|---:|
| 成功 / 唯一解准确 / clues 保留 | 4/4 | 4/4 |
| 工作量 | 343 moves | 64 条件样本 |
| 条件样本合法率 | — | 64/64（100%） |
| 总端到端时间 | 0.0278 s | 203.53 s |
| 每题中位时间 | 0.0063 s | 59.82 s |

每题有 8 个自由格，对应 32 个逻辑自旋 + 1 个参考自旋；16 个扰动恰好能装入
一个 550-spin 任务，因此 4 道题对应 4 个任务。第一题在扩展评测时复用了先前
相同任务，其他三题新提交；这里的端到端时间包含查询、网络、排队和求解，但样本
太少，不能据此建立稳定 latency 分布或声称 CIM 比软件更快。

### 12.1 推理过程 GIF

使用未缓存的新任务 `puzzle-001` 制作了同题对比：Focused Gibbs 实测
`0.005658 s`，真实 CIM 实测 `68.354350 s`，在本次端到端口径下约
`12,080×`。4 题中位数为 `0.006297 s` 对 `59.817565 s`，约 `9,499×`。

- [综合对比 GIF](artifacts/puzzle-001-focused-vs-real-cim.gif)
- [机制回放 GIF](artifacts/puzzle-001-focused-vs-real-cim-mechanism.gif)
- [墙钟差异 GIF](artifacts/puzzle-001-focused-vs-real-cim-wallclock.gif)
- [最终画面](artifacts/puzzle-001-focused-vs-real-cim.png)
- [完整轨迹与来源审计](artifacts/puzzle-001-focused-vs-real-cim.json)

GIF 完全离线重放已有真机 checkpoint，没有创建新任务。Focused 侧的逐格轨迹被
慢放；CIM 侧在等待期间保持题面，到任务完成时一次性显示整批结果，因为 SDK 不
提供硬件内部连续动力学。本次 16 个真机全局样本全部相同且合法，因此没有把它们
伪装成 16 步连续搜索。动画中的 CIM 时间包含 SDK、网络、服务排队、轮询、解码
和选择，不是纯光学核心计算时间。

## 13. 安全事项

私密 `.env` 文件权限为 600，程序只从环境变量读取授权；授权未写入 checkpoint、
JSON、日志或任务名。仓库初始提交前已将 Kaiwu 指南中的授权值替换为环境
变量占位说明，并将 `.env*`、训练产物、远端任务缓存与 PDF 排除在 Git 之外。

## 14. 测试结果

- 4×4 子项目：`51 passed`；
- 原 9×9 项目回归：`10 passed`。

覆盖内容包括 288 解枚举、fields/energy、clue 消元、任意 binary 映射、one-hot
penalty、参考自旋、量化、训练梯度、checkpoint 精确恢复、Focused Gibbs 增量
更新、条件 CIM fake backend、任务预算、CPU 模拟后端、唯一解 A/B 评测、报告
证据标签以及 toy TVD/KL。

## 15. 下一阶段执行顺序

1. 轮换并安全配置授权，保留 Kaiwu 子进程的无代理启动方式；
2. 扩大 3×4 toy 真机样本并做三种随机种子，不把 64-sample smoke 当作分布结论；
3. 扫描 penalty、matrix scale、温度和 perturbation scale，至少报告 TVD、KL、
   unary/pair marginal 与三种随机种子的置信区间；
4. 优先改善完整模型当前 61.54% 的 one-hot 接受率；
5. 将同一参数点的 CIM moments 与长链 Gibbs moments 比较，包括 MAE 和梯度余弦；
6. 通过预设分布门槛后再做多步真机训练，并逐 step 保存模型、任务名、量化误差、one-hot 接受率、
   重试次数和端到端时间；
7. 最后将真机 A/B 从 4 题扩到固定 32 题套件并做重复运行。只有实际使用
   `KaiwuBackend` 并成功返回的记录才能标为 `real-cim`。

## 16. 复核入口与产物

代码入口：

- `src/cram4x4_cim/focused_search.py`：A；
- `src/cram4x4_cim/inference.py`：clue 消元和完整棋盘重建；
- `src/cram4x4_cim/kaiwu_backend.py`：B 的真实/可注入后端接口；
- `src/cram4x4_cim/simulator.py`：明确标注的 CPU 接口替身；
- `src/cram4x4_cim/experiment.py`：同题 A/B 编排；
- `src/cram4x4_cim/toy_calibration.py`：分布指标。

可复现实验：

```bash
PYTHONPATH=src python scripts/run_toy_calibration.py
PYTHONPATH=src python scripts/run_final_ab.py
PYTHONPATH=src python scripts/run_simulated_cim_finetune.py

# 以下命令会消耗远端任务，必须显式确认并在当前机器上移除冲突代理
PYTHONPATH=src python scripts/run_toy_calibration_real.py --confirm-remote
PYTHONPATH=src python scripts/run_real_cim_finetune.py --confirm-remote
PYTHONPATH=src python scripts/run_real_ab_smoke.py --confirm-remote
```

产物：

- `outputs/train-gibbs-final/model.pt` 与 `metrics.json`；
- `outputs/final_ab_simulator/evaluation.json`；
- `outputs/final_ab_simulator/evaluation.csv`；
- `outputs/final_ab_simulator/EXPERIMENT_REPORT.md`（32 题逐题记录）；
- `outputs/final_ab_simulator/model_diagnostics.json`；
- `outputs/toy_calibration_simulator.json`；
- `outputs/train-cim-simulator-finetune/`；
- `outputs/toy_calibration_real_smoke.json`；
- `outputs/train-cim-real-finetune-smoke/`；
- `outputs/final_real_model_ab_simulator/`（最终 checkpoint 的 32 题回归）；
- `outputs/final_ab_real_smoke/evaluation.json`；
- `outputs/final_ab_real_smoke/evaluation.csv`；
- `outputs/final_ab_real_smoke/EXPERIMENT_REPORT.md`（4 题逐题真机记录）；
- `artifacts/puzzle-001-focused-vs-real-cim*.gif`（三种推理可视化）；
- `artifacts/puzzle-001-focused-vs-real-cim.json`（GIF 数据与时间口径审计）；
- `scripts/render_real_cim_comparison_gif.py`（fail-closed 离线重放与渲染脚本）。

