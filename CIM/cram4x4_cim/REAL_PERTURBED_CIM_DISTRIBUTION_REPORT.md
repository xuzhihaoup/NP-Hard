# 真实 CIM 独立扰动分布实验报告

> 完成时间：`2026-12-02T11:47:32.612033+00:00`  
> 运行：`real_perturb_dist_20261203a`  
> 真机任务：`66` 个；独立扰动/最终票数：`5000`  
> 每块内部候选：`2000` 行；Gibbs 修正：`0`；局部修复：`0`

## 结论

这次测试使用了真正的独立扰动，不再把同一矩阵的 raw Sampling 行频率当作目标分布。每个 Gumbel 扰动只生成一个 Hamiltonian block；CIM 返回的多行只构成该 block 的 MAP候选池，最终严格投一票。

真实 CIM 端到端 full-binary TV 为 `0.070266`，one-hot 条件 TV 为 `0.069142`。精确整数目标命中率为 `100.0000%`；因此可以把 factor 近似、int8 量化和 CIM 求解误差分开，而不是把所有误差都归给硬件。

真实 CIM 与“同一批 int8 扰动矩阵的 4096 态精确 MAP”分布逐状态完全一致，二者之间的
TV 为 `0`。因此本实验里剩余的 `0.070266` 端到端误差不是 CIM 没找到最低能量，而主要来自
factor-Gumbel 本身只是 full-state Gumbel 的结构化近似，以及 5000 票有限样本波动。

![扰动分布主图](figures/real_perturbed_distribution/perturbed_distribution_top16.png)

## 1. 为什么上一轮不够

上一轮零点保持真机实验把相同矩阵重复放入 block，统计的是 CIM Sampling 原始行频率。本实验按 Perturb-and-MAP 协议：先对每个 block 独立加 factor-Gumbel，再用 CIM 近似求扰动后 MAP。概率来自 5000 个独立扰动的 winner 频率，而不是一个 block 内 2000 行的重复率。

## 2. 固定模型与扰动协议

- 条件题面：`2...314212344321`，自由格：`[1, 2, 3]`；
- 12 个逻辑自旋 + 1 个参考自旋，共 13 spins/block；
- one-hot penalty：`8.0`；
- 冻结尺度：unary=`0.225`，pairwise=`0.725`；
- 独立扰动：`5000`，每个扰动一票；
- 1000-spin 任务最多打包 `76` 个 block；
- 每个 block 的 CIM 内部候选行数：`2000`。

`unary=0.225 / pairwise=0.725` 在 4 个独立 seed、每个 20,000 次（合计 80,000 次）
的精确验证中，平均 TV 为 `0.067273`；旧的 `0.2 / 0.9` 平均 TV 为 `0.136900`，且 4/4 个
seed 都是新尺度更好。正式真机使用另一组 seed，校准数据没有进入本表。factor-Gumbel 本身
仍是对完整状态 Gumbel 的结构化近似，所以即使 MAP 求解完全准确，TV 也不必为零。

## 3. 保零 int8 映射

先冻结全部正式扰动矩阵，再用同一个正倍率

\[
S=\min\!\left(\frac{127}{\max M^+},\frac{128}{|\min M^-|}\right),
\qquad Q=\operatorname{round}(SM).
\]

本次 `S=23.6999021`，整数范围 `[-128, 11]`。精确零变成非零的数量为 `0`；非零舍入成零的比例为 `12.6421%`。没有仿射零点、裁剪或溢出重采样。

## 4. 分布误差分解

| 分布 | full 4096-state TV | JS (nats) | one-hot mass | 条件 one-hot TV | unary MAE | pair MAE |
|---|---:|---:|---:|---:|---:|---:|
| 完整状态 Gumbel（有限样本基线） | 0.026019 | 0.001836 | 0.998600 | 0.024781 | 0.003029 | 0.001464 |
| factor-Gumbel + 浮点精确 MAP | 0.076382 | 0.008519 | 1.000000 | 0.075265 | 0.012069 | 0.004811 |
| factor-Gumbel + int8 精确 MAP | 0.070266 | 0.008352 | 1.000000 | 0.069142 | 0.011869 | 0.004732 |
| factor-Gumbel + 真实 CIM MAP | 0.070266 | 0.008352 | 1.000000 | 0.069142 | 0.011869 | 0.004732 |

相邻阶段的直接分布 TV 为：`exact target → full-state Gumbel = 0.026019`、
`full-state Gumbel → factor-float = 0.074200`、`factor-float → factor-int8 = 0.013800`、
`factor-int8 → real CIM = 0`。最后一项为零说明这次真机把 5000 个整数扰动问题都解到了
与穷举相同的 winner。

![误差分解](figures/real_perturbed_distribution/perturbation_error_decomposition.png)

读表顺序：

1. exact Boltzmann → full-state Gumbel：5000 票本身的有限样本误差；
2. full-state → factor float：结构化 factor 扰动近似；
3. factor float → factor int8：保零量化与整数并列；
4. factor int8 → real CIM：真实硬件近似 MAP 的求解误差。

## 5. CIM 是否找到每个扰动的 MAP

- exact int8 objective hit：`100.0000%`；
- 经过预注册 tie-break 后 winner agreement：`100.0000%`；
- 最大整数 objective gap：`0`；
- 每块返回的唯一候选状态中位数：`58.0`。
- 请求每个任务返回 2000 行；64 个任务实际返回 2000 行，2 个任务实际返回 2001 行；
  分析保留全部实际返回行，但每个扰动仍严格只投一票。
- 66 个任务的远程 wall time 合计 `6092.37 s`（约 `101.54 min`）。

![CIM MAP 求解审计](figures/real_perturbed_distribution/real_cim_map_solver_audit.png)

同一整数最低能量可能对应多个状态。选择规则在运行前固定为：先取返回候选中的最低整数能量；若并列，用该扰动的原始浮点能量；仍并列则取最小 state id。所有非法one-hot winner 都保留到 `invalid` 桶，不拒绝、不补采。

## 6. 统计口径

- 真机 task-cluster bootstrap：`66` 个远程任务作为独立簇；
- real-CIM TV 的 cluster 95% 区间：`[0.067243, 0.087216]`；
- 从精确目标直接抽 5000 票的 IID TV 中位基线：`0.028290`。

同一 packed task 中的 block 及返回行可能相关，因此置信区间不把 5000 个 winner简单当作完全 IID。主结果仍是一次冻结协议的 5000 票点估计。

## 7. 证据与复现

- checkpoint SHA-256：`a3b401500275522f415877d05c69d2c8a3db101607450809ff1d43ce75eef169`；
- 离线扰动校准 SHA-256：`b29669ec4e38774141c379d27431f91bbd1a4620b67208b25b1688a80ed77403`；
- float 扰动 bank SHA-256：`19ab3ca5e20423984d1af6e2ccd0adcaf48872dc649378bedc4b216224b433f1`；
- int8 bank SHA-256：`258f2cac98a94050a5c80b1b75358e21e395a35b41e763f8dee5ddc309ce11a9`；
- 原始真机文件：`66` 个，全部保存；
- 结果：`outputs/real-perturbed-distribution-20261203a/results.json`；
- 凭证值没有写入 manifest、结果或报告。
