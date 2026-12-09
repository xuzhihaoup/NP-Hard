# 9×9 继续训练离线校准

## 1. 校准边界

本文只使用已冻结的首轮训练、首轮推理和本地精确计算，没有提交新的 CIM 任务，也没有改写旧 `outputs/` 证据。父模型是：

- run：`cram9x9_eqc_s48_r8_p8_n100_r3_20261203a`
- 最后接受的 checkpoint：`step_0013.pt`
- 原训练参数：`lr=0.1`，训练正样本 1000，固定量化 `scale=48`，`P=8`，`R=8`
- 旧 step 14 在更新前拒绝：`1083/2400=45.125%` one-hot 合法率

## 2. 冻结验证集

验证数据取自 `data/frm/dev10k/dev.npz`：

1. 先排除旧最终推理的 5 个索引：`8014, 6133, 9750, 3522, 5921`；
2. 对剩余索引用 `numpy.random.default_rng(20261205).permutation(...)`；
3. 取前 1000 个作为冻结验证集。

索引数组的带 dtype/形状 SHA-256 是：

```text
03ac4f7be3e6ae9752167825bf49acbd38a80ceb49d707aee3d6586a29c97ad7
```

评价一张完整真实终盘时，对每个格子计算精确单格条件分布，其他 80 格保持真实值。指标为 81,000 个单格预测的 top-1 accuracy、NLL 和

\[
m_i=\min_{a\ne y_i}\ell_i(a)-\ell_i(y_i).
\]

`mean margin > 0` 表示平均而言真值的局部能量低于最强错误候选。

## 3. 为什么不能原样加载后直接提交

旧轨迹中，nonpeer `mean|K|` 由 step 5 的 `0.3022` 增长到 step 13 的 `0.4371`；one-hot 合法率后期下降，并在旧 step 14 达到 `45.125%`。新 run 若只在 `optimizer.step()` 之后执行 proximal，第 0 步真机仍会看到未收缩的 step-13 模型，因而很可能在第一次更新前再次被拒绝。

另一个关键现象是：旧训练的 Adam 首步会将大量只有很小统计偏差的坐标也更新约 `0.1`。step 0 后 peer/nonpeer 的 `mean|K|` 几乎都是 `0.1`。这是稠密 nonpeer 参数迅速增长的直接原因，而不是单纯“训练轮数不够”。

## 4. elementwise nonpeer 收缩

对非 peer 的每个元素使用

\[
K\leftarrow\operatorname{sign}(K)\max(|K|-t,0).
\]

| 初始阈值 | accuracy | NLL | mean margin | 结论 |
|---:|---:|---:|---:|---|
| 0.0 | 31.10% | 3.7610 | -2.5021 | 失败 |
| 0.3 | 37.02% | 2.5655 | -1.2337 | 失败 |
| 0.6 | 44.42% | 1.8737 | -0.4430 | 失败 |
| 0.8 | 49.46% | 1.5690 | -0.0614 | 未过预注册门槛 |
| 1.0 | 53.10% | 1.4166 | +0.1420 | 通过验证门槛 |
| peer-only | 54.31% | 1.3724 | +0.2022 | 最佳 |

但是 `t=1.0` **不能通过已预注册的 0.60 量化存活门槛**。精确复现旧 step-14 RNG 并编译 8 个扰动块后：

- learned-K survival：`0.245417`
- submitted cross-variable survival：`0.469780`
- `nonzero -> zero`：`0.513063`
- 整数范围：`[-96, 127]`

原因是 sampler 在编译前会做 zero-mean gauge canonicalization。elementwise 稀疏表的行/列均值被吸收后，又会生成大量微小非零元素，它们随后被 int8 量化为零。因此，不应为了 `t=1.0` 临时降低量化门槛。

## 5. table-group proximal 校准

更符合 pair-table 结构的收缩是：

\[
K_e\leftarrow
\max\left(1-\frac{t}{\lVert K_e\rVert_F},0\right)K_e,
\qquad e\in\text{nonpeer}.
\]

它会将整张 `9×9` 表一起缩放或置零，避免一张表中只剩零散元素。

| group `t` | accuracy | NLL | mean margin | 整表为零 | learned survival |
|---:|---:|---:|---:|---:|---:|
| 4.0 | 51.96% | 1.4774 | +0.0682 | 0.86% | 0.4112 |
| 4.5 | 53.67% | 1.4009 | +0.1663 | 17.82% | 0.2997 |
| 5.0 | 54.22% | 1.3761 | +0.1976 | 70.49% | 0.4739 |
| 5.153 | 54.29% | 1.3740 | +0.2003 | 84.12% | 0.6002 |
| 5.25 | 54.34% | 1.3733 | +0.2012 | 89.79% | 0.6771 |
| 5.5 | 54.32% | 1.3725 | +0.2021 | 97.00% | 0.8098 |
| peer-only | 54.31% | 1.3724 | +0.2022 | 100% | 0.8825 |

`t≈5.153` 是本次 0.001 网格上同时通过 validation 和 `survival>=0.60` 的最小值，但余量只有 `0.0002`，不适合正式运行。`t=5.25` 有明确余量，完整旧 step-14 编译指标为：

- learned survival：`0.677122`
- submitted survival：`0.452633`
- 最大 `nonzero -> zero`：`0.529655`
- pair-perturbation survival 最小值：`0.328266`
- reference-field survival 最小值：`0.747599`
- one-hot edge survival：`1.0`
- 整数范围：`[-96, 127]`

这些都通过旧正式 gate。

## 6. 每步 L1 和学习率

对旧 15 步真实 CIM 返回重建实际 moment gradient，从 nonpeer 全零状态重置 Adam 后重放 30 步：

- `lr=0.02, lambda=1.0`：极少坐标会残留，最大约 `0.0017`；
- `lr=0.02, lambda>=1.25`：30 步中 nonpeer 始终精确为零；
- `lambda=2.0` 对应每步阈值 `lr*lambda`，能给动量变化留出余量。

成熟的旧 step 10--14 梯度循环重放只是压力测试，不是新 CIM 负相的伪造替代。它给出了清晰的步长风险：

| 配置 | 代理最佳点 | 20 步 validation | 30 步 validation |
|---|---|---|---|
| `lr=0.02` | 约 5 步 | 46.60% / margin -0.350 | 39.74% / -1.168 |
| `lr=0.01` | 约 10 步 | 54.08% / +0.210 | 50.71% / -0.001 |
| `lr=0.005` | 约 20 步 | 55.88% / +0.297 | 55.49% / +0.286 |

因此 `30 steps, lr=0.02` 没有离线证据支持。

## 7. 建议的正式配置

两个可审计的选项是：

### 选项 A：保留少量强 nonpeer 表

- 从父 checkpoint 只加载 `K/B`，不加载 optimizer/RNG；
- 初始 raw table-group threshold：`5.25`；
- 新 Adam；
- `learning_rate=0.01`；
- 每步 elementwise nonpeer proximal `lambda=2.0`；
- 预注册 10 步；
- 正样本使用 `train-s0/s1/s2` 去重后 2997 张；
- 量化/真机负相保持 `S48/P8/R8/sample100/8 perturbations/3 repeats`；
- 保持所有原量化、reference、one-hot 质量门槛。

### 选项 B：结构化 peer-only 继续训练

- 初始 elementwise threshold `1.5`；父 nonpeer 最大绝对值是 `1.406536`，因此这会精确清零所有 nonpeer 表；
- 其余与选项 A 相同；
- `lambda=2.0` 使 nonpeer 在旧真机梯度压力测试中持续为零。

选项 B 的首步 preflight 更稳定，但它不再是完全无结构先验的 dense CRAM，正式报告必须明确称为“structure-informed continuation/fine-tuning”，不得改写为 from-zero 结果。

本次建议优先采用 **选项 B + 10 steps + `lr=0.01` + `lambda=2.0`**。它同时满足验证、量化和首步合法率风险的约束，而真机结果仍必须作为新的独立实验证据。
