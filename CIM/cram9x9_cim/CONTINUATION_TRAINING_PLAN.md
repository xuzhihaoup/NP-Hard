# 9×9 CRAM 结构化真机 CIM 继续训练方案

## 1. 目标与边界

本实验不是对旧 formal run 执行 `--resume`。它建立一个独立的新 run：仅从旧模型的
step 13 读取 `K/B`，重置 Adam、随机数状态、step、history 和真机任务计数，然后用
真实 Kaiwu CIM 返回的全部编码合法样本继续做负相矩匹配。

严格保持以下边界：

- 负相不使用 Gibbs、局部修复或 Sudoku oracle；
- 每个预注册扰动的所有 one-hot 合法返回行保留原始重复次数；
- 不根据返回质量选择性重试任务；
- 旧 run 及其冻结产物不被修改；
- 原正式推理的 5 道题不参与超参数选择或 checkpoint 选择。

## 2. 为什么不能直接续跑旧 step 14

旧 run 的最后接受模型为 step 13。旧 step 14 已经用这份参数执行过完整 24 个真机
任务，但 one-hot 合法率只有 `1083/2400 = 45.125%`，因此在参数更新前被质量门拒绝。
只扩大正样本、降低学习率或重置优化器都不会改变新 run 第一次负相提交的矩阵，所以
若原样加载 `K/B`，第一次提交很可能重现同一失败。

更重要的是，旧模型在独立开发集上的条件预测表明真正问题不是“少跑几步”：

| 指标 | 原 step 13 | 非 peer 因子清零后 |
|---|---:|---:|
| 条件 top-1 准确率 | 0.3110 | 0.5431 |
| 条件 NLL | 3.7610 | 1.3724 |
| 正确值相对最优错误值的平均 logit/能量间隔 | -2.5021 | +0.2022 |
| 非 peer `mean(abs(K))` | 0.4371 | 0 |

旧模型用 pair-table 对角与非对角差自动识别出的最大分数断层恰好把 3240 条边分为
810 条强边和 2430 条弱边；这 810 条强边与 Sudoku peer 图完全一致。因此继续训练
采用结构化投影不是重新猜规则，而是保留第一阶段已经学出的拓扑、再消除造成错误低能量
的稠密非 peer 因子。

## 3. 数据冻结

训练数据由三个官方训练分片稳定拼接并按完整答案去重：

- 输入行数：`3000`；
- 重复答案：`3`；
- 最终训练终盘：`2997`；
- 合法终盘：`2997/2997`；
- 合并文件 SHA-256：`39b1ac8f3c5eb3febbb7f289690cb9d11a1006237b8b50b37d2cc6ae14cad4a9`。

详细源文件哈希及稳定来源行映射见 `CONTINUATION_DATASET_MANIFEST.json`。

验证集从独立 `dev10k` 中按 seed `20261205` 冻结 1000 行，并明确排除旧正式推理索引
`[3522, 5921, 6133, 8014, 9750]`。验证索引 SHA-256 为
`03ac4f7be3e6ae9752167825bf49acbd38a80ceb49d707aee3d6586a29c97ad7`。

## 4. 初始化与正则化

父模型：

- checkpoint：`outputs/train-equalcluster-s48-r8-p8-n100-r3-20261203a/model.pt`；
- 文件 SHA-256：`d397d0597c3a149cd9ad43c77c59b3600d381bf35a7520b35788643f0039b4ea`；
- 参数摘要：`820db91ea923345be620f2ee78626004b769c4ec282e674db7a3542dd353e1fd`；
- 父 step：`13`。

新 run 初始化时对 2430 条非 peer pair table 做逐元素 soft-threshold：

\[
K_e \leftarrow \operatorname{sign}(K_e)\max(|K_e|-1.5,0),
\qquad e\notin\mathcal E_{peer}.
\]

父模型非 peer 参数最大绝对值为 `1.4065364`，因此阈值 `1.5` 会把非 peer 表完整归零，
不会留下经 gauge canonicalization 后难以量化的碎片小系数。每次 Adam 更新后继续执行非
peer proximal L1，正式参数暂定为：

\[
\lambda_{nonpeer}=2.0,\qquad
t_{step}=\eta\lambda=0.01\times2.0=0.02.
\]

该 proximal 只在一个训练 step 的真机证据通过全部门槛并执行 `optimizer.step()` 后发生；
质量拒绝步骤绝不能改变 `K/B`。

## 5. 预注册训练配置

| 项目 | 值 |
|---|---:|
| 新训练 steps | 10 |
| 正样本数 | 2997 |
| learning rate | 0.01 |
| nonpeer proximal L1 | 2.0 |
| L2 | 0.001 |
| gradient clip | 5 |
| parameter clip | 4 |
| perturbations/step | 8 |
| hardware repeats/perturbation | 3 |
| sample number/task | 100 |
| tasks/step | 24 |
| 最大计划任务数 | 240 |
| fixed quantization scale | 48 |
| one-hot penalty | 8（整数边 -96） |
| reference spins | 8 |
| sync penalty | 5.291666666666667 |
| unary/pairwise Gumbel scale | 0.2 / 0.9 |

正式提交前必须让初始化后的精确 step-0 矩阵通过离线编译门：int8 范围、严格零保持、
one-hot edge、reference-sync edge、扰动存活率、learned-K 存活率及固定 scale 全部与真机
训练使用同一验证函数。

步数和学习率不是按墙钟预算猜测。使用旧 run 已观测的真实 CIM 梯度序列、在 peer-only
初始化和重置 Adam 下做固定轨迹重放后：`lr=0.02` 在约 15 步后验证 margin 已转负；
`lr=0.01` 在 10 步附近达到约 `accuracy=0.554、margin=+0.271`；继续到 30 步又接近
margin 0。因此预注册 10 步，避免把“多训练”误当成“训练更好”。

## 6. 训练门与 checkpoint 选择

真机返回质量门沿用旧 formal run 的严格配置；若离线预检或首次真机证据表明某个门与
结构化初始化不兼容，只能在提交前重新登记一个新 run，不能在已开始的 run 中改门。

训练结束后用冻结验证集评价 `initial.pt` 和全部已接受 `step_XXXX.pt`：

1. 条件 top-1 准确率最高；
2. 若相同，条件 NLL 最低；
3. 若仍相同，正确值相对最优错误值的平均间隔最大；
4. 若仍相同，选择更早 step。

只有所选 checkpoint 同时满足 `accuracy >= 0.50` 且 `mean margin >= 0`，才进入新的正式
真机推理。旧 5 道最终测试题只在模型与 checkpoint 均冻结之后使用。
