# 本机数独复现结果

日期：2026-11-17（Asia/Shanghai）。

环境：NVIDIA GeForce RTX 5060 Ti 16 GB，驱动 580.178.04，Python 3.13.5，PyTorch 2.12.0+cu130，CUDA 13.0，NumPy 2.4.6。

## 正确性检查

- 10 个 CPU 单元测试全部通过：合法盘、peer 图、NPZ 编码、263,169 参数、PL 初值、精确能量差、增量 field、安全 checkpoint 往返、count 约束恢复和实际解题。
- 相对作者实现的随机张量对照：PL 误差 `0`；`W/B` 梯度最大误差分别为 `9.31e-10` 和 `4.66e-10`；float32 board energy 因求和顺序不同，最大误差 `3.05e-5`。
- 合成 smoke：count 和 learned 两条路径都恢复 810/810 peer pair，均解出合法盘，0 wrong stops。

## 官方 Sudoku-Extreme 数据

流式抽取脚本验证了作者 split 的内容哈希：

| Split | Rows | 内容 SHA-256 |
|---|---:|---|
| train-s0 | 1,000 | `c45fad39fc3da28d3139157c38b068f300afa1b3e4292cffa32fc350b0cf4590` |
| train-s1 | 1,000 | `613e8620f1ea6bd97d26425aa3df38abf6076a1db7ff93b938a13cdcc4b7bb98` |
| train-s2 | 1,000 | `22c40e8c72ca605a2025075d55660c9c94ead76f3123c28778b1d9245a100d97` |
| dev10k | 10,000 | `beb5ceff36a9ada1eb7c90f1052f53089af21f19774203359485cb11fb0f9df8` |

## 三个训练 seed

每个 seed 都按论文配方从零训练：32 次 full-batch PL、heavy-ball momentum 0.5、初始学习率 540、余弦衰减、proximal L1 `3e-3/9`、每次更新独立数字置换。

| Seed | 本机 fit loop | 非零参数 | 恢复 peer pairs | 相对作者 W 最大误差 | B 最大误差 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.450 s | 7,716 | 810/810 | `2.98e-7` | `0` |
| 1 | 0.392 s | 7,750 | 810/810 | `3.58e-7` | `7.57e-10` |
| 2 | 0.391 s | 7,761 | 810/810 | `2.38e-7` | `0` |

非零参数数与论文/作者 checkpoint 的三个值完全一致。时间是本机热态训练循环，不等于论文 H200 的完整 fit-time 边界。

## 官方开发题搜索

下面使用作者的 Triton focused-Gibbs 内核，但权重来自本项目刚刚训练的 checkpoint：

| Model | 开发集范围 | Solved | Wrong stops | Budget failures |
|---|---:|---:|---:|---:|
| seed 0 | 前 1,000 题 | 1,000/1,000 | 0 | 0 |
| seed 1 | 前 100 题 | 100/100 | 0 | 0 |
| seed 2 | 前 100 题 | 100/100 | 0 | 0 |

seed 0 的 1,000 题搜索耗时 159.8 秒；mean FLOPs/puzzle 为 `1.565e9`。这不是完整的 10,000 题开发门控，更不是 412,786 题正式测试，因此目前结论是“数独复现链路和官方数据子集通过”，尚不是论文整行结果的完整复现。

作为搜索实现诊断，可读 NumPy 后端在每链仅 50,000 moves 时只解出开发集前 10 题中的 2 题，0 wrong stops；换成论文 Triton 内核和论文预算后，同 10 题为 10/10。这说明模型训练已对齐，而完整 Sudoku-Extreme 吞吐需要优化内核和大搜索预算。

## 正式测试集随机三题 smoke

用 NumPy PCG64、seed `20261117` 从官方 `test.csv` 连续均匀抽样，并拒绝 `dev10k` 行和重复行。前三题都属于论文保留的 412,786 题正式测试范围；流式扫描完整训练集后，三题的题面和完整解均为 0 次命中。

seed 0 checkpoint 使用论文 Triton focused-Gibbs 配置全部求解，轨迹每 4,096 moves 采样一次：

| Official row | Rating | Clues | Found move | Final energy | States | GIF duration | Result |
|---:|---:|---:|---:|---:|---:|---:|---|
| 289608 | 24 | 26 | 212,511 | -0.003988 | 53 | 9.37 s | solved |
| 99692 | 70 | 24 | 180,195 | -0.001073 | 45 | 8.37 s | solved |
| 72462 | 7 | 23 | 345,977 | -0.012210 | 86 | 13.51 s | solved |

三题合计 `3/3` solved、`0` wrong stops、`0` budget failures。GIF、最终帧和逐帧能量记录位于 `artifacts/sudoku-test-row<row>-inference-energy.{gif,png,json}`。其中 row 289608 的无轨迹采集纯搜索墙钟为 `0.572 s`；GIF 播放时长不是推理耗时。

这是同一模型和超参数下的可复现三题 smoke；单题运行的链 RNG 排布不同于 412,786 题整批评测，因此不并入正式测试准确率。

机器可读记录位于 `runs/sudoku-smoke/` 和 `runs/sudoku-official-s{0,1,2}/`（默认被 `.gitignore` 忽略）。

