# Sudoku-Extreme 复现协议

## 论文目标

论文的数独 CRAM 使用 81 个格子、每格 9 个候选值。能量为

\[
E(y)=\sum_{i<j}K_{ij}[y_i,y_j]+\sum_i B_i[y_i].
\]

共有 `3240×9×9 + 81×9 = 263,169` 个可学习参数。格子在训练前只是无结构索引；行、列、宫规则不进入模型。

训练配方：

- 每个 seed 使用 1,000 个 Sudoku-Extreme 训练题；
- 伪似然只在非线索格上求平均；
- 32 次 full-batch 更新；
- heavy-ball SGD，动量 `0.5`；
- 初始学习率 `540`，余弦衰减；
- proximal L1 `3e-3 / 9`；
- 每次更新对每盘独立随机置换数字标签。

推理配方：

- 每题 4 条随机初始化链，线索格固定；
- focused single-cell Gibbs；
- 温度 `0.40 h̄ → 0.31 h̄`，周期 524,288 moves；
- 聚焦阈值为训练解平均 own-field 加 `0.45 h̄`；
- 每 4,096 moves 精确重算 fields；
- 当任一链的能量 `E <= τ + 1e-3` 时停止，`τ` 是训练解最大能量。

## 本机分阶段验收

### M0：数学与数据单测

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

必须验证：263,169 参数、PL 初值为 `log(9)`、单格能量差与 field 一致、线索不变、生成盘合法、每格 20 个 peer、搜索返回合法解。

### M1：合成 smoke

```bash
PYTHONPATH=src python -m cram_sudoku smoke --device cuda
```

默认生成 1,000 个合法完成盘和每盘 30 个线索。验收：

- count 路径恢复恰好 810 条 peer 边，无假阳性/假阴性；
- learned 路径学得 810/810 条正对角 peer 表；
- 两条路径都解出内置题，线索一致，行/列/宫全部合法；
- learned 停止不得是错误停止。

若已下载作者仓库，可对照作者的能量、PL 和参数梯度实现：

```bash
PYTHONPATH=src python scripts/check_upstream_parity.py --upstream upstream
```

### M2：官方训练划分

使用作者固定版本准备数据：

```bash
git clone https://github.com/Prefrontal-AI/CRAM.git upstream
git -C upstream checkout --detach 62bbe830c7d6f87f2ba18f30a28039258b986454
uv sync --project upstream --frozen
uv run --project upstream python upstream/scripts/prepare_data.py sudoku
```

数据准备约需 32 GB 内存并写入约 2 GB。随后对 `train-s0/s1/s2` 分别训练本实现，比较：非零参数数、训练解最大能量、peer 表恢复、官方 checkpoint 权重与开发集解题率。

若只先取训练划分和开发集，可用本项目的流式低内存脚本（仍会下载完整源 CSV）：

```bash
PYTHONPATH=src python scripts/prepare_sudoku_subset.py \
  --upstream upstream --out data --splits 0 1 2
```

### M3：开发集门控

每个 seed 在同一固定搜索设置下跑 10,000 个开发题。进入正式测试前要求：

- 至少 9,999/10,000 solved；
- 0 wrong stops；
- 固定设置、checkpoint 哈希和数据哈希均写入报告。

先做一个较小、明确标注的内核 smoke（不能替代 10,000 题门控）：

```bash
PYTHONPATH=src python scripts/evaluate_upstream_kernel.py \
  --upstream upstream --data-root data \
  --checkpoint runs/sudoku-s0/model.pt \
  --n 100 --output runs/sudoku-s0/dev100.json
```

### M4：完整测试

仅在 M3 通过后，每个 seed 对 412,786 个未参与选择的测试题运行一次。论文报告约为 99.996% solved，失败应为到达预算而不是错误停止。

作者优化实现的对应命令（从 `upstream/experiments` 运行）是：

```bash
python sudoku.py diag
python sudoku.py search --split 0 --scale hbar --hi 0.40 --lo-t 0.31 --theta 0.45 --stop fit --data dev10k --out runs/CRAM-S/full/dev/cram0-hb-fit-s0.json
touch runs/CRAM-S/full/test-approved
python sudoku.py final --split 0 --scale hbar --hi 0.40 --lo-t 0.31 --theta 0.45 --stop fit
```

对 seed 1、2 重复开发与正式测试。不得把开发集、测试子集或 count 对照的结果写成完整论文复现。

## 硬件与时间口径

论文使用 NVIDIA H200；本机为 RTX 5060 Ti 16 GB。训练墙钟、Triton 编译和搜索吞吐只能作为本机测量，不能用于确认论文的“1,000×”硬件匹配速度结论。应同时记录：GPU/驱动、PyTorch/CUDA/Triton、代码 commit、数据哈希、冷启动/热启动边界和三个 seed。

