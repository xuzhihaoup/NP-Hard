# CRAM 数独优先复现

本项目先复现论文 [Classical Energies Learn to Reason 1,000× Faster than Looped Models](https://arxiv.org/abs/2611.17309v1) 的数独部分，并参考：

- 作者实现：[Prefrontal-AI/CRAM](https://github.com/Prefrontal-AI/CRAM)
- 独立复现：[catid/hopfield](https://github.com/catid/hopfield)

当前实现包含两条明确分开的路径：

1. `learned`：论文主体的 263,169 参数 CRAM。每对格子有一个自由的 `9×9` 代价表，每格有 9 个一元代价；用伪似然、32 次 full-batch heavy-ball SGD、余弦学习率、proximal L1 和逐盘数字重标记训练。
2. `count`：参考 `catid/hopfield` 的无优化器对照。若两个格子在训练完成盘中从未取相同数字，就学习一条“不可相等”边。它适合快速检查数据、搜索和停止证书，但不是论文主结果的训练方法。

两条路径共用离散 focused Gibbs 搜索：4 条链、随机初始化、线索硬钳制、按局部能量聚焦选格、温度从 `0.40 h̄` 几何退火到 `0.31 h̄`，并用训练解拟合能量停止阈值。所有输出还会经过独立的行、列、宫和线索一致性检查。

## 先跑最小闭环

无需下载数据，使用 1,000 个合法数独完成盘的对称变换作为训练集：

```bash
PYTHONPATH=src python -m cram_sudoku smoke --device cuda
```

没有 GPU 时可用：

```bash
PYTHONPATH=src python -m cram_sudoku smoke --device cpu
```

结果写到 `runs/sudoku-smoke/`。这一步验证公式、训练、约束恢复、搜索、停止和合法性，不代表 Sudoku-Extreme 的论文级准确率。

观察一个完整的逐 move 推理过程（顶部显示当前能量和能量曲线）：

```bash
PYTHONPATH=src python scripts/render_sudoku_inference_gif.py \
  --checkpoint runs/sudoku-official-s0/model.pt \
  --output artifacts/sudoku-inference-energy.gif
```

运行 CPU 单元测试：

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## 使用 Sudoku-Extreme

本项目读取作者数据准备脚本生成的 `.npz` 格式：

- `solutions`: `(N, 81)`，数字可为 `1..9` 或 `0..8`
- `clue_mask`: `(N, 81)`，`True/1` 表示题目给定格

训练：

```bash
PYTHONPATH=src python -m cram_sudoku train \
  --data data/frm/split/train-s0.npz \
  --device cuda \
  --output runs/sudoku-s0/model.pt
```

求解单题：

```bash
PYTHONPATH=src python -m cram_sudoku solve \
  --checkpoint runs/sudoku-s0/model.pt \
  --puzzle '53..7....6..195....98....6.8...6...34..8.3..17...2...6.6....28....419..5....8..79'
```

完整论文协议、硬件差异和验收标准见 [REPRODUCTION.md](REPRODUCTION.md)。
本机已完成的三 seed 训练和开发子集结果见 [RESULTS.md](RESULTS.md)。

若已有固定版本的作者仓库，可让本项目训练的权重直接使用论文 Triton 搜索内核：

```bash
PYTHONPATH=src python scripts/evaluate_upstream_kernel.py \
  --upstream upstream --data-root data \
  --checkpoint runs/sudoku-s0/model.pt \
  --n 100 --output runs/sudoku-s0/dev100.json
```

## 结果边界

- 合成 smoke 的训练盘来自标准数独对称轨道，适合工程验收，不是官方 Sudoku-Extreme 划分。
- 本实现是可读参考；论文的大规模搜索使用作者的 Triton 内核。
- 论文 H200 时间不能直接与本机 RTX 5060 Ti 时间比较。
- 只有完成三个训练划分、10,000 题开发门控和 412,786 题测试后，才能声称复现论文完整数独结果。

