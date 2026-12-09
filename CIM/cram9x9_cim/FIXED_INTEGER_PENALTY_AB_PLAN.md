# 9×9 真机固定整数域 one-hot penalty 辨识实验

## 1. 要回答的问题

现有真机结果的严格 one-hot 合法率会在不同任务之间大幅波动。这个最小实验
专门区分两个解释：

1. one-hot penalty 相对于扰动和同步项确实太弱；
2. 即使提交矩阵完全受控，远端采样过程仍存在任务级非平稳性。

它不训练模型、不更新 `K/B`，也不选择最低能量行。每个任务返回的全部行都
保存并进入合法率分母。

## 2. 唯一自变量

使用与正式方案相同的 729 个逻辑自旋和 8 个同步参考自旋，共 737 spins。
默认比较同一格子内部的整数耦合：

```text
-64, -96, -127
```

三组条件共同固定：

- 浮点到整数的解释尺度：`common_scale=16`；
- 同一份 Gumbel unary 扰动及其整数边幅度：最大绝对值 `8`；
- 参考自旋同步边：整数 `+127`；
- `K=B=0`、无 pairwise 扰动；
- 8 个参考自旋、相同返回行数、Sampling 模式、`sort_solutions=False`。

需要注意：one-hot 平方项转换到 Ising 后，不仅产生同一格子候选 bit 之间的
负耦合，还产生线性场。在线性场用参考自旋表示后，它位于
logical-reference 边。因此三组矩阵允许变化的“one-hot 支持集”包括：

1. 同一格子内部的 logical-logical 边；
2. one-hot 线性项对应的 logical-reference 基线。

把这两部分解析地扣除后，脚本要求其余整数矩阵逐元素完全相同；固定 unary
扰动残差、reference-reference 同步边、零结构和 hash 都会写入审计文件。
如果任何一项不满足，脚本会在提交前失败。

默认三组矩阵的关键审计结果为：

| one-hot 整数边 | one-hot reference 基线 | 整数非法-合法基态能隙 | 矩阵 hash 前缀 |
|---:|---:|---:|---|
| -64 | -56 | 128 | `9f76f9952233` |
| -96 | -84 | 256 | `79c97fb8bb29` |
| -127 | -111 | 376 | `82177a9ad366` |

三者的所有精确整数全局基态都严格合法。这个事实用于排除“非法状态已经成为
整数基态”，但不预设有限温度/非平衡真机返回分布必然合法。

## 3. 真机任务设计

- 每个 penalty 条件重复 8 次，共 24 个独立任务；
- 使用随机完全区组：每连续 3 个任务各包含一次 `-64/-96/-127`，并用固定
  `schedule_seed` 随机化区组顺序及区组内条件顺序，避免条件和提交时间混淆；
- 每个任务默认请求 50 行；
- 每次重复同一条件时提交逐字节相同的整数矩阵；
- 保存矩阵、矩阵 hash、随机顺序、SDK 审计记录、完整原始行、逐行合法 mask、
  逐行整数能量和严格合法 categorical 状态；
- 汇总使用加权计数 `总合法行 / 总返回行`，不做 MAP、best-of-N、能量筛选或
  Sudoku oracle 筛选。

主要观察量：每个任务和每个条件的参考对齐率、严格 one-hot 合法率、给定参考
对齐后的 one-hot 合法率，以及同一字节矩阵在重复任务之间的极差。

## 4. 如何判读

- 如果合法率随 `-64 → -96 → -127` 稳定、单调提升，且同条件重复方差较小，
  说明 penalty 比值是主要因素；
- 如果均值有所提升但同一矩阵仍出现很大的任务间跨度，说明 penalty 影响平均
  能量景观，但不能解释远端非平稳性；
- 如果三组都出现相近的大幅任务间切换，主要问题不是客户端保零量化，也不是
  one-hot penalty 的单一取值。

24 个任务仍是辨识实验而不是最终统计结论。若观察到边界情况，应增加重复数，
而不是从已有任务中挑选高合法率批次。

## 5. 安全运行方式

第一步只生成和审计矩阵，不读凭证、不提交真机：

```bash
cd CIM/cram9x9_cim
PYTHONPATH=src:../cram4x4_cim/src \
python scripts/run_fixed_integer_penalty_ab.py \
  --output outputs/fixed-integer-penalty-ab
```

检查 `plan.json`、`matrices/` 和 24 个任务的随机顺序后，才显式提交这些已经
冻结的矩阵：

```bash
PYTHONPATH=src:../cram4x4_cim/src \
python scripts/run_fixed_integer_penalty_ab.py \
  --output outputs/fixed-integer-penalty-ab \
  --resume --confirm-remote
```

实现文件：

- `src/cram9x9_cim/fixed_integer_penalty_ab.py`：矩阵构造、逐元素审计和全行统计；
- `scripts/run_fixed_integer_penalty_ab.py`：dry-run、随机交错真机任务、证据落盘；
- `tests/test_fixed_integer_penalty_ab.py`：固定分量、调度与“全返回行”语义测试。

