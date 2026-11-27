# CRAM 数独复现：仓库结构与完整方法

本文档从代码、数学和实验三个层面说明本仓库。目标是让读者能够回答五个问题：

1. 这个仓库解决什么问题，核心贡献是什么；
2. CRAM 如何从完成盘中学习数独约束；
3. 训练后的静态能量如何通过 focused Gibbs 搜索完成推理；
4. 从数独棋盘到 one-hot、局部场、交叉熵和参数更新时，每个张量具体是什么；
5. 数据、checkpoint、评估报告和 GIF 在仓库中如何流动。

论文与参考实现：

- 论文：[Classical Energies Learn to Reason 1,000× Faster than Looped Models](https://arxiv.org/html/2611.17309v1)
- 作者实现：[Prefrontal-AI/CRAM](https://github.com/Prefrontal-AI/CRAM)
- 独立参考：[catid/hopfield](https://github.com/catid/hopfield)
- 归属与复现声明：[NOTICE.md](NOTICE.md)

## 1. 方法主线

本项目最重要的设计不是“写一个数独求解器”，而是验证以下学习—推理范式：

> 用少量完成盘训练一个静态、可解释的两两能量函数，让行、列、宫约束以稀疏能量结构的形式自行出现；推理阶段不再运行神经网络循环，而是在该能量面上执行快速局部随机搜索。

这条主线包含三个关键点：

- **规则由数据恢复。** learned 路径把 81 个格子视为无结构索引；行、列、宫关系不进入训练或搜索。
- **训练与推理解耦。** 训练只优化单格条件伪似然，不展开搜索轨迹，也不做 BPTT。
- **推理是局部能量更新。** 当前棋盘始终决定下一步局部场，但每次只重采样一个自由格并增量更新缓存，不必重新运行一次完整 PyTorch 前向；L1 产生的稀疏结构使搜索可以用 Triton 高效执行。

仓库同时保留两条能量构造路径：

| 路径 | 作用 | 是否为论文主方法 |
|---|---|---|
| `learned` | 学习每个格子对的自由 `9×9` 代价表和每格一元代价 | 是 |
| `count` | 统计两个格子是否在训练完成盘中从未相等，直接构造排斥边 | 否；用于快速校验数据、搜索和停止逻辑 |

## 2. 端到端流程

```mermaid
flowchart LR
    A[Sudoku-Extreme CSV] --> B[固定 manifest<br/>流式抽取与哈希校验]
    B --> C[train-s0/s1/s2]
    B --> C2[dev10k / 正式 test]
    C --> D[伪似然训练<br/>32 次 full-batch]
    D --> E[W、B 与搜索统计量<br/>tau、ebar、hbar]
    E --> F[可读 NumPy 搜索]
    E --> G[官方 Triton GeneralSearch]
    F --> H[本地闭环与逐 move GIF]
    C2 --> G
    G --> I[开发集/测试集报告]
    G --> J[每 4096 moves 采样 GIF]
    H --> K[独立合法性检查]
    I --> K
    J --> K
```

训练和推理共享同一组学习参数，但输入与动态状态不同：

| 阶段 | 外部输入 | 运行中的状态 | 直接输出 |
|---|---|---|---|
| 训练 | 完整答案 `labels (N,81)` 与 `free (N,81)` | one-hot、局部场、logits、梯度 | 学到的 `W/B` 与搜索统计量 |
| 推理 | 带 `-1` 空格的题面 `puzzle (81,)` | 已填满的 `board`、缓存 `fields`、标量 `energy` | 通过门限并经独立验证的完整棋盘 |

因此，“完整答案进入训练”和“带空格题面进入搜索”是两条不同链路；开发集和测试集不参与训练。

从文件角度看，数据依次经过：

```text
data/sudoku-extreme/{train,test}.csv
             │
             ▼  scripts/prepare_sudoku_subset.py
             ├──► data/frm/split/train-s{0,1,2}.npz
             │           │
             │           ▼  python -m cram_sudoku train
             │   runs/sudoku-official-s{0,1,2}/{model.pt,model.json}
             │           │
             │           ├──► scripts/render_sudoku_inference_gif.py
             │           └──────────────┐
             │                          │
             └──► data/frm/dev10k/dev.npz / test.csv rows
                                        │
                                        ├──► scripts/evaluate_upstream_kernel.py ──► runs/*/*.json
                                        └──► scripts/render_test_sudoku_inference_gif.py
                                                                 │
                                                                 ▼
                                                   artifacts/**/*.{gif,png,json}
```

## 3. 仓库结构

```text
NP/
├── src/cram_sudoku/                 # 权威核心实现
│   ├── data.py                      # 表示、解析、合法性、数据加载
│   ├── energy.py                    # 稠密两两 CRAM 能量
│   ├── training.py                  # PL 训练、统计量、checkpoint
│   ├── counting.py                  # 无优化器 count 对照
│   ├── search.py                    # 可读 NumPy focused-Gibbs
│   ├── cli.py                       # smoke/train/solve 编排
│   ├── __init__.py                  # 公共 API
│   └── __main__.py                  # python -m cram_sudoku 入口
├── scripts/
│   ├── prepare_sudoku_subset.py     # 固定划分的流式数据抽取
│   ├── check_upstream_parity.py     # 与作者公式和梯度对齐
│   ├── evaluate_upstream_kernel.py  # 本地权重 + 作者 Triton 搜索
│   ├── render_sudoku_inference_gif.py
│   └── render_test_sudoku_inference_gif.py
├── tests/                           # 数学和工程单元测试
├── data/                            # 原始 CSV 与固定 NPZ 划分
├── runs/                            # checkpoint 与机器可读实验记录
├── artifacts/                       # GIF、最终帧、能量轨迹、打包文件
├── build/lib/cram_sudoku/           # 构建产物，不是权威源码
├── README.md                        # 快速入口
├── REPRODUCTION.md                  # M0–M4 复现协议
├── RESULTS.md                       # 本机实测结果
├── NOTICE.md                        # 论文和参考实现归属
└── pyproject.toml                   # 包配置与基础依赖
```

### 3.1 核心模块职责

| 模块 | 核心职责 | 关键输出 |
|---|---|---|
| `data.py` | 统一 `0..8` 数字编码、题面解析、行列宫验证、NPZ 加载、合成完成盘 | `labels`、`free mask`、合法性布尔值 |
| `energy.py` | 参数化 `W/B`，计算局部场、整盘能量和条件 logits | `SudokuCRAM` |
| `training.py` | 伪似然、数字重标记、heavy-ball、余弦学习率、proximal L1 | checkpoint 与搜索统计量 |
| `counting.py` | 从“训练中从未相等”恢复不可相等边 | `CountFit` |
| `search.py` | 将 PyTorch 能量导出为离散查表结构，执行多链 focused Gibbs | `SearchResult` |
| `cli.py` | 组织 smoke、正式训练、单题求解与报告写入 | `.pt`、`.json`、终端输出 |

`src/cram_sudoku/` 是唯一应当阅读和修改的实现目录。`build/lib/cram_sudoku/` 是打包时生成的副本，可能落后于 `src/`。

### 3.2 三类运行目录

- `data/`：实验输入。包含约 767 MB 原始 CSV，以及经过作者 manifest 和内容哈希校验的固定划分。
- `runs/`：模型与实验事实。`.pt` 保存权重、配置和训练统计量；`.json` 保存训练、评估、环境与哈希。
- `artifacts/`：面向观察和展示的 GIF、PNG、轨迹 JSON 与压缩包，不作为准确率统计来源。

`data/` 与 `runs/` 默认被 `.gitignore` 忽略。可视化脚本会把 `.gif`、`.png`、`.json` 三件套写在 `--output` 同一目录；若后续整理文件，建议三件套一起移动，否则 JSON 中记录的路径会失效。

当前工作区经过人工打包：经典 GIF、row 99692 GIF 和 row 72462 GIF 位于 `artifacts/展示/`，对应 PNG/JSON 仍在 `artifacts/` 根目录；row 289608 三件套仍在根目录。因此部分 JSON 的 `gif` 字段保留的是生成时路径，而不是移动后的现路径。重新生成时应以脚本的 `--output` 为准，压缩包只作为交付副本。

## 4. 数据与问题表示

### 4.1 内部编码

令：

- $M=81$：格子数；
- $C=9$：每格候选数字数；
- $y_i\in\{0,\ldots,8\}$：格子 $i$ 的内部数字；
- $p_{ia}=\mathbf 1[y_i=a]$：对应 one-hot；
- $\mathcal F$：非线索格集合。

仓库采用以下约定：

| 对象 | 表示 |
|---|---|
| 内部数字 | `0..8` |
| 文本题面数字 | `1..9` |
| 文本空格 | `.`, `0` 或 `_` |
| 解析后的空格 | `-1` |
| `clue_mask` | `True/1` 表示给定格 |
| `free` | `~clue_mask`，`True` 表示可更新格 |

训练文件中的完整答案可以是 `1..9` 或 `0..8`；`load_npz()` 会统一转换为 `0..8`。

### 4.2 题面如何进入推理

题面不作为第二路特征送进一个普通前馈网络，但它确实是搜索输入：它直接决定初始棋盘中哪些位置被固定、哪些位置可更新。推理时：

- 线索格被硬钳制为题面数字；
- 自由格随机初始化并参与搜索；
- 参考答案只用于搜索结束后的评分，不会泄漏给自由格的更新规则。

### 4.3 数独几何的使用边界

`sudoku_peer_mask()` 根据行、列、宫返回真实 peer 图：每格有 20 个 peer，共 810 条无序边。它只用于：

- 单元测试；
- 训练后规则恢复诊断；
- 最终行、列、宫合法性检查；
- GIF 中的冲突格着色。

learned 模型训练和 learned 搜索不会调用该函数，因此几何规则没有被硬编码到主方法中。

### 4.4 官方数据划分

固定数据源为 Hugging Face `sapientinc/sudoku-extreme` revision `58942f96baeb572ca3127e2a9e9c70f330783d6b`：

| 原始文件 | 题数 | 用途 |
|---|---:|---|
| `train.csv` | 3,831,994 | 固定抽取每个 seed 的 1,000 个训练题 |
| `test.csv` | 422,786 | 抽取 dev10k；其余 412,786 构成论文正式测试范围 |

本项目当前使用：

| Split | Rows | 内容 SHA-256 |
|---|---:|---|
| `train-s0` | 1,000 | `c45fad39fc3da28d3139157c38b068f300afa1b3e4292cffa32fc350b0cf4590` |
| `train-s1` | 1,000 | `613e8620f1ea6bd97d26425aa3df38abf6076a1db7ff93b938a13cdcc4b7bb98` |
| `train-s2` | 1,000 | `22c40e8c72ca605a2025075d55660c9c94ead76f3123c28778b1d9245a100d97` |
| `dev10k` | 10,000 | `beb5ceff36a9ada1eb7c90f1052f53089af21f19774203359485cb11fb0f9df8` |

`prepare_sudoku_subset.py` 仍会下载完整 CSV，但逐行抽取 manifest 指定位置，不把数百万字符串同时载入内存。写入 NPZ 前会验证 CSV 表头、总行数、目标行完整性和内容哈希。

### 4.5 训练样本中的 `labels`、`free` 与题面

从深度学习的数据接口看，`command_train()` 读取并搬到设备上的两个张量是：

```python
labels = torch.as_tensor(labels_np, dtype=torch.long, device=device)
free = torch.as_tensor(free_np, dtype=torch.bool, device=device)
```

若训练集有 1,000 道题，则二者都是二维张量：

| 变量 | 形状与类型 | 一个元素的含义 |
|---|---|---|
| `labels` | `(1000, 81)`, `torch.long` | 完整正确答案在某格的内部数字 `0..8` |
| `free` | `(1000, 81)`, `torch.bool` | 该格是否为原题空格、是否计入训练损失 |

这里最容易混淆的是：`labels` **不是**带 `-1` 的题面，而是已经填满的答案。题面的空格只保存在 `free` 中。例如，对某一格：

```text
labels[b, i] = 7     # 内部数字 7，即显示数字 8
free[b, i]   = True  # 这格在原题里是空格，训练时需要预测它
```

如果 `free[b,i] == False`，`labels[b,i]` 仍然保存该线索的正确数字。它虽然不贡献该位置的 loss，却仍作为预测其他格子时的条件上下文。

这与推理数据不同：

```text
训练：labels[b] = 81 个完整答案数字，free[b] 另行说明原题哪些格为空
推理：puzzle[i] = -1 表示空格，0..8 表示线索
```

`SudokuCRAM.one_hot()` 只接受 `0..8`，因此带 `-1` 的推理题面不会直接送进这个函数。搜索器会先随机填满自由格，再对完整的当前棋盘计算局部场。

### 4.6 数字置换增强的逐张量示例

每次参数更新都会为每张棋盘独立重命名数字。代码可以按四步理解：

```python
random_digit_scores = torch.rand(N, 9)       # (N, 9)
permutation = random_digit_scores.argsort(1) # (N, 9)
original_digits = labels.long()              # (N, 81)
batch_labels = permutation.gather(1, original_digits)  # (N, 81)
```

`random_digit_scores` 只是生成随机顺序的临时分数。即使浮点分数偶然相等，`argsort` 返回的仍是九个不同列下标的排列，所以 `permutation[b]` 总会包含 `0..8` 各一次。

取一个只展示三个数字的缩小例子：

```text
permutation[0]     = [2, 0, 1]
original_digits[0] = [0, 2, 1, 0]
batch_labels[0]    = [2, 1, 0, 2]
```

`gather(1, original_digits)` 中的参数 `1` 表示沿第 1 维，也就是数字查表维取值：

$$
\texttt{batch\_labels}[b,i]
=
\texttt{permutation}[b,\texttt{original\_digits}[b,i]].
$$

因此，同一张棋盘里每个原数字 `0` 都查到同一个新数字 `2`；结果中出现两个 `2`，是因为输入里本来有两个 `0`，不是置换表发生了重复。九个旧数字到九个新数字是一一映射，故“相等/不相等”关系和数独合法性保持不变。

这个增强改变的是数字名称，不改变：

- 81 个格子的位置；
- 哪些位置是线索或自由格；
- 行、列、宫中的相等关系。

严格说，线索位置和空格位置都没有被“换掉”；`free` 完全不变。只是完整答案中所有数字——包括线索格的值和自由格的训练目标——被同一张置换表一致重命名。默认 1,000 道题训练 32 次，模型会看到 32,000 次随机重标记后的呈现，但底层仍是 1,000 个棋盘结构，不应表述成获得了 32,000 个独立结构样本。

## 5. 两两 CRAM 能量

### 5.1 参数化

对每个无序格子对 $i<j$，学习自由代价表：

$$
W_{ij}\in\mathbb R^{C\times C}.
$$

每个格子还具有一元代价：

$$
B_i\in\mathbb R^C.
$$

离散棋盘的能量为：

$$
E(y)
=
\sum_{i<j}W_{ij}[y_i,y_j]
+
\sum_i B_i[y_i].
$$

若定义 $S_{ij}=W_{ij}$、$S_{ji}=W_{ij}^{\mathsf T}$、$S_{ii}=0$，也可以写成：

$$
E(y)
=
\frac12\sum_{i\ne j}S_{ij}[y_i,y_j]
+
\sum_i B_i[y_i].
$$

参数总数为：

$$
\binom{81}{2}\times9^2+81\times9
=3240\times81+729
=263\,169.
$$

论文的连续 mean-field 表达还包含负熵项。仓库中的 `SudokuCRAM.energy()` 实现交互项和一元项；训练标签与离散搜索状态均为 one-hot，此时熵为零。

### 5.2 局部场与精确能量差

固定其他格子时，将格子 $i$ 设为数字 $a$ 的局部代价为：

$$
\ell_i(a;y_{-i})
=
B_i[a]
+
\sum_{j\ne i}S_{ij}[a,y_j].
$$

若把当前值 $y_i$ 改为 $a$，整盘能量变化满足：

$$
E(y^{i\leftarrow a})-E(y)
=
\ell_i(a;y_{-i})-\ell_i(y_i;y_{-i}).
$$

因此单格精确条件分布的 logits 是：

$$
z_{ia}=-\ell_i(a;y_{-i}).
$$

这一恒等式连接了训练和推理：训练用它计算单格条件概率，推理用一次局部场之差得到精确能量变化，无需为每个候选数字重算整盘。

代码对应：

- `SudokuCRAM.fields()`：批量计算所有 $\ell_i(a)$；
- `SudokuCRAM.energy()` / `board_energy()`：计算整盘能量；
- `SudokuCRAM.conditional_logits()`：返回 $-\ell_i(a)$；
- `DiscreteEnergy.apply_move()`：增量更新能量与相邻 field。

### 5.3 `pairs`、`W` 与 `B` 的实际布局

模型没有保存一个 `(81,81,81)` 张量。实际初始化为：

```python
self.register_buffer("pairs", torch.triu_indices(81, 81, 1))
self.W = nn.Parameter(torch.zeros(3240, 9, 9))
self.B = nn.Parameter(torch.zeros(81, 9))
```

三者含义如下：

| 对象 | 实际形状 | 含义 |
|---|---:|---|
| `pairs` | `(2, 3240)` | 第 `e` 张能量表对应哪两个格子 |
| `W` | `(3240, 9, 9)` | 每个无序格子对的一张候选组合代价表 |
| `B` | `(81, 9)` | 每个格子对九个候选的基础一元代价 |

`torch.triu_indices(4,4,1)` 的缩小结果是：

```text
[[0, 0, 0, 1, 1, 2],
 [1, 2, 3, 2, 3, 3]]
```

也就是 `(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)`。81 个格子时同理，只保存 `i<j` 的 3,240 对，避免把 `(i,j)` 和 `(j,i)` 重复存两次。

`pairs` 是索引元数据，不需要梯度，所以用 `register_buffer` 而不是 `nn.Parameter`。buffer 仍会随 `model.to(device)` 移到 GPU，并进入 `state_dict`；区别只是优化器不会更新它。

对固定格子 `i`，`B[i]` 是长度为 9 的向量，而不是单个标量。`fields()` 最后的：

```python
return result + self.B
```

利用广播逐元素计算：

$$
\text{output}[b,i,a]=\text{result}[b,i,a]+B[i,a].
$$

它不是把 729 个偏置全部求和；每个批次、格子、候选只加与自己位置对应的一个基础代价。

### 5.4 one-hot 与“尝试 1～9”不是同一件事

`one_hot(labels)` 将：

```text
labels        (N, 81)
    ↓ F.one_hot(..., 9)
probabilities (N, 81, 9)
```

例如内部数字 `2` 变成 `[0,0,1,0,0,0,0,0,0]`。每个格子的向量只有当前正确/当前已填数字为 1；这里没有为该格显式创建九张不同棋盘。

九个候选是在 `fields()` 中一次性得到的。以预测格子 $i$ 为例：

- 其他格子 $j$ 的 one-hot 固定为完整答案中的 $y_j$，用于从 $W_{ij}$ 选择相应行或列；
- 目标格子的候选轴 $a$ 没有被求和，因而输出同时保留 $a=0,\ldots,8$ 九个值。

所以：

```text
one-hot 的作用：固定上下文格子的当前数字
W 中未收缩的候选轴：并行表示目标格填 1～9 的九种代价
```

对所有 81 个格子都执行同样计算，最终 `fields[b,i,:]` 是“固定该棋盘其余 80 格后，格子 `i` 分别填九个候选的局部代价”。这里每次概念上把 `i` 当待预测格、把所有 `j≠i` 当固定上下文；实现则把 81 个 `i` 并行算完。

### 5.5 `left/right`、`einsum` 与 `index_add_`

```python
left_cell, right_cell = self.pairs
```

得到两个长度为 3,240 的一维张量。对第 `e` 条边：

```text
left_cell[e]  = 较小的格子编号 i
right_cell[e] = 较大的格子编号 j
```

这里的 left/right 只是能量表的存储方向，不是棋盘上的左/右，也不是“左端永远是当前访问格”。例如格子 2 在 `(0,2),(1,2)` 中是 right，在 `(2,3),(2,4),...` 中又是 left。

`fields()` 要一次得到不含熵项的 $\partial E/\partial p$。对单条边能量 $p_i^{\mathsf T}W_{ij}p_j$：

$$
\frac{\partial E_{ij}}{\partial p_i}=W_{ij}p_j,
\qquad
\frac{\partial E_{ij}}{\partial p_j}=W_{ij}^{\mathsf T}p_i.
$$

所以同一条无序边需要分别向两个端点贡献一次，这正是后面 `left` 和 `right` 的来源。

设 `p = probabilities`，则：

```python
p[:, right_cell]  # (N, 3240, 9)
```

并且：

$$
\texttt{p[:,right\_cell]}[b,e,:]
=p[b,\texttt{right\_cell}[e],:].
$$

两个 `einsum` 分别处理能量表的两个存储方向：

```python
left  = torch.einsum("eac,bec->bea", W, p[:, right_cell])
right = torch.einsum("eac,bea->bec", W, p[:, left_cell])
```

当上下文是 one-hot 时，它们可直接读成：

$$
\texttt{left}[b,e,:]=W[e,:,y_{\mathrm{right}(e)}],
$$

$$
\texttt{right}[b,e,:]=W[e,y_{\mathrm{left}(e)},:].
$$

第一式固定右端当前数字并保留左端九个候选，第二式固定左端当前数字并保留右端九个候选。所谓“分别对两端求贡献”，只是同一张无序边表必须向两个端点提供局部场，并不是算法在一个目标上重复求了两次梯度。

用三候选的缩小能量表举例：

$$
W_e=
\begin{bmatrix}
10&11&12\\
20&21&22\\
30&31&32
\end{bmatrix},
\qquad
p_j=[0,0,1].
$$

固定右端为候选 2 后，$W_ep_j=[12,22,32]$。这三个数正是左端分别尝试三个候选的代价；one-hot 只选择了上下文列，目标候选行仍全部保留。

最后：

```python
result.index_add_(1, left_cell, left)
result.index_add_(1, right_cell, right)
```

沿格子维 `dim=1`，把 3,240 条边的候选代价累加回 81 个格子。若缩小例中 `left_cell=[0,0,1]`，那么前两条边的向量都会加到 `result[:,0,:]`，第三条加到 `result[:,1,:]`。因此：

$$
\texttt{result}[b,i,:]
=
\sum_{j\ne i}\text{pair contribution from }(i,j),
$$

再加 `B[i,:]` 就得到使用全局其他格子状态的 $\ell_i(:)$。

### 5.6 `fields()`、`energy()` 与 `evaluate()` 的职责

| 函数 | 输入 | 输出 | 主要用途 |
|---|---|---|---|
| `SudokuCRAM.fields` | `(N,81,9)` 概率/one-hot | `(N,81,9)` | 训练时得到所有单格候选代价 |
| `SudokuCRAM.energy` | `(N,81,9)` | `(N,)` | 训练后阈值统计、公式对齐与测试 |
| `DiscreteEnergy.fields` | 一张完整 `board (81,)` | `(81,9)` | 搜索初始化和周期性精确刷新 |
| `DiscreteEnergy.evaluate` | 一张完整 `board (81,)` | 标量 | 搜索初始化、刷新与能量比较 |
| `DiscreteEnergy.apply_move` | 棋盘、缓存 field、能量、一次 move | 新能量，并原地改缓存 | 普通搜索步的增量更新 |

`energy()` 计算的是模型定义的整盘能量，不是训练 loss。训练真正反向传播的是下一节的伪似然交叉熵。代码里看不到 Python 的 pair 循环，是因为 `einsum` 或 NumPy 高级索引已经把“对所有边取值并求和”向量化了；循环仍存在于张量算子的底层执行中。

## 6. 伪似然训练

### 6.1 损失函数

每个训练样本包含完整解 $y^{(b)}$ 和自由格集合 $\mathcal F_b$。单格条件概率为：

$$
q_{bi}(a)
=
\frac{\exp[-\ell_i(a;y^{(b)}_{-i})]}
{\sum_{c=0}^{8}\exp[-\ell_i(c;y^{(b)}_{-i})]}.
$$

伪似然损失是所有训练盘自由格上的平均交叉熵：

$$
\mathcal L_{\mathrm{PL}}
=
-\frac{1}{N_F}
\sum_b\sum_{i\in\mathcal F_b}
\log q_{bi}\!\left(y_i^{(b)}\right),
\qquad
N_F=\sum_b|\mathcal F_b|.
$$

代码中的完整形状链是：

```text
batch_labels                         (N, 81)
    ↓ one_hot
probabilities                        (N, 81, 9)
    ↓ fields，再取负号
logits                               (N, 81, 9)
    ↓ transpose(1, 2)
cross_entropy input                  (N, 9, 81)
integer target = batch_labels        (N, 81)
    ↓ reduction="none"
nll                                  (N, 81)
    ↓ 与 free 相乘、求和并除以 free.sum()
loss                                 标量
```

交叉熵的监督答案不需要另行构造 one-hot 张量；它就是增强后的整数类别 `batch_labels[b,i]`。数学上若真实分布为 one-hot $t_{bia}=\mathbf1[a=y_{bi}]$，则：

$$
-\sum_{a=0}^{8}t_{bia}\log q_{bi}(a)
=
-\log q_{bi}(y_{bi}).
$$

所以“只写正确类别的一项”不是少算了八项：另外八项的目标系数为零，而 $q$ 的 softmax 分母仍然使用全部九个 logits，九个候选都参与竞争。

虽然 `conditional_logits(labels)` 接收了完整答案，但不存在目标格自身的标签泄漏。模型没有 $W_{ii}$ 自环，因此 $\ell_i(:)$ 不依赖 $p_i$；`labels[:,i]` 只作为其他格子条件分布的上下文。代码一次并行计算 81 个条件分布，每一行都遵循“当前 `i` 遍历候选、其余 `j` 固定”的逻辑。

计算局部场时，其他格子使用完整解中的标签；`free` 只决定哪些位置计入损失。训练不运行搜索，也不对推理轨迹求梯度。

所有参数从零初始化。初始时九个数字等概率，因此：

$$
\mathcal L_{\mathrm{PL}}(W=0,B=0)=\log9\approx2.197224.
$$

### 6.2 数字重标记增强

每次更新、每个训练盘独立采样数字置换：

$$
\pi_{b,k}:\{0,\ldots,8\}\rightarrow\{0,\ldots,8\},
$$

并替换：

$$
y_i^{(b)}\leftarrow\pi_{b,k}(y_i^{(b)}).
$$

位置和 free/clue mask 不变。该增强向模型表达“数字名称可任意置换”，同时仍不提供行、列、宫信息。

代码中 `argsort + gather` 的逐张量例子见 4.6 节。增强发生在每次 update 的 loss 前，所以 `F.cross_entropy` 的 target 是 `batch_labels`，不是未重标记的原始 `labels`。

### 6.3 优化配方

每个 seed 使用 1,000 个训练题，执行 32 次 full-batch 更新。第 $k$ 次更新的学习率为：

$$
\eta_k
=
\frac{540}{2}
\left[1+\cos\left(\frac{\pi k}{32}\right)\right],
\qquad k=0,\ldots,31.
$$

为避免与论文连续推理状态 $v_i$ 混淆，本文把 heavy-ball 的训练动量记为 $u_k$：

$$
u_k=0.5u_{k-1}+\nabla_\theta\mathcal L_{\mathrm{PL}}(\theta_k),
$$

$$
\widetilde\theta_{k+1}=\theta_k-\eta_ku_k.
$$

随后对 $W$ 和 $B$ 都执行 proximal L1 soft-threshold：

$$
\theta_{k+1}
=
\operatorname{sign}(\widetilde\theta_{k+1})
\max\left(
|\widetilde\theta_{k+1}|-\eta_k\lambda,
0
\right),
$$

其中：

$$
\lambda=\frac{3\times10^{-3}}9.
$$

这里的 L1 不是简单加到 autograd loss，而是每次更新后的 proximal 步。它会把大量参数精确压到零，为后续稀疏搜索创造条件。

对应代码执行顺序是：

```text
model.zero_grad(set_to_none=True)
→ loss = pseudolikelihood(model, batch_labels, free)
→ loss.backward()
→ u = momentum * u + parameter.grad
→ parameter -= learning_rate * u
→ parameter = sign(parameter) * max(abs(parameter) - learning_rate*l1, 0)
```

`pseudolikelihood()` 只负责返回标量 loss；反向传播和参数更新位于 `fit_pseudolikelihood()`。当前实现没有实例化常规 PyTorch optimizer，而是手写 heavy-ball 和 soft-threshold，以精确复现配方。近端 L1 同时逐元素作用于 `W` 和 `B`：小参数会变成精确零，之后推理可删除整张为零的 pair table。训练变量 `velocity`/本文 $u_k$ 只是梯度历史，不是论文动力学中的连续状态 $v_i$。

### 6.4 训练后统计量

训练结束后，从原始训练完成盘拟合搜索需要的统计量。令正确数字的 own-field 为：

$$
\ell_{bi}^{\mathrm{own}}
=
\ell_i(y_i^{(b)};y_{-i}^{(b)}).
$$

停止阈值：

$$
\tau=\max_b E(y^{(b)}).
$$

聚焦搜索参考场：

$$
\bar e
=
\frac1{N_{\mathrm{train}}M}\sum_{b,i}\ell_{bi}^{\mathrm{own}}.
$$

温度单位是所有严格正的两两参数均值，不包含 $B$：

$$
\bar h
=
\operatorname{mean}\{W_{ij}[a,c]\mid W_{ij}[a,c]>0\}.
$$

同时记录最小单格 margin：

$$
\delta_{\min}
=
\min_{b,i}
\left[
\min_{a\ne y_i^{(b)}}\ell_i(a;y_{-i}^{(b)})
-
\ell_i(y_i^{(b)};y_{-i}^{(b)})
\right].
$$

$\delta_{\min}$ 用于诊断，不直接进入当前搜索。

| 数学量 | checkpoint 字段 |
|---|---|
| $\tau$ | `energy_threshold` |
| $\bar e$ | `mean_own_field` |
| $\bar h$ | `mean_positive_cost` |
| $\delta_{\min}$ | `minimum_margin` |

### 6.5 Checkpoint 内容

`save_checkpoint()` 通过临时文件和原子替换写入：

- `W`, `B`；
- `fit_config`；
- loss 序列与纯 fit loop 秒数；
- 上述四个训练统计量；
- 数据来源、行数和硬件环境元数据。

加载使用 `torch.load(..., weights_only=True)`，测试覆盖安全往返。

### 6.6 从一张棋盘到 loss 的调试视图

若像调试普通分类网络一样沿调用链查看变量，建议按以下顺序断点：

| 位置 | 变量 | 典型形状 | 应检查的含义 |
|---|---|---:|---|
| `cli.command_train` | `labels` | `(1000,81)` | 完整答案，值为 `0..8` |
| `cli.command_train` | `free` | `(1000,81)` | `True` 的位置才计入 loss |
| `training.fit_pseudolikelihood` | `permutation` | `(1000,9)` | 每行是 `0..8` 的一个排列 |
| 同上 | `batch_labels` | `(1000,81)` | 本 update 重命名后的完整答案 |
| `energy.one_hot` | `probabilities` | `(1000,81,9)` | 每格只有当前标签位置为 1 |
| `energy.fields` | `left/right` | `(1000,3240,9)` | 每条边向两个端点提供的九候选代价 |
| 同上 | `result + B` | `(1000,81,9)` | 全部格子的九候选局部场 |
| `energy.conditional_logits` | `logits` | `(1000,81,9)` | `-field`，越大表示候选能量越低 |
| `training.pseudolikelihood` | `nll` | `(1000,81)` | 每盘每格的条件负对数似然 |
| 同上 | `loss` | `()` | 只在所有 `free=True` 位置取平均 |

对一个具体自由格 `(b,i)`，可以把调试过程压缩成：

```python
costs = fields[b, i]                 # 9 个候选局部代价
logits_i = -costs                    # 9 个分类 logits
probs_i = logits_i.softmax(dim=0)    # 9 类概率，和为 1
target = batch_labels[b, i]          # 一个 0..8 整数
cell_nll = -probs_i[target].log()    # 与 cross_entropy 该位置一致
```

零初始化时九个候选 logits 全相同，故每格 `cell_nll = log(9)`。训练的目标是让正确类别的局部代价相对另外八类更低，而不是直接最小化每张训练盘的 `energy()` 标量。

## 7. learned 路径学到了什么

数独中，共享行、列或宫的两个格子不能取相同数字。训练并未提供这张图，但 learned 模型在 L1 后形成稀疏结构：peer pair 的 `9×9` 表表现为正的同数字对角代价。

`rule_diagnostics()` 将每个 pair table 的对角线取均值，并与只用于评估的真实 peer 图比较。当前三个 seed 都恢复了 810/810 条 peer 约束，且非零参数数 `7,716 / 7,750 / 7,761` 与作者 checkpoint 一致。

需要区分两个统计口径：

- **810 条规则边**：正对角结构恢复出的数独 peer 关系；
- **运行时非零 pair block**：只要表内任一元素非零就会被快速内核保留，其中还可能包含少量负值块，因此数量会高于 810。

## 8. count 对照

count 路径参考 `catid/hopfield`，不使用优化器。对格子对 $i<j$，统计：

$$
N_{ij}=\sum_b\mathbf1[y_i^{(b)}=y_j^{(b)}].
$$

若 $N_{ij}=0$，建立“不可相等”边：

$$
A_{ij}=\mathbf1[N_{ij}=0].
$$

能量为：

$$
E_{\mathrm{count}}(y)
=
\sum_{i<j}A_{ij}\mathbf1[y_i=y_j].
$$

代码上等价于为每条边放置 `9×9` 单位矩阵，并使用 $\tau=0$、$\bar e=0$、$\bar h=1$。它提供一个清晰的工程对照：若数据、field、搜索和停止逻辑正确，合成训练集应恢复恰好 810 条边并求得合法解。

## 9. Focused Gibbs 推理

### 9.1 初始化

每题运行 $R=4$ 条链。每条链：

$$
y_i=
\begin{cases}
\text{题面线索},&i\notin\mathcal F,\\
\operatorname{Uniform}\{0,\ldots,8\},&i\in\mathcal F.
\end{cases}
$$

线索格始终固定，不会被选中更新。

### 9.2 聚焦选格

在 move $t$，定义高局部代价自由格集合：

$$
\mathcal A_t
=
\left\{
i\in\mathcal F:
\ell_i(y_i;y_{-i})>\bar e+0.45\bar h
\right\}.
$$

若 $\mathcal A_t$ 非空，就从中均匀选格；否则从全部自由格均匀选格：

$$
i_t\sim
\begin{cases}
\operatorname{Uniform}(\mathcal A_t),&\mathcal A_t\ne\varnothing,\\
\operatorname{Uniform}(\mathcal F),&\text{otherwise}.
\end{cases}
$$

这使计算集中在当前局部能量异常的格子，同时保留无聚焦候选时的全局探索。

### 9.3 Heat-bath 更新

被选格的新数字按能量条件分布采样：

$$
P(y_{i_t}\leftarrow a)
=
\frac{\exp[-\ell_{i_t}(a)/T_t]}
{\sum_c\exp[-\ell_{i_t}(c)/T_t]}.
$$

温度以 524,288 moves 为周期作几何退火：

$$
T_t
=
0.40\bar h
\left(\frac{0.31}{0.40}\right)^{(t\bmod524\,288)/524\,288}.
$$

周期结束后温度回到 $0.40\bar h$，再开始一轮退火。

上式描述共同的退火日程。NumPy 后端逐 move 计算 $T_t$；Triton 后端在每个 4,096-move kernel/check 块开始时计算一次温度，并在该块内保持不变。

### 9.4 增量更新与精确刷新

一次 move 的能量差为：

$$
\Delta E
=
\ell_i(y_i^{\mathrm{new}})
-
\ell_i(y_i^{\mathrm{old}}).
$$

搜索只更新与格子 $i$ 相连的其他格子的 field，而不从头计算整盘。每条链累计 4,096 次 Gibbs 尝试后，再从当前棋盘精确重算 field 和能量，消除增量浮点误差；采样回原值也计一次尝试。可读 NumPy 后端使用 float64，Triton 后端按其内核精度执行。

### 9.5 停止、返回与独立验证

任意链首次满足：

$$
E(y)\le\tau+10^{-3}
$$

时，该链被冻结。NumPy 后端在逐 move 循环中检测门限并返回；Triton 后端在 kernel 内记录精确 found move，并在下一次 4,096-move check 汇总题目状态。

若预算耗尽仍没有链通过，NumPy `SearchResult` 会返回搜索中最低能量棋盘。官方 Triton 评估则在 check 点维护最低能量状态并对其是否等于 target 进行评分；当前 `evaluate_upstream_kernel.py` 输出汇总指标，不导出该棋盘本身。

仓库将停止与正确性分开记录：

| 字段 | 含义 |
|---|---|
| `stopped` | 是否有链通过能量门限 |
| `valid` | NumPy CLI/渲染器使用 `is_valid_solution()` 检查行、列、宫和线索 |
| `solved` | Triton 评估中返回状态是否与官方 target 逐格完全相等 |
| `wrong_stop` | 已通过能量门限，但对应的 `valid`/`solved` 为假 |
| `budget_failures` | 达到预算仍未通过门限 |
| `unstopped_but_right` | 未通过门限，但预算末盘恰好正确 |

验证口径随入口而异：NumPy CLI 和两类 GIF 都调用 `is_valid_solution()`；测试 GIF还要求末盘与官方答案完全一致。批量 `evaluate_upstream_kernel.py` 直接沿用作者 summary，以 target 逐格相等定义 `solved`，不会额外调用行、列、宫检查。所有这些验证都只用于评估，不参与搜索决策。

### 9.6 从 PyTorch 参数导出离散搜索结构

单题 CLI 中的关键调用是：

```python
energy_model = DiscreteEnergy.from_model(model, statistics)
result = focused_gibbs(energy_model, puzzle, config)
```

这里的“编译”更准确地说是**导出和表示转换**，不包含重新训练、JIT 或机器码生成。`from_model()` 依次完成：

1. `model.W.detach()`：退出 autograd 计算图；
2. `.cpu().numpy()`：把 PyTorch 参数转为 NumPy 查表；
3. `model.pairs.T`：把 `(2,E)` 转成搜索器使用的 `(E,2)`；
4. 删除整张 `9×9` 表精确为零的 pair block；
5. 携带训练得到的停止、聚焦和温度统计量；
6. 在 `__post_init__()` 中建立 `cell → incident edges` 反向索引。

删除全零边不会改变任何棋盘能量，只减少搜索工作量。转换前后的数学函数仍是同一个 $E(y)$；改变的是存储格式和更新方式。

### 9.7 `fields(board)`、`evaluate(board)` 与高级索引

搜索初始化时，每条链先得到一个已经填满的离散棋盘 `board (81,)`，然后调用：

```python
fields = energy_model.fields(board)    # (81, 9)
energy = energy_model.evaluate(board)  # float
```

二者职责不同：

- `fields[i,a]` 用于比较格子 `i` 的九个候选、选择异常格和执行 heat-bath；
- `energy` 用于停止门限、历史最佳状态和增量一致性检查。

`evaluate()` 中没有显式 Python 循环，是因为下面的 NumPy 高级索引一次为每条边取出当前数字组合的代价：

```python
edge = np.arange(len(pairs))
tables[edge, board[pairs[:, 0]], board[pairs[:, 1]]]
```

结果是长度为 `E` 的向量，第 `e` 项恰为：

$$
W_e[y_{\mathrm{left}(e)},y_{\mathrm{right}(e)}].
$$

再对它求和，并加上同样向量化取得的 81 个 `B[i,y_i]`，就得到整盘能量。

聚焦选格时的：

```python
own = fields[np.arange(81), board]
```

不是“多加一维”，而是成对高级索引：

$$
\texttt{own}[i]=\texttt{fields}[i,\texttt{board}[i]].
$$

`np.arange(81)` 提供第 `0..80` 行，`board` 提供每行应选择的当前数字列，输出是一维 `(81,)`。如果只写 `fields[board]`，NumPy 会用数字 `0..8` 去重复选择**行**，语义完全不同。

### 9.8 一次 focused-Gibbs move 如何使用当前棋盘

完整的一步可以按状态变化理解：

```text
当前 board / fields / energy
    │
    ├─ own[i] = fields[i, board[i]]
    ├─ 从高 own 的自由格中选 cell
    ├─ probabilities = softmax(-fields[cell] / temperature)
    ├─ 采样 new_value
    └─ apply_move(cell, new_value)
           ├─ ΔE = fields[cell,new] - fields[cell,old]
           ├─ 修改 board[cell]
           └─ 只修正所有 incident peer 的九候选 field
```

因此对“每一步是否把新棋盘重新输入网络”的准确回答分两层：

- **数学上是。** 修改后的棋盘就是下一步条件分布的状态，新数字会影响其相邻格子的局部场；
- **工程上不是完整前向。** 代码不在每一步重新调用 PyTorch `one_hot → fields`，也不每步从头遍历全部边，而是缓存 `board/fields/energy` 并只更新受本次 move 影响的边。

由于模型没有自相互作用，改变 `board[cell]` 不会改变 `fields[cell,:]` 本身；它改变的是以该格为上下文的其他格子的 field。每 4,096 次尝试或发生周期重启时才进行一次全量 `fields/evaluate` 刷新。

### 9.9 论文连续状态 `v` 与当前离散实现

论文的连续 mean-field 视角可以写成：

$$
\tau_i\frac{dv_i}{dt}
=
-v_i-\left(\sum_jS_{ij}p_j+B_i\right),
$$

Euler 离散后类似：

$$
v_i\leftarrow(1-\eta)v_i
-\eta\left(\sum_jS_{ij}p_j+B_i\right),
\qquad
p_i=\operatorname{softmax}(\beta v_i).
$$

若只作概念对应，可把当前单格条件 logits 看成：

$$
v_i(a)\leftrightarrow-\ell_i(a),
\qquad
\beta\leftrightarrow1/T.
$$

但这不是 `search.py` 实际执行的状态更新。当前仓库没有持久保存一个 `(81,9)` 的连续 `v`，也没有运行上述 Euler 循环。它维护的是：

| 动态量 | 形状 | 含义 |
|---|---:|---|
| `board` / $y$ | `(81,)` | 每格当前具体数字 |
| `fields` / $\ell$ | `(81,9)` | 由当前离散棋盘决定的候选局部代价缓存 |
| `energy` / $E$ | 标量 | 当前整盘能量 |

然后直接按 $\operatorname{softmax}[-\ell_i/T]$ 对一个格子采样。所谓“显式保存 $v$”，是指把连续状态张量作为跨迭代持久变量并按动力学更新；本实现的 `(81,9)` `fields` 虽然形状相同，却是由离散棋盘决定的能量导数缓存，不能把二者当成同一个变量。

同样要区分训练中的 `velocity`：它只是 heavy-ball 梯度历史 $u_k$，既不是棋盘状态，也不是连续推理状态 $v_i$。

## 10. 两个搜索后端

本仓库有两个职责不同的搜索后端：

| 维度 | 可读 NumPy 后端 | 作者 Triton 后端 |
|---|---|---|
| 入口 | `search.py::focused_gibbs` | 上游 `GeneralSearch`，由本仓库脚本接入 |
| 目标 | 公式理解、单测、本地 smoke、逐 move 轨迹 | 论文配置下的大规模开发集与测试集搜索 |
| 状态更新 | Python/NumPy 增量 field | CUDA/Triton 稀疏增量 field |
| 默认预算 | 每链 50,000 moves | 每题内部 cap `4e11` FLOPs |
| 温度更新粒度 | 每 move 更新 | 每 4,096-move 块更新，块内恒定 |
| 退火周期末 | 温度重置，并重随机化自由格 | 只把温度从低温重置到高温，不重置棋盘 |
| 随机数轨迹 | NumPy RNG | Triton RNG |

两者共享相同的高层方法：4 链、线索钳制、focused single-cell heat-bath、`0.40h̄ → 0.31h̄` 退火、每 4,096 moves 精确刷新以及拟合能量门限。

NumPy 默认 50,000 moves，不会到达 524,288 的周期边界。正式开发集评估、正式测试 smoke 和测试集 GIF 使用 Triton 后端。

## 11. 稀疏搜索与复杂度

令 $P=\binom M2$ 为全部无序格子对数，$D=\max_i\deg(i)$ 为删除全零 pair block 后的最大邻接度。

模型参数存储为：

$$
PC^2+MC=263\,169.
$$

训练阶段对完整 pair table 做 dense field 计算，一个 full batch 的主要复杂度为：

$$
O(N_{\mathrm{batch}}PC^2).
$$

L1 后，推理会裁掉精确全零的 pair block。一次增量 move 的主要复杂度降为 $O(DC+C)$。

可读 NumPy 后端的 `fields(board)` 已知每个上下文数字，只需为每条保留边取一行和一列、各累加 $C$ 个数，因此全量重算为 $O(EC)=O(MDC)$；每 4,096 次尝试刷新一次后的摊销复杂度为：

$$
O\left(DC+C+\frac{MDC}{4096}\right).
$$

作者 Triton 内核使用固定稀疏矩阵布局，其报告采用包含 $C^2$ 精确刷新项的 FLOP 口径。单链 move 内部估算为：

$$
F_{\mathrm{move}}
=
2DC+(2D+1)+5C+4
+
\frac{2MDC^2}{4096}.
$$

这些项依次对应邻居 field 更新、focused 标志、九分类 heat-bath、能量/停止检查和周期性精确刷新。当前 seed 0 checkpoint 的 $D=30$，单链约 `746.108` FLOPs/move。

## 12. 脚本层如何接入完整实验

### 12.1 `prepare_sudoku_subset.py`

该脚本读取固定作者 checkout 中的 split manifest，从固定 Hugging Face revision 下载 CSV，逐行抽取目标划分，校验内容哈希后写入 `data/frm/`。作者完整 `prepare_data.py sudoku` 还会生成 `full-all` 与测试 shards，供 412,786 题完整评估使用。

### 12.2 `check_upstream_parity.py`

在相同 `W/B` 和随机 batch 上比较整盘能量、伪似然、`W` 梯度和 `B` 梯度。这一步验证数学实现与作者实现一致，而不是仅比较最终准确率。

### 12.3 `evaluate_upstream_kernel.py`

该脚本把本仓库训练出的 `W/B` 送入作者 Triton `GeneralSearch`：

1. 从匹配的 `train-s{seed}` 重建 $\tau,\bar e,\bar h$；
2. 从作者 manifest 读取相对温度和 focus 参数；
3. 加载 `dev10k`、`full-all` 或指定 `test.csv` 行；
4. 执行搜索；
5. 写入 checkpoint hash、数据范围、搜索耗时、环境和 summary。

验收时必须读取 JSON 中的 `solved`、`stopped`、`wrong_stops` 和 `budget_failures`，不能只看进程退出码。

`--test-row` 决定实际读取哪道题；`--selection-seed` 只把外部抽样种子写入 JSON，脚本本身不会依据该 seed 选行。

### 12.4 两类 GIF

`render_sudoku_inference_gif.py` 使用可读 NumPy 后端，对内置经典示例逐 move 记录全部链，结束后抽取 winning chain。该题不是官方训练、开发或测试题，默认 24 fps。

`render_test_sudoku_inference_gif.py` 从官方 `test.csv` 读取指定行，使用 Triton `GeneralSearch`：

- 每 4,096 moves 记录一个 checkpoint，不是逐 move 录像；
- 保存全部链后，选择最早通过门限的 winning chain；
- 末帧显示真实 found move；
- 末盘必须等于官方答案并通过独立合法性检查；
- 默认 8 fps，首帧停 1 秒、末帧停 2 秒。

当前渲染版已去掉顶部的 `CRAM Sudoku inference • winning chain ...` 大标题，也不在解出后的末帧显示 `SOLVED • valid rows, columns, boxes, and clues` 状态条；顶部仍保留 move、当前能量、历史最佳能量、停止阈值和能量曲线，因为这些是轨迹本身的信息。

GIF 播放时长是人为可视化时长，不等于推理墙钟。轨迹 JSON 会记录 checkpoint SHA、样本信息、chain、found move、采样 steps、能量、停止阈值和搜索 summary。

## 13. 正确性验证体系

仓库按“局部不变量 → 作者公式对齐 → 完整闭环 → 官方数据搜索”逐层验收。

### 13.1 CPU 单元测试

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

当前 10 个测试覆盖：合成完成盘合法、peer 图、冲突题面拒绝、NPZ 编码、263,169 参数、初始 PL=`log(9)`、field/能量差、增量/全量 field、checkpoint 往返，以及 count 搜索闭环。

### 13.2 作者实现对齐

当前实测：

- PL 误差：`0`；
- `W` 梯度最大误差：`9.31e-10`；
- `B` 梯度最大误差：`4.66e-10`；
- float32 board energy 最大误差：`3.05e-5`，来自求和顺序差异。

### 13.3 合成 smoke

```bash
PYTHONPATH=src python -m cram_sudoku smoke --device cuda
```

这一步同时运行 count 与 learned 路径，验证训练、规则恢复、搜索、停止、checkpoint 和最终合法性。两条路径都恢复 810/810 peer pairs 并求出合法盘。

## 14. 可复现运行顺序

### 14.1 固定作者仓库与数据

```bash
git clone https://github.com/Prefrontal-AI/CRAM.git upstream
git -C upstream checkout --detach 62bbe830c7d6f87f2ba18f30a28039258b986454
uv sync --project upstream --frozen

PYTHONPATH=src uv run --project upstream python scripts/prepare_sudoku_subset.py \
  --upstream upstream --out data --splits 0 1 2
```

以下复现命令显式通过 `uv run --project upstream` 使用作者锁定环境；仅执行 `uv sync` 不会让裸 `python` 自动进入 `upstream/.venv`。基础包依赖是 NumPy 与 PyTorch；数据下载额外需要 `huggingface-hub`，GIF 额外需要 Pillow 和系统 `ffmpeg`。

[RESULTS.md](RESULTS.md) 中的现有本机测量来自当前工作环境（PyTorch 2.12.0+cu130），不是 upstream lock 的 PyTorch 2.11/cu128 环境。复现实验时应固定其中一种环境并单独记录，计时不要跨环境混合比较。

### 14.2 训练三个 seed

```bash
for s in 0 1 2; do
  PYTHONPATH=src uv run --project upstream python -m cram_sudoku train \
    --data data/frm/split/train-s${s}.npz \
    --device cuda --seed ${s} \
    --output runs/sudoku-official-s${s}/model.pt \
    --reference-checkpoint upstream/checkpoints/sudoku-extreme/seed${s}/model.pt
done
```

### 14.3 运行开发子集

```bash
PYTHONPATH=src uv run --project upstream python scripts/evaluate_upstream_kernel.py \
  --upstream upstream --data-root data \
  --checkpoint runs/sudoku-official-s0/model.pt --split 0 \
  --data dev10k --offset 0 --n 1000 \
  --output runs/sudoku-official-s0/dev1000.json
```

### 14.4 运行一个正式测试行

```bash
PYTHONPATH=src uv run --project upstream python scripts/evaluate_upstream_kernel.py \
  --upstream upstream --data-root data \
  --checkpoint runs/sudoku-official-s0/model.pt --split 0 \
  --data test-csv --test-row 289608 \
  --selection-seed 20261117 --n 1 \
  --output runs/sudoku-official-s0/test-row289608.json
```

这里的 row `289608` 是预先抽样得到的显式输入；`--selection-seed` 仅保存抽样来源信息。

### 14.5 生成测试题 GIF

```bash
PYTHONPATH=src uv run --project upstream python scripts/render_test_sudoku_inference_gif.py \
  --upstream upstream --data-root data \
  --checkpoint runs/sudoku-official-s0/model.pt --split 0 \
  --test-row 289608 --selection-seed 20261117 \
  --fps 8 \
  --output artifacts/sudoku-test-row289608-inference-energy.gif
```

完整的 M0–M4 验收协议见 [REPRODUCTION.md](REPRODUCTION.md)。

## 15. 当前复现状态

当前环境：RTX 5060 Ti 16 GB、Python 3.13.5、PyTorch 2.12.0+cu130、CUDA 13.0、NumPy 2.4.6。

### 15.1 训练对齐

| Seed | 纯 fit loop | 非零参数 | 恢复 peer pairs | 相对作者 `W` 最大误差 |
|---:|---:|---:|---:|---:|
| 0 | 0.450 s | 7,716 | 810/810 | `2.98e-7` |
| 1 | 0.392 s | 7,750 | 810/810 | `3.58e-7` |
| 2 | 0.391 s | 7,761 | 810/810 | `2.38e-7` |

这些时间是 GPU 同步后的热态纯 fit loop，不包含下载、预处理、进程启动、保存和评估。

### 15.2 官方开发子集

| Model | 范围 | Solved | Wrong stops | Budget failures |
|---|---:|---:|---:|---:|
| seed 0 | dev 前 1,000 | 1,000/1,000 | 0 | 0 |
| seed 1 | dev 前 100 | 100/100 | 0 | 0 |
| seed 2 | dev 前 100 | 100/100 | 0 | 0 |

seed 0 的 1,000 题耗时 159.8 秒，mean FLOPs/puzzle 为 `1.565e9`。

### 15.3 正式测试随机三题 smoke

本次一次性审计使用 PCG64 seed `20261117` 连续抽样，并在外部排除 dev10k，得到 rows `289608`、`99692`、`72462`；随后完整扫描训练 CSV，三题题面与完整解均无匹配。当前仓库记录了 seed 和显式 rows，但尚未把“选行 + 训练集查重”封装成独立脚本，因此复跑推理应直接使用表中的 row。

| Official row | Rating | Clues | Found move | Final energy | Result |
|---:|---:|---:|---:|---:|---|
| 289608 | 24 | 26 | 212,511 | -0.003988 | solved |
| 99692 | 70 | 24 | 180,195 | -0.001073 | solved |
| 72462 | 7 | 23 | 345,977 | -0.012210 | solved |

三题合计 `3/3` solved、`0` wrong stops、`0` budget failures。详细机器记录与 GIF 信息见 [RESULTS.md](RESULTS.md)。

其中 row `289608` 在 move `212,511` 找到答案；不采集轨迹时的纯搜索墙钟为 `0.572 s`，而生成的 GIF 播放约 `9.37 s`。后者包含抽帧、固定帧率以及首末帧停留，不能用来衡量推理速度。

### 15.4 结果层级

当前仓库已经形成以下证据链：

1. 数学不变量和增量更新通过单测；
2. 能量、PL、梯度与作者实现对齐；
3. 合成闭环恢复规则并求解；
4. 三个官方训练 seed 与作者 checkpoint 的稀疏结构对齐；
5. 官方 Triton 内核在已运行开发子集与随机正式测试题上通过。

完整论文表格的下一层验收是：每个 seed 完成 10,000 题开发门控，再对 412,786 题正式测试集各运行一次。开发子集和三题 smoke 的结果保持各自口径，不折算为正式测试准确率。

## 16. 方法对象与代码映射

| 方法对象 | 实现位置 |
|---|---|
| 数字、空格、clue/free 编码 | `src/cram_sudoku/data.py` |
| $W,B$ 与参数计数 | `energy.SudokuCRAM.__init__` |
| 局部代价 $\ell_i(a)$ | `energy.SudokuCRAM.fields` |
| 棋盘能量 $E(y)$ | `energy.SudokuCRAM.energy` / `board_energy` |
| 条件 logits $-\ell_i(a)$ | `energy.SudokuCRAM.conditional_logits` |
| PL 损失 | `training.pseudolikelihood` |
| 数字增强、优化与 proximal L1 | `training.fit_pseudolikelihood` |
| $\tau,\bar e,\bar h,\delta_{\min}$ | `training.fit_statistics` |
| 规则恢复诊断 | `training.rule_diagnostics` |
| 稀疏离散能量 | `search.DiscreteEnergy` |
| 可读 focused Gibbs | `search.focused_gibbs` |
| count 对照 | `counting.fit_never_equal` |
| 作者 Triton 搜索接入 | `scripts/evaluate_upstream_kernel.py` |
| 能量、PL、梯度对齐 | `scripts/check_upstream_parity.py` |
| 最终数独合法性 | `data.is_valid_solution` |

## 17. 推荐阅读顺序

1. [README.md](README.md)：理解项目目标和两条路径；
2. [REPRODUCTION.md](REPRODUCTION.md)：理解 M0–M4 协议；
3. `src/cram_sudoku/data.py`：掌握数据表示；
4. `src/cram_sudoku/energy.py`：理解能量与局部场；
5. `src/cram_sudoku/training.py`：理解 PL、优化和统计量；
6. `src/cram_sudoku/search.py`：理解可读 focused Gibbs；
7. `src/cram_sudoku/cli.py`：理解模块如何组成闭环；
8. `scripts/`：理解官方数据、作者内核和可视化接入；
9. `tests/`：核对关键数学不变量；
10. [RESULTS.md](RESULTS.md)：查看当前机器上的测量结果。

最短阅读主线是：`data.py → energy.py → training.py → search.py → evaluate_upstream_kernel.py`。

## 18. 易混概念与此前问题速查

本节不再推导公式，只把前文容易混在一起的对象放到同一张表中。

### 18.1 变量与操作消歧

| 容易混淆的对象 | 准确定义 | 不应理解成 |
|---|---|---|
| `labels` | 训练用完整答案 `(N,81)` | 带空格的题面 |
| `free` | 同形布尔 loss mask | 一组需要先补成数字的输入值 |
| `p` | 当前完整状态的 one-hot/软概率 `(N,81,9)` | 九张分别尝试候选的棋盘 |
| 候选下标 $a$ | 某格正在比较的类别 `0..8`，显示为 `1..9` | 格子编号 |
| `left/right` | `i<j` 无序边的存储方向 | 棋盘空间方向或固定 target/context |
| `B[i,a]` | 格子 `i` 取候选 `a` 的一元能量代价 | 普通网络中直接加到正 logits 的偏置；这里 logits 中出现的是 `-B` |
| `fields[i,a]` | 固定其他格后，格子 `i` 取 `a` 的局部代价 | 整盘总能量或概率 |
| `energy` | 一张具体完整棋盘的标量 $E(y)$ | 训练交叉熵 loss |
| `nll/loss` | 单格条件交叉熵及其 masked mean | 棋盘能量 |
| 训练 `velocity` / $u_k$ | heavy-ball 梯度历史 | 论文连续推理状态 $v_i$ |
| 论文 $v_i$ | 连续 mean-field 状态 `(81,9)` | 当前离散搜索实际持久变量 |
| `board` / $y$ | 搜索中每格已经选定的具体数字 | 候选概率分布 |
| `from_model()` | PyTorch → NumPy 的等价表示转换与稀疏化 | 重新训练或编译机器码 |

### 18.2 从“自己给一道数独”到输出的最短路径

```text
81 字符题面（1..9 为线索，. / 0 / _ 为空格）
    ↓ parse_puzzle
puzzle (81,)：线索为 0..8，空格为 -1
    ↓ focused_gibbs 初始化
4 个完整随机 board：随机填空格，再用题面覆盖并钳制线索
    ↓ fields(board), evaluate(board)
局部场与总能量
    ↓ focused single-cell heat-bath + apply_move
新 board / 新缓存 / 新能量
    ↓ 门限通过后独立检查行、列、宫与线索
最终完整棋盘
```

题面没有作为额外图像或特征张量进入网络；它通过“当前离散棋盘 + 固定线索”参与每一步能量查询。训练时使用完整答案学习 `W/B`，推理时只加载已经学好的 `W/B` 和统计量，不需要目标答案。

### 18.3 CUDA 可见性与实际运行设备

`nvidia-smi` 能显示显卡，证明宿主驱动能够看到设备；它不单独保证当前 Python 环境安装的是 CUDA 版 PyTorch、CUDA runtime 与驱动兼容，或容器/进程已经获得 GPU 访问权。判断本项目能否使用 CUDA，应在**实际运行训练的同一个环境**里检查：

```python
import torch
print(torch.__version__, torch.version.cuda)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
x = torch.ones(1, device="cuda")
print(x)
```

本次复核中，`nvidia-smi` 显示 RTX 5060 Ti 16 GB；同一套 PyTorch 2.12.0+cu130 在受限工具沙箱内会返回 `torch.cuda.is_available() == False`，而在沙箱外实际创建 CUDA tensor 后返回 `True`，设备名也正确。由此可见，早先的“没有 CUDA”只描述了当时受限进程的设备访问状态，不代表机器没有显卡，也不代表本项目的正常运行环境不能用 CUDA。[RESULTS.md](RESULTS.md) 中的训练和 Triton 搜索来自已经通过真实 CUDA 运算验证的环境。

### 18.4 数据归属、准确率与时间应该怎样表述

| 问题 | 当前可确认的答案 |
|---|---|
| 经典示例 GIF 是测试集吗？ | 不是；它是内置展示题。只有 `render_test_sudoku_inference_gif.py --test-row ...` 读取官方 `test.csv`。 |
| 随机三道测试题训练时见过吗？ | 已扫描完整训练 CSV；rows `289608/99692/72462` 的题面与完整解均无匹配。 |
| 当前完整测试集准确率是多少？ | 尚未运行全部 412,786 题，不能给出完整测试准确率；已测口径是开发子集 `1000/1000`（seed 0）、`100/100`（seed 1/2）和正式测试随机三题 `3/3`。 |
| 约 21 万步花了多久？ | row `289608` 在 `212,511` moves 找到，纯搜索 `0.572 s`；GIF 播放 `9.37 s` 不是推理耗时。 |
| 训练花了多久？ | 三个 seed 的同步热态纯 fit loop 为 `0.450/0.392/0.391 s`；不含数据、进程启动、统计、保存与评估。 |

这些数字都应保留各自范围和计时边界：局部 smoke 不能外推成完整测试集准确率，GIF 播放时长也不能替代搜索墙钟。
