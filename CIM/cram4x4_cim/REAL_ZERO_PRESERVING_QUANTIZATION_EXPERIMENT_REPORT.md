# 零点保持 int8 映射：真实 Kaiwu CIM 分布实验

> 状态：`complete`  
> 完成时间（UTC）：`2026-12-02T09:14:41.935392+00:00`  
> run id：`zpm_real_20261202a`  
> 后端：`KaiwuBackend / kaiwu 1.4.1`  
> 原始任务证据：`outputs/real-zero-preserving-quantization-20261202a/raw_tasks/`  
> 机器可读结果：`outputs/real-zero-preserving-quantization-20261202a/results.json`

## 1. 结论

这次已经不是软件穷举或模拟器，而是重新提交的 **真实 Kaiwu CIM Sampling 任务**。
所有返回行均原样保存并进入统计，没有挑最低能量、没有丢弃非法 one-hot、没有去重、
没有 Gibbs 修正，也没有局部修复。

- **真机频率不能视为目标整数 Hamiltonian 的独立同分布精确 Boltzmann 样本。** 自适应保零条件的 leave-one-task-out TV 中位数为 `0.868594`，而同样样本数的理想 IID multinomial 99% TV 为 `0.098712`。
- **映射本身在精确分布上有效。** 对同一个稠密真实模型，固定 `×16` 的自然温度 TV 为
  `0.138352`，自适应单倍率保零映射降到 `0.036177`；这部分结果来自全部 4096 个
  binary 状态的精确归一化，不受真机采样噪声影响。
- 稠密真实模型中，自适应保零映射共得到 `144,000` 个未筛选 block-row 样本；经验 one-hot 合法质量为 `0.923479`，浮点 T=1 目标为 `0.998104`。
- **在这 6 个真机任务上，自适应方案相对固定 `×16` 的优势尚未达到 task-level 显著。**
  两者端到端 TV 分别为 `0.357613` 和 `0.380048`，但 paired task-cluster bootstrap 的
  `adaptive - fixed` 95% 区间为 `[-0.096665, 0.048063]`，跨过 0。
- **稀疏真机对照支持零点保持。** paired task-cluster bootstrap 中 `adaptive - affine` 的端到端 TV 95% 区间为 `[-0.645875, -0.474869]`（负值代表 adaptive 更好）。
- **保零不等于分布自动准确。** 单一全局倍率只避免凭空造边和正负两侧不同缩放；舍入、小系数塌零、CIM 动力学、有效温度、block 内相关性仍会造成分布误差。

因此，对问题“返回的分布还是不是准确的”的直接回答是：应当把它看成有系统偏差的经验采样分布，而不是精确 Boltzmann 分布。零点保持映射减少了可避免的量化形变，但不能消除真机采样偏差。

## 2. 真机协议

- 冻结同一个真实训练 checkpoint，固定答案的格子，只留下 `[1, 2, 3]` 三个自由格。
- 每格 4 个 one-hot bit，共 12 个逻辑自旋；加 1 个 reference spin，所以每个 block 是 13 spins。
- 每个任务装入 `72` 个 block，共 `936` spins；超过 550，请求审计标签为 `spqc-1000`。该标签是本地请求契约，平台任务 ID 和实际返回结果才是真机证据。
- 六种条件每任务各 `12` 个副本；六个任务做循环轮换，使每一个物理 slot 恰好承载每种条件一次。
- 每任务请求 `sample_number=2000`、`TaskMode.SAMPLING`、`sort_solutions=False`、`negtail_flip=False`。
- 稀疏 sentinel 删除自由变量 `(0,2)` 的整张 categorical pair table，从而在 13×13 reference matrix 中产生真正的非对角结构零。

六种条件：

| 条件 | 模型 | 映射 | 单一自然倍率 | 样本数 |
|---|---|---|---:|---:|
| `dense_fixed_global_16` | dense | `fixed_global_scale_16` | 16 | 144,000 |
| `dense_adaptive_global_zero_preserving` | dense | `adaptive_global_zero_preserving` | 28.47 | 144,000 |
| `dense_split_range_zero_preserving` | dense | `split_range_zero_preserving` | — | 144,000 |
| `dense_affine_minmax_zero_moved` | dense | `affine_minmax_zero_moved` | — | 144,000 |
| `sparse_adaptive_global_zero_preserving` | sparse | `adaptive_global_zero_preserving` | 28.4822 | 144,000 |
| `sparse_affine_minmax_zero_moved` | sparse | `affine_minmax_zero_moved` | — | 144,000 |

## 3. 输入矩阵与零点审计

仿射 min-max 会把矩阵中的 0 移到非零整数。由于设备要求对角为 0，仿射映射完成后只把对角清零；对 Ising 自旋来说对角项 `s_i²=1` 只是状态无关常数，因此这个操作不改变分布。非对角伪耦合则全部保留，正是 sparse sentinel 要检验的错误。

| 条件 | int8 范围 | 原非对角 0 | 0→非零 | 非零→0 | SHA-256 前 12 位 |
|---|---:|---:|---:|---:|---|
| `dense_fixed_global_16` | [-72, 1] | 0 | 0 | 54 | `27ea66c8cce8` |
| `dense_adaptive_global_zero_preserving` | [-128, 1] | 0 | 0 | 16 | `e45da7b0386e` |
| `dense_split_range_zero_preserving` | [-128, 127] | 0 | 0 | 0 | `c272d015b3cc` |
| `dense_affine_minmax_zero_moved` | [-128, 127] | 0 | 0 | 0 | `e50983f264aa` |
| `sparse_adaptive_global_zero_preserving` | [-128, 1] | 32 | 0 | 12 | `f7b821736c80` |
| `sparse_affine_minmax_zero_moved` | [-128, 127] | 32 | 32 | 0 | `37c5e550502c` |

## 4. 真机原始任务证据

| task | 返回形状 | 每条件样本 | 用时(s) | packed SHA 前12位 | result SHA 前12位 | 平台 task id |
|---:|---:|---:|---:|---|---|---|
| 0 | `[2000, 936]` | 24,000 | 74.33 | `7bd69b6c32c0` | `f51cdae118dd` | `5cba12b92cd5e7624c0ea3ebd89d0623` |
| 1 | `[2000, 936]` | 24,000 | 81.07 | `d78149a9e436` | `d7449f9ae1ce` | `0087de247a5e05de202221c67cb714fb` |
| 2 | `[2000, 936]` | 24,000 | 75.14 | `88c57d3ce460` | `e06faa642d43` | `e4a4934ccc05ec305e4eb0e8f53dcf75` |
| 3 | `[2000, 936]` | 24,000 | 78.83 | `493f03557350` | `f5df4b729ddf` | `75eb0614c957d791e7925eeea166a3d0` |
| 4 | `[2000, 936]` | 24,000 | 67.29 | `11fc0b521959` | `57afac076b7b` | `5a4a3de59e7fff22d5abe78446e18baf` |
| 5 | `[2000, 936]` | 24,000 | 77.62 | `ce701696ad10` | `c5cda0f32792` | `5dc07e83f14abeb782e6d377511f6af7` |

每个 raw `.npz` 保存完整 packed spin rows；`analysis_arrays.npz` 保存逐任务、逐条件的4096-state 频数。频数总和与原始行数×副本数逐项守恒。

## 5. 精确量化误差（不含硬件）

这里精确枚举全部 `2^12=4096` 个 binary 状态，包括 zero-hot 和 multi-hot。`natural TV` 只对单一倍率映射有定义；`oracle TV` 允许为每个整数矩阵选一个最优温度，因此是量化形变在单温度可校准后的下限。

| 条件 | natural TV | oracle 温度 | oracle TV | oracle one-hot mass |
|---|---:|---:|---:|---:|
| `dense_fixed_global_16` | 0.138352 | 16.328 | 0.138827 | 0.997591 |
| `dense_adaptive_global_zero_preserving` | 0.0361772 | 27.9742 | 0.031286 | 0.998438 |
| `dense_split_range_zero_preserving` | — | 669.572 | 0.912431 | 0.125893 |
| `dense_affine_minmax_zero_moved` | — | 2288.96 | 0.957317 | 0.050541 |
| `sparse_adaptive_global_zero_preserving` | 0.0308365 | 27.8292 | 0.025661 | 0.998505 |
| `sparse_affine_minmax_zero_moved` | — | 2291.32 | 0.956642 | 0.050561 |

## 6. 真机分布结果

有效温度通过完整 4096 态上的最大似然能量均值匹配得到。`LOO TV` 是用其余五个任务拟合温度，再评价留出的第六个任务；它避免在同一批数据上既拟合又评分。`IID 99% TV`是按相同样本数从精确拟合分布 multinomial 重采样得到的乐观有限样本基线。

| 条件 | one-hot mass | T_eff | T_eff/S | LOO TV 中位 | IID 99% TV | 端到端 TV | 端到端 one-hot TV |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense_fixed_global_16` | 0.917188 | 91.3491 | 5.70932 | 0.861537 | 0.099117 | 0.380048 | 0.359456 |
| `dense_adaptive_global_zero_preserving` | 0.923479 | 161.545 | 5.6742 | 0.868594 | 0.098712 | 0.357613 | 0.34175 |
| `dense_split_range_zero_preserving` | 0.000146 | 272.633 | — | 0.135458 | 0.012523 | 0.999714 | 0.899979 |
| `dense_affine_minmax_zero_moved` | 0.000000 | 617.026 | — | 0.009528 | 0.002142 | 0.999991 | — |
| `sparse_adaptive_global_zero_preserving` | 0.923285 | 159.144 | 5.58749 | 0.869888 | 0.097737 | 0.425255 | 0.412071 |
| `sparse_affine_minmax_zero_moved` | 0.000000 | 613.815 | — | 0.009169 | 0.002076 | 0.999985 | — |

### 6.1 精确分布与真实 CIM 频率图

下面第一张图与此前的分布拟合柱状图使用相同口径：固定使用 float 精确分布的
top-16 状态，然后比较：

1. 原始浮点 Hamiltonian 在 `T=1` 下的精确 Boltzmann 分布；
2. 自适应保零 int8 Hamiltonian 在自然温度 `T=S=28.470034` 下的精确分布；
3. 真实 CIM 的 144,000 个经验样本。

左图先条件化到合法 one-hot 支持上，右侧单独显示没有被隐藏的非法质量。真实 CIM
共有 `132,981 / 144,000` 个合法行，另外 `11,019` 行是 zero-hot 或 multi-hot。
在合法状态内部，float→int8 的 TV 只有 `0.036138`，而 float→真实 CIM 的 TV 为
`0.341750`。M01 是三个自由格取值 `(4,1,3)`，也就是 fixture 正确终盘对应的局部状态；
其精确概率为 `0.356647`，真实 CIM 条件频率却达到 `0.620863`，表现出明显过度集中。

![合法 one-hot 条件分布：精确 float、精确 int8 与真实 CIM](figures/real_zero_preserving/dense_adaptive_conditional_top16_distribution.svg)

第二张图不做 one-hot 条件化，直接检查全部 4,096 个 binary 状态。左侧表明量化后的
精确概率基本贴近对角线；中间的真机频率明显偏离；右侧把三种分布放在同一个 float
目标排序下观察累计质量。完整空间的 TV 分别为：

- float ↔ exact int8：`0.036177`；
- float ↔ real CIM：`0.357613`；
- exact int8 ↔ real CIM：`0.378799`。

![全部 4096 状态的概率散点与累计质量](figures/real_zero_preserving/dense_adaptive_all4096_distribution.svg)

第三张图把六个远程任务分别画成灰点。即使任务内有 24,000 个该条件的 block-row，
任务间仍有明显漂移：one-hot 合法率范围为 `75.80%–100%`。因此不能把 144,000 行
简单当作相互独立、同分布的重复采样。

![六个真实 CIM 任务的分布漂移](figures/real_zero_preserving/dense_adaptive_task_variability.svg)

不做条件化、并把“其余合法”与“非法编码”拆开的 top-16 图见
[`dense_adaptive_top16_distribution.svg`](figures/real_zero_preserving/dense_adaptive_top16_distribution.svg)。
作图的逐状态数据与文件哈希见
[`distribution_figure_data.json`](figures/real_zero_preserving/distribution_figure_data.json)，
生成脚本为 `scripts/plot_real_zero_preserving_distributions.py`。

### 6.2 配对 task-cluster bootstrap

差值统一定义为 `adaptive TV - comparator TV`，负数表示自适应单倍率保零更好。bootstrap 的独立重采样单位是真机远程 task，而不是同一 task 内的数十万 block-row。

| 配对差值 | 中位数 | 95% CI |
|---|---:|---:|
| `dense_adaptive_minus_fixed_tv` | -0.020520 | [-0.096665, 0.048063] |
| `dense_adaptive_minus_split_tv` | -0.636637 | [-0.693810, -0.591104] |
| `dense_adaptive_minus_affine_tv` | -0.636792 | [-0.693850, -0.591573] |
| `sparse_adaptive_minus_affine_tv` | -0.569284 | [-0.645875, -0.474869] |

## 7. 如何解释

本报告把误差拆成三层：

1. `float T=1 → exact integer`：只包含 int8 映射与舍入误差；
2. `exact integer fitted-T → hardware`：真机动力学、相关性和非 Boltzmann 形状误差；
3. `float T=1 → hardware`：最终端到端误差。

只看拟合后的有效温度是不够的。温度只能整体缩放能量，无法修复正负双倍率、仿射伪耦合、舍入引起的能量排序变化或硬件动力学造成的状态特异偏差。完整 binary分布是主判据；one-hot 条件分布只回答“已经合法以后，1～4 的相对频率怎样”。

## 8. 边界与复现

- 只有 `6` 个独立远程 task；cluster 区间可用于本次 A/B，不能替代更大规模的跨日期、跨设备复现实验。
- 同一个 packed row 内的 72 个 block 可能相关，故 IID baseline 明确标为乐观下界。
- `requested_device_profile=spqc-1000` 是请求侧标签，不单独证明设备物理实现；本报告以平台 task ID、checkpoint、936-spin 返回形状和 SHA-256 作为真机调用证据。
- sparse sentinel 是从真实 reduced CRAM 删除一条 pair factor 得到的机制对照，不冒充另一个训练模型。
- sparse adaptive 与 affine 的比较验证的是**完整映射策略**；affine 同时移动结构零并改变
  所有非零系数，因而这个 A/B 不能把二者差值全部归因于“造出 32 条方向化伪边”这一项。
- 凭证未写入任何结果文件；代理只在真机子进程中清除。

复现命令记录在 `results.json` 的 `configuration.command`。所有矩阵、slot→condition 布局、原始 spins、SDK checkpoint、频数和分析数组均在输出目录中保留。
