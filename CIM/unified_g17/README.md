# 统一 G17 代码入口

[1000 自旋真机结果](HARDWARE_RESULTS.md)覆盖标准三着色、多类型图和数独共四个问题。用 `bash hardware.sh replay` 离线核验已有结果。`bash hardware.sh preflight` 核对导出的四个矩阵，`bash hardware.sh run` 在缺少原始记录时会使用开物额度。

**新实验** [关系门控与约束恢复报告](RELATION_RESULTS.md)给出了图着色、数独分别训练的结果。使用相同的全可见能量，加入可学习的关系表示和按关系归一化的频率辅助项。主实验不使用零共现标签。下面的 `train.py` 仍对应首轮基线。

```bash
# 在 CIM/unified_g17 下，任选一个任务，分别从零训练
bash run.sh relation_train.py --task color --seeds 17 29 43 --modes balanced_bm --output outputs/new-relations
bash run.sh relation_train.py --task sudoku --seeds 17 29 43 --modes balanced_bm --output outputs/new-relations
bash run.sh relation_eval.py outputs/new-relations
bash run.sh exchange_eval.py outputs/new-relations --pattern '*-balanced_bm-*' --split dev
```

现有全套数据离线复核用 `bash run.sh relation_check.py outputs`。从零重做全部独立训练、诊断、测试与复核用 `bash run_relations.sh outputs/reproduce-relations`。第二批确认集的 `confirm.npz`、第一批 `holdout.npz` 要放在各任务权重目录的上一级。命令仅用本地 CPU，不调用物理设备。

[设计](../UNIFIED_G17_REVIEW_PLAN.md) · [独立实验报告](REPORT.md) · [已核验的本地结果](outputs/independent_verified.json)

在 `CIM/unified_g17` 目录执行。训练命令的 `--task` 必须且只能选一个。三个任务依次调用同一个训练程序，每次从头创建网络、优化器和持久链。不加载其他任务的权重、数据或统计表。

## 各自训练

需要 Python 3.10+、NumPy、PyTorch、g++ 和仓库中的数据及相邻 Python 包。图表额外需要 Matplotlib。默认使用 CPU，GPU 环境可把 `--device cpu` 改为 `--device cuda`。`UNIFIED_PYTHON` 可指定 Python 解释器。

```bash
cd CIM/unified_g17
bash run.sh train.py --task queens --features full --device cpu --seeds 17 29 43 --output outputs/new/queens
bash run.sh train.py --task color --features full --device cpu --seeds 17 29 43 --output outputs/new/color
bash run.sh train.py --task sudoku --features full --device cpu --seeds 17 29 43 --output outputs/new/sudoku
```

例如，只测 N 皇后，或另开一个目录复现图着色的统计特征对照。

```bash
bash run.sh evaluate.py outputs/new/queens --workers 3
bash run.sh train.py --task color --features evidence --steps 1200 --cosine --seeds 17 29 43 --output outputs/new/color-stats
bash run.sh evaluate.py outputs/new/color-stats --workers 3
```

模型存放在 `<输出目录>/<任务>-<特征>-<种子>/final.pt`，同时记录训练历史和中间快照。`evidence` 版本还需要同目录的 `counts.npz`。特征 `direction`、`endpoints`、`full` 是原方案的三档输入，`evidence` 是单独的统计特征对照。

## 完整实验与复核

```bash
bash run.sh -m unittest -v
DEVICE=cuda WORKERS=6 bash run_suite.sh outputs/replay
```

套件依次运行各自的训练、相同协议的本地求解、统计对照、选模及新题复测。它不会访问 CIM。完整输出使用新目录。只复查当前目录下已有的记录时执行以下两条命令。

```bash
bash run.sh audit.py outputs
bash run.sh plot_results.py outputs
```

| 入口 | 职责 |
|---|---|
| [data.py](data.py) | 从真实训练终盘或图生成二值候选向量，保留任务自身的输入字段 |
| [model.py](model.py) | 32 维关系描述、端点交换、可选训练集计数、G17 门控与两个标量 |
| [train.py](train.py) | 单任务正负相训练，每个训练实例独立维护链尾 |
| [sampler.py](sampler.py)、[binary.cpp](binary.cpp) | 随机顺序的二值 Gibbs，不输入判题器 |
| [solve.py](solve.py)、[evaluate.py](evaluate.py) | 固定线索、退火、编译检查及跨链选解 |
| [evaluation.py](evaluation.py) | 固定评估题单、独立判题与约束图诊断 |
| [controls.py](controls.py)、[probe.py](probe.py) | 初始化、共现统计、理想门控对照和正样本拟合诊断 |
| [choose.py](choose.py)、[fresh.py](fresh.py) | 每个任务依据自己的训练集选权重，在另一题单上复测 |
| [audit.py](audit.py) | 重算模型、能量、合法性、门错误数和小实例全状态枚举 |

`outputs/` 默认被 Git 忽略，报告中的汇总表可独立阅读。
