# 双比特三着色与多类型图约束

[首轮实验报告](EXPERIMENT_REPORT.md) · [本地结果](outputs/three-color-v1/) · [单元测试](tests/test_graph_coloring.py)

后续已完成 [1000 自旋 CIM 真机验证](REAL_CIM_1000_REPORT.md)，覆盖 300、400、498 节点。已保存真机样本，离线复核无需重新提交。

本项目在小图上训练全可见能量模型，再用同一套权重处理大图。每个节点两位，保留三种颜色，无隐藏自旋。图的边携带一个类型编号，模型按类型共享一张可学习的 $3\times3$ 表。下方训练命令在本地运行；只有 `run_cim.sh run` 与 `run_cim.sh queue` 会访问开物服务。

## 运行

需要 Python 3.10+、NumPy、支持 C++17 的 g++。画图需要 Matplotlib 和中文字体。复用同一仓库的两个数独编码模块，路径由 [run.py](run.py) 设置。可通过环境变量 `GRAPH_PYTHON` 选择解释器。

```bash
cd CIM/graph_coloring_cim
python3 -m unittest discover -s tests -v
bash run_local_suite.sh outputs/three-color-replay
```

单独运行一组实验时使用新目录。输出的训练权重和结果文件默认保留，重复训练请改目录。

```bash
run=outputs/typed-demo
bash run.sh train --task typed --steps 400 --seed 17 --output "$run"
bash run.sh audit --task typed --run "$run"
bash run.sh evaluate --task typed --run "$run"
bash run.sh evaluate --task typed --run "$run" --sizes 250 --degrees 5 --sweeps 400 --output "$run/long"
```

`standard` 对应普通三着色，`typed` 对应多类型约束。运行完整协议后，以下命令重建测试图、逐条校验和画图。首轮结果可以直接复核。

```bash
bash run.sh verify --root outputs/three-color-v1
python3 plot.py outputs/three-color-v1
```

## 代码和数据流

| 模块 | 作用 |
|---|---|
| [graph.py](src/graph_coloring_cim/graph.py) | 生成有合法见证的图和训练样本。规则用于生成、校验，图对象只存节点数和边。 |
| [model.py](src/graph_coloring_cim/model.py) | 共享颜色偏置和类型能量表，正负相矩差，Adam 更新以及可选二值分档。 |
| [sampling.py](src/graph_coloring_cim/sampling.py)、[gibbs.cpp](src/graph_coloring_cim/gibbs.cpp) | 随机顺序的逐节点分块 Gibbs。C++ 内核在临时目录编译。 |
| [encoding.py](src/graph_coloring_cim/encoding.py) | 三色到两位的仿射展开，非法码惩罚，QUBO、Ising、四参考自旋与 int8。 |
| [audit.py](src/graph_coloring_cim/audit.py) | 8 节点穷举、概率与中心差分梯度复核。 |
| [experiment.py](src/graph_coloring_cim/experiment.py) | 大图退火、按能量选解、逐图导出矩阵示例。 |
| [verify.py](src/graph_coloring_cim/verify.py) | 按题目种子重建图，校验输出能量、解、矩阵尺寸与图标识。 |

每个 run 的 `train.npz` 保存训练并图及颜色，`model.npz` 保存参数、正相与末轮更新前负相统计、链尾。训练过程见 `metrics.json`。8 节点数据在 `audit.json` 与 `audit.npz`，逐图输出在 `evaluation/results.json`。导出的 `example-250.npz` 包含整数矩阵、倍率、常数偏移、图边及节点数。若四个参考自旋对齐，先乘参考符号再解码；整数矩阵能量按 $E=c-s^\top M_{\mathrm{int}}s/\mathrm{scale}$ 恢复。
