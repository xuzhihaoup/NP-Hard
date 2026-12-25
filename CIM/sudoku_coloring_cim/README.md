# 9×9 数独独立训练与 CIM 编码

[实验报告](EXPERIMENT_REPORT.md) · [真机五题解图](outputs/cim1000-five-v1/solutions.png)

在 `CIM/sudoku_coloring_cim` 目录运行。需要仓库内已有的数独训练集、开发集、官方测试 CSV，以及 Python、NumPy、PyTorch 和支持 C++17 的 g++。绘图额外使用 Matplotlib。复用共享的 Gibbs 内核、QUBO 编译器与二值搜索实现，不读其他任务的模型权重。

## 看现有结果

```bash
bash run.sh verify.py outputs/sudoku9-v1
bash hardware.sh replay
bash run.sh audit_return.py
python3 plot_solutions.py
bash run.sh -m unittest -v
```

以上均为离线操作。`hardware.sh` 默认选用原开物虚拟环境，可用 `KAIWU_PYTHON` 指定解释器。真机已经提交过一次，查看结果无需再提交。`hardware.sh run` 在缺少原始记录时会申请硬件任务，使用原稳定任务名。所有权重和实验产物在本地忽略的 outputs 目录。

## 重做训练与本地评估

完整的三个实验组与三个种子使用 `bash run_suite.sh outputs/replay`。单独运行非负组可用以下命令。

```bash
run=outputs/demo/nonnegative-17
bash run.sh train.py --mode nonnegative --seed 17 --output "$run"
bash run.sh evaluate.py "$run"
bash run.sh compact.py "$run"
bash run.sh focused.py "$run" --matched
bash run.sh official.py outputs/demo/official.npz
bash run.sh focused.py "$run" --official outputs/demo/official.npz --budget 4194304
```

| 文件 | 用途 |
|---|---|
| [train.py](train.py) | 从零训练共享表、无符号限制盲学和非负盲学，保存分档前后参数 |
| [evaluate.py](evaluate.py) | 固定线索，在九态空间内退火推理 |
| [compact.py](compact.py) | 按真实候选数编码，二值退火与整数矩阵回算 |
| [focused.py](focused.py) 与 [focused.cpp](focused.cpp) | 只根据冻结后的图做冲突聚焦搜索 |
| [official.py](official.py) | 生成独立测试题单 |
| [verify.py](verify.py) | 逐条校验本地推理结果和权重 |
| [hardware.py](hardware.py) | 五题双副本打包，单次真机调用、原始样本保存、离线重放 |
| [audit_return.py](audit_return.py) | 独立计算所有块的整数能量并统计同一物理行同时解出几题 |
