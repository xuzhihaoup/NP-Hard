# N-Queens binary BM + real 550-spin CIM

这个子项目用全可见二值 Boltzmann 能量训练 N 皇后生成模型。每个棋盘格直接是
一个 bit；模型从合法终局学习，不预先加入行、列、对角线规则。

## 当前已完成

- N=4…8 的确定性完整解枚举与计数验证；
- N=4 全部 65,536 个二值状态的精确 Boltzmann 负相；
- dense binary BM：N=8 共 2080 个可学习参数；
- Binary/QUBO/Ising/同步参考自旋/零点保持 int8 编译；
- 550-spin block packing；
- 真实 CIM Perturb-and-MAP 负相；
- 每个独立扰动只保留首个绝对最低整数能量返回行；
- 训练 checkpoint、optimizer、RNG 与 step 内任务缓存恢复；
- N 皇后规则只用于正样本与报告，不用于负相过滤。

详细数学与任务预算见
[NQUEENS_CIM_EXPERIMENT_PLAN.md](NQUEENS_CIM_EXPERIMENT_PLAN.md)。

## 数据

标准 N 皇后无需外部数据集。本项目使用确定性回溯直接生成全部带坐标终局：

- N=4：2 个；
- N=5：10 个；
- N=6：4 个；
- N=7：40 个；
- N=8：92 个。

已生成：

- data/nqueens_n4_all.npz
- data/nqueens_n8_all.npz

每个 NPZ 都有相邻 manifest，记录生成器和数据 SHA-256。

## 环境

从项目目录运行：

    cd /home/aaa/EBM/NP/CIM/nqueens_cim
    export PYTHONPATH=.:src:../cram4x4_cim/src:../cram9x9_cim/src

### 可选 W&B 监控

W&B 只用于查看训练标量曲线，不参与参数更新、checkpoint 恢复、CIM 候选选择或
实验审计。本地 checkpoint、task record、原始返回和哈希证据始终是权威记录。

安装可选依赖：

    python -m pip install -e '.[monitor]'

训练入口提供：

- --wandb-mode {disabled,online,offline}，默认 disabled；
- --wandb-project，默认 nqueens-cim；
- --wandb-entity，可选。

API key 只能通过运行环境注入，例如：

    export WANDB_API_KEY='从 W&B 获取的密钥'

不要把真实 API key 写入 README、脚本、命令历史、JSON manifest 或 Git 仓库。
多人或服务器环境优先使用 secret manager。

正式训练脚本使用 online 模式。稳定 W&B id 直接使用本地 run-id；20 轮必须记录
在同一个 W&B run 中。训练脚本每轮以显式 train/step 记录 accepted step，并在
子进程续训时使用 resume=allow 续写同一 run，而不是每一轮建立新 run。

建议只上传以下标量：

- positive/negative mean energy；
- unary/pairwise moment MAE；
- positive-data binary pseudolikelihood NLL；
- gradient norm、K/B 范数和最大绝对值；
- winner 合法率、皇后数量、行/列/对角冲突；
- unique winners、entropy、inverse-Simpson；
- effective int8 scale、非零变零率和 learned-K 存活率；
- 每轮真机任务数与墙钟时间。

这里的 pseudolikelihood 是逐 bit 条件概率诊断，不是 N=8 模型的精确 NLL。
N=8 完整状态空间为 2^64，无法在正式训练中精确计算配分函数；只有 N=4
全状态枚举实验报告 exact NLL。

## 已执行的纯软件验证

运行测试：

    PYTHONPATH=.:src:../cram4x4_cim/src:../cram9x9_cim/src \
      /home/aaa/EBM/eb_jepa/.venv/bin/pytest tests -q

重新生成数据：

    bash scripts/run_n8_550_experiment.sh prepare

N=4 精确训练：

    bash scripts/run_n8_550_experiment.sh exact

当前 N=4 结果位于 outputs/n4-exact-calibration-20261209：

- 完整枚举状态：65,536；
- 最终模型落在两个合法解上的概率质量：约 96.45%；
- 两个合法解条件分布相对均匀分布的 TV：约 1.36e-15；
- 远程 CIM 任务：0。

## 550-spin N=8 设计

- 64 个逻辑 spin；
- 4 个同步参考 spin；
- 每个扰动 68 spins；
- 每任务打包 8 个独立扰动：8×68=544 spins；
- 每任务返回 1000 行；
- 每个 block 只保留一个整数 MAP winner。

smoke 使用 16 个扰动，共 2 个真实任务：

    bash scripts/run_n8_550_experiment.sh smoke-preflight
    bash scripts/run_n8_550_experiment.sh smoke-run

正式训练使用 20 轮 × 104 扰动：

- 每轮 13 个任务；
- 总预算 260 个真实任务。

20 轮属于同一个训练 run：共享一套 K/B、Adam state、NumPy RNG、任务计数和
同一个 W&B run id。每轮只是该 run 的一个 accepted step。

先审阅本地 preflight：

    bash scripts/run_n8_550_experiment.sh train-preflight

确认预算后才运行：

    bash scripts/run_n8_550_experiment.sh train-run

脚本每轮保存 checkpoint；若进程中断，同一任务的完整本地证据会重新校验并复用，
不会重复调用后端。任何缓存哈希不一致都会 fail closed。

## 当前 preflight 结果

smoke 与正式训练 preflight 均已通过，且未提交远程任务：

- 逻辑/参考/物理 spins：64 / 4 / 68；
- 每任务 8 blocks；
- 有效量化尺度：128；
- 精确零泄漏：0；
- smoke：2 个计划任务；
- 正式训练：每轮 13 个、合计 260 个计划任务。

