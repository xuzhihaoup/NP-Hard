# N-Queens binary BM + real 1000-spin CIM

这个子项目用全可见二值 Boltzmann 能量训练 N 皇后生成模型。每个棋盘格直接是
一个 bit；模型从合法终局学习，不预先加入行、列、对角线规则。

## 跨尺寸共享 BM 与本地 Gibbs

[实验方案](NQUEENS_MULTISIZE_GIBBS_REVIEW_PLAN.md)中的 A～E 组使用独立入口。
从 `CIM/nqueens_cim` 运行以下命令。脚本优先使用本机 Kaiwu 虚拟环境，也可用
`NQUEENS_PYTHON` 指定 Python 解释器。需要 NumPy、PyTorch。系统有 cc 时会在
临时目录编译 CPU 单点更新内核，缺少编译器时沿用 NumPy 实现。

离散门控版通过 `--group G` 选择。G 组保留跨尺寸共享 MLP、二值门控、耦合强度和放置奖励比例，
默认只用 BM 正负相矩差更新，L1 为 0。第 13 节记录无 L1 重训结果。
历史目录 `outputs/multi-G17` 保存 L1 为 0.01 的旧实验，重训使用新目录。

```bash
out=outputs/replay-G17-no-l1
bash scripts/run_multisize_gibbs.sh train --group G --seed 17 --output "$out"
bash scripts/run_multisize_gibbs.sh select --run "$out" --output "$out/validation" --workers 8
bash scripts/run_multisize_gibbs.sh evaluate --checkpoint "$out/validation/best.pt" --output "$out/test" --sizes 8 12 16 20 30 --workers 8
```

`--workers` 控制评估时并行处理的题数，默认 1。各题独立使用题单中的随机种子。

### 单次主方案训练、选步与测试

```bash
bash scripts/run_multisize_gibbs.sh train --output outputs/multi-A17
bash scripts/run_multisize_gibbs.sh select --run outputs/multi-A17 --output outputs/multi-A17/validation
bash scripts/run_multisize_gibbs.sh evaluate --checkpoint outputs/multi-A17/validation/best.pt --output outputs/multi-A17/test --sizes 8 12 16
```

默认每步按 6、7、8、9 阶分别采集 15 × 2,000 个负样本，统一更新共享网络和偏置，
共 200 步。A 组默认 L1 为 0.01，G、D 组默认关闭。训练曲线见 `metrics.json`，`model.pt` 是末步权重。
训练中断后在原命令末尾加 `--resume`，会恢复 Adam、各尺寸链尾和随机数状态。
用 `--limit 20` 可先执行 20 步。需要在线记录时，配置 W&B 登录后加
`--wandb online`，项目为 `CIM-NP`，运行 ID 取输出目录名。默认只做本地记录。

选步使用 N=10 的 60 道固定题，比较第 50、100、150、200 步，平局选较早步。
评估输出 `summary.json`、每尺寸题单和逐题记录。指定 `--sizes 20 30` 可在单独
目录进行更大尺寸测试。用 `--cases 3 --empty-trials 1 --sweeps 3 --puzzle-seed 0`
可在独立目录做小预算流程测试。评估中断后原命令会复用已完成的题目。

### 按评审方案自动调参和批量对照

```bash
bash scripts/run_multisize_gibbs.sh tune --output outputs/multi-tuning
bash scripts/run_multisize_gibbs.sh study --tuning outputs/multi-tuning/tuning.json --output outputs/multi-study
```

`tune` 用 seed 0 比较三个 L1 系数。随后 `study` 用选出的系数运行 A～E 各三次，
默认评估 8、12、16 阶，可加 `--extended` 测试 20、30 阶。用 `--groups A` 可单独
运行主方案。每个种子的权重、题单和统计保存在子目录，跨种子的均值、标准差和
配对差值见 `study.json`。批量命令中断后使用相同命令续跑。不同预算使用独立输出目录。

## 当前已完成

- N=4…8 的确定性完整解枚举与计数验证；
- N=4 全部 65,536 个二值状态的精确 Boltzmann 负相；
- dense binary BM：N=8 共 2080 个可学习参数；
- Binary/QUBO/Ising/同步参考自旋/零点保持 int8 编译；
- 1000-spin formal block packing（保留已有 550-spin 校准/smoke 证据）；
- 真实 CIM Perturb-and-MAP 负相；
- 每个独立扰动只保留首个绝对最低整数能量返回行；
- 训练 checkpoint、optimizer、RNG 与 step 内任务缓存恢复；
- N 皇后规则只用于正样本与报告，不用于负相过滤。

详细数学与任务预算见
[NQUEENS_550_CIM_REVIEW_PLAN.md](NQUEENS_550_CIM_REVIEW_PLAN.md)。文件名保留历史
标识，正文已更新为 1000-spin 正式方案。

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
- --wandb-project，默认 CIM-NP；
- --wandb-entity，可选。

API key 只能通过运行环境注入。为避免密钥进入 shell history，可在启动训练前使用
隐藏输入：

    read -rsp 'W&B API key: ' WANDB_API_KEY
    export WANDB_API_KEY
    printf '\n'

如果希望以后直接执行训练命令，可自行在仓库外的本机环境文件
`/home/aaa/EBM/BM/.env` 中加入下面这一行（只填写本机文件，不要提交到 Git）：

    declare -x WANDB_API_KEY="在这里填写你的key"

启动脚本会读取该环境变量；仓库源码中不保存 key。

不要把真实 API key 写入 README、脚本、命令历史、JSON manifest 或 Git 仓库。
多人或服务器环境优先使用 secret manager；曾在聊天或日志中明文出现的 key 应先
在 W&B 后台撤销并重新生成。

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

    bash scripts/run_n8_1000_experiment.sh prepare

N=4 精确训练：

    bash scripts/run_n8_1000_experiment.sh exact

当前审计版 N=4 结果位于 outputs/n4-exact-calibration-audit-20261209：

- 完整枚举状态：65,536；
- 最终模型落在两个合法解上的概率质量：0.9645347；
- 两个合法解条件分布相对均匀分布的 TV：4.44e-16；
- Binary/QUBO/Ising/multi-reference 能量恒等式最大误差：3.69e-13；
- 有限差分梯度审计最大误差：6.81e-12；
- 远程 CIM 任务：0。

N=4 软件扰动校准位于 outputs/n4-perturbation-replicated-final-20261209，冻结参数为
unary=0.2、pair-factor=1.2、4 references、scale ceiling=128。4×8192 个样本的
floating TV/JS 为 0.00910/0.00160；2048 个量化样本相对浮点 MAP 的匹配率为
0.99170，量化 TV 为 0.01498，精确零泄漏为 0。

对应真实 CIM 校准位于 outputs/n4-real-calibration-map104-real-20261209：4 个真机
任务全部成功，104/104 reference 对齐，101/104 winner 合法，TV/JS 为
0.03392/0.01728，精确零泄漏为 0。

## 1000-spin N=8 正式设计

- 64 个逻辑 spin；
- 4 个同步参考 spin；
- 每个扰动 68 spins；
- 每任务最多打包 14 个独立扰动：14×68=952 spins；
- 每任务返回 1000 行；
- 每个 block 只保留一个整数 MAP winner。

已有 550-spin smoke 使用 16 个扰动，共 2 个真实任务；它只作为历史链路证据：

    bash scripts/run_n8_550_experiment.sh smoke-preflight
    bash scripts/run_n8_550_experiment.sh smoke-run

1000-spin 正式训练使用 20 轮 × 104 扰动：

- 每轮 8 个任务（7×14 blocks + 1×6 blocks）；
- 总预算 160 个真实任务。

20 轮属于同一个训练 run：共享一套 K/B、Adam state、NumPy RNG、任务计数和
同一个 W&B run id。每轮只是该 run 的一个 accepted step。

先审阅本地 preflight：

    bash scripts/run_n8_1000_experiment.sh train-preflight

确认预算后才运行：

    bash scripts/run_n8_1000_experiment.sh train-run

推荐在当前终端以前台方式启动，不使用 nohup：

    cd /home/aaa/EBM/NP/CIM/nqueens_cim
    read -rsp 'W&B API key: ' WANDB_API_KEY
    export WANDB_API_KEY
    printf '\n'
    bash scripts/run_n8_1000_experiment.sh train-run

API key 只存在于当前终端环境，不写入源码、日志、manifest 或 Git。

脚本每轮保存 checkpoint；若进程中断，同一任务的完整本地证据会重新校验并复用，
不会重复调用后端。任何缓存哈希不一致都会 fail closed。

## 当前 preflight 状态

早期 smoke preflight 已通过且对应的 2-task smoke 已完成：

- 逻辑/参考/物理 spins：64 / 4 / 68；
- 每任务 8 blocks；
- 有效量化尺度：128；
- 精确零泄漏：0；
- smoke：2 个计划任务。

该 smoke 使用校准前的旧扰动设置，只验证 550-spin 编码、远程提交和证据保存链路，
不能作为冻结的 unary=0.2、pair-factor=1.2 配置的效果证据。

新的 1000-spin x20 preflight 已生成并审核通过，位于：
outputs/n8-map104x20-1000-plan-20261209/preflight.json。其状态为
passed-no-remote-submission，远程提交数为 0，关键结果为：

- 20 轮 × 104 个独立扰动；
- 每轮 8 个任务，共 160 个真实 CIM 任务；
- 92 个 N=8 合法终局；
- 公共量化尺度 128，整数范围 [-47, 127]；
- 精确零泄漏为 0；
- 最小 unary/pairwise 非零存活率为 0.9375/0.91964；
- W&B project/run id 为 CIM-NP/nq8_1000_map104x20_20261209。

正式训练尚未完成。首次启动或中断续训都执行同一个前台 train-run 命令；脚本会
根据 latest.pt 自动恢复。旧 550-spin/x15/x20 preflight 不得复用。

训练完成后先生成并审阅零扰动推理 preflight，再提交 8 个推理任务：

    bash scripts/run_n8_1000_experiment.sh inference-preflight
    bash scripts/run_n8_1000_experiment.sh inference-run

训练和推理都完成后生成最终强审计报告：

    PYTHONPATH=.:src:../cram4x4_cim/src:../cram9x9_cim/src \
      /home/aaa/EBM/eb_jepa/.venv/bin/python \
      scripts/build_nqueens_experiment_report.py \
      --phase-a-report outputs/n4-exact-calibration-audit-20261209/report.json \
      --phase-b-software-report \
        outputs/n4-perturbation-replicated-final-20261209/report.json \
      --phase-b-real-results \
        outputs/n4-real-calibration-map104-real-20261209/results.json \
      --training-dir outputs/n8-map104x20-1000-real-20261209 \
      --inference-dir outputs/n8-zero104-1000-real-20261209 \
      --output-dir outputs/nqueens-final-report-20261209

报告生成器会从原始 CIM 返回重新选择每个 integer-MAP winner，逐轮重放 RNG、
量化矩阵、负相统计和 Adam 更新，并从最终模型重新编译 Stage E 矩阵。任何证据或
冻结配置不一致都会 fail closed。

