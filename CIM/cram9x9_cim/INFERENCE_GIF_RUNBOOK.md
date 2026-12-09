# 9×9 真实 CIM 推理、候选证据与 GIF 操作手册

这份手册描述本次正式实验的可复现推理链。正式模型不是“30 步训练完成”的
checkpoint：训练接受了 step 0..13，step 14 在更新前触发质量门控，最终状态为
`quality_gated_early_stop`。推理脚本不会把答案规则当作选择 oracle：每个 replica
先按提交给 CIM 的整数 Hamiltonian 选择一个 MAP 返回行，严格解码后，再用训练
得到的原始浮点 CRAM 能量选择最终棋盘。行、列、宫检查及数据集答案只用于事后
报告。

## 1. 输入与输出

正式推理需要：

- 完成训练后的 `model.pt`；
- 同一训练目录下的 `run_manifest.json` 和 `positive_subset.npz`；
- 与训练正样本无完整终盘重叠的评估数据，例如 `data/frm/dev10k/dev.npz`；
- Kaiwu 凭证。当前可复现环境是 `/home/aaa/EBM/BM/.venv-kaiwu/bin/python`，凭证文件位于 `/home/aaa/EBM/BM/.env`。

推理目录会保存：

```text
inference_plan.json                 # 提交前冻结的题目、spin 宽度和任务预算
progress.json                       # 逐题进度；异常时记录失败题和异常类型
results.json                        # 汇总、逐题结果及完整候选诊断
puzzle_XXXXX_result.json            # 单题可读记录
puzzle_XXXXX_result.npz             # 所有原始/唯一候选、能量、重数和合法性
puzzle_XXXXX/
├── inputs/*.npy                    # 实际提交的整数耦合矩阵
├── raw_tasks/*.npz                 # 真机原始 spin 行与对应矩阵
└── task_records/*.json             # 矩阵/结果哈希、block 和后端审计记录
```

`*_result.npz` 中的关键数组是：

- `raw_candidate_boards`：所有严格解码成功的 replica MAP 棋盘，保留重复；
- `raw_candidate_float_energies`：它们在未量化的已学习 CRAM 上的能量；
- `raw_candidate_to_unique_index`：原始候选到唯一候选的映射；
- `unique_candidate_boards`、`unique_candidate_float_energies`；
- `unique_candidate_multiplicities`；
- `unique_candidate_valid_reporting_only`：只用于评估，不参与选择。

## 2. 先执行不联网的 dry-run

本次已审核的正式训练目录和 dry-run 目录分别是：

```text
CIM/cram9x9_cim/outputs/train-equalcluster-s48-r8-p8-n100-r3-20261203a
CIM/cram9x9_cim/outputs/infer-eqc-s48-n100-r30-plan-20261203a
```

可复现命令：

```bash
cd /home/aaa/EBM/NP

PYTHONPATH=CIM/cram9x9_cim/src:CIM/cram4x4_cim/src \
/home/aaa/EBM/BM/.venv-kaiwu/bin/python \
  CIM/cram9x9_cim/scripts/run_real_cim_inference.py \
  --dry-run \
  --checkpoint CIM/cram9x9_cim/outputs/train-equalcluster-s48-r8-p8-n100-r3-20261203a/model.pt \
  --data data/frm/dev10k/dev.npz \
  --output CIM/cram9x9_cim/outputs/infer-eqc-s48-n100-r30-plan-20261203a \
  --count 5 \
  --minimum-clues 33 \
  --replicas 30 \
  --sample-number 100 \
  --selection-seed 20261204 \
  --seed 20261204 \
  --run-id infer9x9_eqc_plan_20261203a
```

dry-run 会：

1. 自动在 checkpoint 上一级或上两级找到训练 manifest 和正样本子集；
2. 自动继承训练时的 `onehot_penalty`、`reference_spins` 和 `synchronization_penalty`；
3. 先排除训练终盘，再按固定 seed 选择测试题；
4. 计算条件裁剪后的 logical/physical spins、每任务可打包 replicas 数和远端任务总数；
5. 只写 `inference_plan.json`，不会读取凭证、构造后端或提交任务。

本次审核后的 dry-run 文件 SHA-256 为
`eff40d0d7520c98300b760e92d69acc9f4d3e7d7c47e1c0105fe394e9e3402ac`，
预飞行 contract SHA-256 为
`2b00c6ad6d53626c246bf0c5f088d42ba309304004cafa5afc410c17653c5c8c`。

已经用现有 checkpoint 对真实 `dev10k` 执行过该链路。33 clues 即 48 个自由格时：

- 单参考编码：`48×9+1=433` spins，每任务 2 replicas；
- 8 参考编码：`48×9+8=440` spins，每任务仍为 2 replicas；
- 30 replicas 因而需要每题 15 个远端任务。

这只是任务预算验证，不是新的正式准确率结果。

## 3. 正式真实 CIM 推理

确认 dry-run 计划后，使用一个新的空输出目录，并通过 `--preflight-plan` 绑定已经
人工审核的计划：

```bash
cd /home/aaa/EBM/NP
set -a
source /home/aaa/EBM/BM/.env
set +a
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export KPP_STATS_ENABLED=false

PYTHONPATH=CIM/cram9x9_cim/src:CIM/cram4x4_cim/src \
/home/aaa/EBM/BM/.venv-kaiwu/bin/python \
  CIM/cram9x9_cim/scripts/run_real_cim_inference.py \
  --confirm-remote \
  --preflight-plan CIM/cram9x9_cim/outputs/infer-eqc-s48-n100-r30-plan-20261203a/inference_plan.json \
  --checkpoint CIM/cram9x9_cim/outputs/train-equalcluster-s48-r8-p8-n100-r3-20261203a/model.pt \
  --data data/frm/dev10k/dev.npz \
  --output CIM/cram9x9_cim/outputs/infer-eqc-s48-n100-r30-20261203a \
  --count 5 \
  --minimum-clues 33 \
  --replicas 30 \
  --sample-number 100 \
  --selection-seed 20261204 \
  --seed 20261204 \
  --run-id infer9x9_eqc_s48_n100_r30_20261203a \
  --poll-seconds 2 \
  --timeout-seconds 1800 \
  --max-network-attempts 20
```

如需明确指定某一题，可重复使用 `--dataset-index`：

```text
--dataset-index 8014 --dataset-index 6133
```

显式指定的题如果低于 clue 阈值、越界或与训练终盘重叠，脚本会在提交前拒绝运行。

严格解码可能拒绝 reference 未对齐或非 one-hot 的 replica MAP 行。只要至少一个
replica 保留下来，推理仍按保留候选完成，同时记录 `requested_replicas`、
`retained_replica_candidates` 和 `rejected_replica_candidates`；不会用更高能量的
合法行替换无效 MAP 行。

### 3.1 中断恢复

恢复时必须保持同一输出目录、run-id 和所有正式参数，只额外增加 `--resume`。
程序会重新编译并核对完整计划，跳过已原子提交的完整题，并只在 task name、矩阵、
journal、raw 和 SDK checkpoint 全部一致时复用任务。输出目录有 `fcntl` 单写者锁，
两个正式进程不能同时提交。

若已经存在 submit intent，但 SDK checkpoint 尚不可读，恢复会故意 fail closed，
要求人工核对远端状态；不要删除 intent 后强行重提。

### 3.2 本次正式结果

本次 5 题共执行 75/75 个真实 CIM 任务，没有重试、缓存命中或恢复事件。150 个
replica 中有 147 个整数 MAP winner 严格解码成功，但 147 个候选中合法数独为 0，
最终准确率为 `0/5`。这说明真机任务完成不等于解题成功；正式报告将失败归因到
当前训练所得能量排序，而不是把任务提交成功写成 `SOLVED`。

## 4. 从真实结果生成 GIF

```bash
PYTHONPATH=CIM/cram9x9_cim/src:CIM/cram4x4_cim/src \
/home/aaa/EBM/BM/.venv-kaiwu/bin/python \
  CIM/cram9x9_cim/scripts/render_real_cim_inference_gif.py \
  --results CIM/cram9x9_cim/outputs/infer-eqc-s48-n100-r30-20261203a/results.json \
  --output CIM/cram9x9_cim/outputs/infer-eqc-s48-n100-r30-20261203a/demo.gif \
  --record-order 0 \
  --max-candidates 8 \
  --allow-invalid
```

默认选择第一道成功解出的题，也可以使用 `--record-order` 或 `--dataset-index`。
本次没有成功题，因此必须显式传入 `--allow-invalid`；GIF 会如实标记最终棋盘未通过
行/列/宫验证。渲染器只接受同时带有以下证据的结果：

- `hardware_generated=true`；
- `evidence=real-cim`；
- `solution_oracle_used_for_selection=false`；
- prediction 与被选 candidate、浮点能量完全一致。

GIF 的候选帧按浮点 CRAM 能量排序，但它们是同一次推理批次的并行 replica 结果，不是人为构造的逐步求解轨迹。脚本同时生成最终 PNG 和带输入/输出 SHA-256 的 JSON trace。

## 5. 自动生成最终实验报告

训练和推理均完成、GIF 已生成后：

```bash
PYTHONPATH=CIM/cram9x9_cim/src:CIM/cram4x4_cim/src \
/home/aaa/EBM/BM/.venv-kaiwu/bin/python \
  CIM/cram9x9_cim/scripts/build_training_inference_report.py \
  --training-dir CIM/cram9x9_cim/outputs/train-equalcluster-s48-r8-p8-n100-r3-20261203a \
  --inference-results CIM/cram9x9_cim/outputs/infer-eqc-s48-n100-r30-20261203a/results.json \
  --gif-trace CIM/cram9x9_cim/outputs/infer-eqc-s48-n100-r30-20261203a/demo.json \
  --output CIM/cram9x9_cim/REAL_CIM_9X9_TRAINING_INFERENCE_REPORT.md
```

报告生成器要求接受 history 精确覆盖 step 0..13、step 14 拒绝发生在更新前、推理
记录数量完整、训练/评估重叠为 0，并校验 GIF 确实由给定的 `results.json` 生成。
它还从冻结模型重新计算候选/真解能量、冲突对及 peer/nonpeer/B 分解。条件不满足
时不会输出一份看似完成的报告。

