# MAP100×15 手动续训交接

最近更新：2026-12-08（Asia/Shanghai）

## 当前持久化状态

- run id：`cram9x9_overfit10_map100x15_20261208b`
- 计划：15 轮 × 每轮 100 个独立扰动
- 每个任务：1000 个 raw rows，只保留首个绝对最低整数能量 MAP winner
- step 0 已完整完成：`100/100` 个真实 CIM 任务、100 个 raw 结果和 100 个 MAP winner
- 参数更新：1 次；`latest.pt` 为 step `0`，`remote_tasks_used=100`
- 原 step 1 在本地编译阶段因固定 `scale=48` 将一个系数舍入为 `-129` 而停止；没有提交 step 1 真机任务，也没有更新参数或 optimizer
- 原始 rejection 保留在 `rejected_steps/step_0001.json`
- 已完成审计恢复迁移：把 48 定义为零点保持尺度上限，每轮全部 100 个扰动共享 `min(48, 最大安全尺度)`
- checkpoint RNG 精确重放的 step 1 有效尺度为 `47.713907165984956`，整数范围 `[-128,126]`，`exact_zero_to_nonzero=0`
- 恢复授权位于 `overflow_recovery/authorize_step_0001.json`
- 恢复后的本地无远程预检已通过，未消耗 CIM 任务
- 本地训练进程和自动 watcher 已停止

## 证据哈希

- 以 `overflow_recovery/authorize_step_0001.json` 中绑定的哈希为准；它同时绑定原 rejection、未改变的 `latest.pt` 和迁移前 manifest

## 前台续训命令

```bash
cd /home/aaa/EBM/NP/CIM/cram9x9_cim
bash scripts/run_overfit10_map100_15rounds.sh run
```

脚本会检测 `checkpoints/latest.pt`，自动加入 `--resume`，从 step 1 继续到 15 轮结束；不会重跑已完成的 step 0。

## 后台续训命令

```bash
cd /home/aaa/EBM/NP/CIM/cram9x9_cim
nohup bash scripts/run_overfit10_map100_15rounds.sh run \
  >> outputs/train-overfit10-map100x15-s48-r8-p105-n1000-r1-u1-g0-lr003-noaug-20261208b/manual_training.log \
  2>&1 &
echo $!
```

查看训练日志：

```bash
tail -f /home/aaa/EBM/NP/CIM/cram9x9_cim/outputs/train-overfit10-map100x15-s48-r8-p105-n1000-r1-u1-g0-lr003-noaug-20261208b/manual_training.log
```

## 训练完成后的推理与报告

训练目录生成 `model.pt` 和 `metrics.json` 后执行：

```bash
cd /home/aaa/EBM/NP/CIM/cram9x9_cim
bash scripts/run_overfit10_map100x15_full_pipeline.sh
```

该命令会依次执行：

1. 审计 1500 个训练任务；
2. 浮点/int8 checkpoint 审计；
3. 同 10 道训练题真实 CIM 推理，每题 30 replicas；
4. 生成 `REAL_CIM_9X9_MAP100X15_OVERFIT_REPORT.md` 和配套 JSON；报告会逐轮列出有效量化尺度，并校验原 overflow rejection 与恢复授权的哈希绑定。

## 快速检查进度

```bash
cd /home/aaa/EBM/NP/CIM/cram9x9_cim
python -c "from pathlib import Path; b=Path('outputs/train-overfit10-map100x15-s48-r8-p105-n1000-r1-u1-g0-lr003-noaug-20261208b'); print('tasks', len(list((b/'task_records').glob('*.json')))); print('checkpoints', len(list((b/'checkpoints').glob('step_*.pt')))); print('complete', (b/'metrics.json').exists())"
```
