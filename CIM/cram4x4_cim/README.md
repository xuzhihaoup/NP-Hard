# 4×4 CRAM + Kaiwu CIM

这是与根目录 9×9 复现隔离的 4×4 概念验证。第一版固定为：

- 4×4 棋盘、2×2 宫；
- 16 个 categorical 变量，每格 4 个状态；
- 120 张自由 `4×4` pair table 和 `16×4` unary table，共 1,984 个参数；
- 288 个完整合法终盘作为均匀正相；
- categorical Gibbs 软件负相基线；
- 可选 Kaiwu factor-perturb-and-MAP 近似负相。

## 当前实现

```text
src/cram4x4_cim/
├── sudoku.py         # 288 解枚举、行列宫验证、peer 图
├── energy.py         # CRAM4x4、56-peer oracle、充分统计量、clue 消元
├── encoding.py       # one-hot、QUBO、Ising、参考自旋、量化
├── sampling.py       # categorical Gibbs 和小模型精确枚举器
├── kaiwu_backend.py  # 延迟加载 SDK、轮询、块打包、扰动 MAP
├── training.py       # 正相−负相 NLL 梯度和 Adam 更新
├── inference.py      # categorical 层 clue 消元和条件采样
├── focused_search.py # 原论文风格 focused Gibbs 增量推理
├── simulator.py      # CIM 整数矩阵接口的 CPU 退火替身（非真机）
├── toy_calibration.py# 3×4 toy 分布的精确 TVD/KL/边缘校准
├── evaluation.py     # 唯一解题集与独立结果验证
├── experiment.py     # A/B 同题编排与证据标签
├── reporting.py      # JSON/CSV/Markdown 报告
└── cli.py            # 数据、映射、训练、dry-run、求解入口
```

## 本地验证

在本目录执行：

```bash
PYTHONPATH=src python -m unittest discover -s tests -v

PYTHONPATH=src python -m cram4x4_cim generate-data
PYTHONPATH=src python -m cram4x4_cim build-oracle
PYTHONPATH=src python -m cram4x4_cim verify-mapping
PYTHONPATH=src python -m cram4x4_cim kaiwu-dry-run --perturbations 64
```

软件 Gibbs 负相的短训练：

```bash
PYTHONPATH=src python -m cram4x4_cim train \
  --sampler gibbs \
  --steps 5 \
  --negative-samples 128 \
  --output outputs/train-gibbs-smoke
```

训练会在每一步原子写入 `outputs/.../checkpoints/step_XXXX.pt` 和 `latest.pt`。中断后可在保持其余训练参数一致的前提下增加总 steps 并恢复：

```bash
PYTHONPATH=src python -m cram4x4_cim train \
  --sampler gibbs \
  --steps 10 \
  --negative-samples 128 \
  --resume outputs/train-gibbs-smoke/checkpoints/latest.pt \
  --output outputs/train-gibbs-smoke
```

默认使用原论文风格的 Focused Gibbs。下面先用显式行列宫冲突能量；传入
`--checkpoint outputs/train-gibbs-final/model.pt` 即可改用训练所得参数：

```bash
PYTHONPATH=src python -m cram4x4_cim solve \
  --method focused \
  --puzzle '1..4.4.22.4.4..1'
```

同一题也可以走条件 CIM。程序先精确代入固定 clues，只把自由格编译成
one-hot QUBO/Ising，再将采样结果重建为完整棋盘；下面的默认题有 8 个自由格，
所以每个扰动块是 32 个逻辑自旋加 1 个参考自旋，而不是完整模型的 65 个物理自旋：

```bash
PYTHONPATH=src python -m cram4x4_cim solve \
  --method cim \
  --puzzle '1..4.4.22.4.4..1' \
  --samples 16 \
  --confirm-remote \
  --max-remote-tasks 2
```

该命令会消耗 Kaiwu Sampling 配额。输出中的 `diagnostics` 会记录自由格编号、
合法完整解数量/比例、逻辑与物理自旋数、打包数、任务名和量化误差。

## 可复现实验脚本

本次完整软件基线、CIM 接口模拟和报告可用以下脚本复核：

```bash
# 已完成的 80-step 软件 Gibbs ML 训练配置见实验报告；重新训练可运行 CLI train。

# 3×4 toy：精确目标 vs factor-perturb-and-MAP + CPU 退火接口替身
PYTHONPATH=src python scripts/run_toy_calibration.py

# 在同一批 32 道严格唯一解题上比较 Focused Gibbs 与全局采样路径
PYTHONPATH=src python scripts/run_final_ab.py

# 只验证 CIM 负相训练链路的 3-step 模拟器微调，不属于真机训练
PYTHONPATH=src python scripts/run_simulated_cim_finetune.py

# 以下三项会创建远端任务；需显式确认并在该机器上临时移除冲突的代理变量
PYTHONPATH=src python scripts/run_toy_calibration_real.py --confirm-remote
PYTHONPATH=src python scripts/run_real_cim_finetune.py --confirm-remote
PYTHONPATH=src python scripts/run_real_ab_smoke.py --confirm-remote
```

本机当前代理会导致 Kaiwu 许可 TLS 下载失败。真机命令需只对该子进程临时移除
`HTTP_PROXY`、`HTTPS_PROXY`、`ALL_PROXY`（及对应小写变量）；不要修改系统的
全局代理。授权仍由权限 600 的私密环境文件提供，禁止在命令行或 Markdown 中写值。

当前实测结果：

- 软件 Gibbs ML：80 步、每步 256 个负样本，280.35 秒；最终负样本 Sudoku
  合法率 81.64%；
- 学得模型对 288 个合法终盘的 4,608 个单格条件预测 top-1 为 100%，最小
  margin 为 3.61；
- 32 道、每题 6 条线索的唯一解测试：Focused Gibbs 为 32/32；
- 同题 CIM 整数矩阵接口 + **CPU 退火替身**为 32/32，512 个条件样本中
  498 个为合法完整解；这不是 Kaiwu 真机结果；
- toy 分布在温度 0.5/1.0/2.0 的模拟器 TVD 分别为
  0.1008/0.0646/0.0561，说明“能求解”不等于“Boltzmann 分布准确”。
- Kaiwu 真机 toy smoke：64 个扰动、2 个任务、one-hot 接受率 100%；样本量
  太小，只作为连通与编码证据；
- 从软件 checkpoint 出发完成 1 步真实 CIM 负相更新：32 个负样本、8 个任务、
  301.42 秒，one-hot 接受率 61.54%；
- 真机更新后的模型在 4 道 8-clue 唯一解题上，Focused Gibbs 与 Kaiwu CIM
  均为 4/4；CIM 的 64 个条件样本全部合法，总端到端时间 203.53 秒。

详细结果见 `EXPERIMENT_REPORT.md`、`outputs/final_ab_simulator/` 与
`outputs/final_ab_real_smoke/`。

推理可视化：

```bash
PYTHONPATH=src python scripts/render_real_cim_comparison_gif.py
```

脚本只重放 `outputs/final_ab_real_smoke/kaiwu_checkpoints/` 中已有的真机结果，
找不到精确 task hash 时直接失败，绝不回退到联网提交。输出位于 `artifacts/`：

- `puzzle-001-focused-vs-real-cim.gif`：综合对比；
- `...-mechanism.gif`：Focused 逐格更新与 CIM 批量返回机制；
- `...-wallclock.gif`：端到端时间差异。

CIM 端在等待期间不显示伪造的中间棋盘；真机接口只在任务完成后返回整批结果。

## Kaiwu 真机负相

安装 Kaiwu 的 Python 3.10 环境后，只通过进程环境提供许可：

```bash
export LICENSE_USER_ID='<user-id>'
export LICENSE_SDK_CODE='<sdk-code>'
export KPP_STATS_ENABLED=false
```

代码不会把许可写入 checkpoint、JSON 或任务名。真机训练入口为：

```bash
PYTHONPATH=src python -m cram4x4_cim train \
  --sampler kaiwu-perturb \
  --confirm-remote \
  --max-remote-tasks 8 \
  --steps 1 \
  --negative-samples 32 \
  --onehot-penalty 4 \
  --matrix-scale 16 \
  --unary-scale 0.2 \
  --pairwise-scale 0.9 \
  --output outputs/train-kaiwu-smoke
```

先从 32 个外层扰动做链路验证，不要直接使用 5,000 个样本开始多步训练。完整模型有 64 个逻辑自旋；参考自旋编码后，每个扰动问题占 65 个物理自旋，因此 550-spin 设备一次最多打包 8 个问题。5,000 个负相样本至少需要 625 个远端任务/训练步。

## 固定数学约定

QUBO 使用对称零对角矩阵：

\[
E_Q(y)=c+q^\top y+\frac12y^\top Qy.
\]

Ising 使用：

\[
E_I(s)=c'-b^\top s-\frac12s^\top Ws,
\qquad y=(1+s)/2.
\]

设备参考自旋矩阵满足：

\[
E_{\rm device}(x)=-x^\top Mx=E_I(s)-c'.
\]

映射测试同时检查有效 one-hot 状态、任意非法 binary 状态和参考自旋全局翻转，防止常数项、符号或二次项重复计数错误。

## 统计边界

- 负相只拒绝 one-hot 非法编码，绝不按 Sudoku 规则过滤 categorical 状态。
- 默认在写入 QUBO 前把 pair row/column mean 吸收到 unary，再把 unary mean 吸收到常数项；该 gauge 变换保持所有合法 categorical 状态能量不变，并减少硬件系数的冗余动态范围。它会改变非法 zero-/multi-hot 状态的能量，所以 Stage-B 必须同时扫描 penalty，并用 `--no-canonicalize-gauge` 做对照。
- `negative_sudoku_valid_rate` 只是诊断指标。
- Kaiwu Sampling API 没有指定目标温度；factor Gumbel 扰动也是近似方法。
- 因此真机路径称为“近似、有偏负相”，不能称为精确 Boltzmann 采样。
- 量化 scale 会改变动态范围和有效温度，每次修改都必须重新校准。
- 288 个合法解可被冲突能量逐渐完全分离；当前训练器使用 L2 和参数裁剪防止参数无界增长，后续正式长训练还应加入验证门控和早停。

## 当前验收边界与下一步

已经完成并通过离线测试：

- M1：288 个终盘、行/列/2×2 宫 validator、56-peer oracle；
- M2：categorical、one-hot QUBO、Ising、参考自旋和 clue 消元的能量恒等；
- M3 软件部分：小模型精确分布工具与完整 4×4 categorical Gibbs 基线；
- M4 软件部分：正相−负相 NLL 梯度、Adam、L2、参数裁剪、逐 step checkpoint/resume；
- M5 软件/接口部分：Focused Gibbs、clue 精确消元、条件 CIM 编译、完整棋盘
  重建、同题 A/B 评测、Kaiwu 延迟连接、整数化、65-spin block、550-spin
  打包、逐块 MAP、任务预算、mock 与 CPU 退火接口测试。

尚未完成、因此不能宣称“CIM 负相已经准确”的部分：

- 大样本、多温度、多随机种子的 toy 真机 TVD、KL、marginal、ground-hit 校准；
- 64-spin 模型的 one-hot penalty、matrix scale、有效温度和 perturbation scale 扫描；
- 与软件 Gibbs 负相矩及梯度方向的定量比较；
- 多步 Kaiwu 训练的验证门控和早停；
- 条件 CIM 已有 4 题真机 smoke；更大测试集、多种 clues 数量和重复运行的
  time-to-solution 统计仍未完成。

本次发现系统 HTTP/HTTPS 代理会让 Kaiwu 许可下载在 TLS 阶段失败；仅对 Kaiwu
进程移除代理后，许可与任务提交恢复正常。已经完成 toy smoke、1 步真实负相更新
和 4 题真机推理，但样本规模仍不足以证明近似负相准确。只有实际走
`KaiwuBackend` 的结果标为 `real-cim`，CPU SA 结果继续标为 `cim-simulator`。

只有完成上述校准，才应把 `kaiwu-perturb` 从“可运行的近似负相后端”提升为本实验中经过验证的训练采样器。
