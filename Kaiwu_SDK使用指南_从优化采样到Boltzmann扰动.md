---
title: "Kaiwu SDK使用指南：Optimization、Sampling与扰动Boltzmann采样"
date: 2026-11-26
description: "基于Kaiwu SDK 1.4.1真机实验，介绍许可初始化、Ising矩阵编码、两种任务模式、秒级轮询，以及如何通过一阶和二阶Gumbel扰动近似恢复Boltzmann分布。"
tags:
  - Kaiwu SDK
  - CIM
  - Ising
  - Boltzmann Sampling
  - Perturb-and-MAP
---

# Kaiwu SDK使用指南：Optimization、Sampling与扰动Boltzmann采样

本文记录本项目中已经实际运行过的Kaiwu SDK调用方式，包含：

1. 安装与许可初始化；
2. Ising矩阵及一阶偏置的编码；
3. Optimization模式；
4. Sampling模式；
5. `wait=False`下的主动轮询；
6. 用扰动与低能搜索近似恢复Boltzmann分布；
7. 550自旋设备上的块对角打包；
8. 常见错误、断网恢复和结果校验。

本文对应的本地环境是：

- Python 3.10；
- `kaiwu==1.4.1`；
- `kaiwu-community==1.0.7`；
- Sampling资源规格：SPQC-550；
- 单任务最大物理自旋数：550。
- 用户 ID：通过私有环境变量 `LICENSE_USER_ID` 提供；
- SDK 授权码：通过私有环境变量 `LICENSE_SDK_CODE` 提供，不写入仓库。

官方资料：

- [Kaiwu SDK 1.4.1 CIM接口](https://kaiwu-sdk-docs.qboson.com/zh/latest/source/modules/kaiwu.cim.html)
- [云平台Optimization与Sampling模式说明](https://kaiwu.qboson.com/docs/serviceChain.html)

## 1. 创建环境与安装

在项目根目录执行：

```bash
python -m venv .venv-kaiwu
.venv-kaiwu/bin/python -m pip install --upgrade pip
.venv-kaiwu/bin/python -m pip install 'kaiwu==1.4.1'
```

检查真正安装的发行包版本：

```bash
.venv-kaiwu/bin/python - <<'PY'
from importlib.metadata import version

print("kaiwu:", version("kaiwu"))
print("kaiwu-community:", version("kaiwu-community"))
PY
```

不要只依赖：

```python
import kaiwu
print(kaiwu.__version__)
```

在当前组合中，顶层模块的 `__version__` 可能显示依赖包 `kaiwu-community` 的版本，而不是发行包 `kaiwu` 的版本。`importlib.metadata.version("kaiwu")` 更可靠。

## 2. 安全配置许可

Kaiwu真机调用需要两个环境变量：

```bash
export LICENSE_USER_ID='<你的Kaiwu用户ID>'
export LICENSE_SDK_CODE='<你的Kaiwu SDK授权码>'
```

然后在Python中初始化：

```python
import os
import kaiwu as kw

user_id = os.environ["LICENSE_USER_ID"]
sdk_code = os.environ["LICENSE_SDK_CODE"]
kw.license.init(user_id, sdk_code)
```

### 为什么本文不写真实授权码

`Blog`目录可能被提交到Git仓库或发布到网站。真实授权码一旦写入Markdown，即使后续删除，也可能永久留在Git历史、构建缓存或网页快照中。

推荐在本机创建一个不进入Git的私密文件，例如 `.env.kaiwu.local`：

```bash
export LICENSE_USER_ID='<你的Kaiwu用户ID>'
export LICENSE_SDK_CODE='<你的Kaiwu SDK授权码>'
```

将它加入 `.gitignore`，并限制读取权限：

```bash
chmod 600 .env.kaiwu.local
source .env.kaiwu.local
```

运行实验前可以检查变量是否存在，但不要打印授权码：

```bash
test -n "$LICENSE_USER_ID" && echo 'LICENSE_USER_ID is set'
test -n "$LICENSE_SDK_CODE" && echo 'LICENSE_SDK_CODE is set'
```

## 3. 本项目采用的Ising能量约定

逻辑模型写成：

$$
E(s)
=
-b^\top s
-\frac12s^\top Ws,
\qquad
s_i\in\{-1,+1\}.
$$

其中：

- $b\in\mathbb R^n$ 是一阶偏置；
- $W\in\mathbb R^{n\times n}$ 是对称耦合矩阵；
- $W_{ii}=0$；
- $\frac12$ 用来避免对称矩阵的非对角元素被重复计算。

## 4. 用参考自旋编码一阶偏置

设备矩阵只表示二阶耦合时，可以增加一个参考自旋$r$：

$$
x=(s_1,\ldots,s_n,r),
\qquad r\in\{-1,+1\}.
$$

构造矩阵：

$$
M=
\begin{bmatrix}
W/2 & b/2\\
b^\top/2 & 0
\end{bmatrix}.
$$

设备目标采用本项目中的约定：

$$
E_M(x)=-x^\top Mx.
$$

展开可得：

$$
E_M(x)
=
-\frac12s^\top Ws
-r b^\top s.
$$

返回结果需要使用参考自旋解码：

$$
s_i^{\text{logical}}=x_i r.
$$

这样无论参考自旋返回$+1$还是$-1$，都能恢复同一个逻辑解。

对应代码：

```python
import numpy as np


def compile_ising_block(bias: np.ndarray, coupling: np.ndarray) -> np.ndarray:
    bits = len(bias)
    matrix = np.zeros((bits + 1, bits + 1), dtype=np.float32)
    matrix[:bits, :bits] = coupling / 2.0
    matrix[:bits, bits] = bias / 2.0
    matrix[bits, :bits] = bias / 2.0
    return matrix


def decode_reference_spin(raw: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw)
    if raw.ndim == 1:
        raw = raw[None, :]
    return raw[:, :-1] * raw[:, -1:]
```

## 5. 矩阵整数化

当前真机任务使用整数矩阵。浮点矩阵通过：

$$
M_{\mathrm{int}}
=
\operatorname{round}(\alpha M)
$$

转换，其中$\alpha$是 `matrix_scale`。

本项目多数实验使用：

```python
matrix_scale = 32.0
matrix_int = np.rint(matrix_float * matrix_scale).astype(np.int16)

if matrix_int.min() < -128 or matrix_int.max() > 127:
    raise ValueError("matrix coefficients overflow signed 8-bit range")
```

`matrix_scale`不是物理温度，但它会改变能量差相对于设备内部噪声的尺度，因此会影响Sampling表现和有效温度：

- 太小：弱偏置和弱耦合会被四舍五入为0；
- 太大：可能溢出系数范围，或者让分布表现得过冷；
- 修改scale后，需要重新校准采样分布。

## 6. 初始化许可与Checkpoint目录

完整初始化代码：

```python
import os
from pathlib import Path
import kaiwu as kw


def initialize_kaiwu(checkpoint_dir: str = "outputs/kaiwu_checkpoints") -> None:
    user_id = os.environ.get("LICENSE_USER_ID")
    sdk_code = os.environ.get("LICENSE_SDK_CODE")
    if not user_id or not sdk_code:
        raise RuntimeError(
            "Set LICENSE_USER_ID and LICENSE_SDK_CODE before running Kaiwu."
        )

    kw.license.init(user_id, sdk_code)

    path = Path(checkpoint_dir)
    path.mkdir(parents=True, exist_ok=True)
    kw.common.CheckpointManager.save_dir = str(path)
```

Checkpoint目录用于保存任务中间状态。相同的 `task_name` 和矩阵可以查询或恢复已有任务，避免网络中断后重复创建任务。

建议关闭不需要的插件统计：

```bash
export KPP_STATS_ENABLED=false
```

## 7. 主动轮询：不强制等待一分钟

Kaiwu SDK的 `CIMOptimizer` 支持：

```python
wait=False
```

这种方式不会让SDK内部按照分钟级间隔阻塞等待。程序可以自己以秒为单位轮询。

### 7.1 基础轮询函数

```python
import time
import numpy as np


def poll_solution(
    optimizer,
    matrix: np.ndarray,
    *,
    poll_seconds: float = 5.0,
    timeout_seconds: float = 1800.0,
    sort_solutions: bool = True,
):
    started = time.monotonic()

    while True:
        result = optimizer.solve(
            matrix,
            negtail_flip=False,
            sort_solutions=sort_solutions,
        )

        if result is not None:
            return np.asarray(result)

        elapsed = time.monotonic() - started
        if elapsed >= timeout_seconds:
            raise TimeoutError(
                f"Kaiwu task exceeded {timeout_seconds:g} seconds"
            )

        remaining = timeout_seconds - elapsed
        time.sleep(min(poll_seconds, remaining))
```

这里的逻辑是：

1. 第一次 `solve()` 创建或查询任务；
2. 如果任务仍在运行，SDK返回 `None`；
3. 程序等待 `poll_seconds`；
4. 使用相同的 `task_name` 和矩阵再次查询；
5. 返回非空结果后结束；
6. 超过总时限则抛出 `TimeoutError`。

### 7.2 为什么使用 `time.monotonic()`

`time.monotonic()`不会受到系统时间校准、NTP或手动修改时钟的影响，适合计算轮询超时。

### 7.3 网络中断时如何恢复

网络错误和“任务仍在运行”是两种情况：

- 返回 `None`：正常等待，继续轮询；
- 抛出SSL、EOF、连接重置或超时异常：网络链路异常，可以重试；
- 返回“非标准矩阵文件”：矩阵或远端任务验证失败，不能只靠无限等待解决；
- 返回“资源不足/配额不足”：应停止或稍后重新提交，不应高频重试。

一个实用的外层重试框架：

```python
import time


TRANSIENT_MARKERS = (
    "SSLError",
    "UNEXPECTED_EOF",
    "Max retries exceeded",
    "ConnectionError",
    "Connection reset",
    "Read timed out",
    "RemoteDisconnected",
    "资源不足",
)


def solve_with_retry(factory, matrix, *, max_attempts=5, **poll_kwargs):
    last_error = None

    for attempt in range(1, max_attempts + 1):
        try:
            optimizer = factory()
            return poll_solution(optimizer, matrix, **poll_kwargs)
        except Exception as error:
            last_error = error
            message = str(error)

            if "非标准矩阵文件" in message or "Non-standard matrix file" in message:
                raise RuntimeError("Kaiwu rejected the submitted matrix") from error

            if "补充配额" in message:
                raise RuntimeError("Kaiwu quota is unavailable") from error

            transient = any(marker in message for marker in TRANSIENT_MARKERS)
            if not transient or attempt == max_attempts:
                raise

            delay = min(5 * attempt, 30)
            print(
                f"[Kaiwu retry] {type(error).__name__}; "
                f"attempt {attempt + 1}/{max_attempts} in {delay}s",
                flush=True,
            )
            time.sleep(delay)

    raise RuntimeError("Kaiwu solve failed") from last_error
```

重试时必须继续使用同一个任务名和同一个矩阵，才能优先查询已有远端任务。不要在一次普通网络抖动后立刻换名字，否则可能重复创建真机任务。

## 8. Optimization模式

Optimization模式用于获得更低能、更稳定的候选解。平台会动态分配计算资源，并对大量候选进行能量排序和后处理。

```python
import numpy as np
import kaiwu as kw
from kaiwu.cim import TaskMode


initialize_kaiwu()

matrix = np.array(
    [
        [0, 1, -1, 0],
        [1, 0, 1, -1],
        [-1, 1, 0, 1],
        [0, -1, 1, 0],
    ],
    dtype=np.int16,
)

# 任务名要稳定保存，断网或进程重启后才能继续查询同一远端任务。
# 当矩阵或实验语义发生变化时，再显式增加版本号。
task_name = "ising_optimization_demo_v1"

optimizer = kw.cim.CIMOptimizer(
    task_name=task_name,
    wait=False,
    task_mode=TaskMode.OPTIMIZATION,
)

solutions = poll_solution(
    optimizer,
    matrix,
    poll_seconds=5,
    timeout_seconds=1800,
    sort_solutions=True,
)

print("shape:", solutions.shape)
print(solutions)
```

### Optimization结果怎样使用

- 重新计算每个返回候选在提交矩阵上的能量；
- 选择最低能候选用于推理或组合优化；
- 不要把Optimization返回候选的重复次数解释为Boltzmann概率；
- 返回多少个候选由平台决定，不由 `sample_number` 控制。

本项目采用的本地能量检查：

```python
def matrix_energy(states: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    states = np.asarray(states, dtype=np.float64)
    if states.ndim == 1:
        states = states[None, :]
    return -np.einsum("bi,ij,bj->b", states, matrix, states)


energies = matrix_energy(solutions, matrix)
best = solutions[np.argmin(energies)]
```

## 9. Sampling模式

Sampling模式由用户指定 `sample_number`，当前接口范围为10到2000。它返回多次独立演化候选，更适合观察状态分布、模型稳定性和参数变化。

```python
import kaiwu as kw
from kaiwu.cim import TaskMode


initialize_kaiwu()

task_name = "ising_sampling_demo_v1"

optimizer = kw.cim.CIMOptimizer(
    task_name=task_name,
    wait=False,
    task_mode=TaskMode.SAMPLING,
    sample_number=2000,
)

samples = poll_solution(
    optimizer,
    matrix,
    poll_seconds=5,
    timeout_seconds=1800,
    sort_solutions=False,
)

print("returned:", samples.shape)
```

### 为什么Sampling必须设置 `sort_solutions=False`

如果要统计经验分布，必须尽可能保留原始返回顺序和重复状态。排序、只取最优解或去重都会破坏频率信息。

统计状态频率：

```python
from collections import Counter


counts = Counter(map(tuple, samples.tolist()))
total = sum(counts.values())

frequency = {
    state: count / total
    for state, count in counts.items()
}
```

### Sampling与Optimization为什么不重复

两种模式的单次物理演化都可能朝低能区域推进，但上层目标不同：

| 模式 | 返回方式 | 主要目标 |
|---|---|---|
| Optimization | 平台动态追加计算、排序、聚类和筛选 | 获得更低能、更稳定的解 |
| Sampling | 用户指定次数，保留多个演化样本 | 分析候选分布和随机性 |

对于Optimization，频率通常不重要；对于Sampling，频率本身就是研究对象。

## 10. Sampling不自动等于指定温度的Boltzmann采样

Boltzmann分布为：

$$
p(s)
=
\frac{\exp[-E(s)/T]}{Z}.
$$

Kaiwu Sampling接口没有显式的目标温度$T$参数。因此，调用Sampling得到多个样本，并不自动说明这些频率就是用户希望的$T=1$或其他指定温度下的Boltzmann概率。

实际使用前至少应验证：

- 状态总变差距离TV；
- JS散度；
- 一阶矩$\langle s_i\rangle$；
- 二阶矩$\langle s_is_j\rangle$；
- 拟合有效温度；
- 不同task name重复调用的稳定性。

本项目在可枚举的8-bit不规则多峰模型上发现，原始Sampling频率可能明显偏离目标Boltzmann分布。因此，我们进一步使用外层Perturb-and-MAP。

## 11. Full-state Gumbel：理论上精确的参照

如果能为每个完整状态$s$生成独立Gumbel噪声：

$$
G_s\sim\operatorname{Gumbel}(0,1),
$$

并计算：

$$
\hat s
=
\arg\min_s\left[E(s)-TG_s\right],
$$

那么Gumbel-Max定理保证：

$$
\Pr(\hat s=s)
\propto
\exp[-E(s)/T].
$$

但$n$个自旋有$2^n$个完整状态。Full-state Gumbel需要指数级枚举，只适合作为小规模精确参考。

## 12. 一阶Gumbel扰动

对每个自旋分别生成两种取值的Gumbel奖励：

$$
g_{i,+},g_{i,-}
\sim
\operatorname{Gumbel}(0,\sigma_1).
$$

它可以分解为：

$$
g_i(s_i)
=
\frac{g_{i,+}+g_{i,-}}2
+
\frac{g_{i,+}-g_{i,-}}2s_i.
$$

第一项是与状态无关的常数，可以忽略；第二项更新偏置：

$$
b_i'
=
b_i
+
\frac{g_{i,+}-g_{i,-}}2.
$$

此时：

$$
W'=W.
$$

Python实现：

```python
import numpy as np


def sample_gumbel(shape, scale, rng):
    u = np.clip(rng.random(shape), 1e-7, 1 - 1e-7)
    return -scale * np.log(-np.log(u))


def unary_perturbation(bias, sigma1, rng):
    plus = sample_gumbel(bias.shape, sigma1, rng)
    minus = sample_gumbel(bias.shape, sigma1, rng)
    return bias + 0.5 * (plus - minus)
```

## 13. 二阶因子Gumbel扰动

对于一对自旋$(s_i,s_j)$，为四种联合取值分别生成奖励：

$$
g^{++},\quad g^{+-},\quad g^{-+},\quad g^{--}.
$$

分解为：

$$
g_{ij}(s_i,s_j)
=
c+a s_i+d s_j+k s_is_j,
$$

其中：

$$
a
=
\frac{g^{++}+g^{+-}-g^{-+}-g^{--}}4,
$$

$$
d
=
\frac{g^{++}-g^{+-}+g^{-+}-g^{--}}4,
$$

$$
k
=
\frac{g^{++}-g^{+-}-g^{-+}+g^{--}}4.
$$

因此二阶因子扰动会同时产生：

$$
b'=b+\delta b_{\mathrm{pair}},
\qquad
W'=W+\delta W_{\mathrm{pair}}.
$$

这不是把耦合矩阵随意加到偏置，而是一般二元奖励表分解后必然包含两个线性分量和一个二阶分量。

完全图中每个节点连接$n-1$条边。为了控制累计噪声，本项目使用：

$$
\sigma_{\mathrm{edge}}
=
\frac{\sigma_2}{\sqrt{n-1}}.
$$

## 14. 一阶与二阶组合扰动

本项目当前效果最好的组合为：

$$
\boxed{
b'
=
b
+\delta b_{\mathrm{unary}}
+\delta b_{\mathrm{pair}},
\qquad
W'=W+\delta W_{\mathrm{pair}}
}
$$

在当前8-bit不规则多峰模型上的经验设置：

```yaml
sigma_1: 0.2
sigma_2: 0.9
matrix_scale: 32
perturbations: 5000
cim_sample_number: 10
```

这些数值是当前实验的校准结果，不是所有Ising模型都适用的通用常数。换模型、规模、矩阵scale或设备状态后应重新扫描。

## 15. 扰动恢复Boltzmann分布的完整流程

```text
固定原始能量 E(s)
        ↓
独立生成一次一阶与二阶因子Gumbel扰动
        ↓
得到 b^(r)、W^(r)
        ↓
参考自旋编码为二阶矩阵 M^(r)
        ↓
乘 matrix_scale 并取整
        ↓
提交Kaiwu Sampling，每个扰动问题返回10个候选
        ↓
按提交后的整数能量，为每个扰动块选择最低候选
        ↓
每个扰动问题贡献一个状态 s^(r)
        ↓
对5000个状态统计经验频率 q(s)
```

经验分布：

$$
q(s)
=
\frac1R
\sum_{r=1}^{R}
\mathbf 1[s^{(r)}=s].
$$

注意：内部的 `sample_number=10` 不是最终分布的样本数。最终分布由外层$R=5000$个独立扰动问题各贡献一个状态组成。

## 16. 在550自旋设备上打包独立问题

8个逻辑自旋加1个参考自旋，每个扰动问题占9个物理自旋。

550自旋设备一次最多打包：

$$
\left\lfloor\frac{550}{9}\right\rfloor=61
$$

个独立扰动问题。

不同问题之间的耦合全部设为0，形成块对角矩阵：

```python
from scipy.linalg import block_diag

packed = block_diag(*integer_blocks)
```

5000个扰动问题需要：

$$
\left\lceil\frac{5000}{61}\right\rceil=82
$$

个真机任务。

设备一次返回的每一行包含所有61个块的联合结果。需要把它reshape为：

```text
[returned_candidates, logical_blocks, block_size]
```

然后分别为每个块选择整数能量最低的候选。不能只选整行总能量最低的结果，否则不同独立问题会被错误绑定在一起。

## 17. 直接运行本项目的组合扰动实验

先加载本地许可：

```bash
source .env.kaiwu.local
```

再运行：

```bash
KPP_STATS_ENABLED=false PYTHONPATH=. .venv-kaiwu/bin/python \
  -m experiments.exp22_pairwise_factor_noise_scan \
  --samples 5000 \
  --target-temperature 1.0 \
  --unary-scale 0.2 \
  --pairwise-scales 0.9 \
  --matrix-scale 32 \
  --with-cim \
  --cim-max-spins 550 \
  --cim-parallelism 5 \
  --cim-samples-per-task 10 \
  --cim-poll-seconds 5 \
  --cim-timeout-seconds 1800 \
  --output-name exp22_unary0p2_pairwise0p9_n5000_cim \
  --task-name exp22_u02_p09_n5000_s10_scale32
```

关键输出：

```text
outputs/exp22_unary0p2_pairwise0p9_n5000_cim/
├── metrics.json
├── metrics_by_pairwise_scale.csv
├── state_distribution_pairwise_scale_0p9.csv
├── cim_tasks.csv
├── best_pairwise_modes.svg
├── ground_hit_vs_pairwise_scale.svg
└── kaiwu_checkpoints/
```

## 18. 如何判断结果是否可信

### 18.1 小规模问题必须设置精确基线

对于8-bit或16-bit问题，枚举全部状态，分别比较：

1. 浮点矩阵全局MAP；
2. 整数量化矩阵全局MAP；
3. CIM返回；
4. 精确Boltzmann分布；
5. Full-state Gumbel有限样本参考。

这样可以把误差拆成：

```text
扰动近似误差
    +
整数编码误差
    +
设备侧搜索误差
    +
有限样本误差
```

### 18.2 检查最低点命中率

对每个已提交的整数小问题精确求最低能量$E_{\min}$，再计算：

$$
\text{ground hit rate}
=
\frac1R
\sum_r
\mathbf 1[E_{\mathrm{CIM}}^{(r)}=E_{\min}^{(r)}].
$$

这个指标衡量CIM是否完成了扰动后的MAP任务，但它不等同于最终分布TV。局部扰动本身只是近似时，少量非最低能返回有时可能偶然改善分布，也可能使分布更差。

### 18.3 分布指标

至少记录：

$$
\operatorname{TV}(p,q)
=
\frac12\sum_s|p(s)-q(s)|,
$$

以及：

- JS散度；
- 唯一状态数；
- 一阶矩MAE；
- 二阶矩MAE；
- 负相梯度余弦相似度；
- 样本平均能量；
- 拟合有效温度。

## 19. 常见问题

### 19.1 Sampling返回数量和请求值不完全一致

不要在代码中写死返回数组一定是 `[sample_number, spins]`。先检查实际shape，再决定如何reshape和统计。历史实验中出现过请求10个但SDK返回11行的情况。

### 19.2 `CPQC-1资源不足`、`SPQC-550资源不足`

这是平台资源或配额信息，不是本地矩阵计算错误。确认当前任务模式和对应资源：

- Optimization消耗Optimization配额；
- Sampling消耗Sampling配额。

如果必须使用Sampling，不要因为Optimization配额不足自动切换任务语义。

### 19.3 `Non-standard matrix file`

检查：

- 矩阵是否为方阵；
- 是否对称；
- 是否包含NaN或无穷值；
- 系数是否为允许的整数范围；
- 块对角打包后维度是否超过设备限制；
- 是否意外提交了全零块或格式异常的矩阵。

仅重复轮询同一个已失败任务通常不能修复矩阵验证错误。修复矩阵后应使用新的task name提交。

### 19.4 断网后是否能继续

可以。保持：

- 相同的矩阵；
- 相同的 `task_name`；
- 相同的Checkpoint目录。

重新运行后优先查询已有任务或读取本地结果，不要删除Checkpoint，也不要随意改变任务名。

### 19.5 `sort_solutions`怎么选

- Optimization：通常使用 `True`，便于查看低能候选；
- 原始Sampling频率：必须使用 `False`；
- 扰动后MAP：可以排序，也可以返回后自己按每个块重新计算能量；本项目选择后者。

### 19.6 task name怎么设置

建议包含：

```text
实验名 + 模式 + 关键参数 + shard编号 + 矩阵hash
```

例如：

```text
exp22_sampling_s10_sigma2_0p9_sh017_68dac9235a49
```

矩阵hash可以避免不同矩阵意外共用同一个远端任务标识。

## 20. 对当前方案的定位

Optimization模式适合：

$$
\arg\min_s E(s).
$$

原始Sampling模式用于观察多次物理演化的候选分布，但在用于Boltzmann Machine前，需要验证其有效温度和统计准确性。

外层扰动方案把目标改写为很多个随机化的低能搜索问题：

$$
\hat s^{(r)}
=
\arg\min_s E^{(r)}(s),
$$

再混合：

$$
q(s)
=
\frac1R\sum_r
\mathbf1[\hat s^{(r)}=s].
$$

它利用了CIM擅长的低能搜索能力，同时用外部噪声控制多样性和近似温度。当前方法仍不是严格、通用的Boltzmann采样证明，但已经能显著改善原始Sampling在不规则多峰模型上的概率失真。

对应的原理与实验分析见：

- [用扰动把CIM低能搜索变成多峰分布采样](用扰动把CIM低能搜索变成多峰分布采样.md)
- [`exp19_perturb_and_map_sampling.py`](../experiments/exp19_perturb_and_map_sampling.py)
- [`exp20_fixed_target_perturbation_mixture.py`](../experiments/exp20_fixed_target_perturbation_mixture.py)
- [`exp21_factor_perturbation_comparison.py`](../experiments/exp21_factor_perturbation_comparison.py)
- [`exp22_pairwise_factor_noise_scan.py`](../experiments/exp22_pairwise_factor_noise_scan.py)

