"""数独 CRAM 的局部伪似然训练、训练后标定和 checkpoint 读写。

训练直接使用完整答案，令正确数字相对于另外八个候选具有更低局部能量；它不
直接最小化整盘总能量，也不会把 focused-Gibbs 搜索放进计算图。搜索所需的
能量门限以及温度、聚焦所需的能量统计量在训练结束后另行计算。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from .data import N_CELLS, N_VALUES, sudoku_peer_mask
from .energy import SudokuCRAM


def pseudolikelihood(model: SudokuCRAM, labels: Tensor, free: Tensor) -> Tensor:
    """计算所有自由格的平均单格条件负对数似然。

    ``labels`` 是形状为 ``(batch, 81)`` 的完整正确答案，而不是带 ``-1`` 的
    题面；``free`` 只决定哪些格子的损失计入平均。计算某格 logits 时，其他
    80 格的完整正确值仍作为条件上下文，因此这是真正的伪似然
    ``-log P(y_i | y_-i)``。
    """

    if labels.ndim != 2 or labels.shape[1] != N_CELLS:
        raise ValueError("labels must have shape (batch, 81)")
    if free.shape != labels.shape or free.dtype != torch.bool:
        raise ValueError("free must be a boolean tensor matching labels")
    if not bool(free.any()):
        raise ValueError("Pseudolikelihood requires at least one free cell")

    # conditional_logits = -ell_i(a)，形状为 (batch, 81, 9)。能量越低，
    # 对应候选的 logit 越高；模型没有自环，所以格子 i 的 logits 只依赖 y_-i。
    logits = model.conditional_logits(labels)

    # cross_entropy 约定类别维位于 dim=1，因此转成 (batch, 9, 81)。
    # reduction="none" 后得到每张棋盘、每个格子的 NLL，形状为 (batch, 81)。
    nll = F.cross_entropy(logits.transpose(1, 2), labels.long(), reduction="none")

    # 线索格仍参与条件上下文，但不贡献损失；最后按自由格总数取平均。
    return (nll * free).sum() / free.sum()


@dataclass(frozen=True)
class FitConfig:
    """论文训练配方的超参数。"""

    # full-batch 参数更新次数。
    updates: int = 32

    # 余弦调度开始时的学习率；数值较大是该伪似然配方的原始设置。
    learning_rate: float = 540.0

    # 手写 heavy-ball 梯度缓冲的动量系数，不是论文推理状态 v_i。
    momentum: float = 0.5

    # 对 W 和 B 都执行的近端 L1 阈值系数。
    l1: float = 3e-3 / 9

    # 每次更新是否为每张训练盘独立随机重命名数字 0..8。
    digit_augmentation: bool = True

    # 仅控制训练增强随机数，便于复现。
    seed: int = 0


@dataclass(frozen=True)
class FitResult:
    """训练循环观测到的逐步损失以及纯拟合循环墙钟时间。"""

    # 每项是在对应参数更新之前、当前增强批次上计算出的损失。
    losses: list[float]

    # 不包含数据加载、模型创建、统计量计算和 checkpoint 保存。
    seconds: float


@dataclass(frozen=True)
class TrainingStatistics:
    """从训练解标定、供离散搜索使用的能量尺度。"""

    # 训练完整解中的最大总能量；它是搜索的能量停止门限。搜索时另加浮点
    # 容差，触发门限后仍会独立检查数独合法性。
    energy_threshold: float

    # 训练解当前正确数字的局部代价 ell_i(y_i) 的全体均值。
    mean_own_field: float

    # W 中所有严格正标量的均值，不包含 B、零值和负值。
    mean_positive_cost: float

    # 全训练集最小的“最佳错误候选代价 - 正确候选代价”，仅作诊断。
    minimum_margin: float


def fit_pseudolikelihood(
    model: SudokuCRAM,
    labels: Tensor,
    free: Tensor,
    config: FitConfig = FitConfig(),
) -> FitResult:
    """执行 full-batch heavy-ball、余弦学习率和近端 L1 伪似然训练。"""

    # 这些检查同时防止无训练步骤、反向学习率和非法近端阈值。
    if config.updates < 1 or config.learning_rate <= 0 or config.l1 < 0:
        raise ValueError("Need positive updates/LR and nonnegative L1")
    if not 0 <= config.momentum < 1:
        raise ValueError("momentum must be in [0, 1)")
    if labels.device != model.W.device or free.device != labels.device:
        raise ValueError("model, labels, and free mask must be on the same device")

    # 在与训练张量相同的设备上创建独立生成器，使数字增强可重复。
    generator = torch.Generator(device=labels.device).manual_seed(config.seed)

    # 只优化 W/B。velocity 是 heavy-ball 的梯度历史，与推理中的 v_i 无关。
    parameters = [model.W, model.B]
    velocity = [torch.zeros_like(parameter) for parameter in parameters]
    losses: list[float] = []

    # CUDA kernel 异步执行；计时前同步，避免把此前工作算入训练时间。
    if labels.device.type == "cuda":
        torch.cuda.synchronize(labels.device)
    started = time.perf_counter()

    # 没有 DataLoader/mini-batch：每个 step 都使用全部训练棋盘。
    for step in range(config.updates):
        if config.digit_augmentation:
            # 为每张棋盘独立生成 0..8 的随机置换，保持格子位置和 free mask 不变。
            # 数字名称本来是任意的，这一增强抑制模型依赖某个数字的固定语义。

            # 第一步：为每张棋盘的 9 个数字生成随机分数。
            # 形状：(batch, 9)。分数本身不参与训练，只用于产生随机顺序。
            random_digit_scores = torch.rand(
                len(labels),
                N_VALUES,
                generator=generator,
                device=labels.device,
            )

            # 第二步：每行按随机分数排序，得到一张旧数字 -> 新数字的置换表。
            # permutation[b, old_digit] = new_digit，形状仍为 (batch, 9)。
            permutation = random_digit_scores.argsort(dim=1)

            # 第三步：gather 的 index 必须是 int64；labels 通常已经是 long，
            # 这里显式转换，让“原数字将作为置换表下标”这一语义更清楚。
            original_digits = labels.long()

            # 第四步：对每张棋盘、每个格子查置换表：
            # batch_labels[b, cell] = permutation[b, original_digits[b, cell]]。
            # 形状从输入到输出都为 (batch, 81)，格子位置与 free mask 均不改变。
            batch_labels = permutation.gather(1, original_digits)
        else:
            batch_labels = labels

        # 标准训练顺序：清梯度 -> 前向计算伪似然 -> 有限值检查 -> 反向传播。
        model.zero_grad(set_to_none=True)
        loss = pseudolikelihood(model, batch_labels, free)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"Non-finite loss at update {step}")
        loss.backward()

        # 半余弦调度：step 从 0 到 updates-1，因此最后一步接近 0、但不精确等于 0。
        learning_rate = config.learning_rate * 0.5 * (
            1 + math.cos(math.pi * step / config.updates)
        )

        # 手动更新参数，避免优化器默认值或版本差异影响论文配方复现。
        with torch.no_grad():
            for parameter, gradient_buffer in zip(parameters, velocity):
                if parameter.grad is None or not bool(torch.isfinite(parameter.grad).all()):
                    raise FloatingPointError(f"Missing/non-finite gradient at update {step}")

                # heavy-ball：u_t = momentum*u_{t-1} + grad_t；theta -= lr*u_t。
                gradient_buffer.mul_(config.momentum).add_(parameter.grad)
                parameter.add_(gradient_buffer, alpha=-learning_rate)
                if config.l1:
                    # 近端 L1 soft-threshold：sign(theta)*max(|theta|-lr*lambda, 0)。
                    # 它发生在梯度步之后，不是把 lambda*|theta| 加入 autograd loss。
                    parameter.copy_(
                        parameter.sign()
                        * (parameter.abs() - learning_rate * config.l1).clamp_min(0)
                    )

        # 记录的是本次更新前刚计算的 loss；不会在更新后再次前向重算。
        losses.append(float(loss.detach()))

    # 同步最后一批 CUDA 工作，使 seconds 反映完整训练循环的真实墙钟。
    if labels.device.type == "cuda":
        torch.cuda.synchronize(labels.device)
    return FitResult(losses, time.perf_counter() - started)


@torch.no_grad()
def fit_statistics(model: SudokuCRAM, labels: Tensor) -> TrainingStatistics:
    """在原始完整训练解上计算搜索门限及温度、聚焦所需的能量统计量。"""

    if labels.ndim != 2 or len(labels) == 0:
        raise ValueError("Need nonempty labels with shape (batch, 81)")

    # fields[b,i,a]=ell_i(a)。统计阶段不需要梯度，也不使用训练时的 free mask。
    fields = model.fields(model.one_hot(labels))

    # gather 取出每格正确数字当前的局部代价 ell_i(y_i)。
    own = fields.gather(-1, labels[..., None]).squeeze(-1)

    # 把正确候选临时置为 +inf，再从另外八个候选中找代价最低者。
    alternatives = fields.scatter(-1, labels[..., None], torch.inf).amin(-1)

    # hbar 只按 W 中严格为正的标量定义；它给温度和聚焦阈值提供能量单位。
    positive = model.W[model.W > 0]
    if positive.numel() == 0:
        raise ValueError("Model has no positive pair cost, so hbar is undefined")
    return TrainingStatistics(
        # 低能量更好；最大训练解能量是覆盖全部训练解的最宽松停止门限。
        energy_threshold=float(model.board_energy(labels).max()),
        mean_own_field=float(own.mean()),
        mean_positive_cost=float(positive.mean()),
        # 正 margin 表示即使最有竞争力的错误数字也比正确数字更贵。
        minimum_margin=float((alternatives - own).min()),
    )


@torch.no_grad()
def rule_diagnostics(model: SudokuCRAM) -> dict[str, int | float]:
    """比较模型学出的“同数字惩罚边”和真实数独 peer 几何。

    行、列、宫几何只在这里作为训练后评估器使用，从未进入损失或搜索。
    """

    # 对每张 9×9 表取对角线均值：正值意味着两格取相同数字总体受到惩罚。
    score = model.W.diagonal(dim1=1, dim2=2).mean(1).detach().cpu()
    predicted = score > 0

    # 此处才显式调用已知 peer 几何；此前训练只从完整答案数据中学习结构。
    geometry = torch.from_numpy(sudoku_peer_mask())
    left, right = model.pairs.cpu()
    expected = geometry[left, right]
    return {
        "true_positive_pairs": int((predicted & expected).sum()),
        "false_positive_pairs": int((predicted & ~expected).sum()),
        "false_negative_pairs": int((~predicted & expected).sum()),
        "expected_peer_pairs": int(expected.sum()),
        "nonzero_parameters": sum(int(torch.count_nonzero(p)) for p in model.parameters()),
        "mean_peer_diagonal_cost": float(score[expected].mean()),
        "mean_nonpeer_diagonal_cost": float(score[~expected].mean()),
    }


def save_checkpoint(
    path: str | Path,
    model: SudokuCRAM,
    fit_config: FitConfig,
    fit_result: FitResult,
    statistics: TrainingStatistics,
    metadata: dict[str, Any] | None = None,
) -> None:
    """原子保存推理所需参数、训练配方、结果、标定统计与元数据。

    checkpoint 不包含 heavy-ball velocity 或随机数生成器状态，因此用于推理和
    复现实验记录，而不是从任意 step 精确恢复训练。
    """

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    # 先写同目录临时文件，再原子替换目标，避免中断留下半个 checkpoint。
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(
        {
            # detach 并搬到 CPU，使保存内容脱离训练图且可在无 GPU 环境加载。
            "W": model.W.detach().cpu(),
            "B": model.B.detach().cpu(),
            "fit_config": asdict(fit_config),
            "fit_result": asdict(fit_result),
            "statistics": asdict(statistics),
            "metadata": metadata or {},
        },
        temporary,
    )
    os.replace(temporary, destination)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[SudokuCRAM, TrainingStatistics | None, dict[str, Any]]:
    """安全加载 W/B，重建模型，并在存在时恢复训练后标定统计。"""

    # weights_only=True 限制反序列化对象类型；map_location 决定恢复设备。
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    if not isinstance(payload, dict) or "W" not in payload or "B" not in payload:
        raise ValueError("Checkpoint must be a mapping containing W and B")

    # pairs 是由 81 个格子确定的固定 buffer，构造模型即可重建，无须单独保存。
    model = SudokuCRAM().to(device)
    with torch.no_grad():
        model.W.copy_(payload["W"])
        model.B.copy_(payload["B"])

    # 兼容只含 W/B 的上游 checkpoint；此时调用方可用训练集重新拟合 statistics。
    raw_statistics = payload.get("statistics")
    statistics = TrainingStatistics(**raw_statistics) if raw_statistics is not None else None
    return model, statistics, payload

