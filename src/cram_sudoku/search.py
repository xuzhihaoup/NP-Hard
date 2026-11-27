"""离散两两能量上的可读版增量 focused-Gibbs 搜索。

训练阶段得到的 ``SudokuCRAM`` 保存 PyTorch 参数 ``W/B``；本模块先把它们
编译成适合 CPU 搜索的 NumPy 查表结构，然后维护四类动态量：具体棋盘、每格
九个候选的局部代价、整盘总能量和历史最低能量。推理不显式保存连续状态
``v``，而是每次选择一个自由格，按 ``softmax(-局部代价 / 温度)`` 采样新值。
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .counting import CountFit
from .data import N_CELLS, N_VALUES, is_consistent_partial, is_valid_solution
from .energy import SudokuCRAM
from .training import TrainingStatistics


@dataclass
class DiscreteEnergy:
    """能量模型的 CPU 离散搜索视图。

    对具体棋盘 ``y`` 计算

    ``E(y) = sum_e tables[e, y_left, y_right] + sum_i unary[i, y_i]``。

    ``pairs`` 的形状为 ``(E, 2)``；``tables`` 为 ``(E, 9, 9)``；``unary``
    为 ``(81, 9)``。训练统计量不参与能量定义，只用于聚焦、温度缩放和停止。
    """

    pairs: np.ndarray
    tables: np.ndarray
    unary: np.ndarray
    energy_threshold: float
    mean_own_field: float
    mean_positive_cost: float
    _incident: list[list[tuple[int, int, bool]]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """规范化数组并构建“格子 -> 入射边”的反向索引。"""

        # 搜索统一在 CPU/NumPy 上使用固定精度：索引用 int64，能量用 float64。
        self.pairs = np.asarray(self.pairs, dtype=np.int64)
        self.tables = np.asarray(self.tables, dtype=np.float64)
        self.unary = np.asarray(self.unary, dtype=np.float64)

        # 尽早验证结构，避免在长时间搜索中才因错误形状或 NaN 失败。
        if self.pairs.ndim != 2 or self.pairs.shape[1] != 2:
            raise ValueError("pairs must have shape (edges, 2)")
        if self.tables.shape != (len(self.pairs), N_VALUES, N_VALUES):
            raise ValueError("tables must have shape (edges, 9, 9)")
        if self.unary.shape != (N_CELLS, N_VALUES):
            raise ValueError("unary must have shape (81, 9)")
        if not np.isfinite(self.tables).all() or not np.isfinite(self.unary).all():
            raise ValueError("Energy contains non-finite values")
        if not np.isfinite(self.mean_positive_cost) or self.mean_positive_cost <= 0:
            raise ValueError("mean_positive_cost must be finite and positive")

        # _incident[cell] 中每项为 (edge, peer, cell_is_left)：
        # edge 是能量表编号，peer 是边的另一端，最后一个布尔值说明当前 cell
        # 在 tables[edge] 中对应行（左端）还是列（右端）。这个索引使单格变化后
        # 只需更新相关 peer 的 field，而不必遍历全部 E 条边。
        incident: list[list[tuple[int, int, bool]]] = [[] for _ in range(N_CELLS)]
        for edge, (left, right) in enumerate(self.pairs):
            if not 0 <= left < right < N_CELLS:
                raise ValueError("Each pair must satisfy 0 <= left < right < 81")
            incident[int(left)].append((edge, int(right), True))
            incident[int(right)].append((edge, int(left), False))
        self._incident = incident

    @classmethod
    def from_model(
        cls,
        model: SudokuCRAM,
        statistics: TrainingStatistics,
        *,
        prune_exact_zeros: bool = True,
    ) -> "DiscreteEnergy":
        """把训练后的 PyTorch 模型编译成 NumPy 搜索结构。

        L1 近端更新会把许多整张 9×9 表精确压成零；删掉这些零边不会改变
        能量，却能减少初始化和每步增量更新的工作量。
        """

        # detach：搜索不进入训练计算图；cpu/numpy：交给可读版 CPU 搜索器。
        weights = model.W.detach().cpu().numpy()
        pairs = model.pairs.T.detach().cpu().numpy()
        if prune_exact_zeros:
            # 只有 9×9 表中至少一个元素非零的格子对才需要保留。
            keep = np.any(weights != 0, axis=(1, 2))
            pairs, weights = pairs[keep], weights[keep]
        return cls(
            pairs=pairs,
            tables=weights,
            unary=model.B.detach().cpu().numpy(),
            energy_threshold=statistics.energy_threshold,
            mean_own_field=statistics.mean_own_field,
            mean_positive_cost=statistics.mean_positive_cost,
        )

    @classmethod
    def from_count_fit(cls, fit: CountFit) -> "DiscreteEnergy":
        """为计数基线构造“相同数字代价为 1”的冲突计数能量。"""

        # 单位矩阵意味着该 pair 两端取相同数字时贡献 1，否则贡献 0。
        tables = np.broadcast_to(np.eye(N_VALUES), (len(fit.pairs), N_VALUES, N_VALUES)).copy()
        return cls(
            pairs=fit.pairs,
            tables=tables,
            unary=np.zeros((N_CELLS, N_VALUES)),
            energy_threshold=0.0,
            mean_own_field=0.0,
            mean_positive_cost=1.0,
        )

    def evaluate(self, board: np.ndarray) -> float:
        """从头计算一张完整离散棋盘的总能量。"""

        state = np.asarray(board, dtype=np.int64).reshape(-1)
        if state.shape != (N_CELLS,) or np.any((state < 0) | (state >= N_VALUES)):
            raise ValueError("board must contain 81 digits in 0..8")
        if len(self.pairs):
            # 对每条边 e=(i,j)，高级索引直接取 tables[e, y_i, y_j]，再对边求和。
            edge = np.arange(len(self.pairs))
            pair_energy = self.tables[edge, state[self.pairs[:, 0]], state[self.pairs[:, 1]]].sum()
        else:
            pair_energy = 0.0

        # unary[i, y_i] 是格子 i 当前具体数字的一元能量。
        return float(pair_energy + self.unary[np.arange(N_CELLS), state].sum())

    def fields(self, board: np.ndarray) -> np.ndarray:
        """从头计算 ``ell_i(a)``，返回形状为 ``(81, 9)`` 的局部代价场。

        ``result[i, a]`` 表示保持其他 80 格不变、让格子 i 尝试候选 a 时，
        所有含 i 的两两项加上一元项所产生的代价。
        """

        state = np.asarray(board, dtype=np.int64).reshape(-1)

        # 先放入 B_i(a)，再逐边累加 W_ij(a, y_j) 或其转置方向。
        result = self.unary.copy()
        for edge, (left, right) in enumerate(self.pairs):
            # 固定右端当前值 y_right：取能量表对应列，贡献给左端九个候选。
            result[left] += self.tables[edge, :, state[right]]

            # 固定左端当前值 y_left：取能量表对应行，贡献给右端九个候选。
            result[right] += self.tables[edge, state[left], :]
        return result

    def apply_move(
        self,
        board: np.ndarray,
        fields: np.ndarray,
        energy: float,
        cell: int,
        new_value: int,
    ) -> float:
        """原地执行一次单格 move，并增量维护 field，返回更新后的总能量。

        ``board`` 和 ``fields`` 会被原地修改。由于模型没有自相互作用，格子
        ``cell`` 自己的 field 只由其他格子决定；改变它的值只会改变各 peer
        的 field。
        """

        old_value = int(board[cell])
        if new_value == old_value:
            # 采样可能抽回原值，此时棋盘、field 和能量都无须变化。
            return energy

        # 精确能量差：E(y_i <- new)-E(y)=ell_i(new)-ell_i(old)。
        updated_energy = energy + float(fields[cell, new_value] - fields[cell, old_value])
        board[cell] = new_value

        # 只访问与 cell 相连的保留边，把旧数字的贡献替换成新数字的贡献。
        for edge, peer, cell_is_left in self._incident[cell]:
            if cell_is_left:
                # cell 是 W 的行端、peer 是列端：peer 的九候选代价取 W 的行差。
                fields[peer] += self.tables[edge, new_value, :] - self.tables[edge, old_value, :]
            else:
                # cell 是 W 的列端、peer 是行端：peer 的九候选代价取 W 的列差。
                fields[peer] += self.tables[edge, :, new_value] - self.tables[edge, :, old_value]
        return updated_energy


@dataclass(frozen=True)
class SearchConfig:
    """focused-Gibbs 的搜索预算、退火、聚焦与数值刷新配置。"""

    # 相互独立的随机初盘数量；任一链达到能量门限即可返回。
    chains: int = 4

    # 外层迭代上限；正常情况下每条链每轮获得一次单格采样机会。
    max_moves: int = 50_000

    # 温度相对于 mean_positive_cost 的周期起点和终点。
    high_temperature_scale: float = 0.40
    low_temperature_scale: float = 0.31

    # 聚焦阈值为 mean_own_field + focus_scale * mean_positive_cost。
    focus_scale: float = 0.45

    # 一个几何退火周期的采样轮数；周期结束时自由格重新随机初始化。
    # 默认 max_moves 小于该周期，所以默认可读版运行不会触发重启。
    temperature_period: int = 524_288

    # 判断 E <= energy_threshold 时允许的浮点余量。
    energy_tolerance: float = 1e-3

    # 每条链累计这么多采样尝试后，从当前棋盘精确重算 field 和能量。
    exact_refresh: int = 4_096

    # 用于派生各条独立随机链的根种子。
    seed: int = 0


@dataclass(frozen=True)
class SearchResult:
    """一次搜索返回的棋盘、停止状态和逐链诊断信息。"""

    # 达到门限时返回首条通过的链；预算耗尽时返回历史最低能量棋盘。
    board: np.ndarray
    energy: float

    # stopped 只表示通过能量门限；valid 是独立的数独规则与线索检查。
    stopped: bool
    valid: bool

    # wrong_stop=True 表示能量认证通过，但独立合法性检查失败。
    wrong_stop: bool
    selected_chain: int

    # 每条链的采样尝试次数（包括抽回原值），以及搜索历史中的最低能量。
    moves_per_chain: list[int]
    best_energies: list[float]


def _sample_from_costs(costs: np.ndarray, temperature: float, rng: np.random.Generator) -> int:
    """按 ``q(a) ∝ exp(-cost(a)/T)`` 执行一次九分类 heat-bath 采样。"""

    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError("temperature must be finite and positive")

    # 能量越低，logit 越高；减去最大值只为防止 exp 溢出，不改变 softmax。
    logits = -costs / temperature
    logits -= logits.max()
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum()

    # 这里是随机采样而不是 argmin；有限温度允许暂时走向较高能量以逃离局部谷底。
    return int(rng.choice(N_VALUES, p=probabilities))


def focused_gibbs(
    energy_model: DiscreteEnergy,
    puzzle: np.ndarray,
    config: SearchConfig = SearchConfig(),
    trace_callback: Callable[[int, np.ndarray, np.ndarray], None] | None = None,
) -> SearchResult:
    """运行多条独立 focused-Gibbs 链，每轮返回当前通过链中编号最小的一条。

    ``puzzle`` 用 ``-1`` 表示空格、``0..8`` 表示题面数字。搜索状态始终是填满
    具体数字的离散棋盘；题面格被硬钳制，只有自由格参与随机初始化和更新。
    """

    # 统一展平题面并验证线索本身没有行、列、宫冲突。
    given = np.asarray(puzzle, dtype=np.int64).reshape(-1)
    if given.shape != (N_CELLS,) or not is_consistent_partial(given):
        raise ValueError("puzzle must be a consistent 81-cell board with -1 blanks")
    if config.chains < 1 or config.max_moves < 0 or config.temperature_period < 1:
        raise ValueError("Invalid chain count, move budget, or temperature period")
    if config.exact_refresh < 0 or config.energy_tolerance < 0:
        raise ValueError("Invalid refresh interval or tolerance")

    # free=True 表示可更新空格；~free 是全程保持不变的题面线索。
    free = given < 0

    # SeedSequence.spawn 为每条链派生独立而可复现的随机数流。
    seeds = np.random.SeedSequence(config.seed).spawn(config.chains)
    generators = [np.random.default_rng(seed) for seed in seeds]

    # 先把 81 格全部随机填为 0..8，再用题面覆盖线索格，得到完整初盘。
    boards = np.stack([rng.integers(0, N_VALUES, N_CELLS, dtype=np.int64) for rng in generators])
    boards[:, ~free] = given[~free]

    # 初始化时从完整棋盘精确计算每条链的 (81,9) field 和标量总能量。
    fields = [energy_model.fields(board) for board in boards]
    energies = np.asarray([energy_model.evaluate(board) for board in boards], dtype=np.float64)

    # 即使最终没有链通过门限，也保留整个搜索历史中的最低能量棋盘。
    best_boards = boards.copy()
    best_energies = energies.copy()
    moves = np.zeros(config.chains, dtype=np.int64)
    if trace_callback is not None:
        # 传副本，防止回调保存的历史帧被后续原地更新覆盖。
        trace_callback(0, boards.copy(), energies.copy())

    for step in range(config.max_moves + 1):
        # “通过门限”与“数独合法”是两件事：先按训练能量门限停止，再独立验证。
        passed = np.flatnonzero(energies <= energy_model.energy_threshold + config.energy_tolerance)
        if len(passed):
            # 多条链同时通过时，按数组顺序返回第一条。
            chain = int(passed[0])
            board = boards[chain].copy()
            valid = is_valid_solution(board, given)
            return SearchResult(
                board=board,
                energy=float(energies[chain]),
                stopped=True,
                valid=valid,
                wrong_stop=not valid,
                selected_chain=chain,
                moves_per_chain=moves.tolist(),
                best_energies=best_energies.tolist(),
            )

        # 最后一次循环只负责检查门限，不再执行超出预算的新 move。
        if step == config.max_moves:
            break

        # 一个完整温度周期结束后，只重随机化自由格；题面线索保持钳制。
        # 历史 best 不清空，因此重启不会丢失之前找到的低能量状态。
        if step and step % config.temperature_period == 0:
            for chain, rng in enumerate(generators):
                boards[chain, free] = rng.integers(0, N_VALUES, int(free.sum()))
                fields[chain] = energy_model.fields(boards[chain])
                energies[chain] = energy_model.evaluate(boards[chain])
                if energies[chain] < best_energies[chain]:
                    best_energies[chain] = energies[chain]
                    best_boards[chain] = boards[chain]

        # 周期内的 phase 从 0 增至接近 1；温度按几何曲线从 high 降到 low。
        phase = (step % config.temperature_period) / config.temperature_period
        relative_temperature = config.high_temperature_scale * (
            config.low_temperature_scale / config.high_temperature_scale
        ) ** phase

        # mean_positive_cost 把无量纲比例恢复到当前 checkpoint 的实际能量尺度。
        temperature = energy_model.mean_positive_cost * relative_temperature
        focus_threshold = energy_model.mean_own_field + config.focus_scale * energy_model.mean_positive_cost

        for chain, rng in enumerate(generators):
            # own[i]=ell_i(y_i)：格子 i 当前所填数字的局部代价。
            own = fields[chain][np.arange(N_CELLS), boards[chain]]

            # 只把“自由且当前代价高于阈值”的格子列为优先修正对象。
            focused = free & (own > focus_threshold)

            # 若没有异常格，退化为从全部自由格选择，避免搜索完全停滞。
            pool = np.flatnonzero(focused if focused.any() else free)
            if not len(pool):
                # 题面没有空格时不会执行 move，只等待门限检查或预算结束。
                continue

            # 先均匀选择一个待更新格，再按该格九个候选的 heat-bath 分布采样。
            cell = int(rng.choice(pool))
            new_value = _sample_from_costs(fields[chain][cell], temperature, rng)

            # apply_move 原地修改棋盘与缓存 field，并用精确局部差更新总能量。
            energies[chain] = energy_model.apply_move(
                boards[chain], fields[chain], float(energies[chain]), cell, new_value
            )
            # 即使采样抽回原值，也算一次 Gibbs 尝试，并参与刷新周期计数。
            moves[chain] += 1

            # 长时间增量加减会积累舍入误差；定期从当前整盘精确刷新缓存。
            if config.exact_refresh and moves[chain] % config.exact_refresh == 0:
                fields[chain] = energy_model.fields(boards[chain])
                energies[chain] = energy_model.evaluate(boards[chain])

            # 保存每条链迄今最优的状态，供预算耗尽时兜底返回。
            if energies[chain] < best_energies[chain]:
                best_energies[chain] = energies[chain]
                best_boards[chain] = boards[chain]

        if trace_callback is not None:
            trace_callback(step + 1, boards.copy(), energies.copy())

    # 没有任何链通过能量门限：从各链历史最优中选全局最低能量棋盘。
    selected = int(best_energies.argmin())
    board = best_boards[selected].copy()
    valid = is_valid_solution(board, given)
    return SearchResult(
        board=board,
        energy=float(best_energies[selected]),
        stopped=False,
        valid=valid,
        # 未宣称通过门限，因此即使棋盘无效也不计为“错误停止”。
        wrong_stop=False,
        selected_chain=selected,
        moves_per_chain=moves.tolist(),
        best_energies=best_energies.tolist(),
    )

