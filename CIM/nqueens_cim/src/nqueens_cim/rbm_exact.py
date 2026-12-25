"""小棋盘的精确可见分布和联合基态检查，分块枚举，解析消去隐藏位。"""

from __future__ import annotations

import math

import torch

from .rbm import decode, free_energy, joint_minimum, positives


@torch.no_grad()
def hidden_bounds(w, c):
    """对每个隐藏位精确求 C + vW 的上下界，判断最优隐藏状态是否随 v 改变。"""
    lower = c + w.clamp_max(0).sum(0)
    upper = c + w.clamp_min(0).sum(0)
    return dict(
        min_field=lower.min().item(),
        max_field=upper.max().item(),
        always_off_at_minimum=int((lower > 0).sum()),
        always_on_at_minimum=int((upper < 0).sum()),
        sign_changing=int(((lower < 0) & (upper > 0)).sum()),
    )


@torch.no_grad()
def audit(model, n=8, chunk_size=65536):
    width = n * (n - 1).bit_length()
    if not 4 <= n <= 8 or chunk_size <= 0:
        raise ValueError("exact audit supports 4..8 and a positive chunk size")
    w, b, c = model(n)
    legal = positives(n, model.encoding)
    shifts = torch.arange(width)
    legal_ids = (legal.long() << shifts).sum(1)
    legal_f = free_energy(legal, w, b, c)
    legal_e = joint_minimum(legal, w, b, c)
    total = 1 << width
    log_z = torch.tensor(-torch.inf, dtype=torch.double)
    min_bad = math.inf
    best_id = None
    # 用能量阈值计算完整合法集的排名。遇到边界并列时同时报告严格和含并列数量。
    top_scores = torch.empty(0, dtype=torch.double)
    for start in range(0, total, chunk_size):
        stop = min(start + chunk_size, total)
        ids = torch.arange(start, stop)
        v = ((ids[:, None] >> shifts) & 1).double()
        fields = v @ w + c
        base = v @ b
        neg_f = torch.nn.functional.softplus(-fields, threshold=64).sum(1) - base
        log_z = torch.logaddexp(log_z, torch.logsumexp(neg_f, 0))
        e = base + fields.clamp_max(0).sum(1)
        top_scores = torch.topk(
            torch.cat((top_scores, e)), min(len(legal), len(top_scores) + len(e)), largest=False
        ).values
        inside = legal_ids[(legal_ids >= start) & (legal_ids < stop)]
        e[inside - start] = torch.inf
        val, ix = e.min(0)
        if val.item() < min_bad:
            min_bad = val.item()
            best_id = start + ix.item()
    if not math.isfinite(min_bad) or not torch.isfinite(log_z):
        raise FloatingPointError("invalid enumeration result")
    min_good = legal_e.min().item()
    tol = 1e-8
    legal_log_prob = -legal_f - log_z
    threshold = top_scores.max()
    bad_bits = ((best_id >> shifts) & 1).numpy()
    return dict(
        n=n,
        variant=model.variant,
        encoding=model.encoding,
        visible=width,
        hidden=len(c),
        hidden_field_bounds=hidden_bounds(w, c),
        total_visible_states=total,
        legal_count=len(legal),
        log_partition=log_z.item(),
        exact_nll=float(-legal_log_prob.mean()),
        uniform_nll=width * math.log(2),
        legal_probability_mass=float(legal_log_prob.exp().sum()),
        legal_conditional_entropy=float(torch.distributions.Categorical(logits=-legal_f).entropy()),
        legal_min_energy=min_good,
        legal_max_energy=legal_e.max().item(),
        illegal_min_energy=min_bad,
        illegal_example=decode(bad_bits, n, model.encoding).tolist(),
        ground_gap=min_bad - min_good,
        separation_gap=min_bad - legal_e.max().item(),
        only_legal_ground_states=bool(min_bad - min_good > tol),
        legal_at_global_minimum=int((legal_e <= min(min_bad, min_good) + tol).sum()),
        top_k_energy=float(threshold),
        legal_strictly_below_kth=int((legal_e < threshold - tol).sum()),
        legal_at_or_below_kth=int((legal_e <= threshold + tol).sum()),
    )
