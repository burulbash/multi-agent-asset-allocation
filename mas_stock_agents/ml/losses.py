from __future__ import annotations

import torch
import torch.nn.functional as F


def regression_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.smooth_l1_loss(pred, target, beta=0.01)


def direction_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, target)


def ranking_loss(scores: torch.Tensor, target_rank: torch.Tensor) -> torch.Tensor:
    return F.smooth_l1_loss(torch.sigmoid(scores), target_rank, beta=0.05)


def _mask_scores(scores: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return scores
    return scores.masked_fill(~mask.bool(), -1e9)


def pairwise_rank_loss(scores: torch.Tensor, returns: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    if scores.ndim == 1:
        scores = scores.unsqueeze(0)
        returns = returns.unsqueeze(0)
        mask = mask.unsqueeze(0) if mask is not None and mask.ndim == 1 else mask
    losses = []
    for s, r, m in zip(scores, returns, mask if mask is not None else [None] * scores.shape[0], strict=False):
        valid = torch.isfinite(r)
        if m is not None:
            valid = valid & m.bool()
        s = s[valid]
        r = r[valid]
        if s.numel() < 2:
            continue
        diff_score = s[:, None] - s[None, :]
        diff_return = r[:, None] - r[None, :]
        target = torch.sign(diff_return)
        pair_mask = target != 0
        if not pair_mask.any():
            continue
        loss = F.softplus(-target[pair_mask] * diff_score[pair_mask]).mean()
        losses.append(loss)
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def topk_pairwise_rank_loss(scores: torch.Tensor, returns: torch.Tensor, mask: torch.Tensor | None = None, k: int = 4) -> torch.Tensor:
    if scores.ndim == 1:
        scores = scores.unsqueeze(0)
        returns = returns.unsqueeze(0)
        mask = mask.unsqueeze(0) if mask is not None and mask.ndim == 1 else mask
    losses = []
    for s, r, m in zip(scores, returns, mask if mask is not None else [None] * scores.shape[0], strict=False):
        valid = torch.isfinite(r)
        if m is not None:
            valid = valid & m.bool()
        s = s[valid]
        r = r[valid]
        if s.numel() < 2:
            continue
        top_n = max(1, min(int(k), int(r.numel())))
        target_rank = torch.argsort(torch.argsort(r, descending=True))
        important = target_rank < top_n
        pair_mask = important[:, None] ^ important[None, :]
        if not pair_mask.any():
            continue
        diff_score = s[:, None] - s[None, :]
        diff_return = r[:, None] - r[None, :]
        target = torch.sign(diff_return)
        pair_mask = pair_mask & (target != 0)
        if pair_mask.any():
            losses.append(F.softplus(-target[pair_mask] * diff_score[pair_mask]).mean())
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def listwise_rank_loss(
    scores: torch.Tensor, returns: torch.Tensor, mask: torch.Tensor | None = None, temperature: float = 0.05
) -> torch.Tensor:
    if scores.ndim == 1:
        scores = scores.unsqueeze(0)
        returns = returns.unsqueeze(0)
        mask = mask.unsqueeze(0) if mask is not None and mask.ndim == 1 else mask
    losses = []
    temp = max(float(temperature), 1e-4)
    for s, r, m in zip(scores, returns, mask if mask is not None else [None] * scores.shape[0], strict=False):
        valid = torch.isfinite(r)
        if m is not None:
            valid = valid & m.bool()
        s = s[valid]
        r = r[valid]
        if s.numel() < 2:
            continue
        target_prob = torch.softmax(r / temp, dim=0)
        losses.append(-(target_prob * F.log_softmax(s, dim=0)).sum())
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def portfolio_rank_loss(
    scores: torch.Tensor,
    returns: torch.Tensor,
    mask: torch.Tensor | None = None,
    temperature: float = 0.35,
    concentration_penalty: float = 0.02,
    downside_penalty: float = 0.25,
) -> torch.Tensor:
    if scores.ndim == 1:
        scores = scores.unsqueeze(0)
        returns = returns.unsqueeze(0)
        mask = mask.unsqueeze(0) if mask is not None and mask.ndim == 1 else mask
    losses = []
    temp = max(float(temperature), 1e-4)
    for s, r, m in zip(scores, returns, mask if mask is not None else [None] * scores.shape[0], strict=False):
        valid = torch.isfinite(r)
        if m is not None:
            valid = valid & m.bool()
        s = s[valid]
        r = r[valid]
        if s.numel() < 2:
            continue
        weights = torch.softmax(s / temp, dim=0)
        port_return = torch.sum(weights * r)
        concentration = torch.sum(weights.square())
        downside = torch.relu(-port_return)
        losses.append(-port_return + float(concentration_penalty) * concentration + float(downside_penalty) * downside)
    if not losses:
        return scores.sum() * 0.0
    return torch.stack(losses).mean()


def masked_huber_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None, beta: float = 0.01) -> torch.Tensor:
    valid = torch.isfinite(target)
    if mask is not None:
        valid = valid & mask.bool()
    if not valid.any():
        return pred.sum() * 0.0
    return F.smooth_l1_loss(pred[valid], target[valid], beta=beta)


def masked_direction_loss(logits: torch.Tensor, returns: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    valid = torch.isfinite(returns)
    if mask is not None:
        valid = valid & mask.bool()
    if not valid.any():
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(logits[valid], (returns[valid] > 0.0).float())


def rank_correlation_loss(scores: torch.Tensor, returns: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    valid = torch.isfinite(returns)
    if mask is not None:
        valid = valid & mask.bool()
    if not valid.any():
        return scores.sum() * 0.0
    s = scores[valid]
    r = returns[valid]
    if s.numel() < 3:
        return scores.sum() * 0.0
    s = (s - s.mean()) / (s.std(unbiased=False) + 1e-6)
    r = (r - r.mean()) / (r.std(unbiased=False) + 1e-6)
    return -(s * r).mean()


def committee_loss(
    logits: torch.Tensor,
    target_u: torch.Tensor,
    target_best: torch.Tensor,
    alpha: float = 0.7,
    target_temperature: float = 0.35,
) -> torch.Tensor:
    ce = F.cross_entropy(logits, target_best)
    target_prob = torch.softmax(target_u / target_temperature, dim=1)
    kl = F.kl_div(F.log_softmax(logits, dim=1), target_prob, reduction="batchmean")
    return alpha * ce + (1.0 - alpha) * kl
