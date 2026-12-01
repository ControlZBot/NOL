"""Reference per-class negative hinge objective for paired experiments."""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class PerClassStats:
    loss: torch.Tensor
    negative_mass: torch.Tensor
    active_fraction: torch.Tensor
    valid_positions: torch.Tensor


def per_class_negative_hinge_loss(
    logits: torch.Tensor,
    negative_mask: torch.Tensor,
    *,
    per_class_budget: float = 0.001953125,
    reduction: str = "mean",
) -> PerClassStats:
    """Mean hinge penalty over marked classes, then over valid positions.

    This is a clearly specified comparison baseline. Empty negative sets are
    excluded. The objective uses only negative membership, never a positive
    target.
    """
    if logits.shape != negative_mask.shape:
        raise ValueError("logits and negative_mask must have identical shapes")
    if not 0.0 < per_class_budget < 1.0:
        raise ValueError("per_class_budget must be strictly between 0 and 1")
    if reduction not in {"mean", "sum", "none"}:
        raise ValueError("reduction must be 'mean', 'sum', or 'none'")
    if negative_mask.dtype != torch.bool:
        raise TypeError("negative_mask must have dtype torch.bool")

    log_probs = F.log_softmax(logits.float(), dim=-1)
    selected = negative_mask
    counts = selected.sum(dim=-1)
    valid = counts > 0
    per_class = F.relu(log_probs - math.log(per_class_budget))
    per_position_sum = (per_class * selected).sum(dim=-1)
    per_position = per_position_sum / counts.clamp_min(1)
    valid_count = valid.sum().clamp_min(1)
    if reduction == "mean":
        loss = (per_position * valid).sum() / valid_count
    elif reduction == "sum":
        loss = (per_position * valid).sum()
    else:
        loss = per_position
    probs = log_probs.exp()
    mass_per_position = (probs * selected).sum(dim=-1)
    mass = (mass_per_position * valid).sum() / valid_count
    active_per_position = (per_position_sum > 0) & valid
    active = active_per_position.float().sum() / valid_count
    return PerClassStats(loss, mass, active, valid.sum())
