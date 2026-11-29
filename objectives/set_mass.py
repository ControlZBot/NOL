"""Aggregate negative-set mass objective.

The dense form accepts a boolean class-membership mask. The natural-language
NOL-100 adapter constructs singleton sets from its current byte-corruption
dataset. The procedural sparse adapter supports multiple explicitly forbidden
IDs per context and validates them in its separate dataset pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class NegativeSetStats:
    loss: torch.Tensor
    negative_mass: torch.Tensor
    max_negative_mass: torch.Tensor
    active_fraction: torch.Tensor
    valid_positions: torch.Tensor


def negative_set_mass_loss(
    logits: torch.Tensor,
    negative_class_mask: torch.Tensor,
    *,
    mass_budget: float = 0.01,
    reduction: str = "mean",
) -> NegativeSetStats:
    """Penalize total probability assigned to marked negative classes only."""
    if logits.shape != negative_class_mask.shape:
        raise ValueError("logits and negative_class_mask must have identical shapes")
    if negative_class_mask.dtype != torch.bool:
        raise TypeError("negative_class_mask must have dtype torch.bool")
    if not math.isfinite(float(mass_budget)) or not 0.0 < float(mass_budget) < 1.0:
        raise ValueError("mass_budget must be finite and strictly between 0 and 1")
    if reduction not in {"mean", "sum", "none"}:
        raise ValueError("reduction must be 'mean', 'sum', or 'none'")

    log_probs = F.log_softmax(logits.float(), dim=-1)
    has_negative = negative_class_mask.any(dim=-1)
    selected = log_probs.masked_fill(~negative_class_mask, -torch.inf)
    # Avoid logsumexp([-inf, ...]) for empty rows; those rows are excluded.
    safe_selected = torch.where(has_negative.unsqueeze(-1), selected, torch.zeros_like(selected))
    log_mass = torch.logsumexp(safe_selected, dim=-1)
    per_position = F.relu(log_mass - math.log(float(mass_budget)))
    per_position = torch.where(has_negative, per_position, torch.zeros_like(per_position))
    valid = per_position[has_negative]

    if valid.numel() == 0:
        # Keep the documented unreduced shape even when the batch has no
        # constrained positions; scalar reductions remain differentiable zeros.
        loss = per_position if reduction == "none" else logits.sum() * 0.0
        mass = torch.zeros((), device=logits.device)
        max_mass = torch.zeros((), device=logits.device)
        active = torch.zeros((), device=logits.device)
    else:
        if reduction == "mean":
            loss = valid.mean()
        elif reduction == "sum":
            loss = valid.sum()
        else:
            loss = per_position
        masses = log_mass[has_negative].exp()
        mass = masses.mean()
        max_mass = masses.max()
        active = (valid > 0).float().mean()
    return NegativeSetStats(loss, mass, max_mass, active, has_negative.sum())


def indexed_negative_set_mass_loss(
    logits: torch.Tensor,
    negative_targets: torch.Tensor,
    negative_positions: torch.Tensor,
    *,
    mass_budget: float = 0.5 / 256,
) -> NegativeSetStats:
    """Adapter for singleton negative IDs; default matches the 256-byte margin."""
    if logits.shape[:-1] != negative_targets.shape or negative_targets.shape != negative_positions.shape:
        raise ValueError("logits, targets, and negative_positions have incompatible shapes")
    if negative_positions.dtype != torch.bool:
        raise TypeError("negative_positions must have dtype torch.bool")
    targets = negative_targets.to(device=logits.device, dtype=torch.long)
    positions = negative_positions.to(device=logits.device)
    if positions.any():
        selected_targets = targets[positions]
        if bool(((selected_targets < 0) | (selected_targets >= logits.shape[-1])).any()):
            raise ValueError("a marked negative target is outside the output vocabulary")
    class_mask = torch.zeros_like(logits, dtype=torch.bool)
    if positions.any():
        class_mask[positions] = F.one_hot(targets[positions], num_classes=logits.shape[-1]).bool()
    return negative_set_mass_loss(logits, class_mask, mass_budget=mass_budget)



def sparse_negative_set_mass_loss(
    logits: torch.Tensor,
    negative_class_ids: torch.Tensor,
    negative_id_mask: torch.Tensor,
    *,
    mass_budget: float = 0.01,
) -> NegativeSetStats:
    """Sparse multi-negative adapter for [B,T,K] forbidden byte IDs.

    Only explicitly listed IDs contribute. Padding IDs are ignored by the
    boolean mask and are never interpreted as positive or negative labels.
    """
    if negative_class_ids.shape != negative_id_mask.shape:
        raise ValueError("negative_class_ids and negative_id_mask must match")
    if negative_class_ids.ndim != logits.ndim:
        raise ValueError("sparse IDs must have shape [batch, time, negatives]")
    if negative_class_ids.shape[:-1] != logits.shape[:-1]:
        raise ValueError("sparse IDs must align with logits batch/time dimensions")
    if negative_id_mask.dtype != torch.bool:
        raise TypeError("negative_id_mask must be boolean")
    ids = negative_class_ids.to(device=logits.device, dtype=torch.long)
    mask = negative_id_mask.to(device=logits.device)
    if bool(mask.any()) and bool(((ids[mask] < 0) | (ids[mask] >= logits.shape[-1])).any()):
        raise ValueError("a marked negative class ID is outside the output vocabulary")
    class_mask = torch.zeros_like(logits, dtype=torch.bool)
    if bool(mask.any()):
        batch, time, width = logits.shape
        rows = torch.arange(batch, device=logits.device)[:, None, None].expand_as(ids)
        cols = torch.arange(time, device=logits.device)[None, :, None].expand_as(ids)
        class_mask[rows[mask], cols[mask], ids[mask]] = True
    return negative_set_mass_loss(logits, class_mask, mass_budget=mass_budget)

def negative_set_log_odds_loss(
    logits: torch.Tensor,
    negative_class_mask: torch.Tensor,
    *,
    mass_budget: float = 0.01,
    reduction: str = "mean",
) -> NegativeSetStats:
    """Penalize forbidden-vs-unmarked log-odds without softmax saturation.

    The zero-loss boundary is identical to negative_set_mass_loss:
    P(negative) <= mass_budget. Unlike a global-softmax mass penalty, the
    group log-odds gradient remains informative when nearly all probability
    has already collapsed onto a forbidden class.
    """
    if logits.shape != negative_class_mask.shape:
        raise ValueError("logits and negative_class_mask must have identical shapes")
    if negative_class_mask.dtype != torch.bool:
        raise TypeError("negative_class_mask must have dtype torch.bool")
    if not math.isfinite(float(mass_budget)) or not 0.0 < float(mass_budget) < 1.0:
        raise ValueError("mass_budget must be finite and strictly between 0 and 1")
    if reduction not in {"mean", "sum", "none"}:
        raise ValueError("reduction must be 'mean', 'sum', or 'none'")

    values = logits.float()
    has_negative = negative_class_mask.any(dim=-1)
    unmarked_mask = ~negative_class_mask
    has_unmarked = unmarked_mask.any(dim=-1)
    if bool((has_negative & ~has_unmarked).any()):
        raise ValueError("each constrained position must leave at least one unmarked class")

    negative_logits = values.masked_fill(~negative_class_mask, -torch.inf)
    unmarked_logits = values.masked_fill(negative_class_mask, -torch.inf)
    safe_negative = torch.where(
        has_negative.unsqueeze(-1), negative_logits, torch.zeros_like(negative_logits)
    )
    safe_unmarked = torch.where(
        has_negative.unsqueeze(-1), unmarked_logits, torch.zeros_like(unmarked_logits)
    )
    log_negative = torch.logsumexp(safe_negative, dim=-1)
    log_unmarked = torch.logsumexp(safe_unmarked, dim=-1)
    log_odds_budget = math.log(float(mass_budget) / (1.0 - float(mass_budget)))
    per_position = F.relu(log_negative - log_unmarked - log_odds_budget)
    per_position = torch.where(has_negative, per_position, torch.zeros_like(per_position))
    valid = per_position[has_negative]

    if valid.numel() == 0:
        loss = per_position if reduction == "none" else logits.sum() * 0.0
        mass = torch.zeros((), device=logits.device)
        max_mass = torch.zeros((), device=logits.device)
        active = torch.zeros((), device=logits.device)
    else:
        if reduction == "mean":
            loss = valid.mean()
        elif reduction == "sum":
            loss = valid.sum()
        else:
            loss = per_position
        log_total = torch.logsumexp(values, dim=-1)
        masses = (log_negative[has_negative] - log_total[has_negative]).exp()
        mass = masses.mean()
        max_mass = masses.max()
        active = (valid > 0).float().mean()
    return NegativeSetStats(loss, mass, max_mass, active, has_negative.sum())


def sparse_negative_set_log_odds_loss(
    logits: torch.Tensor,
    negative_class_ids: torch.Tensor,
    negative_id_mask: torch.Tensor,
    *,
    mass_budget: float = 0.01,
) -> NegativeSetStats:
    """Sparse adapter for the strict negative-set log-odds objective."""
    if negative_class_ids.shape != negative_id_mask.shape:
        raise ValueError("negative_class_ids and negative_id_mask must match")
    if negative_class_ids.ndim != logits.ndim:
        raise ValueError("sparse IDs must have shape [batch, time, negatives]")
    if negative_class_ids.shape[:-1] != logits.shape[:-1]:
        raise ValueError("sparse IDs must align with logits batch/time dimensions")
    if negative_id_mask.dtype != torch.bool:
        raise TypeError("negative_id_mask must be boolean")
    ids = negative_class_ids.to(device=logits.device, dtype=torch.long)
    mask = negative_id_mask.to(device=logits.device)
    if bool(mask.any()) and bool(((ids[mask] < 0) | (ids[mask] >= logits.shape[-1])).any()):
        raise ValueError("a marked negative class ID is outside the output vocabulary")
    class_mask = torch.zeros_like(logits, dtype=torch.bool)
    if bool(mask.any()):
        batch, time, _ = ids.shape
        rows = torch.arange(batch, device=logits.device)[:, None, None].expand_as(ids)
        cols = torch.arange(time, device=logits.device)[None, :, None].expand_as(ids)
        class_mask[rows[mask], cols[mask], ids[mask]] = True
    return negative_set_log_odds_loss(logits, class_mask, mass_budget=mass_budget)
