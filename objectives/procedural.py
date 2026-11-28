"""Procedural objective adapters for strict negative-only experiments.

All training targets are explicitly marked forbidden IDs. No correct/positive
class is supplied to any objective. The temperature parameter rescales logits
only inside the objective; reported prediction metrics use raw model logits.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from objectives.negative import (
    masked_log_probability_margin_loss,
    masked_unlikelihood_loss,
)
from objectives.per_class_hinge import per_class_negative_hinge_loss
from objectives.set_mass import (
    sparse_negative_set_log_odds_loss,
    sparse_negative_set_mass_loss,
)


@dataclass(frozen=True)
class ProceduralObjectiveStats:
    loss: torch.Tensor
    negative_mass: torch.Tensor
    max_negative_mass: torch.Tensor
    active_fraction: torch.Tensor
    valid_positions: torch.Tensor


def _dense_negative_mask(logits, negative_class_ids, negative_id_mask):
    if negative_class_ids.shape != negative_id_mask.shape:
        raise ValueError("negative_class_ids and negative_id_mask must match")
    if negative_class_ids.ndim != logits.ndim:
        raise ValueError("sparse IDs must have shape [batch, time, negatives]")
    if negative_class_ids.shape[:-1] != logits.shape[:-1]:
        raise ValueError("sparse IDs must align with logits batch/time dimensions")
    if negative_id_mask.dtype != torch.bool:
        raise TypeError("negative_id_mask must be boolean")
    ids = negative_class_ids.to(device=logits.device, dtype=torch.long)
    selected = negative_id_mask.to(device=logits.device)
    if bool(selected.any()) and bool(
        ((ids[selected] < 0) | (ids[selected] >= logits.shape[-1])).any()
    ):
        raise ValueError("a marked negative class ID is outside the output vocabulary")
    dense = torch.zeros_like(logits, dtype=torch.bool)
    if bool(selected.any()):
        batch, time, _ = ids.shape
        rows = torch.arange(batch, device=logits.device)[:, None, None].expand_as(ids)
        cols = torch.arange(time, device=logits.device)[None, :, None].expand_as(ids)
        dense[rows[selected], cols[selected], ids[selected]] = True
    return dense


def compute_procedural_objective(
    logits: torch.Tensor,
    negative_class_ids: torch.Tensor,
    negative_id_mask: torch.Tensor,
    objective: dict,
) -> ProceduralObjectiveStats:
    """Compute one of five matched, explicitly-negative procedural objectives."""
    if logits.ndim != 3 or logits.shape[-1] != 256:
        raise ValueError("procedural objective expects [batch, time, 256] logits")
    name = str(objective.get("name", "negative_set_log_odds"))
    temperature = float(objective.get("temperature", 1.0))
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("objective temperature must be finite and positive")
    scaled_logits = logits.float() / temperature
    mass_budget = float(objective.get("mass_budget", 0.01))
    if not math.isfinite(mass_budget) or not 0.0 < mass_budget < 1.0:
        raise ValueError("mass_budget must be finite and between 0 and 1")

    if name == "negative_set_mass":
        inner = sparse_negative_set_mass_loss(
            scaled_logits, negative_class_ids, negative_id_mask,
            mass_budget=mass_budget,
        )
        loss = inner.loss
    elif name == "negative_set_log_odds":
        inner = sparse_negative_set_log_odds_loss(
            scaled_logits, negative_class_ids, negative_id_mask,
            mass_budget=mass_budget,
        )
        loss = inner.loss
    elif name in {"log_probability_margin", "unlikelihood"}:
        # The reference losses accept one negative ID per row. Expand only
        # explicitly marked IDs; no unmarked class becomes a training target.
        ids = negative_class_ids.to(device=logits.device, dtype=torch.long)
        selected = negative_id_mask.to(device=logits.device, dtype=torch.bool)
        if bool(selected.any()):
            batch, time, _ = ids.shape
            rows = torch.arange(batch, device=logits.device)[:, None, None].expand_as(ids)
            cols = torch.arange(time, device=logits.device)[None, :, None].expand_as(ids)
            selected_logits = scaled_logits[rows[selected], cols[selected], :]
            selected_ids = ids[selected]
            selected_mask = torch.ones_like(selected_ids, dtype=torch.bool)
        else:
            selected_logits = scaled_logits.new_empty((0, scaled_logits.shape[-1]))
            selected_ids = torch.empty((0,), dtype=torch.long, device=logits.device)
            selected_mask = torch.empty((0,), dtype=torch.bool, device=logits.device)
        if not bool(selected.any()):
            loss = logits.sum() * 0.0
        elif name == "log_probability_margin":
            loss, _ = masked_log_probability_margin_loss(
                selected_logits, selected_ids, selected_mask,
                margin=float(objective.get("margin", 0.5 / 256.0)),
            )
        else:
            loss, _ = masked_unlikelihood_loss(
                selected_logits, selected_ids, selected_mask,
                eps=float(objective.get("eps", 1.0e-7)),
            )
    elif name == "per_class_negative_hinge":
        dense = _dense_negative_mask(logits, negative_class_ids, negative_id_mask)
        inner = per_class_negative_hinge_loss(
            scaled_logits, dense,
            per_class_budget=float(objective.get("per_class_budget", 0.5 / 256.0)),
        )
        loss = inner.loss
    else:
        supported = (
            "negative_set_mass", "negative_set_log_odds",
            "log_probability_margin", "unlikelihood",
            "per_class_negative_hinge",
        )
        raise ValueError(
            f"unsupported procedural negative-only objective {name!r}; "
            f"choose one of {supported}"
        )

    # Prediction diagnostics use unscaled model logits so objective runs remain
    # comparable even when their optimization temperature differs.
    dense = _dense_negative_mask(logits, negative_class_ids, negative_id_mask)
    valid = dense.any(dim=-1)
    raw_probabilities = logits.float().softmax(dim=-1)
    position_mass = (raw_probabilities * dense).sum(dim=-1)
    selected_mass = position_mass[valid]
    if selected_mass.numel():
        mean_mass = selected_mass.mean()
        max_mass = selected_mass.max()
        active_fraction = (selected_mass > mass_budget).float().mean()
    else:
        mean_mass = logits.new_zeros((), dtype=torch.float32)
        max_mass = logits.new_zeros((), dtype=torch.float32)
        active_fraction = logits.new_zeros((), dtype=torch.float32)
    return ProceduralObjectiveStats(
        loss=loss,
        negative_mass=mean_mass.detach(),
        max_negative_mass=max_mass.detach(),
        active_fraction=active_fraction.detach(),
        valid_positions=valid.sum().detach(),
    )
