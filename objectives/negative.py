"""Negative-only objectives. No positive-target loss is defined in this module."""
import math
import torch
import torch.nn.functional as F


def _validate(logits, negative_targets, negative_mask):
    if logits.shape[:-1] != negative_targets.shape or negative_targets.shape != negative_mask.shape:
        raise ValueError("logits, targets, and mask have incompatible shapes")
    mask = negative_mask.to(device=logits.device, dtype=torch.bool)
    if not bool(mask.any()):
        raise ValueError("batch contains no negative target positions")
    selected_targets = negative_targets.to(device=logits.device, dtype=torch.long)[mask]
    if bool(((selected_targets < 0) | (selected_targets >= logits.shape[-1])).any()):
        raise ValueError("a marked negative target is outside the output vocabulary")
    return mask


def masked_log_probability_margin_loss(logits, negative_targets, negative_mask, margin=None, position_weights=None):
    """Push explicitly negative targets below a probability margin.

    This is the primary from-random-initialization objective. It minimizes a
    hinge penalty on log probability and never supplies an alternative target.
    """
    mask = _validate(logits, negative_targets, negative_mask)
    targets = negative_targets.to(device=logits.device, dtype=torch.long)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    # Gather only masked IDs. Unmasked EOS/PAD placeholders may lie outside
    # the byte-only output vocabulary and must never enter the objective.
    selected_log_p = log_probs[mask].gather(-1, targets[mask].unsqueeze(-1)).squeeze(-1)
    if margin is None:
        margin = 0.5 / logits.shape[-1]
    if not math.isfinite(float(margin)) or not 0.0 < float(margin) < 1.0:
        raise ValueError("margin must be finite and between 0 and 1")
    log_margin = torch.log(torch.tensor(float(margin), device=logits.device))
    per_item = F.relu(selected_log_p - log_margin)
    if position_weights is None:
        loss = per_item.mean()
    else:
        if position_weights.shape != negative_mask.shape:
            raise ValueError("position_weights must match negative_mask shape")
        selected_weights = position_weights.to(device=logits.device, dtype=per_item.dtype)[mask].detach()
        if not bool(torch.isfinite(selected_weights).all()) or bool((selected_weights < 0).any()):
            raise ValueError("position_weights must be finite and non-negative")
        loss = (per_item * selected_weights).mean()
    selected_p = selected_log_p.detach().exp()
    diagnostics = {
        "negative_count": int(mask.sum().item()),
        "mean_negative_probability": selected_p.mean(),
        "max_negative_probability": selected_p.max(),
        "active_fraction": (selected_log_p.detach() > log_margin).float().mean(),
        "margin": float(margin),
        "mean_position_weight": (selected_weights.mean() if position_weights is not None else torch.ones((), device=logits.device)),
    }
    return loss, diagnostics


def masked_unlikelihood_loss(logits, negative_targets, negative_mask, eps=1e-7, position_weights=None):
    """Classic unlikelihood ablation over explicitly negative targets only."""
    mask = _validate(logits, negative_targets, negative_mask)
    if not math.isfinite(float(eps)) or not 0.0 < float(eps) < 1.0:
        raise ValueError("eps must be finite and between 0 and 1")
    targets = negative_targets.to(device=logits.device, dtype=torch.long)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    selected_log_p = log_probs[mask].gather(-1, targets[mask].unsqueeze(-1)).squeeze(-1)
    selected_p = selected_log_p.exp().clamp(max=1.0 - eps)
    per_item = -torch.log1p(-selected_p)
    if position_weights is None:
        loss = per_item.mean()
    else:
        if position_weights.shape != negative_mask.shape:
            raise ValueError("position_weights must match negative_mask shape")
        selected_weights = position_weights.to(device=logits.device, dtype=per_item.dtype)[mask].detach()
        if not bool(torch.isfinite(selected_weights).all()) or bool((selected_weights < 0).any()):
            raise ValueError("position_weights must be finite and non-negative")
        loss = (per_item * selected_weights).mean()
    diagnostics = {
        "negative_count": int(mask.sum().item()),
        "mean_negative_probability": selected_p.detach().mean(),
        "max_negative_probability": selected_p.detach().max(),
    }
    return loss, diagnostics



def adaptive_negative_pressure_weights(
    logits, negative_targets, negative_mask, *,
    min_weight=0.5, max_weight=2.0, power=0.5, reference_probability=None,
):
    """Detached hard-negative weighting based only on currently forbidden mass.

    More probable forbidden continuations receive more optimization weight.
    Weights are calibrated against the uniform byte probability by default,
    so the mechanism remains active even with one negative per microbatch. No positive target
    or alternative-class reward is introduced.
    """
    mask = _validate(logits, negative_targets, negative_mask)
    if (
        not math.isfinite(float(min_weight))
        or not math.isfinite(float(max_weight))
        or not 0.0 < float(min_weight) <= float(max_weight)
    ):
        raise ValueError("weights must be finite and satisfy 0 < min_weight <= max_weight")
    if not math.isfinite(float(power)) or float(power) < 0.0:
        raise ValueError("power must be finite and non-negative")
    targets = negative_targets.to(device=logits.device, dtype=torch.long)
    with torch.no_grad():
        log_probs = F.log_softmax(logits.float(), dim=-1)
        selected = log_probs[mask].gather(-1, targets[mask].unsqueeze(-1)).squeeze(-1).exp()
        reference = (1.0 / logits.shape[-1]) if reference_probability is None else float(reference_probability)
        if not math.isfinite(reference) or not 0.0 < reference < 1.0:
            raise ValueError("reference_probability must be finite and between 0 and 1")
        relative = selected / reference
        weights = relative.clamp(float(min_weight), float(max_weight)).pow(float(power))
        full = torch.ones_like(negative_mask, dtype=torch.float32, device=logits.device)
        full[mask] = weights
    return full.detach()
