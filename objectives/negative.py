"""Negative-only objectives. No positive-target loss is defined in this module."""
import torch
import torch.nn.functional as F


def _validate(logits, negative_targets, negative_mask):
    if logits.shape[:-1] != negative_targets.shape or negative_targets.shape != negative_mask.shape:
        raise ValueError("logits, targets, and mask have incompatible shapes")
    mask = negative_mask.to(device=logits.device, dtype=torch.bool)
    if not bool(mask.any()):
        raise ValueError("batch contains no negative target positions")
    return mask


def masked_log_probability_margin_loss(logits, negative_targets, negative_mask, margin=None):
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
    if not 0.0 < float(margin) < 1.0:
        raise ValueError("margin must be between 0 and 1")
    log_margin = torch.log(torch.tensor(float(margin), device=logits.device))
    per_item = F.relu(selected_log_p - log_margin)
    loss = per_item.mean()
    selected_p = selected_log_p.detach().exp()
    diagnostics = {
        "negative_count": int(mask.sum().item()),
        "mean_negative_probability": selected_p.mean(),
        "max_negative_probability": selected_p.max(),
        "active_fraction": (selected_log_p.detach() > log_margin).float().mean(),
        "margin": float(margin),
    }
    return loss, diagnostics


def masked_unlikelihood_loss(logits, negative_targets, negative_mask, eps=1e-7):
    """Classic unlikelihood ablation over explicitly negative targets only."""
    mask = _validate(logits, negative_targets, negative_mask)
    targets = negative_targets.to(device=logits.device, dtype=torch.long)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    selected_log_p = log_probs[mask].gather(-1, targets[mask].unsqueeze(-1)).squeeze(-1)
    selected_p = selected_log_p.exp().clamp(max=1.0 - eps)
    loss = -torch.log1p(-selected_p).mean()
    diagnostics = {
        "negative_count": int(mask.sum().item()),
        "mean_negative_probability": selected_p.detach().mean(),
        "max_negative_probability": selected_p.detach().max(),
    }
    return loss, diagnostics
