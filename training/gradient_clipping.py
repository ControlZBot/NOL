"""Gradient clipping strategies with auditable pre/post diagnostics."""
from __future__ import annotations

import math
import torch


def clip_gradients_(
    parameters,
    *,
    mode: str = "global",
    max_norm: float = 1.0,
    agc_clip_factor: float = 0.01,
    eps: float = 1.0e-3,
    skip_1d: bool = True,
) -> dict:
    """Clip gradients globally or with parameter-wise adaptive gradient clipping.

    AGC bounds each tensor's gradient norm relative to that tensor's parameter
    norm. One-dimensional bias/normalization parameters are skipped by default,
    matching common AGC practice. All norms are computed in FP32.
    """
    params = [p for p in parameters if p.grad is not None]
    if mode not in {"global", "adaptive"}:
        raise ValueError("gradient clipping mode must be 'global' or 'adaptive'")
    if not math.isfinite(float(max_norm)) or max_norm <= 0:
        raise ValueError("max_norm must be finite and positive")
    if not math.isfinite(float(agc_clip_factor)) or agc_clip_factor <= 0:
        raise ValueError("agc_clip_factor must be finite and positive")
    if not math.isfinite(float(eps)) or eps <= 0:
        raise ValueError("AGC eps must be finite and positive")

    if not params:
        return {
            "pre_clip_global_norm": 0.0,
            "post_clip_global_norm": 0.0,
            "clipped_parameter_count": 0,
            "eligible_parameter_count": 0,
            "clipped_parameter_fraction": 0.0,
            "mean_clip_scale": 1.0,
            "min_clip_scale": 1.0,
        }

    grad_norms = [torch.linalg.vector_norm(p.grad.detach().float()) for p in params]
    pre_norm = torch.linalg.vector_norm(torch.stack(grad_norms))

    if mode == "global":
        torch.nn.utils.clip_grad_norm_(params, float(max_norm))
        clipped = int((pre_norm > float(max_norm)).detach().cpu())
        post_norm = torch.linalg.vector_norm(torch.stack([
            torch.linalg.vector_norm(p.grad.detach().float()) for p in params
        ]))
        scale = min(1.0, float(max_norm) / (float(pre_norm.detach().cpu()) + 1.0e-6))
        return {
            "pre_clip_global_norm": float(pre_norm.detach().cpu()),
            "post_clip_global_norm": float(post_norm.detach().cpu()),
            "clipped_parameter_count": len(params) if clipped else 0,
            "eligible_parameter_count": len(params),
            "clipped_parameter_fraction": 1.0 if clipped else 0.0,
            "mean_clip_scale": scale,
            "min_clip_scale": scale,
        }

    eligible = [p for p in params if not (skip_1d and p.ndim <= 1)]
    if not eligible:
        post_norm = pre_norm
        scales = torch.ones(1, device=pre_norm.device, dtype=torch.float32)
    else:
        parameter_norms = torch.stack([
            torch.linalg.vector_norm(p.detach().float()) for p in eligible
        ])
        eligible_grad_norms = torch.stack([
            torch.linalg.vector_norm(p.grad.detach().float()) for p in eligible
        ])
        limits = parameter_norms.clamp_min(float(eps)) * float(agc_clip_factor)
        scales = torch.clamp(limits / eligible_grad_norms.clamp_min(1.0e-12), max=1.0)
        for parameter, scale in zip(eligible, scales):
            parameter.grad.mul_(scale.to(dtype=parameter.grad.dtype))
        post_norm = torch.linalg.vector_norm(torch.stack([
            torch.linalg.vector_norm(p.grad.detach().float()) for p in params
        ]))

    clipped_count = int((scales < 1.0).sum().detach().cpu())
    return {
        "pre_clip_global_norm": float(pre_norm.detach().cpu()),
        "post_clip_global_norm": float(post_norm.detach().cpu()),
        "clipped_parameter_count": clipped_count,
        "eligible_parameter_count": len(eligible),
        "clipped_parameter_fraction": clipped_count / max(1, len(eligible)),
        "mean_clip_scale": float(scales.mean().detach().cpu()),
        "min_clip_scale": float(scales.min().detach().cpu()),
    }
