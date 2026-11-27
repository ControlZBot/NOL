"""Unified causal constraint dynamics for NOL's NCFN.

This is a low-rank auxiliary field hooked into existing NCFN layers. It does
not replace the original field/memory/inhibitory paths, use attention, or add
positive-target supervision.
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn
import torch.nn.functional as F


def _causal_window_mean(x: torch.Tensor, window: int) -> torch.Tensor:
    """Inclusive causal moving average with no future leakage."""
    if window < 1:
        raise ValueError("window must be >= 1")
    cumulative = torch.cumsum(x, dim=1)
    prefix_len = min(window, x.shape[1])
    zero_prefix = torch.zeros_like(cumulative[:, :prefix_len])
    earlier = cumulative[:, :max(0, x.shape[1] - window)]
    shifted = torch.cat((zero_prefix, earlier), dim=1)
    total = cumulative - shifted
    counts = torch.arange(1, x.shape[1] + 1, device=x.device).clamp_max(window)
    return total / counts.to(dtype=x.dtype).view(1, -1, 1)


class UnifiedConstraintField(nn.Module):
    """Coupled multi-timescale, conflict-aware and relational latent field.

    Learned positive/negative channels are internal feature channels, not
    ground-truth logical labels. All sequence operations are causal.
    """
    def __init__(
        self, dim: int, windows: Tuple[int, ...] = (3, 9, 27),
        groups: int = 4, bottleneck: int | None = None,
    ):
        super().__init__()
        if dim < 16:
            raise ValueError("constraint field requires dim >= 16")
        if not windows or any(int(w) < 1 for w in windows):
            raise ValueError("constraint windows must be positive")
        self.windows = tuple(int(w) for w in windows)
        if tuple(sorted(set(self.windows))) != self.windows:
            raise ValueError("constraint windows must be strictly increasing")
        if int(groups) < 1:
            raise ValueError("groups must be >= 1")
        if bottleneck is not None and int(bottleneck) < 1:
            raise ValueError("bottleneck must be >= 1 when provided")
        self.groups = int(groups)
        self.field_dim = int(bottleneck if bottleneck is not None else max(16, dim // 8))
        self.norm = nn.LayerNorm(dim)
        self.encode = nn.Linear(dim, self.field_dim, bias=False)
        self.constraint = nn.Linear(self.field_dim, self.field_dim, bias=False)
        self.activity_gate = nn.Linear(self.field_dim, self.field_dim, bias=False)
        self.positive = nn.Linear(self.field_dim, self.field_dim, bias=False)
        self.negative = nn.Linear(self.field_dim, self.field_dim, bias=False)
        self.conflict_projection = nn.Linear(self.field_dim, self.field_dim, bias=False)
        self.relation = nn.Linear(self.field_dim, self.field_dim, bias=False)
        self.propagation = nn.Linear(self.field_dim, self.field_dim, bias=False)
        self.prediction = nn.Linear(self.field_dim, self.field_dim, bias=False)
        self.consolidation = nn.Linear(self.field_dim, self.field_dim, bias=False)
        self.competition_logits = nn.Linear(self.field_dim, self.groups, bias=True)
        self.competition_features = nn.Linear(self.field_dim, self.field_dim * self.groups, bias=False)
        self.output = nn.Linear(self.field_dim, dim, bias=False)
        self.pressure = nn.Linear(self.field_dim, self.field_dim, bias=False)
        self.resonance_scale = nn.Parameter(torch.tensor(0.1))
        self.conflict_scale = nn.Parameter(torch.tensor(0.1))
        self.propagation_scale = nn.Parameter(torch.tensor(0.1))
        self.consolidation_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor, return_stats: bool = False):
        if x.ndim != 3 or x.shape[-1] != self.norm.normalized_shape[0]:
            raise ValueError("constraint field input must have shape [batch, time, configured_dim]")
        z = self.encode(self.norm(x))
        base = torch.tanh(self.constraint(z))
        activity = torch.sigmoid(self.activity_gate(z))
        active = base * activity

        # Multi-timescale memory: each window sees only the current and past.
        scales = [_causal_window_mean(active, w) for w in self.windows]
        short = scales[0]
        medium = scales[len(scales) // 2]
        long = scales[-1]
        consolidated = torch.tanh(self.consolidation(long))
        resonance = short * medium + medium * long + short * long

        # Distinct learned channels permit conflict sensing, not semantic polarity.
        pos = torch.tanh(self.positive(z))
        neg = torch.tanh(self.negative(z))
        conflict = torch.sigmoid((pos * neg).mean(dim=-1, keepdim=True))
        conflict_state = torch.tanh(self.conflict_projection(pos * neg))

        # Causal relationship propagation from the preceding latent position.
        rel = torch.tanh(self.relation(active))
        previous = torch.cat((torch.zeros_like(rel[:, :1]), rel[:, :-1]), dim=1)
        propagated = torch.tanh(self.propagation(previous * rel))

        # Predictive state uses only the slow field from preceding positions.
        prior_long = torch.cat((torch.zeros_like(long[:, :1]), long[:, :-1]), dim=1)
        predicted = torch.tanh(self.prediction(prior_long))

        # Learned feature-group competition.
        gates = torch.softmax(self.competition_logits(z), dim=-1)
        group_features = self.competition_features(active).view(
            active.shape[0], active.shape[1], self.groups, self.field_dim
        )
        competitive = (group_features * gates.unsqueeze(-1)).sum(dim=2)

        # Context-adaptive pressure changes the influence of this auxiliary field.
        pressure = torch.sigmoid(self.pressure(z) + conflict)
        combined = (
            active
            + self.resonance_scale * resonance
            + self.conflict_scale * conflict_state
            + self.propagation_scale * propagated
            + self.consolidation_scale * consolidated
            + predicted
            + competitive
        )
        delta = self.output(torch.tanh(combined) * pressure)
        if not return_stats:
            return delta
        gate_probs = gates.detach().float().clamp_min(1e-8)
        stats = {
            "constraint_activity_rms": active.detach().float().square().mean().sqrt(),
            "conflict_mean": conflict.detach().float().mean(),
            "propagation_rms": propagated.detach().float().square().mean().sqrt(),
            "resonance_rms": resonance.detach().float().square().mean().sqrt(),
            "consolidated_rms": consolidated.detach().float().square().mean().sqrt(),
            "competition_entropy": (-(gate_probs * gate_probs.log()).sum(-1)).mean(),
            "constraint_delta_rms": delta.detach().float().square().mean().sqrt(),
        }
        return delta, stats
