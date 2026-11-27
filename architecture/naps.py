"""Neural Activation Pathway Search (NAPS) recurrent-state prototype.

This module is deliberately isolated from the NCFN training path. It explores a
bounded set of latent trajectories using one shared transition repeatedly.
It does not score a pathway as correct, prune branches, or add optimizer
supervision. Those mechanisms require separate, justified experiments.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class NAPSConfig:
    dim: int
    steps: int = 3
    branches: int = 2

    def __post_init__(self) -> None:
        if self.dim < 1:
            raise ValueError("dim must be positive")
        if self.steps < 1:
            raise ValueError("steps must be positive")
        if self.branches < 1:
            raise ValueError("branches must be positive")


class NAPSPathwaySearch(nn.Module):
    """Evolve multiple latent pathways with a shared recurrent transition.

    Args:
        initial_state: Causal NCFN features shaped [batch, time, dim].

    Returns:
        Trajectory tensor shaped [steps + 1, batch, branches, time, dim].
        Index zero contains the branch-initialized states; later indices
        contain successive recurrent states.

    The module performs no cross-time mixing. Causality therefore depends on
    the supplied initial features being causal, as they are for NCFN.
    """

    def __init__(self, config: NAPSConfig):
        super().__init__()
        self.config = config
        dim = config.dim
        self.branch_codes = nn.Parameter(torch.empty(config.branches, dim))
        self.context_projection = nn.Linear(dim, dim, bias=False)
        self.state_projection = nn.Linear(dim * 2, dim, bias=False)
        self.gate_projection = nn.Linear(dim * 2, dim, bias=False)
        self.norm = nn.LayerNorm(dim)
        nn.init.normal_(self.branch_codes, mean=0.0, std=0.02)

    def forward(self, initial_state: torch.Tensor) -> torch.Tensor:
        if initial_state.ndim != 3:
            raise ValueError("initial_state must have shape [batch, time, dim]")
        if initial_state.shape[-1] != self.config.dim:
            raise ValueError(
                f"expected latent width {self.config.dim}, got {initial_state.shape[-1]}"
            )
        if initial_state.shape[1] < 1:
            raise ValueError("time dimension must be non-empty")

        context = self.context_projection(initial_state)
        branch_codes = self.branch_codes[None, :, None, :]
        state = initial_state[:, None, :, :] + branch_codes
        batch, branches, time, dim = state.shape
        context = context[:, None, :, :].expand(batch, branches, time, dim)

        trajectory = [state]
        for _ in range(self.config.steps):
            joined = torch.cat((state, context), dim=-1)
            proposal = torch.tanh(self.state_projection(joined))
            gate = torch.sigmoid(self.gate_projection(joined))
            state = self.norm(state + gate * proposal)
            trajectory.append(state)
        return torch.stack(trajectory, dim=0)
