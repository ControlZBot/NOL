"""Neural Activation Pathway Search (NAPS).

NAPS evolves actual NCFN latent activations along bounded candidate paths.
When supplied an existing NCFN layer, it reuses that exact module and its
parameters rather than copying a second transition network. The optional
standalone transition is retained for isolated mechanism tests only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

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
    """Explore alternative evolutions of a causal latent activation tensor.

    Args:
        initial_state: NCFN features shaped [batch, time, dim].
        shared_transition: preferably an existing NCFN ConstraintFieldLayer.
            Its exact parameters are reused; this object is deliberately held
            without registering a second module tree. The owning NCFN remains
            responsible for optimizer/checkpoint ownership.
        standalone_transition: when no shared layer is supplied, use the small
            learned transition below for isolated NAPS mechanism experiments.

    Returns:
        [steps + 1, batch, branches, time, dim] activation trajectories.

    This module does not rank trajectories as correct. It only exposes the
    candidate states for an independent constraint evaluator or verifier.
    """

    def __init__(
        self,
        config: NAPSConfig,
        shared_transition: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.config = config
        self.branch_codes = nn.Parameter(torch.empty(config.branches, config.dim))
        nn.init.normal_(self.branch_codes, mean=0.0, std=0.02)

        # Avoid registering a second copy of the NCFN layer under NAPS. The
        # shared object is still called normally and gradients flow into its
        # original parameters owned by the NCFN.
        object.__setattr__(self, "_shared_transition", shared_transition)
        if shared_transition is None:
            self.context_projection = nn.Linear(config.dim, config.dim, bias=False)
            self.state_projection = nn.Linear(config.dim * 2, config.dim, bias=False)
            self.gate_projection = nn.Linear(config.dim * 2, config.dim, bias=False)
            self.norm = nn.LayerNorm(config.dim)
        else:
            self.context_projection = None
            self.state_projection = None
            self.gate_projection = None
            self.norm = None

    @property
    def uses_shared_transition(self) -> bool:
        return self._shared_transition is not None

    def forward(self, initial_state: torch.Tensor) -> torch.Tensor:
        if initial_state.ndim != 3:
            raise ValueError("initial_state must have shape [batch, time, dim]")
        if initial_state.shape[-1] != self.config.dim:
            raise ValueError(
                f"expected latent width {self.config.dim}, got {initial_state.shape[-1]}"
            )
        if initial_state.shape[1] < 1:
            raise ValueError("time dimension must be non-empty")

        batch, time, dim = initial_state.shape
        state = initial_state[:, None, :, :] + self.branch_codes[None, :, None, :]
        trajectory = [state]

        if self.uses_shared_transition:
            for _ in range(self.config.steps):
                flat = state.reshape(batch * self.config.branches, time, dim)
                evolved = self._shared_transition(flat)
                if isinstance(evolved, tuple):
                    evolved = evolved[0]
                state = evolved.reshape(batch, self.config.branches, time, dim)
                trajectory.append(state)
        else:
            context = self.context_projection(initial_state)
            context = context[:, None, :, :].expand_as(state)
            for _ in range(self.config.steps):
                joined = torch.cat((state, context), dim=-1)
                proposal = torch.tanh(self.state_projection(joined))
                gate = torch.sigmoid(self.gate_projection(joined))
                state = self.norm(state + gate * proposal)
                trajectory.append(state)

        return torch.stack(trajectory, dim=0)

    @staticmethod
    def activation_summary(trajectory: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return descriptive activation statistics, never correctness scores."""
        if trajectory.ndim != 5:
            raise ValueError("trajectory must have shape [steps, batch, branches, time, dim]")
        return {
            "mean": trajectory.detach().float().mean(dim=(-1, -2)),
            "rms": trajectory.detach().float().square().mean(dim=(-1, -2)).sqrt(),
            "max_abs": trajectory.detach().float().abs().amax(dim=(-1, -2)),
            "step_delta_rms": (
                trajectory[1:].detach().float() - trajectory[:-1].detach().float()
            ).square().mean(dim=(-1, -2, -3)).sqrt(),
        }
