import pytest
import torch

from tools.profile_train import compute_profile_objective


@pytest.mark.parametrize("objective", [
    {"name": "log_probability_margin", "margin": 0.01},
    {"name": "unlikelihood"},
    {"name": "negative_set_mass", "mass_budget": 0.05},
    {"name": "negative_set_log_odds", "mass_budget": 0.05},
])
def test_profile_objective_dispatch_matches_supported_training_objectives(objective):
    logits = torch.randn(2, 5, 7, requires_grad=True)
    targets = torch.randint(0, 7, (2, 5))
    mask = torch.tensor([[True, False, True, False, False], [False, True, False, True, False]])
    loss, diagnostics = compute_profile_objective(logits, targets, mask, objective, 7)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert "mean_negative_probability" in diagnostics
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_profile_rejects_unknown_objective():
    with pytest.raises(ValueError, match="Unsupported profiling objective"):
        compute_profile_objective(torch.randn(1, 2, 3), torch.zeros(1, 2, dtype=torch.long),
                                  torch.ones(1, 2, dtype=torch.bool), {"name": "unknown"}, 3)
