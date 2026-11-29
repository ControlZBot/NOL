import torch

from objectives.procedural import compute_procedural_objective
from architecture.model import ModelConfig, NOLFieldNetwork
from training.procedural import _build_procedural_optimizer

OBJECTIVES = [
    {"name": "negative_set_mass", "mass_budget": 0.01},
    {"name": "negative_set_log_odds", "mass_budget": 0.01},
    {"name": "log_probability_margin", "margin": 0.5 / 256},
    {"name": "unlikelihood", "eps": 1.0e-7},
    {"name": "per_class_negative_hinge", "per_class_budget": 0.5 / 256},
]


def _one_position_inputs():
    logits = torch.zeros((1, 1, 256), dtype=torch.float32, requires_grad=True)
    ids = torch.arange(255, dtype=torch.long).view(1, 1, 255)
    mask = torch.ones_like(ids, dtype=torch.bool)
    return logits, ids, mask


def test_all_procedural_objectives_are_negative_only_and_have_useful_gradients():
    for objective in OBJECTIVES:
        logits, ids, mask = _one_position_inputs()
        stats = compute_procedural_objective(logits, ids, mask, objective)
        assert torch.isfinite(stats.loss)
        assert stats.loss.item() > 0
        stats.loss.backward()
        gradient = logits.grad[0, 0]
        assert torch.all(gradient[:255] > 0)
        assert gradient[255] < 0
        assert torch.isfinite(gradient).all()


def test_objective_temperature_changes_optimization_but_not_raw_diagnostics():
    logits = torch.tensor(
        [[[4.0, 1.0, -1.0] + [0.0] * 253]], dtype=torch.float32,
        requires_grad=True,
    )
    ids = torch.tensor([[[0, 1]]], dtype=torch.long)
    mask = torch.ones_like(ids, dtype=torch.bool)
    cold = compute_procedural_objective(
        logits, ids, mask,
        {"name": "negative_set_log_odds", "mass_budget": 0.01, "temperature": 1.0},
    )
    warm = compute_procedural_objective(
        logits, ids, mask,
        {"name": "negative_set_log_odds", "mass_budget": 0.01, "temperature": 1.5},
    )
    assert cold.loss.item() != warm.loss.item()
    assert cold.negative_mass.item() == warm.negative_mass.item()


def test_procedural_optimizer_exposes_independent_parameter_group_lr_multipliers():
    model = NOLFieldNetwork(ModelConfig(
        dim=32, n_layers=1, max_seq_len=27, local_kernels=(3, 5, 9),
        use_inhibitory_stream=True,
    ))
    optimizer = _build_procedural_optimizer(
        model,
        {
            "lr": 3.0e-5,
            "embedding_lr_multiplier": 0.25,
            "inhibitory_lr_multiplier": 0.5,
        },
    )
    groups = {group["group_name"]: group for group in optimizer.param_groups}
    assert set(groups) == {"core", "embedding", "inhibitory_stream"}
    assert groups["core"]["lr"] == 3.0e-5
    assert groups["embedding"]["lr"] == 7.5e-6
    assert groups["inhibitory_stream"]["lr"] == 1.5e-5


def test_margin_and_unlikelihood_objectives_return_differentiable_zero_for_empty_negative_sets():
    for name in ("log_probability_margin", "unlikelihood"):
        logits = torch.randn((2, 3, 256), requires_grad=True)
        ids = torch.zeros((2, 3, 2), dtype=torch.long)
        mask = torch.zeros_like(ids, dtype=torch.bool)
        stats = compute_procedural_objective(
            logits, ids, mask, {"name": name}
        )
        assert stats.loss.item() == 0.0
        stats.loss.backward()
        assert torch.equal(logits.grad, torch.zeros_like(logits))
