import torch
from objectives.negative import masked_log_probability_margin_loss, masked_unlikelihood_loss


def _probability(logits, target, position):
    return logits.detach().softmax(-1)[0, position, target].item()


def test_margin_objective_pushes_only_selected_negative_probability_down():
    torch.manual_seed(4)
    logits = torch.randn(1, 3, 7, requires_grad=True)
    targets = torch.tensor([[1, 2, 3]])
    mask = torch.tensor([[True, False, False]])
    before = _probability(logits, 1, 0)
    loss, diag = masked_log_probability_margin_loss(logits, targets, mask, margin=0.01)
    loss.backward()
    assert torch.count_nonzero(logits.grad[0, 1:]).item() == 0
    with torch.no_grad():
        updated = logits - 0.1 * logits.grad
        after = _probability(updated, 1, 0)
    assert after < before
    assert diag["negative_count"] == 1


def test_unlikelihood_objective_pushes_negative_probability_down():
    torch.manual_seed(4)
    logits = torch.randn(1, 2, 4, requires_grad=True)
    targets = torch.tensor([[1, 2]])
    mask = torch.tensor([[True, False]])
    before = _probability(logits, 1, 0)
    loss, _ = masked_unlikelihood_loss(logits, targets, mask)
    loss.backward()
    with torch.no_grad():
        updated = logits - 0.1 * logits.grad
    assert _probability(updated, 1, 0) < before


def test_empty_mask_fails_loudly():
    logits = torch.randn(1, 2, 4, requires_grad=True)
    targets = torch.tensor([[1, 2]])
    mask = torch.zeros(1, 2, dtype=torch.bool)
    try:
        masked_log_probability_margin_loss(logits, targets, mask)
    except ValueError:
        return
    raise AssertionError("empty negative mask should raise")


def test_near_uniform_initialization_has_nonzero_margin_gradient():
    logits = torch.zeros(1, 1, 256, requires_grad=True)
    targets = torch.tensor([[42]])
    mask = torch.tensor([[True]])
    loss, diag = masked_log_probability_margin_loss(
        logits, targets, mask, margin=0.5 / 256
    )
    loss.backward()
    assert loss.item() > 0
    assert diag["active_fraction"].item() == 1.0
    assert torch.isfinite(logits.grad).all()


def test_unmasked_special_targets_outside_output_vocab_are_ignored():
    logits = torch.randn(1, 2, 256, requires_grad=True)
    # 256 is BOS and is not part of the byte-only output vocabulary; 258 is invalid too.
    targets = torch.tensor([[42, 258]])
    mask = torch.tensor([[True, False]])
    loss, diagnostics = masked_log_probability_margin_loss(logits, targets, mask)
    loss.backward()
    assert diagnostics["negative_count"] == 1
    assert torch.isfinite(logits.grad).all()


def test_adaptive_negative_pressure_weights_only_forbidden_positions():
    from objectives.negative import adaptive_negative_pressure_weights
    logits = torch.tensor([[[4.0, 0.0, 0.0], [0.0, 0.0, 4.0]]])
    targets = torch.tensor([[0, 1]])
    mask = torch.tensor([[True, False]])
    weights = adaptive_negative_pressure_weights(logits, targets, mask)
    assert weights.shape == mask.shape
    assert weights[0, 0].item() > 1.0
    assert weights[0, 1].item() == 1.0
    assert not weights.requires_grad


def test_weighted_negative_margin_remains_negative_only():
    from objectives.negative import masked_log_probability_margin_loss
    logits = torch.randn(1, 3, 5, requires_grad=True)
    targets = torch.tensor([[1, 2, 3]])
    mask = torch.tensor([[True, False, True]])
    weights = torch.tensor([[2.0, 1.0, 0.5]])
    loss, _ = masked_log_probability_margin_loss(
        logits, targets, mask, margin=0.1, position_weights=weights
    )
    loss.backward()
    assert torch.count_nonzero(logits.grad[0, 1]).item() == 0
    assert torch.isfinite(logits.grad).all()


def test_adaptive_pressure_prioritizes_higher_probability_negative():
    from objectives.negative import adaptive_negative_pressure_weights
    logits = torch.tensor([[[4.0, 0.0, 0.0], [0.0, 0.0, 4.0]]])
    targets = torch.tensor([[0, 1]])
    mask = torch.tensor([[True, True]])
    weights = adaptive_negative_pressure_weights(logits, targets, mask)
    assert weights[0, 0] > weights[0, 1]
    assert weights[0, 0] > 1.0 > weights[0, 1]



def test_singleton_pressure_weight_changes_negative_gradient_magnitude():
    from objectives.negative import masked_log_probability_margin_loss
    logits_a = torch.zeros(1, 1, 4, requires_grad=True)
    logits_b = torch.zeros(1, 1, 4, requires_grad=True)
    targets = torch.tensor([[2]])
    mask = torch.tensor([[True]])
    base_loss, _ = masked_log_probability_margin_loss(logits_a, targets, mask, margin=0.1)
    weighted_loss, _ = masked_log_probability_margin_loss(
        logits_b, targets, mask, margin=0.1,
        position_weights=torch.tensor([[2.0]])
    )
    base_loss.backward()
    weighted_loss.backward()
    assert torch.allclose(logits_b.grad, logits_a.grad * 2.0, atol=1e-6)



def test_marked_negative_target_outside_vocabulary_is_rejected():
    import pytest
    logits = torch.randn(1, 1, 4)
    targets = torch.tensor([[4]])
    mask = torch.tensor([[True]])
    with pytest.raises(ValueError, match="outside the output vocabulary"):
        masked_log_probability_margin_loss(logits, targets, mask)
    with pytest.raises(ValueError, match="outside the output vocabulary"):
        masked_unlikelihood_loss(logits, targets, mask)


def test_unlikelihood_rejects_invalid_epsilon():
    import pytest
    logits = torch.randn(1, 1, 4)
    targets = torch.tensor([[1]])
    mask = torch.tensor([[True]])
    with pytest.raises(ValueError, match="eps"):
        masked_unlikelihood_loss(logits, targets, mask, eps=0.0)
