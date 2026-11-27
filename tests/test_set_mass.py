import pytest
import torch

from objectives.set_mass import negative_set_mass_loss, indexed_negative_set_mass_loss


def test_aggregate_set_penalizes_all_marked_classes_and_not_unmarked():
    logits = torch.tensor([[2.0, 1.0, 0.0]], requires_grad=True)
    mask = torch.tensor([[True, True, False]])
    stats = negative_set_mass_loss(logits, mask, mass_budget=0.5)
    assert stats.negative_mass.item() > 0.5
    assert stats.loss.item() > 0
    stats.loss.backward()
    assert logits.grad[0, 0] > 0 and logits.grad[0, 1] > 0
    assert logits.grad[0, 2] < 0


def test_indexed_adapter_matches_single_class_margin_hinge():
    logits = torch.tensor([[[1.0, 0.0, -1.0], [0.0, 2.0, 1.0]]], requires_grad=True)
    targets = torch.tensor([[0, 1]])
    positions = torch.tensor([[True, False]])
    budget = 0.2
    stats = indexed_negative_set_mass_loss(logits, targets, positions, mass_budget=budget)
    log_p = logits.float().log_softmax(-1)[0, 0, 0]
    expected = torch.relu(log_p - torch.log(torch.tensor(budget)))
    assert torch.allclose(stats.loss, expected)


def test_empty_negative_batch_is_differentiable_zero():
    logits = torch.randn(2, 3, 4, requires_grad=True)
    targets = torch.zeros(2, 3, dtype=torch.long)
    positions = torch.zeros(2, 3, dtype=torch.bool)
    stats = indexed_negative_set_mass_loss(logits, targets, positions)
    assert stats.loss.item() == 0
    stats.loss.backward()
    assert torch.equal(logits.grad, torch.zeros_like(logits))


def test_invalid_marked_target_rejected_but_unmarked_placeholder_ignored():
    logits = torch.randn(1, 2, 4)
    targets = torch.tensor([[1, 999]])
    positions = torch.tensor([[True, False]])
    indexed_negative_set_mass_loss(logits, targets, positions)
    positions[0, 1] = True
    with pytest.raises(ValueError):
        indexed_negative_set_mass_loss(logits, targets, positions)


def test_invalid_mask_type_rejected():
    with pytest.raises(TypeError):
        negative_set_mass_loss(torch.randn(1, 3), torch.ones(1, 3))


def test_empty_rows_are_zero_in_none_reduction():
    logits = torch.randn(2, 3, 5)
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[0, 1, 2] = True
    stats = negative_set_mass_loss(logits, mask, reduction="none")
    assert torch.equal(stats.loss[~mask.any(-1)], torch.zeros_like(stats.loss[~mask.any(-1)]))


def test_noncontiguous_logits_and_mask_work():
    base = torch.randn(2, 4, 3)
    logits = base.transpose(1, 2).requires_grad_()
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[..., 1] = True
    stats = negative_set_mass_loss(logits, mask, mass_budget=0.2)
    stats.loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_singleton_set_mass_matches_per_class_log_probability_margin():
    from objectives.negative import masked_log_probability_margin_loss
    torch.manual_seed(19)
    logits = torch.randn(2, 4, 11, requires_grad=True)
    targets = torch.randint(0, 11, (2, 4))
    positions = torch.tensor([[True, False, True, True], [False, True, False, True]])
    budget = 0.5 / 11
    set_stats = indexed_negative_set_mass_loss(logits, targets, positions, mass_budget=budget)
    margin_loss, _ = masked_log_probability_margin_loss(logits, targets, positions, margin=budget)
    assert torch.allclose(set_stats.loss, margin_loss, atol=1e-7, rtol=1e-6)
    set_grad = torch.autograd.grad(set_stats.loss, logits, retain_graph=True)[0]
    margin_grad = torch.autograd.grad(margin_loss, logits)[0]
    assert torch.allclose(set_grad, margin_grad, atol=1e-7, rtol=1e-6)



def test_all_empty_negative_sets_preserve_none_reduction_shape():
    logits = torch.randn(2, 3, 5, requires_grad=True)
    mask = torch.zeros_like(logits, dtype=torch.bool)
    stats = negative_set_mass_loss(logits, mask, reduction="none")
    assert stats.loss.shape == (2, 3)
    assert torch.equal(stats.loss, torch.zeros_like(stats.loss))
    stats.loss.sum().backward()
    assert torch.equal(logits.grad, torch.zeros_like(logits))
