import pytest
import torch
from objectives.per_class_hinge import per_class_negative_hinge_loss


def test_per_class_hinge_suppresses_marked_classes():
    logits = torch.zeros(1, 4, requires_grad=True)
    mask = torch.tensor([[True, False, False, False]])
    stats = per_class_negative_hinge_loss(logits, mask, per_class_budget=0.1)
    stats.loss.backward()
    assert stats.loss.item() > 0
    assert logits.grad[0, 0] > 0  # gradient descent lowers the marked logit
    assert logits.grad[0, 1:].sum() < 0


def test_empty_mask_is_differentiable_zero():
    logits = torch.randn(2, 4, requires_grad=True)
    mask = torch.zeros_like(logits, dtype=torch.bool)
    stats = per_class_negative_hinge_loss(logits, mask)
    assert stats.loss.item() == 0
    stats.loss.backward()
    assert torch.equal(logits.grad, torch.zeros_like(logits))


def test_rejects_bad_mask_dtype():
    with pytest.raises(TypeError):
        per_class_negative_hinge_loss(torch.zeros(1, 4), torch.ones(1, 4))
