import pytest
import torch

from objectives.set_mass import sparse_negative_set_mass_loss


def test_sparse_multi_negative_mass_penalizes_only_explicit_ids():
    logits = torch.zeros(2, 3, 8, requires_grad=True)
    ids = torch.tensor([[[1, 2], [3, 0], [4, 5]], [[0, 7], [2, 6], [1, 3]]])
    mask = torch.tensor([[[1, 1], [1, 0], [0, 0]], [[1, 1], [1, 1], [1, 0]]], dtype=torch.bool)
    stats = sparse_negative_set_mass_loss(logits, ids, mask, mass_budget=0.1)
    assert stats.valid_positions.item() == 5
    assert torch.isfinite(stats.loss)
    stats.loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_sparse_multi_negative_rejects_invalid_marked_ids():
    logits = torch.zeros(1, 2, 4)
    ids = torch.tensor([[[1, 9], [0, 0]]])
    mask = torch.tensor([[[True, True], [False, False]]])
    with pytest.raises(ValueError, match="outside"):
        sparse_negative_set_mass_loss(logits, ids, mask)
