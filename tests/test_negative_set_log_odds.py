import pytest
import torch

from objectives.set_mass import (
    negative_set_log_odds_loss,
    negative_set_mass_loss,
    sparse_negative_set_log_odds_loss,
)


def test_log_odds_gradient_does_not_vanish_when_forbidden_class_dominates():
    mask = torch.tensor([[[True, False, False]]])

    mass_logits = torch.tensor([[[20.0, 0.0, 0.0]]], requires_grad=True)
    mass_loss = negative_set_mass_loss(mass_logits, mask, mass_budget=0.01).loss
    mass_loss.backward()
    mass_gradient = mass_logits.grad.detach().norm().item()

    odds_logits = torch.tensor([[[20.0, 0.0, 0.0]]], requires_grad=True)
    odds_loss = negative_set_log_odds_loss(odds_logits, mask, mass_budget=0.01).loss
    odds_loss.backward()
    odds_gradient = odds_logits.grad.detach()

    assert mass_gradient < 1e-6
    assert odds_gradient.norm().item() > 0.5
    assert odds_gradient[0, 0, 0] > 0
    assert torch.all(odds_gradient[0, 0, 1:] < 0)



def test_log_odds_reduces_mass_for_254_forbidden_and_two_legal_classes():
    # Mirrors the procedural task's extreme 254:2 class imbalance.
    logits = torch.zeros((1, 1, 256), requires_grad=True)
    mask = torch.ones((1, 1, 256), dtype=torch.bool)
    mask[..., -2:] = False

    before = logits.detach().softmax(-1)[..., :-2].sum()
    stats = negative_set_log_odds_loss(logits, mask, mass_budget=0.01)
    stats.loss.backward()
    assert torch.isfinite(stats.loss)
    assert torch.isfinite(logits.grad).all()
    assert torch.all(logits.grad[..., :-2] > 0)
    assert torch.all(logits.grad[..., -2:] < 0)

    with torch.no_grad():
        updated = logits - 1.0 * logits.grad
    after = updated.softmax(-1)[..., :-2].sum()
    assert after < before


def test_log_odds_has_same_mass_budget_boundary():
    mask = torch.tensor([[[True, True, False, False]]])
    # Negative mass is 0.005, below the 0.01 budget.
    logits = torch.tensor([[[0.0, 0.0, 5.3, 5.3]]])
    stats = negative_set_log_odds_loss(logits, mask, mass_budget=0.01)
    assert stats.negative_mass.item() < 0.01
    assert stats.loss.item() == pytest.approx(0.0)


def test_sparse_log_odds_matches_dense_mask():
    logits = torch.tensor([[[2.0, 0.0, -1.0, 1.0]]], requires_grad=True)
    ids = torch.tensor([[[0, 2]]])
    sparse_mask = torch.tensor([[[True, True]]])
    dense_mask = torch.tensor([[[True, False, True, False]]])
    sparse = sparse_negative_set_log_odds_loss(
        logits, ids, sparse_mask, mass_budget=0.1
    )
    dense = negative_set_log_odds_loss(
        logits, dense_mask, mass_budget=0.1
    )
    assert sparse.loss.item() == pytest.approx(dense.loss.item())
    assert sparse.negative_mass.item() == pytest.approx(dense.negative_mass.item())


def test_log_odds_rejects_all_classes_marked_negative():
    logits = torch.zeros(1, 1, 3)
    mask = torch.ones_like(logits, dtype=torch.bool)
    with pytest.raises(ValueError, match="unmarked class"):
        negative_set_log_odds_loss(logits, mask)


def test_log_odds_empty_positions_are_differentiable_zero():
    logits = torch.randn(2, 3, 5, requires_grad=True)
    mask = torch.zeros_like(logits, dtype=torch.bool)
    stats = negative_set_log_odds_loss(logits, mask)
    assert stats.loss.item() == 0.0
    stats.loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_log_odds_keeps_gradient_on_saturated_254_to_2_forbidden_set():
    mask = torch.ones((1, 1, 256), dtype=torch.bool)
    mask[..., -2:] = False
    mass_logits = torch.zeros((1, 1, 256), requires_grad=True)
    with torch.no_grad():
        mass_logits[..., 0] = 20.0
    mass_loss = negative_set_mass_loss(mass_logits, mask, mass_budget=0.01).loss
    mass_loss.backward()
    mass_gradient_norm = mass_logits.grad.norm().item()

    odds_logits = torch.zeros((1, 1, 256), requires_grad=True)
    with torch.no_grad():
        odds_logits[..., 0] = 20.0
    odds_loss = negative_set_log_odds_loss(odds_logits, mask, mass_budget=0.01).loss
    odds_loss.backward()
    odds_gradient_norm = odds_logits.grad.norm().item()

    assert mass_gradient_norm < 1e-5
    assert odds_gradient_norm > 0.5
    assert torch.isfinite(odds_logits.grad).all()
    assert odds_logits.grad[..., 0].item() > 0
    assert torch.all(odds_logits.grad[..., -2:] < 0)

    with torch.no_grad():
        before_loss = negative_set_log_odds_loss(
            odds_logits.detach(), mask, mass_budget=0.01
        ).loss
        updated = odds_logits - odds_logits.grad
        after_loss = negative_set_log_odds_loss(
            updated, mask, mass_budget=0.01
        ).loss
    assert after_loss < before_loss
