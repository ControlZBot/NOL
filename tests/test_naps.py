import torch
import pytest

from architecture.naps import NAPSConfig, NAPSPathwaySearch


def test_naps_shapes_and_finite_values():
    module = NAPSPathwaySearch(NAPSConfig(dim=16, steps=3, branches=2))
    result = module(torch.randn(2, 7, 16))
    assert result.shape == (4, 2, 2, 7, 16)
    assert torch.isfinite(result).all()


def test_naps_shared_transition_supports_gradients():
    module = NAPSPathwaySearch(NAPSConfig(dim=16, steps=2, branches=3))
    inputs = torch.randn(2, 5, 16, requires_grad=True)
    module(inputs)[-1].square().mean().backward()
    assert inputs.grad is not None
    assert torch.isfinite(inputs.grad).all()
    assert module.state_projection.weight.grad is not None
    assert module.gate_projection.weight.grad is not None
    assert module.branch_codes.grad is not None


def test_naps_preserves_causal_position_isolation():
    torch.manual_seed(7)
    module = NAPSPathwaySearch(NAPSConfig(dim=16, steps=2, branches=2)).eval()
    first = torch.randn(1, 6, 16)
    changed_future = first.clone()
    changed_future[:, 4:] += 100.0
    out_a = module(first)
    out_b = module(changed_future)
    assert torch.allclose(out_a[:, :, :, :4], out_b[:, :, :, :4], atol=1e-6)


def test_naps_rejects_wrong_width():
    module = NAPSPathwaySearch(NAPSConfig(dim=16))
    with pytest.raises(ValueError, match="latent width"):
        module(torch.randn(1, 4, 8))


def test_naps_config_rejects_unbounded_or_empty_dimensions():
    with pytest.raises(ValueError):
        NAPSConfig(dim=0)
    with pytest.raises(ValueError):
        NAPSConfig(dim=16, steps=0)
    with pytest.raises(ValueError):
        NAPSConfig(dim=16, branches=0)


def test_naps_state_dict_round_trip_is_deterministic():
    torch.manual_seed(9)
    first = NAPSPathwaySearch(NAPSConfig(dim=16, steps=2, branches=2)).eval()
    second = NAPSPathwaySearch(NAPSConfig(dim=16, steps=2, branches=2)).eval()
    second.load_state_dict(first.state_dict())
    x = torch.randn(1, 5, 16)
    assert torch.equal(first(x), second(x))
