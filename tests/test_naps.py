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


def test_naps_reuses_exact_ncf_layer_parameters():
    from architecture.model import ModelConfig, NOLFieldNetwork

    torch.manual_seed(31)
    model = NOLFieldNetwork(ModelConfig(dim=16, n_layers=2, max_seq_len=16, local_kernels=(3, 5, 9)))
    naps = model.make_naps(layer_index=0, steps=2, branches=3)
    assert naps.uses_shared_transition
    assert naps._shared_transition is model.layers[0]
    state = torch.randn(2, 5, 16, requires_grad=True)
    trajectory = naps(state)
    assert trajectory.shape == (3, 2, 3, 5, 16)
    trajectory[-1].square().mean().backward()
    assert model.layers[0].field_projection.weight.grad is not None
    assert torch.isfinite(model.layers[0].field_projection.weight.grad).all()


def test_ncfn_exposes_real_activation_trace_and_feature_intervention():
    from architecture.model import ModelConfig, NOLFieldNetwork

    model = NOLFieldNetwork(ModelConfig(dim=16, n_layers=2, max_seq_len=16, local_kernels=(3, 5, 9)))
    tokens = torch.tensor([[256, 1, 2, 3]])
    trace = model.forward_activation_trace(tokens)
    assert trace.shape == (3, 1, 4, 16)
    result = model.inspect_feature_intervention(
        tokens, layer_index=0, feature_indices=[0, 3], scale=0.0
    )
    assert result["feature_delta_rms"] >= 0.0
    assert result["logit_delta_rms"] >= 0.0



def test_naps_activation_summary_keeps_per_branch_step_deltas():
    module = NAPSPathwaySearch(NAPSConfig(dim=16, steps=3, branches=4))
    trajectory = module(torch.randn(2, 5, 16))
    summary = module.activation_summary(trajectory)
    assert summary["mean"].shape == (4, 2, 4)
    assert summary["step_delta_rms"].shape == (3, 2, 4)



def test_naps_branch_parameters_follow_the_owning_model_device():
    from architecture.model import ModelConfig, NOLFieldNetwork
    model = NOLFieldNetwork(
        ModelConfig(dim=16, n_layers=1, max_seq_len=8, local_kernels=(3, 5, 9))
    ).to("meta")
    naps = model.make_naps(steps=1, branches=2)
    assert naps.branch_codes.device.type == "meta"
    assert naps._shared_transition is model.layers[0]
