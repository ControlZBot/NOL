import torch
from torch import nn
from architecture.model import ModelConfig, NOLFieldNetwork


def test_model_shapes_and_tied_embeddings():
    cfg = ModelConfig(vocab_size=257, dim=64, n_layers=2, ffn_mult=2,
                     max_seq_len=32, local_kernels=(3, 5, 9))
    model = NOLFieldNetwork(cfg)
    x = torch.randint(0, 257, (2, 16))
    y = model(x)
    assert y.shape == (2, 16, 256)
    assert model.readout is None


def test_architecture_is_not_a_transformer():
    model = NOLFieldNetwork(ModelConfig(dim=64, n_layers=1, local_kernels=(3, 5, 9)))
    assert not any(isinstance(m, (nn.MultiheadAttention, nn.TransformerEncoderLayer,
                                  nn.TransformerDecoderLayer)) for m in model.modules())
    report = model.architecture_report()
    assert report["uses_self_attention"] is False
    assert report["uses_transformer_blocks"] is False
    assert report["uses_prefix_associative_memory"] is True
    assert report["uses_subtractive_inhibitory_stream"] is True


def test_future_tokens_do_not_change_earlier_outputs():
    torch.manual_seed(7)
    model = NOLFieldNetwork(ModelConfig(vocab_size=257, dim=64, n_layers=2,
                                        max_seq_len=32, local_kernels=(3, 5, 9)))
    model.eval()
    original = torch.randint(0, 257, (1, 16))
    changed = original.clone()
    changed[:, 10:] = torch.randint(0, 257, changed[:, 10:].shape)
    with torch.no_grad():
        a = model(original)
        b = model(changed)
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-6, rtol=1e-5)


def test_checkpoint_layers_match_regular_forward():
    torch.manual_seed(3)
    cfg_a = ModelConfig(dim=64, n_layers=2, local_kernels=(3, 5, 9), checkpoint_layers=False)
    cfg_b = ModelConfig(dim=64, n_layers=2, local_kernels=(3, 5, 9), checkpoint_layers=True)
    a, b = NOLFieldNetwork(cfg_a), NOLFieldNetwork(cfg_b)
    b.load_state_dict(a.state_dict())
    x = torch.randint(0, 257, (1, 12))
    a.train(); b.train()
    ya, yb = a(x), b(x)
    assert torch.allclose(ya, yb, atol=1e-6, rtol=1e-5)
    yb.float().square().mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in b.parameters())


def test_field_trace_exposes_custom_stream_diagnostics():
    model = NOLFieldNetwork(ModelConfig(dim=64, n_layers=2, local_kernels=(3, 5, 9)))
    x = torch.randint(0, 257, (1, 12))
    with torch.no_grad():
        features, trace = model.inspect_fields(x)
    assert features.shape == (1, 12, 64)
    assert len(trace) == 2
    assert "inhibition_to_unconstrained_ratio" in trace[0]
    assert all(torch.isfinite(torch.tensor(v)) for layer in trace for v in layer.values())


def test_architecture_component_ablations_remain_causal_and_trainable():
    cfg = ModelConfig(dim=64, n_layers=2, local_kernels=(3, 5, 9),
                      use_local_field=False, use_prefix_memory=True,
                      use_inhibitory_stream=False)
    model = NOLFieldNetwork(cfg)
    x = torch.randint(0, 257, (2, 16))
    logits = model(x)
    assert logits.shape == (2, 16, 256)
    logits.float().square().mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    report = model.architecture_report()
    assert report["uses_local_multiscale_field"] is False
    assert report["uses_prefix_associative_memory"] is True
    assert report["uses_subtractive_inhibitory_stream"] is False


def test_model_rejects_extra_output_input_symbols():
    import pytest
    with pytest.raises(ValueError, match="exactly 257"):
        ModelConfig(vocab_size=258)
    with pytest.raises(ValueError, match="exactly 256"):
        ModelConfig(output_vocab_size=257)


def test_inhibitory_intervention_reports_per_layer_causal_effect():
    torch.manual_seed(19)
    model = NOLFieldNetwork(ModelConfig(dim=64, n_layers=2, local_kernels=(3, 5, 9)))
    model.eval()
    x = torch.randint(0, 257, (1, 12))
    rows = model.inspect_inhibitory_interventions(x)
    assert len(rows) == 2
    assert [row["layer"] for row in rows] == [0, 1]
    for row in rows:
        assert row["feature_delta_rms"] >= 0
        assert row["logit_delta_rms"] >= 0
        assert row["mean_output_kl"] >= 0
        assert all(torch.isfinite(torch.tensor(value)) for key, value in row.items() if key != "layer")
    assert model.training is False


def test_inhibitory_intervention_is_zero_when_stream_is_absent():
    model = NOLFieldNetwork(ModelConfig(dim=64, n_layers=2, local_kernels=(3, 5, 9),
                                        use_inhibitory_stream=False))
    x = torch.randint(0, 257, (1, 12))
    rows = model.inspect_inhibitory_interventions(x)
    assert all(row["feature_delta_rms"] == 0.0 and row["mean_output_kl"] == 0.0 for row in rows)



def test_unified_constraint_field_is_integrated_and_causal():
    torch.manual_seed(29)
    cfg = ModelConfig(dim=64, n_layers=2, max_seq_len=32, local_kernels=(3, 5, 9),
                      use_unified_constraint_field=True)
    model = NOLFieldNetwork(cfg).eval()
    original = torch.randint(0, 257, (1, 16))
    changed = original.clone()
    changed[:, 10:] = torch.randint(0, 257, changed[:, 10:].shape)
    with torch.no_grad():
        a = model(original)
        b = model(changed)
        _, traces = model.inspect_fields(original)
    assert a.shape == (1, 16, 256)
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-6, rtol=1e-5)
    assert "constraint_delta_rms" in traces[0]
    assert "conflict_mean" in traces[0]
    assert "competition_entropy" in traces[0]
    assert all(torch.isfinite(torch.tensor(v)) for row in traces for v in row.values())
    report = model.architecture_report()
    assert report["uses_unified_constraint_field"] is True
    assert "conflict_detection" in report["constraint_subsystems"]


def test_unified_constraint_field_can_be_disabled_for_ablation():
    cfg = ModelConfig(dim=64, n_layers=1, local_kernels=(3, 5, 9),
                      use_unified_constraint_field=False)
    model = NOLFieldNetwork(cfg)
    x = torch.randint(0, 257, (1, 12))
    logits = model(x)
    logits.float().square().mean().backward()
    assert logits.shape == (1, 12, 256)
    assert model.architecture_report()["constraint_subsystems"] == []



def test_model_config_rejects_invalid_multiscale_and_numeric_settings():
    import pytest
    with pytest.raises(ValueError, match="strictly increasing"):
        ModelConfig(dim=32, n_layers=1, local_kernels=(9, 3))
    with pytest.raises(ValueError, match="memory_eps"):
        ModelConfig(dim=32, n_layers=1, memory_eps=0.0)
    with pytest.raises(ValueError, match="dropout"):
        ModelConfig(dim=32, n_layers=1, dropout=1.0)


def test_constraint_field_rejects_invalid_group_and_window_settings():
    import pytest
    from architecture.constraint_field import UnifiedConstraintField
    with pytest.raises(ValueError, match="groups"):
        UnifiedConstraintField(dim=32, groups=0)
    with pytest.raises(ValueError, match="strictly increasing"):
        UnifiedConstraintField(dim=32, windows=(9, 3))
