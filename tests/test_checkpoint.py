import pytest
import torch

from architecture.model import ModelConfig, NOLFieldNetwork
from training.checkpoint import save_checkpoint, load_checkpoint


def test_checkpoint_roundtrip_preserves_run_metadata_and_weights(tmp_path):
    model = NOLFieldNetwork(ModelConfig(dim=32, n_layers=1, local_kernels=(3, 5, 9)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    metadata = {"dataset_manifest_sha256": "abc", "seed": 7}
    path = tmp_path / "state.pt"
    save_checkpoint(path, model, optimizer, None, 4, {"model": {}}, 7, metadata=metadata)
    restored = NOLFieldNetwork(ModelConfig(dim=32, n_layers=1, local_kernels=(3, 5, 9)))
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-4)
    state = load_checkpoint(path, restored, restored_optimizer, expected_metadata=metadata)
    assert state["step"] == 4
    assert state["run_metadata"] == metadata
    for left, right in zip(model.parameters(), restored.parameters()):
        assert torch.equal(left, right)


def test_checkpoint_refuses_resume_with_changed_dataset_or_contract(tmp_path):
    model = NOLFieldNetwork(ModelConfig(dim=32, n_layers=1, local_kernels=(3, 5, 9)))
    path = tmp_path / "state.pt"
    save_checkpoint(path, model, torch.optim.AdamW(model.parameters(), lr=1e-4), None, 0, {}, 7, metadata={"dataset": "original"})
    with pytest.raises(ValueError, match="does not match"):
        load_checkpoint(path, model, expected_metadata={"dataset": "changed"})


def test_checkpoint_restores_sampler_cursor_and_next_epoch_order(tmp_path):
    from training.sampler import StatefulRandomSampler

    dataset = list(range(13))
    generator = torch.Generator().manual_seed(123)
    sampler = StatefulRandomSampler(dataset, generator)
    iterator = iter(sampler)
    consumed = [next(iterator) for _ in range(5)]

    model = NOLFieldNetwork(ModelConfig(dim=32, n_layers=1, local_kernels=(3, 5, 9)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    path = tmp_path / "sampler_state.pt"
    metadata = {"dataset": "synthetic-resume-fixture", "seed": 123}
    save_checkpoint(
        path, model, optimizer, None, 2, {"model": {}}, 123,
        loader_generator=generator, sampler=sampler, metadata=metadata,
    )
    expected_remaining = list(iterator)
    expected_next_epoch = list(iter(sampler))

    restored_model = NOLFieldNetwork(ModelConfig(dim=32, n_layers=1, local_kernels=(3, 5, 9)))
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=1e-4)
    restored_generator = torch.Generator().manual_seed(999)
    restored_sampler = StatefulRandomSampler(dataset, restored_generator)
    load_checkpoint(
        path, restored_model, restored_optimizer,
        loader_generator=restored_generator, sampler=restored_sampler,
        expected_metadata=metadata,
    )
    actual_remaining = list(iter(restored_sampler))
    actual_next_epoch = list(iter(restored_sampler))

    assert len(consumed) == 5
    assert actual_remaining == expected_remaining
    assert actual_next_epoch == expected_next_epoch

def test_resume_contract_rejects_changed_training_horizon(tmp_path):
    from training.train import build_resume_contract

    data_dir = tmp_path / "dataset"
    data_dir.mkdir()
    (data_dir / "manifest.json").write_text("{}", encoding="utf-8")
    config = {
        "seed": 7,
        "model": {"dim": 32, "n_layers": 1},
        "objective": {"name": "log_probability_margin"},
        "optimizer": {"lr": 1e-4},
        "training": {
            "batch_size": 1, "grad_accum": 1, "warmup_steps": 0,
            "max_steps": 100, "grad_clip": 1.0, "amp": False,
            "require_first_divergence_negative_policy": False,
            "constraint_curriculum": {"enabled": False},
            "adaptive_negative_pressure": {"enabled": False},
            "gradient_geometry": {"enabled": False},
        },
    }
    dataset_audit = {"status": "passed"}
    metadata = build_resume_contract(config, dataset_audit, data_dir)
    assert metadata["training_contract"]["max_steps"] == 100

    model = NOLFieldNetwork(ModelConfig(dim=32, n_layers=1, local_kernels=(3, 5, 9)))
    path = tmp_path / "horizon.pt"
    save_checkpoint(path, model, torch.optim.AdamW(model.parameters(), lr=1e-4), None, 4, config, 7, metadata=metadata)

    changed_config = {
        **config,
        "training": {**config["training"], "max_steps": 200},
    }
    changed_metadata = build_resume_contract(changed_config, dataset_audit, data_dir)
    with pytest.raises(ValueError, match="does not match"):
        load_checkpoint(path, model, expected_metadata=changed_metadata)



def test_auxiliary_model_state_survives_checkpoint_roundtrip(tmp_path):
    cfg = ModelConfig(dim=16, n_layers=4, local_kernels=(3, 5, 9))
    model = NOLFieldNetwork(cfg)
    expected = {
        key: value.clone()
        for key, value in model.state_dict().items()
        if key.endswith("._field_cache")
    }
    assert len(expected) == 4

    path = tmp_path / "extended-state.pt"
    save_checkpoint(
        path, model, torch.optim.AdamW(model.parameters(), lr=1e-4),
        None, 1, {"model": {}}, 17,
    )
    restored = NOLFieldNetwork(cfg)
    load_checkpoint(path, restored)

    actual = restored.state_dict()
    for key, value in expected.items():
        assert torch.equal(actual[key], value)


def test_legacy_checkpoint_loads_without_fabricating_auxiliary_state(tmp_path):
    cfg = ModelConfig(dim=16, n_layers=4, local_kernels=(3, 5, 9))
    model = NOLFieldNetwork(cfg)
    path = tmp_path / "legacy-state.pt"
    save_checkpoint(
        path, model, torch.optim.AdamW(model.parameters(), lr=1e-4),
        None, 1, {"model": {}}, 17,
    )

    legacy = torch.load(path, map_location="cpu", weights_only=False)
    state_keys = [
        key for key in legacy["model"]
        if key.endswith("._field_cache")
    ]
    assert len(state_keys) == 4
    for key in state_keys:
        del legacy["model"][key]
    torch.save(legacy, path)

    restored = NOLFieldNetwork(cfg)
    load_checkpoint(path, restored)
    restored_state = restored.state_dict()
    assert all(
        torch.count_nonzero(restored_state[key]).item() == 0
        for key in state_keys
    )
