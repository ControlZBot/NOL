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
