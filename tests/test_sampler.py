import torch
from training.sampler import StatefulRandomSampler


def test_stateful_sampler_restores_remaining_mid_epoch_order():
    dataset = list(range(17))
    generator = torch.Generator().manual_seed(123)
    sampler = StatefulRandomSampler(dataset, generator)
    iterator = iter(sampler)
    consumed = [next(iterator) for _ in range(6)]
    state = sampler.state_dict()
    expected_remaining = list(iterator)

    restored_generator = torch.Generator().manual_seed(999)
    restored = StatefulRandomSampler(dataset, restored_generator)
    restored.load_state_dict(state)
    actual_remaining = list(iter(restored))

    assert len(consumed) == 6
    assert actual_remaining == expected_remaining
    assert len(set(consumed + actual_remaining)) == len(dataset)


def test_stateful_sampler_starts_new_permutation_after_epoch():
    dataset = list(range(9))
    generator = torch.Generator().manual_seed(7)
    sampler = StatefulRandomSampler(dataset, generator)
    first_epoch = list(iter(sampler))
    second_epoch = list(iter(sampler))
    assert sorted(first_epoch) == list(range(9))
    assert sorted(second_epoch) == list(range(9))
    assert first_epoch != second_epoch
