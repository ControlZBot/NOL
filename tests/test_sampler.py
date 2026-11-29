import numpy as np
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


def test_constraint_curriculum_progressively_admits_harder_rows_and_resumes():
    from training.sampler import ConstraintCurriculumSampler
    dataset = list(range(10))
    difficulty = list(range(10))
    generator = torch.Generator().manual_seed(17)
    sampler = ConstraintCurriculumSampler(
        dataset, difficulty, generator, initial_fraction=0.3
    )
    iterator = iter(sampler)
    first = next(iterator)
    state = sampler.state_dict()
    expected_remaining = list(iterator)
    restored = ConstraintCurriculumSampler(
        dataset, difficulty, torch.Generator().manual_seed(999), initial_fraction=0.3
    )
    restored.load_state_dict(state)
    assert list(iter(restored)) == expected_remaining
    assert first in {0, 1, 2}
    assert all(index in {0, 1, 2} for index in [first] + expected_remaining)
    sampler.set_progress(1.0)
    full_order = list(iter(sampler))
    assert sorted(full_order) == list(range(10))



def test_curriculum_rarity_scores_match_across_bounded_chunks():
    from training.train import compute_negative_rarity_difficulty

    class TinyDataset:
        tokens = np.array([
            [256, 65, 66, 67],
            [256, 65, 68, 69],
            [256, 70, 71, 72],
            [256, 70, 73, 74],
        ], dtype=np.uint16)
        masks = np.array([
            [False, True, False, False],
            [False, True, False, False],
            [False, True, False, False],
            [False, False, True, False],
        ], dtype=np.uint8)

        def __len__(self):
            return len(self.tokens)

    dataset = TinyDataset()
    one_chunk = compute_negative_rarity_difficulty(dataset, 256, chunk_size=16)
    one_row_chunks = compute_negative_rarity_difficulty(dataset, 256, chunk_size=1)
    assert np.allclose(one_chunk, one_row_chunks)
    assert one_chunk[0] == one_chunk[1]


def test_curriculum_rarity_rejects_dataset_without_negative_labels():
    import pytest
    from training.train import compute_negative_rarity_difficulty

    class EmptyDataset:
        tokens = np.zeros((2, 4), dtype=np.uint16)
        masks = np.zeros((2, 4), dtype=np.uint8)

        def __len__(self):
            return 2

    with pytest.raises(ValueError, match="no marked negative"):
        compute_negative_rarity_difficulty(EmptyDataset(), 256, chunk_size=1)



def test_dataloader_iterator_creation_does_not_consume_model_rng():
    from torch.utils.data import DataLoader
    from training.sampler import create_iterator_preserving_rng

    torch.manual_seed(456)
    loader = DataLoader([1, 2, 3], batch_size=1, num_workers=0)
    before = torch.get_rng_state().clone()
    iterator = create_iterator_preserving_rng(loader)
    after = torch.get_rng_state()
    assert torch.equal(before, after)
    assert next(iterator).item() == 1
