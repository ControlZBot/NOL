"""Checkpointable random sampler for exact single-process data-order recovery.

For deterministic mid-epoch resume, use DataLoader(num_workers=0). Worker
prefetching advances a sampler ahead of batches consumed by the optimizer.
"""
from typing import Iterator, Optional

import torch
from torch.utils.data import Sampler


class StatefulRandomSampler(Sampler[int]):
    def __init__(self, data_source, generator: Optional[torch.Generator] = None):
        self.data_source = data_source
        self.generator = generator if generator is not None else torch.Generator()
        self.order = None
        self.cursor = 0

    def __iter__(self) -> Iterator[int]:
        if self.order is None or self.cursor >= len(self.order):
            self.order = torch.randperm(len(self.data_source), generator=self.generator).tolist()
            self.cursor = 0
        while self.cursor < len(self.order):
            index = self.order[self.cursor]
            self.cursor += 1
            yield index

    def __len__(self):
        return len(self.data_source)

    def state_dict(self):
        return {"order": self.order, "cursor": self.cursor}

    def load_state_dict(self, state):
        order = state.get("order")
        cursor = int(state.get("cursor", 0))
        if order is not None:
            if len(order) != len(self.data_source):
                raise ValueError("sampler checkpoint dataset length does not match current dataset")
            if sorted(order) != list(range(len(self.data_source))):
                raise ValueError("sampler checkpoint permutation is invalid")
            if not 0 <= cursor <= len(order):
                raise ValueError("sampler checkpoint cursor is out of range")
        self.order = order
        self.cursor = cursor



class ConstraintCurriculumSampler(StatefulRandomSampler):
    """Checkpointable sampler that gradually admits higher-mask-density rows.

    Difficulty is supplied by the caller (the trainer uses negative-byte
    frequency/rarity). It is only a sampling proxy, not semantic difficulty.
    The sampler never changes or fabricates labels.
    """
    def __init__(
        self, data_source, difficulty, generator=None, *,
        initial_fraction=0.25, progress=0.0,
    ):
        super().__init__(data_source, generator)
        if len(difficulty) != len(data_source):
            raise ValueError("difficulty length must match data source")
        if not 0.0 < float(initial_fraction) <= 1.0:
            raise ValueError("initial_fraction must be in (0, 1]")
        self.difficulty = [float(value) for value in difficulty]
        self.initial_fraction = float(initial_fraction)
        self.progress = min(1.0, max(0.0, float(progress)))

    def set_progress(self, progress):
        progress = min(1.0, max(0.0, float(progress)))
        if self.order is not None and self.cursor < len(self.order):
            raise RuntimeError("curriculum progress can only change at an epoch boundary")
        if progress != self.progress:
            self.progress = progress
            self.order = None
            self.cursor = 0

    def __iter__(self):
        if self.order is None or self.cursor >= len(self.order):
            count = max(1, int(round(
                len(self.data_source) *
                (self.initial_fraction + (1.0 - self.initial_fraction) * self.progress)
            )))
            ranked = sorted(range(len(self.data_source)), key=lambda i: (self.difficulty[i], i))
            eligible = ranked[:count]
            permutation = torch.randperm(len(eligible), generator=self.generator).tolist()
            self.order = [eligible[i] for i in permutation]
            self.cursor = 0
        while self.cursor < len(self.order):
            index = self.order[self.cursor]
            self.cursor += 1
            yield index

    def __len__(self):
        count = max(1, int(round(
            len(self.data_source) *
            (self.initial_fraction + (1.0 - self.initial_fraction) * self.progress)
        )))
        return count

    def state_dict(self):
        state = super().state_dict()
        state.update({
            "curriculum_progress": self.progress,
            "curriculum_initial_fraction": self.initial_fraction,
        })
        return state

    def load_state_dict(self, state):
        initial = float(state.get("curriculum_initial_fraction", self.initial_fraction))
        if initial != self.initial_fraction:
            raise ValueError("curriculum initial_fraction differs from checkpoint")
        order = state.get("order")
        cursor = int(state.get("cursor", 0))
        if order is not None:
            if len(order) > len(self.data_source) or len(set(order)) != len(order):
                raise ValueError("curriculum sampler order is invalid")
            if any(not isinstance(i, int) or i < 0 or i >= len(self.data_source) for i in order):
                raise ValueError("curriculum sampler index is out of range")
            if not 0 <= cursor <= len(order):
                raise ValueError("curriculum sampler cursor is out of range")
        self.progress = min(1.0, max(0.0, float(state.get("curriculum_progress", 0.0))))
        self.order = order
        self.cursor = cursor


def create_iterator_preserving_rng(loader):
    """Create a num_workers=0 DataLoader iterator without consuming model RNG.

    PyTorch draws an otherwise-unused worker base seed when an iterator is
    created, even with zero workers. Restoring the CPU RNG keeps mid-epoch
    checkpoint resume aligned with an uninterrupted run.
    """
    rng_state = torch.get_rng_state()
    try:
        return iter(loader)
    finally:
        torch.set_rng_state(rng_state)
