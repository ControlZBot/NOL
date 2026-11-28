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



class BalancedConstraintCurriculumSampler(StatefulRandomSampler):
    """Difficulty curriculum that preserves equal sampling across rule signatures.

    Difficulty is a caller-supplied proxy. Rows are ranked within each rule
    signature, then the same fraction of each signature is admitted. This
    prevents an easy-first curriculum from silently dropping entire rules.
    """
    def __init__(
        self, data_source, difficulty, groups, generator=None, *,
        initial_fraction=0.25, progress=0.0,
    ):
        super().__init__(data_source, generator)
        if len(difficulty) != len(data_source) or len(groups) != len(data_source):
            raise ValueError("difficulty and groups must match data source length")
        if not 0.0 < float(initial_fraction) <= 1.0:
            raise ValueError("initial_fraction must be in (0, 1]")
        self.difficulty = [float(value) for value in difficulty]
        if any(not torch.isfinite(torch.tensor(value)) for value in self.difficulty):
            raise ValueError("difficulty values must be finite")
        self.groups = {}
        for index, group in enumerate(groups):
            self.groups.setdefault(str(group), []).append(index)
        if not self.groups or any(not values for values in self.groups.values()):
            raise ValueError("curriculum requires non-empty groups")
        counts = {len(values) for values in self.groups.values()}
        if len(counts) != 1:
            raise ValueError("balanced curriculum requires equal examples per group")
        self.initial_fraction = float(initial_fraction)
        self.progress = min(1.0, max(0.0, float(progress)))

    def _eligible_count(self):
        group_size = len(next(iter(self.groups.values())))
        fraction = self.initial_fraction + (1.0 - self.initial_fraction) * self.progress
        return max(1, min(group_size, int(round(group_size * fraction))))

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
            count = self._eligible_count()
            selected = []
            for indices in self.groups.values():
                tie_order = torch.randperm(len(indices), generator=self.generator).tolist()
                shuffled = [indices[position] for position in tie_order]
                # Stable sorting randomizes ties while still prioritizing the
                # lower-difficulty proxy values.
                ranked = sorted(shuffled, key=lambda i: self.difficulty[i])
                selected.extend(ranked[:count])
            permutation = torch.randperm(len(selected), generator=self.generator).tolist()
            self.order = [selected[i] for i in permutation]
            self.cursor = 0
        while self.cursor < len(self.order):
            index = self.order[self.cursor]
            self.cursor += 1
            yield index

    def __len__(self):
        return self._eligible_count() * len(self.groups)

    def state_dict(self):
        state = super().state_dict()
        state.update({
            "curriculum_progress": self.progress,
            "curriculum_initial_fraction": self.initial_fraction,
            "curriculum_group_count": len(self.groups),
            "curriculum_group_size": len(next(iter(self.groups.values()))),
        })
        return state

    def load_state_dict(self, state):
        if float(state.get("curriculum_initial_fraction", self.initial_fraction)) != self.initial_fraction:
            raise ValueError("curriculum initial_fraction differs from checkpoint")
        if int(state.get("curriculum_group_count", len(self.groups))) != len(self.groups):
            raise ValueError("curriculum group count differs from checkpoint")
        if int(state.get("curriculum_group_size", len(next(iter(self.groups.values()))))) != len(next(iter(self.groups.values()))):
            raise ValueError("curriculum group size differs from checkpoint")
        progress = min(1.0, max(0.0, float(state.get("curriculum_progress", 0.0))))
        self.progress = progress
        order = state.get("order")
        cursor = int(state.get("cursor", 0))
        if order is not None:
            if len(order) != self._eligible_count() * len(self.groups) or len(set(order)) != len(order):
                raise ValueError("balanced curriculum sampler order is invalid")
            if any(not isinstance(i, int) or i < 0 or i >= len(self.data_source) for i in order):
                raise ValueError("curriculum sampler index is out of range")
        if not 0 <= cursor <= (len(order) if order is not None else 0):
            raise ValueError("curriculum sampler cursor is out of range")
        self.order = order
        self.cursor = cursor
