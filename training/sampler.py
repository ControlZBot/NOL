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
