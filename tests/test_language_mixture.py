import numpy as np
import torch
from torch.utils.data import Dataset

from training.language import EnglishLogicMixture


class TinyDataset(Dataset):
    def __init__(self, value, size):
        self.value = value
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return self.value, index


def test_english_logic_mixture_is_exactly_nineteen_to_one():
    english = TinyDataset("english", 190)
    logic = TinyDataset("logic", 10)
    mixed = EnglishLogicMixture(english, logic)
    values = [mixed[index][0] for index in range(len(mixed))]
    assert values.count("english") == 190
    assert values.count("logic") == 10
    assert len(mixed) == 200



def test_mixture_uses_every_logic_example_even_when_logic_set_is_larger():
    english = TinyDataset("english", 190)
    logic = TinyDataset("logic", 20)
    mixed = EnglishLogicMixture(english, logic, english_per_logic=19)
    values = [mixed[index][0] for index in range(len(mixed))]
    assert values.count("logic") == 20
    assert values.count("english") == 380
