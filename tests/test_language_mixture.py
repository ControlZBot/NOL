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



def test_language_evaluator_reports_allowed_and_forbidden_mass():
    import torch
    from torch import nn
    from training.language import evaluate_language_dataset

    class TinyConstraintDataset(Dataset):
        def __len__(self):
            return 4

        def __getitem__(self, index):
            tokens = torch.tensor([256, 32, 97, 98], dtype=torch.long)
            negative_ids = torch.tensor([[1, 2]], dtype=torch.long)
            negative_mask = torch.tensor([[True, True]], dtype=torch.bool)
            return tokens, negative_ids, negative_mask

    class UniformModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = nn.Parameter(torch.zeros(256))

        def forward(self, tokens):
            return self.bias.view(1, 1, 256).expand(tokens.shape[0], tokens.shape[1], 256)

    model = UniformModel()
    metrics = evaluate_language_dataset(
        model, TinyConstraintDataset(), batch_size=2, device=torch.device("cpu"),
        objective_config={"name": "negative_set_log_odds", "mass_budget": 0.01},
    )
    assert metrics["samples"] == 4
    assert abs(metrics["mean_forbidden_mass"] + metrics["mean_allowed_mass"] - 1.0) < 1e-6
    assert metrics["top1_allowed_accuracy"] == 1.0
    assert metrics["unique_top1_bytes"] == 1



def test_mixture_length_is_divisible_by_eight_for_distributed_sampling():
    english = TinyDataset("english", 191)
    logic = TinyDataset("logic", 11)
    mixed = EnglishLogicMixture(english, logic, english_per_logic=99)
    assert len(mixed) % 8 == 0
    values = [mixed[index][0] for index in range(len(mixed))]
    assert values.count("logic") * 99 == values.count("english")
