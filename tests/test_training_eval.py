import torch
from torch.utils.data import Dataset

from architecture.model import ModelConfig, NOLFieldNetwork
from training.train import evaluate_split


class TinyNegativeDataset(Dataset):
    def __init__(self):
        self.tokens = torch.tensor([
            [256, 1, 2, 3, 4, 5, 6, 7],
            [256, 8, 9, 10, 11, 12, 13, 14],
        ])
        self.masks = torch.tensor([
            [0, 0, 1, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 1, 0, 0, 0],
        ], dtype=torch.bool)

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, index):
        return self.tokens[index], self.masks[index]


def test_evaluation_is_read_only_and_restores_model_mode():
    torch.manual_seed(8)
    model = NOLFieldNetwork(ModelConfig(dim=32, n_layers=1, max_seq_len=8,
                                       local_kernels=(3, 5, 9)))
    model.train()
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    report = evaluate_split(model, TinyNegativeDataset(), batch_size=1,
                            device=torch.device("cpu"), max_batches=4)
    assert report["negative_count"] == 4
    assert report["mean_negative_probability"] >= 0
    assert model.training is True
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])



def test_field_diagnostics_uses_gram_spectrum_and_restores_model_mode():
    from evaluation.diagnostics import field_diagnostics
    model = NOLFieldNetwork(ModelConfig(dim=32, n_layers=1, max_seq_len=8,
                                       local_kernels=(3, 5, 9)))
    model.train()
    tokens = torch.tensor([[256, 1, 2, 3, 4]])
    report = field_diagnostics(model, tokens, max_vectors=4)
    assert model.training is True
    assert 0.0 <= report["effective_rank_fraction"] <= 1.0
