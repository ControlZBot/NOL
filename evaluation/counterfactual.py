"""Offline counterfactual ranking test for NOL's negative-only hypothesis.

For the earliest changed byte in each synthetic corruption, the prefix is exactly
the original clean prefix. Score the original byte and corrupted byte under that
same prefix. This is evaluation-only: no gradients, optimizer, or checkpoint
selection are involved.
"""
import random
from typing import Dict, Iterable, List

import torch
import torch.nn.functional as F

from data.corruption import CORRUPTION_FAMILIES, corrupt_bytes

BOS, RIGHT_PAD_BYTE = 256, 0


def make_counterfactual_pair(clean: bytes, rng: random.Random, families=CORRUPTION_FAMILIES) -> Dict:
    corrupted, mask, family = corrupt_bytes(clean, rng, families)
    changed = [index for index, value in enumerate(mask) if value]
    if not changed:
        raise ValueError("corruption did not produce a negative position")
    first = changed[0]
    # The prefix before the first changed position must be identical in both strings.
    if clean[:first] != corrupted[:first]:
        raise AssertionError("first changed position does not have a shared prefix")
    return {
        "context": [BOS, *clean[:first]],
        "original_byte": int(clean[first]),
        "negative_byte": int(corrupted[first]),
        "position": first,
        "family": family,
    }


@torch.no_grad()
def score_counterfactual_pairs(model, pairs: List[Dict], batch_size=8, device=None):
    if not pairs:
        raise ValueError("no counterfactual pairs supplied")
    device = device or next(model.parameters()).device
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    was_training = model.training
    model.eval()
    original_logps, negative_logps = [], []
    try:
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start:start + batch_size]
            lengths = [len(item["context"]) for item in batch]
            width = max(lengths)
            ids = torch.full((len(batch), width), RIGHT_PAD_BYTE, dtype=torch.long, device=device)
            for row, item in enumerate(batch):
                encoded = torch.tensor(item["context"], dtype=torch.long, device=device)
                ids[row, :len(encoded)] = encoded
            logits = model(ids).float()
            log_probs = F.log_softmax(logits, dim=-1)
            rows = torch.arange(len(batch), device=device)
            last_positions = torch.tensor(lengths, device=device) - 1
            original_ids = torch.tensor([item["original_byte"] for item in batch], device=device)
            negative_ids = torch.tensor([item["negative_byte"] for item in batch], device=device)
            original_logps.extend(log_probs[rows, last_positions, original_ids].cpu().tolist())
            negative_logps.extend(log_probs[rows, last_positions, negative_ids].cpu().tolist())
    finally:
        model.train(was_training)

    margins = [a - b for a, b in zip(original_logps, negative_logps)]
    return {
        "pairs": len(pairs),
        "mean_original_byte_log_probability": sum(original_logps) / len(original_logps),
        "mean_negative_byte_log_probability": sum(negative_logps) / len(negative_logps),
        "mean_counterfactual_margin": sum(margins) / len(margins),
        "fraction_original_byte_ranked_higher": sum(margin > 0 for margin in margins) / len(margins),
        "positive_margin_count": sum(margin > 0 for margin in margins),
        "families": {name: sum(item["family"] == name for item in pairs)
                     for name in sorted({item["family"] for item in pairs})},
        "interpretation": (
            "A positive margin means the model assigns greater probability to the original byte "
            "than to the corrupted byte under their shared prefix. This is an offline diagnostic, "
            "not a training objective or an LLM benchmark."
        ),
    }
