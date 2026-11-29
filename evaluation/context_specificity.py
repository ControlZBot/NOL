"""Offline context-selectivity probe for NOL negative constraints.

For each held-out corruption, compare the marked negative byte under its exact
clean prefix with the same byte under an unrelated held-out clean prefix of the
same length. This is a diagnostic only: no gradients or optimizer updates.
"""
import random
from typing import Dict, List

import torch
import torch.nn.functional as F

BOS, RIGHT_PAD_BYTE = 256, 0


def make_context_specificity_pairs(documents, sample_count, seq_len, seed=2026):
    """Create matched true-context/control-context trials from held-out docs.

    `documents` is a list of (document_id, raw_bytes). At least two documents
    are required so control contexts come from a different held-out document.
    """
    if len(documents) < 2:
        raise ValueError("context-specificity evaluation requires at least two held-out test documents")
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    rng = random.Random(seed)
    pairs: List[Dict] = []
    attempts = 0
    max_attempts = sample_count * 50
    while len(pairs) < sample_count and attempts < max_attempts:
        attempts += 1
        doc_index = rng.randrange(len(documents))
        doc_id, raw = documents[doc_index]
        if len(raw) < seq_len:
            continue
        start = rng.randrange(0, len(raw) - seq_len + 1)
        segment = raw[start:start + seq_len]
        from data.corruption import CORRUPTION_FAMILIES, corrupt_bytes
        corrupted, mask, family = corrupt_bytes(segment, rng, CORRUPTION_FAMILIES)
        changed = [i for i, is_changed in enumerate(mask) if is_changed]
        if not changed:
            continue
        position = changed[0]
        # Exclude first-byte changes: a non-empty prefix is needed for a useful control.
        if position == 0:
            continue
        true_prefix = segment[:position]

        control_index = rng.choice([i for i in range(len(documents)) if i != doc_index])
        control_id, control_raw = documents[control_index]
        if len(control_raw) < len(true_prefix):
            continue
        control_start = rng.randrange(0, len(control_raw) - len(true_prefix) + 1)
        control_prefix = control_raw[control_start:control_start + len(true_prefix)]

        pairs.append({
            "true_context": [BOS, *true_prefix],
            "control_context": [BOS, *control_prefix],
            "negative_byte": int(corrupted[position]),
            "original_byte": int(segment[position]),
            "position": position,
            "family": family,
            "source_document": str(doc_id),
            "control_document": str(control_id),
        })
    if len(pairs) < sample_count:
        raise RuntimeError(
            f"Could only construct {len(pairs)} of {sample_count} pairs; "
            "provide longer, diverse held-out documents or reduce sample_count"
        )
    return pairs


@torch.no_grad()
def _score_contexts(model, contexts, targets, batch_size=8, device=None):
    if not contexts:
        raise ValueError("contexts must not be empty")
    device = device or next(model.parameters()).device
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    scores = []
    was_training = model.training
    model.eval()
    try:
        for start in range(0, len(contexts), batch_size):
            ctx_batch = contexts[start:start + batch_size]
            target_batch = targets[start:start + batch_size]
            lengths = [len(context) for context in ctx_batch]
            width = max(lengths)
            ids = torch.full((len(ctx_batch), width), RIGHT_PAD_BYTE, dtype=torch.long, device=device)
            for row, context in enumerate(ctx_batch):
                ids[row, :len(context)] = torch.tensor(context, dtype=torch.long, device=device)
            logits = model(ids).float()
            log_probs = F.log_softmax(logits, dim=-1)
            rows = torch.arange(len(ctx_batch), device=device)
            positions = torch.tensor(lengths, device=device) - 1
            target_ids = torch.tensor(target_batch, dtype=torch.long, device=device)
            scores.extend(log_probs[rows, positions, target_ids].cpu().tolist())
        return scores
    finally:
        model.train(was_training)


@torch.no_grad()
def evaluate_context_specificity(model, pairs, batch_size=8, device=None):
    if not pairs:
        raise ValueError("pairs must not be empty")
    true_contexts = [pair["true_context"] for pair in pairs]
    control_contexts = [pair["control_context"] for pair in pairs]
    targets = [pair["negative_byte"] for pair in pairs]
    true_scores = _score_contexts(model, true_contexts, targets, batch_size, device)
    control_scores = _score_contexts(model, control_contexts, targets, batch_size, device)
    margins = [control - true for true, control in zip(true_scores, control_scores)]
    sorted_margins = sorted(margins)
    median = sorted_margins[len(sorted_margins) // 2]
    return {
        "pairs": len(pairs),
        "mean_negative_log_probability_true_context": sum(true_scores) / len(true_scores),
        "mean_negative_log_probability_control_context": sum(control_scores) / len(control_scores),
        "mean_control_minus_true_log_probability": sum(margins) / len(margins),
        "median_control_minus_true_log_probability": median,
        "fraction_negative_less_likely_in_true_context": sum(m > 0 for m in margins) / len(margins),
        "interpretation": (
            "Positive control-minus-true margin means the same marked byte receives lower probability "
            "in the context where it was designated negative than in an unrelated held-out context. "
            "This probes contextual selectivity; it is not proof of semantic understanding."
        ),
        "training_updates": "none; evaluation only",
        "checkpoint_selection": "not performed",
    }
