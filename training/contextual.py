"""Minimal, auditable Run #33 trainer for rule-hidden contextual tasks."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import Dataset, DataLoader

from architecture.model import ModelConfig, NOLFieldNetwork
from objectives.procedural import compute_procedural_objective


class ContextualNegativeDataset(Dataset):
    """Optimizer view contains only inputs and explicit forbidden byte IDs."""

    def __init__(self, data_dir, split, *, include_evaluator=False):
        root = Path(data_dir)
        self.tokens = np.load(root / f"contextual_tokens_{split}.npy", mmap_mode="r")
        self.ids = np.load(root / f"contextual_negative_ids_{split}.npy", mmap_mode="r")
        self.mask = np.load(root / f"contextual_negative_mask_{split}.npy", mmap_mode="r")
        if self.tokens.ndim != 2 or self.ids.ndim != 3 or self.mask.shape != self.ids.shape:
            raise ValueError("invalid contextual array shapes")
        if self.ids.shape[:2] != self.tokens.shape:
            raise ValueError("contextual labels do not align with token positions")
        if self.tokens.dtype != np.uint16 or self.ids.dtype != np.uint16 or self.mask.dtype != np.bool_:
            raise TypeError("invalid contextual array dtypes")
        if not np.all(self.tokens[:, 0] == 256) or np.any(self.tokens[:, 1:] > 255):
            raise ValueError("invalid byte/BOS encoding")
        if not np.all(self.mask[:, -1].any(axis=-1)) or self.mask[:, :-1].any():
            raise ValueError("only final query position must carry negative labels")
        metadata = root / f"contextual_constraints_{split}.jsonl"
        evaluator = root / f"contextual_evaluator_{split}.jsonl"
        self.records = [json.loads(x) for x in metadata.read_text().splitlines() if x.strip()]
        if len(self.records) != len(self.tokens):
            raise ValueError("contextual metadata row count mismatch")
        self.legal_masks = None
        eval_records = None
        if include_evaluator:
            eval_records = [json.loads(x) for x in evaluator.read_text().splitlines() if x.strip()]
            if len(eval_records) != len(self.tokens):
                raise ValueError("contextual evaluator row count mismatch")
            self.legal_masks = np.zeros((len(eval_records), 256), dtype=np.bool_)
            for index, record in enumerate(eval_records):
                if (
                    record.get("task_id") != self.records[index].get("task_id")
                    or record.get("context_sha256") != self.records[index].get("context_sha256")
                ):
                    raise ValueError("contextual evaluator row does not match optimizer row")
                legal_states = [int(state) for state in record["legal_next_states"]]
                if not legal_states or len(legal_states) != len(set(legal_states)):
                    raise ValueError("contextual evaluator legal states are empty or duplicated")
                if any(state < 0 or state >= 16 for state in legal_states):
                    raise ValueError("contextual evaluator legal state is outside the alphabet")
                for state in legal_states:
                    self.legal_masks[index, ord("A") + state] = True
                expected_forbidden = sorted(
                    set(range(256)) - {ord("A") + state for state in legal_states}
                )
                actual_forbidden = sorted(
                    int(value) for value in self.ids[index, -1][self.mask[index, -1]]
                )
                if actual_forbidden != expected_forbidden:
                    raise ValueError("contextual evaluator and negative labels disagree")
        self.context_hashes = set()
        for index, record in enumerate(self.records):
            context = record["context"].encode("ascii")
            if context != self.tokens[index, 1:].astype(np.uint8).tobytes():
                raise ValueError(f"context/token mismatch at row {index}")
            digest = __import__("hashlib").sha256(context).hexdigest()
            if digest != record.get("context_sha256") or digest in self.context_hashes:
                raise ValueError(f"context hash mismatch or duplicate at row {index}")
            self.context_hashes.add(digest)
            if record.get("split") != split:
                raise ValueError("contextual split mismatch")
            if any(key in record for key in ("rules", "legal_next_states", "solution_path", "query")):
                raise ValueError("optimizer metadata leaks evaluator-only information")
            demo_count = record.get("demonstration_count")
            if isinstance(demo_count, bool) or not isinstance(demo_count, int) or demo_count < 1:
                raise ValueError("invalid contextual demonstration count")
            segments = record["context"].split(";")
            if len(segments) != demo_count + 2 or segments[-1] != "":
                raise ValueError("context serialization does not match demonstration count")
            for demo_index, segment in enumerate(segments[:-2]):
                fields = segment.split(":")
                if (
                    len(fields) != 3 or fields[0] != f"D{demo_index}"
                    or len(fields[1]) != 3 or fields[1][1] != ">"
                    or len(fields[2]) != 16 or set(fields[2]) - {"0", "1"}
                ):
                    raise ValueError("malformed contextual demonstration record")
            query_fields = segments[-2].split(":")
            if len(query_fields) != 2 or query_fields[0] != "Q" or len(query_fields[1]) != 3 or query_fields[1][1] != ">":
                raise ValueError("query must contain only source and goal, with no rule descriptor or answer")
            actual = sorted(int(x) for x in self.ids[index, -1][self.mask[index, -1]])
            if actual != sorted(record["forbidden_byte_ids"]) or len(actual) != len(set(actual)):
                raise ValueError("contextual negative labels disagree with metadata")
            if len(record["context"]) != len(self.tokens[index]) - 1:
                raise ValueError("context length mismatch")

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, index):
        base = (
            torch.from_numpy(np.array(self.tokens[index], dtype=np.int64)),
            torch.from_numpy(np.array(self.ids[index], dtype=np.int64)),
            torch.from_numpy(np.array(self.mask[index], dtype=np.bool_)),
        )
        if self.legal_masks is None:
            return base
        return (*base, torch.from_numpy(np.array(self.legal_masks[index], dtype=np.bool_)))


@torch.no_grad()
def evaluate_contextual(model, dataset, batch_size, device, objective):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    total_loss = forbidden_mass = legal_mass = correct = 0.0
    count = 0
    was_training = model.training
    model.eval()
    try:
        for tokens, ids, mask, legal in loader:
            tokens, ids, mask, legal = tokens.to(device), ids.to(device), mask.to(device), legal.to(device)
            logits = model(tokens)
            stats = compute_procedural_objective(logits, ids, mask, objective)
            probabilities = logits[:, -1].float().softmax(-1)
            forbidden_counts = torch.zeros_like(probabilities, dtype=torch.int32)
            forbidden_counts.scatter_add_(
                1, ids[:, -1].long(), mask[:, -1].to(torch.int32)
            )
            forbidden = forbidden_counts > 0
            forbidden_mass += float((probabilities * forbidden).sum(-1).sum().cpu())
            legal_mass += float((probabilities * legal).sum(-1).sum().cpu())
            predictions = probabilities.argmax(-1)
            correct += float(legal.gather(1, predictions[:, None]).sum().cpu())
            total_loss += float(stats.loss.cpu()) * tokens.shape[0]
            count += tokens.shape[0]
    finally:
        model.train(was_training)
    return {
        "samples": count,
        "negative_set_loss": total_loss / max(1, count),
        "mean_forbidden_mass": forbidden_mass / max(1, count),
        "mean_legal_mass": legal_mass / max(1, count),
        "top1_legal_accuracy": correct / max(1, count),
    }


def train_contextual(config_path, data_dir):
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    seed = int(config.get("seed", 1337))
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_name = config.get("device", "cpu")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    objective = dict(config.get("objective", {"name": "negative_set_log_odds", "mass_budget": 0.01}))
    model_config = ModelConfig(**config["model"])
    model = NOLFieldNetwork(model_config).to(device)
    train = ContextualNegativeDataset(data_dir, "train")
    validation = ContextualNegativeDataset(data_dir, "validation", include_evaluator=True)
    test = ContextualNegativeDataset(data_dir, "test", include_evaluator=True)
    heldout = ContextualNegativeDataset(data_dir, "held_out_test", include_evaluator=True)
    training = config["training"]
    batch_size = int(training.get("batch_size", 4))
    loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(seed + 11))
    iterator = iter(loader)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config["optimizer"]["lr"]),
        betas=tuple(config["optimizer"].get("betas", [0.9, 0.95])),
        weight_decay=float(config["optimizer"].get("weight_decay", 0.001)),
    )
    max_steps = int(training["max_steps"])
    output = Path(training.get("output_dir", "runs/run33_contextual"))
    output.mkdir(parents=True, exist_ok=True)
    history = []
    for step in range(max_steps):
        try:
            tokens, ids, mask = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            tokens, ids, mask = next(iterator)
        tokens, ids, mask = tokens.to(device), ids.to(device), mask.to(device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(tokens)
        stats = compute_procedural_objective(logits, ids, mask, objective)
        if not torch.isfinite(stats.loss):
            raise FloatingPointError(f"non-finite contextual loss at step {step}")
        stats.loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(training.get("grad_clip", 1.0))
        )
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(f"non-finite contextual gradient at step {step}")
        gradient_norm_value = float(grad_norm.detach().cpu())
        update_applied = gradient_norm_value > 0.0
        # A zero-signal batch must not trigger AdamW weight decay or stale
        # optimizer momentum; no update is applied without negative gradient.
        if update_applied:
            optimizer.step()
        row = {"step": step, "train_loss": float(stats.loss.detach().cpu()),
               "train_forbidden_mass": float(stats.negative_mass.cpu()),
               "gradient_norm_pre_clip": gradient_norm_value,
               "gradient_was_clipped": gradient_norm_value > float(training.get("grad_clip", 1.0)),
               "optimizer_update_applied": update_applied}
        interval = int(training.get("eval_every", 0))
        if interval and (step + 1) % interval == 0:
            row["validation"] = evaluate_contextual(model, validation, batch_size, device, objective)
        history.append(row)
    report = {
        "experiment": "run33_rule_hidden_contextual_inference",
        "seed": seed, "objective": objective,
        "training_examples": len(train), "validation_examples": len(validation),
        "test_examples": len(test), "held_out_rule_examples": len(heldout),
        "sequence_length": int(train.tokens.shape[1]),
        "demonstrations_per_context": int(train.records[0]["demonstration_count"]),
        "model": model.architecture_report(),
        "metrics": {
            "validation": evaluate_contextual(model, validation, batch_size, device, objective),
            "test": evaluate_contextual(model, test, batch_size, device, objective),
            "held_out_rules": evaluate_contextual(model, heldout, batch_size, device, objective),
        },
        "training_history": history,
        "optimizer_update_count": sum(bool(row["optimizer_update_applied"]) for row in history),
        "zero_gradient_steps": sum(not bool(row["optimizer_update_applied"]) for row in history),
        "gradient_clipped_steps": sum(bool(row["gradient_was_clipped"]) for row in history),
        "positive_targets_used_for_optimization": False,
        "rule_descriptors_visible_to_optimizer": False,
        "checkpoint_selection": "fixed final step; validation is diagnostic only in this initial implementation",
    }
    torch.save({"model": model.state_dict(), "config": config, "seed": seed},
               output / "checkpoint_final.pt")
    (output / "test_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
