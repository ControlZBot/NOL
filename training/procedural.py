"""Unified-trainer backend for procedural sparse negative-only datasets."""
from __future__ import annotations

import hashlib
from contextlib import contextmanager
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import Dataset, DataLoader

from architecture.model import ModelConfig, NOLFieldNetwork
from data.procedural_constraints import SYMBOLS, TransitionRules, verify_negative_labels, shortest_path_next_states
from data.audit import sha256_file
from objectives.procedural import compute_procedural_objective
from training.amp import make_grad_scaler
from training.gradient_clipping import clip_gradients_
from training.checkpoint import save_checkpoint, load_checkpoint
from training.sampler import (
    StatefulRandomSampler, BalancedConstraintCurriculumSampler,
    create_iterator_preserving_rng,
)


@contextmanager
def _temporary_eval_mode(model):
    was_training = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(was_training)


class ProceduralNegativeDataset(Dataset):
    """Rows contain byte context plus a sparse set of forbidden next bytes."""

    def __init__(self, data_dir: str | Path, split: str):
        root = Path(data_dir)
        self.tokens = np.load(root / f"tokens_{split}.npy", mmap_mode="r")
        self.ids = np.load(root / f"negative_class_ids_{split}.npy", mmap_mode="r")
        self.mask = np.load(root / f"negative_id_mask_{split}.npy", mmap_mode="r")
        if self.tokens.ndim != 2 or self.ids.ndim != 3:
            raise ValueError(f"invalid procedural token/label array ranks in {split}")
        if self.mask.shape != self.ids.shape:
            raise ValueError(f"negative mask does not align with sparse labels in {split}")
        self.constrained_position_indices = tuple(
            int(value) for value in np.flatnonzero(self.mask.any(axis=(0, 2)))
        )
        if self.ids.shape[:2] != self.tokens.shape:
            raise ValueError(f"sparse labels do not align with token inputs in {split}")
        if self.tokens.dtype != np.uint16 or self.ids.dtype != np.uint16 or self.mask.dtype != np.bool_:
            raise TypeError(f"invalid procedural array dtypes in {split}")
        if not np.all(self.tokens[:, 0] == 256) or np.any(self.tokens[:, 1:] > 255):
            raise ValueError(f"invalid byte/BOS token encoding in {split}")
        if not np.all(self.mask[:, -1].any(axis=-1)):
            raise ValueError(f"each procedural sample needs a negative set at the final full-context position in {split}")
        selected = self.ids[self.mask]
        if selected.size and (selected.min() < 0 or selected.max() > 255):
            raise ValueError(f"forbidden class ID outside byte vocabulary in {split}")
        metadata_path = root / f"constraints_{split}.jsonl"
        if not metadata_path.exists():
            raise FileNotFoundError(f"missing procedural training metadata: {metadata_path.name}")
        records = [json.loads(line) for line in metadata_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.legal_class_ids = []
        self.state_alphabet_ids = []
        self.rule_signatures = set()
        self.rule_signature_by_sample = []
        self.rule_descriptor_by_sample = []
        self.rule_step_values_by_sample = []
        self.context_hashes = set()
        if len(records) != len(self.tokens):
            raise ValueError(f"procedural metadata row count mismatch in {split}")
        for index, record in enumerate(records):
            context = str(record.get("context", "")).encode("utf-8")
            if context != self.tokens[index, 1:].astype(np.uint8).tobytes():
                raise ValueError(f"procedural context/token mismatch in {split} row {index}")
            context_digest = hashlib.sha256(context).hexdigest()
            if context_digest in self.context_hashes:
                raise ValueError(f"duplicate procedural context in {split} row {index}")
            self.context_hashes.add(context_digest)
            if record.get("split") != split:
                raise ValueError(f"procedural split metadata mismatch in {split} row {index}")
            if bool(self.mask[index, :-1].any()):
                raise ValueError(f"procedural negatives must be attached to the final context position in {split}")
            actual = sorted(int(value) for value in self.ids[index, -1][self.mask[index, -1]])
            declared = sorted(int(value) for value in record.get("forbidden_next_byte_ids", []))
            if actual != declared or len(actual) != len(set(actual)):
                raise ValueError(f"procedural sparse labels disagree with metadata in {split} row {index}")
            rule_data = record.get("rules")
            if not isinstance(rule_data, dict):
                raise ValueError(f"procedural row lacks explicit rule provenance in {split}")
            rules = TransitionRules(
                # Pass raw JSON values through the strict dataclass validator.
                # Casting here first would silently turn tampered values such as
                # 2.5 into 2 and weaken the dataset's rule-provenance audit.
                state_count=rule_data["state_count"],
                step_sizes=tuple(rule_data["step_sizes"]),
                require_even_source_for_step=rule_data.get("require_even_source_for_step"),
            )
            raw_source_state = record["source_state"]
            source_state = int(raw_source_state)
            if isinstance(raw_source_state, bool) or source_state != raw_source_state:
                raise ValueError(f"procedural source state must be an integer in {split} row {index}")
            if not 0 <= source_state < rules.state_count:
                raise ValueError(f"procedural source state outside rule alphabet in {split} row {index}")
            step_a = rules.step_sizes[0]
            step_b = rules.step_sizes[1] if len(rules.step_sizes) > 1 else 0
            even_step = rules.require_even_source_for_step
            expected_prefix = (
                f"N={rules.state_count:02d};D={step_a:02d},{step_b:02d};"
                f"E={even_step if even_step is not None else -1:02d};"
                f"S={SYMBOLS[source_state]};G="
            )
            state_symbol_to_index = {ord(symbol): state for state, symbol in enumerate(SYMBOLS[:rules.state_count])}
            expected_prefix_bytes = expected_prefix.encode("utf-8")
            if not context.startswith(expected_prefix_bytes) or not context.endswith(b";"):
                raise ValueError(f"procedural context does not encode its declared rule/source in {split} row {index}")
            goal_symbol = context[len(expected_prefix_bytes):-1]
            if (
                len(goal_symbol) != 1
                or goal_symbol[0] not in state_symbol_to_index
                or state_symbol_to_index.get(goal_symbol[0]) == source_state
            ):
                raise ValueError(f"procedural context goal is outside the task alphabet in {split} row {index}")
            goal_state = state_symbol_to_index[goal_symbol[0]]
            raw_goal_state = record.get("goal_state")
            if isinstance(raw_goal_state, bool) or raw_goal_state != goal_state:
                raise ValueError(f"procedural goal metadata/context mismatch in {split} row {index}")
            legal_states = shortest_path_next_states(rules, source_state, goal_state)
            if not legal_states:
                raise ValueError(f"procedural task has no shortest-path successor in {split} row {index}")
            legal_class_ids = tuple(ord(SYMBOLS[state]) for state in legal_states)
            expected_forbidden_ids = sorted(set(range(256)) - set(legal_class_ids))
            if actual != expected_forbidden_ids:
                raise ValueError(
                    f"procedural forbidden set is incomplete or goal-invalid in {split} row {index}"
                )
            forbidden_states = [
                state_symbol_to_index[value] for value in actual
                if value in state_symbol_to_index
            ]
            expected_forbidden_states = [
                state for state in range(rules.state_count) if state not in legal_states
            ]
            if sorted(forbidden_states) != expected_forbidden_states:
                raise ValueError(f"procedural in-alphabet forbidden set is invalid in {split} row {index}")
            if not verify_negative_labels(rules, source_state, forbidden_states, goal_state):
                raise ValueError(f"procedural negative label violates goal constraint in {split} row {index}")
            expected_hash = hashlib.sha256(
                json.dumps(rule_data, sort_keys=True).encode("utf-8")
            ).hexdigest()
            if record.get("rule_sha256") != expected_hash:
                raise ValueError(f"procedural rule hash mismatch in {split} row {index}")
            self.rule_signatures.add(expected_hash)
            self.rule_signature_by_sample.append(expected_hash)
            step_label = ",".join(f"{value:02d}" for value in rules.step_sizes)
            even_label = (
                rules.require_even_source_for_step
                if rules.require_even_source_for_step is not None else "none"
            )
            self.rule_descriptor_by_sample.append(
                f"N={rules.state_count};steps={step_label};even_source_step={even_label}"
            )
            self.rule_step_values_by_sample.append(tuple(rules.step_sizes))
            self.legal_class_ids.append(legal_class_ids)
            self.state_alphabet_ids.append(tuple(
                ord(SYMBOLS[state]) for state in range(rules.state_count)
            ))

    def __len__(self):
        return int(self.tokens.shape[0])

    def __getitem__(self, index):
        return (
            torch.from_numpy(np.array(self.tokens[index], dtype=np.int64)),
            torch.from_numpy(np.array(self.ids[index], dtype=np.int64)),
            torch.from_numpy(np.array(self.mask[index], dtype=np.bool_)),
        )


def _nonfinite_gradient_parameters(model):
    """Return parameter names whose accumulated gradients contain NaN or Inf.

    Keep the per-parameter checks on device and synchronize once, rather than
    forcing one GPU synchronization for every parameter in the 100M model.
    """
    named_gradients = [
        (name, parameter.grad)
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    ]
    if not named_gradients:
        return []
    finite_flags = torch.stack([
        torch.isfinite(gradient).all()
        for _, gradient in named_gradients
    ]).detach().cpu().tolist()
    return [
        name for (name, _), is_finite in zip(named_gradients, finite_flags)
        if not is_finite
    ]


def _procedural_loss_function(objective):
    """Build a supported strict-negative loss adapter; strings remain compatible."""
    objective_config = (
        {"name": objective} if isinstance(objective, str) else dict(objective)
    )

    def compute(logits, negative_class_ids, negative_id_mask, *, mass_budget=0.01):
        config = dict(objective_config)
        config.setdefault("mass_budget", mass_budget)
        return compute_procedural_objective(
            logits, negative_class_ids, negative_id_mask, config
        )

    return compute


def evaluate_procedural(
    model, dataset, batch_size: int, device, max_batches=None,
    mass_budget: float = 0.01, objective_name: str = "negative_set_mass",
    objective_config: dict | None = None,
):
    """Evaluate constraint satisfaction and output collapse at supervised positions."""
    if dataset is None:
        return {"status": "unavailable"}
    loss_function = _procedural_loss_function(
        objective_config if objective_config is not None else objective_name
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    mass_sum = 0.0
    max_mass = 0.0
    active_sum = 0.0
    position_count = 0
    negative_count = 0
    entropy_sum = 0.0
    legal_mass_sum = 0.0
    out_of_alphabet_mass_sum = 0.0
    illegal_in_alphabet_mass_sum = 0.0
    top1_legal_sum = 0.0
    top1_confidence_sum = 0.0
    legal_class_count_sum = 0.0
    loss_sum = 0.0
    top1_class_counts = torch.zeros(256, dtype=torch.long)
    forbidden_mass_values = []
    legal_mass_values = []
    top1_confidence_values = []
    top1_correctness_values = []
    entropy_values = []
    calibration_abs_error_sum = 0.0
    position_mass_sums = {}
    per_rule = {}
    batches = 0
    sample_offset = 0
    with _temporary_eval_mode(model), torch.no_grad():
        for index, (tokens, ids, mask) in enumerate(loader):
            if max_batches is not None and index >= max_batches:
                break
            tokens, ids, mask = tokens.to(device), ids.to(device), mask.to(device)
            logits = model(tokens).float()
            probabilities = logits.softmax(-1)
            valid_positions = mask.any(dim=-1)
            rows = torch.arange(logits.shape[0], device=device)[:, None, None].expand_as(ids)
            cols = torch.arange(logits.shape[1], device=device)[None, :, None].expand_as(ids)
            class_mask = torch.zeros_like(probabilities, dtype=torch.bool)
            if bool(mask.any()):
                class_mask[rows[mask], cols[mask], ids[mask]] = True
            selected_mass = (probabilities * class_mask).sum(dim=-1)
            for position_index in range(mask.shape[1]):
                at_position = valid_positions[:, position_index]
                if bool(at_position.any()):
                    values = selected_mass[:, position_index][at_position].detach().cpu().tolist()
                    bucket = position_mass_sums.setdefault(position_index, {"sum": 0.0, "count": 0})
                    bucket["sum"] += float(sum(values))
                    bucket["count"] += len(values)
            valid_mass = selected_mass[valid_positions]
            if valid_mass.numel():
                mass_sum += float(valid_mass.sum())
                max_mass = max(max_mass, float(valid_mass.max()))
                active_sum += float((valid_mass > mass_budget).float().sum())
                position_count += valid_mass.numel()
                negative_count += int(mask.sum())
                loss = loss_function(
                    logits, ids, mask, mass_budget=mass_budget
                ).loss
                loss_sum += float(loss) * valid_mass.numel()
                if probabilities.shape[-1] != 256:
                    raise ValueError("procedural byte evaluation requires a 256-class output head")
                legal_mask = torch.zeros(
                    (tokens.shape[0], probabilities.shape[-1]),
                    dtype=torch.bool, device=device,
                )
                out_of_alphabet_mask = torch.ones_like(legal_mask)
                for local_index in range(tokens.shape[0]):
                    row_index = sample_offset + local_index
                    legal_ids = dataset.legal_class_ids[row_index]
                    alphabet_ids = dataset.state_alphabet_ids[row_index]
                    if legal_ids:
                        legal_mask[local_index, list(legal_ids)] = True
                    out_of_alphabet_mask[local_index, list(alphabet_ids)] = False
                final_probabilities = probabilities[:, -1, :]
                legal_mass = (final_probabilities * legal_mask).sum(dim=-1)
                out_of_alphabet_mass = (final_probabilities * out_of_alphabet_mask).sum(dim=-1)
                illegal_in_alphabet_mass = (
                    1.0 - legal_mass - out_of_alphabet_mass
                ).clamp_min(0.0)
                top1_ids = final_probabilities.argmax(dim=-1)
                top1_class_counts += torch.bincount(
                    top1_ids.detach().cpu(), minlength=256
                )
                top1_is_legal = legal_mask.gather(1, top1_ids[:, None]).squeeze(1)
                legal_mass_sum += float(legal_mass.sum())
                legal_mass_values.extend(legal_mass.detach().cpu().tolist())
                forbidden_mass_values.extend(valid_mass.detach().cpu().tolist())
                out_of_alphabet_mass_sum += float(out_of_alphabet_mass.sum())
                illegal_in_alphabet_mass_sum += float(illegal_in_alphabet_mass.sum())
                top1_legal_sum += float(top1_is_legal.float().sum())
                top1_confidence = final_probabilities.max(dim=-1).values
                top1_confidence_sum += float(top1_confidence.sum())
                calibration_abs_error_sum += float((top1_confidence - top1_is_legal.float()).abs().sum())
                # Aggregate diagnostics by exact rule signature. This is evaluation-only
                # and never feeds gradients, optimizer control, or checkpoint selection.
                cpu_top1 = top1_ids.detach().cpu().tolist()
                cpu_correct = top1_is_legal.detach().cpu().tolist()
                cpu_forbidden = valid_mass.detach().cpu().tolist()
                cpu_legal = legal_mass.detach().cpu().tolist()
                cpu_oov = out_of_alphabet_mass.detach().cpu().tolist()
                for local_index, (predicted, correct, forbidden_value, legal_value, oov_value) in enumerate(
                    zip(cpu_top1, cpu_correct, cpu_forbidden, cpu_legal, cpu_oov)
                ):
                    signature = dataset.rule_signature_by_sample[sample_offset + local_index]
                    bucket = per_rule.setdefault(signature, {
                        "rule_descriptor": dataset.rule_descriptor_by_sample[sample_offset + local_index],
                        "samples": 0, "top1_legal_count": 0,
                        "forbidden_mass_sum": 0.0, "legal_mass_sum": 0.0,
                        "out_of_alphabet_mass_sum": 0.0,
                        "top1_class_counts": [0] * 256,
                    })
                    bucket["samples"] += 1
                    bucket["top1_legal_count"] += int(correct)
                    bucket["forbidden_mass_sum"] += float(forbidden_value)
                    bucket["legal_mass_sum"] += float(legal_value)
                    bucket["out_of_alphabet_mass_sum"] += float(oov_value)
                    bucket["top1_class_counts"][int(predicted)] += 1
                top1_confidence_values.extend(top1_confidence.detach().cpu().tolist())
                top1_correctness_values.extend(top1_is_legal.float().detach().cpu().tolist())
                legal_class_count_sum += float(legal_mask.sum(dim=-1).float().sum())
                final_entropy = -(
                    final_probabilities * final_probabilities.clamp_min(1e-12).log()
                ).sum(dim=-1)
                entropy_sum += float(final_entropy.sum())
                entropy_values.extend(final_entropy.detach().cpu().tolist())
            sample_offset += tokens.shape[0]
            batches += 1
    denominator = position_count or 1
    def quantiles(values):
        if not values:
            return {"p10": float("nan"), "p50": float("nan"), "p90": float("nan")}
        return {
            "p10": float(np.percentile(values, 10)),
            "p50": float(np.percentile(values, 50)),
            "p90": float(np.percentile(values, 90)),
        }
    per_rule_report = {}
    for signature, values in sorted(per_rule.items()):
        count = values["samples"] or 1
        class_counts = values["top1_class_counts"]
        per_rule_report[signature] = {
            "rule_descriptor": values["rule_descriptor"],
            "samples": values["samples"],
            "top1_legal_rate": values["top1_legal_count"] / count,
            "mean_forbidden_set_mass": values["forbidden_mass_sum"] / count,
            "mean_legal_state_mass": values["legal_mass_sum"] / count,
            "mean_out_of_alphabet_mass": values["out_of_alphabet_mass_sum"] / count,
            "unique_top1_classes": int(sum(value > 0 for value in class_counts)),
            "max_top1_class_fraction": max(class_counts) / count,
        }
    confidence_array = np.asarray(top1_confidence_values, dtype=np.float64)
    correctness_array = np.asarray(top1_correctness_values, dtype=np.float64)
    calibration_bins = []
    expected_calibration_error = 0.0
    if confidence_array.size:
        for bin_index in range(10):
            lower = bin_index / 10.0
            upper = (bin_index + 1) / 10.0
            in_bin = (
                (confidence_array >= lower)
                & (
                    (confidence_array < upper)
                    if bin_index < 9
                    else (confidence_array <= upper)
                )
            )
            count = int(in_bin.sum())
            if not count:
                continue
            mean_confidence = float(confidence_array[in_bin].mean())
            accuracy = float(correctness_array[in_bin].mean())
            calibration_error = abs(mean_confidence - accuracy)
            expected_calibration_error += (
                count / confidence_array.size
            ) * calibration_error
            calibration_bins.append({
                "lower": lower,
                "upper": upper,
                "count": count,
                "mean_confidence": mean_confidence,
                "accuracy": accuracy,
                "absolute_calibration_error": calibration_error,
            })

    per_rule_accuracies = [
        float(values["top1_legal_rate"]) for values in per_rule_report.values()
    ]
    macro_rule_accuracy = (
        float(np.mean(per_rule_accuracies))
        if per_rule_accuracies else float("nan")
    )
    minimum_rule_accuracy = (
        float(np.min(per_rule_accuracies))
        if per_rule_accuracies else float("nan")
    )
    std_rule_accuracy = (
        float(np.std(per_rule_accuracies))
        if per_rule_accuracies else float("nan")
    )
    mean_absolute_confidence_error = (
        calibration_abs_error_sum / denominator
        if position_count else float("nan")
    )
    return {
        "mean_negative_set_loss": loss_sum / denominator if position_count else float("nan"),
        "mean_forbidden_set_mass": mass_sum / denominator if position_count else float("nan"),
        "max_forbidden_set_mass": max_mass,
        "active_fraction_over_budget": active_sum / denominator if position_count else float("nan"),
        "negative_positions": position_count,
        "explicit_negative_class_count": negative_count,
        "mean_legal_state_mass": legal_mass_sum / denominator if position_count else float("nan"),
        "mean_illegal_in_alphabet_mass": illegal_in_alphabet_mass_sum / denominator if position_count else float("nan"),
        "mean_out_of_alphabet_mass": out_of_alphabet_mass_sum / denominator if position_count else float("nan"),
        "mean_non_state_alphabet_mass": out_of_alphabet_mass_sum / denominator if position_count else float("nan"),
        "top1_legal_rate": top1_legal_sum / denominator if position_count else float("nan"),
        "mean_top1_confidence": top1_confidence_sum / denominator if position_count else float("nan"),
        "mean_legal_class_count": legal_class_count_sum / denominator if position_count else float("nan"),
        "output_entropy_nats": entropy_sum / denominator if position_count else float("nan"),
        "top1_class_counts": top1_class_counts.tolist(),
        "unique_top1_classes": int((top1_class_counts > 0).sum()),
        "max_top1_class_fraction": (
            float(top1_class_counts.max()) / position_count if position_count else float("nan")
        ),
        "sample_count": position_count,
        "top1_legal_count": int(top1_legal_sum),
        # Legacy field retained for compatibility; this is not ECE.
        "top1_confidence_accuracy_gap": mean_absolute_confidence_error,
        "mean_absolute_confidence_correctness_error": mean_absolute_confidence_error,
        "top1_expected_calibration_error": expected_calibration_error if position_count else float("nan"),
        "top1_brier_score": float(np.mean((confidence_array - correctness_array) ** 2)) if position_count else float("nan"),
        "confidence_calibration_bins": calibration_bins,
        "macro_mean_per_rule_top1_legal_rate": macro_rule_accuracy,
        "minimum_per_rule_top1_legal_rate": minimum_rule_accuracy,
        "std_per_rule_top1_legal_rate": std_rule_accuracy,
        "per_rule": per_rule_report,
        "forbidden_mass_quantiles": quantiles(forbidden_mass_values),
        "legal_mass_quantiles": quantiles(legal_mass_values),
        "top1_confidence_quantiles": quantiles(top1_confidence_values),
        "output_entropy_quantiles_nats": quantiles(entropy_values),
        "forbidden_mass_by_position": {
            str(position): {
                "mean_forbidden_set_mass": values["sum"] / max(1, values["count"]),
                "sample_count": values["count"],
                "offset_from_final_position": position - (dataset.tokens.shape[1] - 1),
            }
            for position, values in sorted(position_mass_sums.items())
        },
        "constraint_position_indices": sorted(position_mass_sums),
        "position_diagnostic_note": (
            "This dataset constrains only the final context position; other positions "
            "have no labels and are intentionally not scored."
        ),
    }

def _scheduled_learning_rate(
    step: int,
    *,
    max_steps: int,
    peak_lr: float,
    warmup_steps: int = 0,
    schedule: str = "constant",
    min_lr_ratio: float = 0.1,
) -> float:
    """Linear warmup followed by a constant or cosine-decayed learning rate."""
    if max_steps < 1 or not 0 <= step < max_steps:
        raise ValueError("step must be inside the configured training range")
    if not math.isfinite(float(peak_lr)) or peak_lr <= 0:
        raise ValueError("peak_lr must be finite and positive")
    if not 0 <= warmup_steps < max_steps:
        raise ValueError("warmup_steps must be non-negative and smaller than max_steps")
    if schedule not in {"constant", "cosine"}:
        raise ValueError("lr schedule must be 'constant' or 'cosine'")
    if not math.isfinite(float(min_lr_ratio)) or not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("min_lr_ratio must be finite and between 0 and 1")

    if warmup_steps and step < warmup_steps:
        return float(peak_lr) * (step + 1) / warmup_steps
    if schedule == "constant":
        return float(peak_lr)

    decay_steps = max(1, max_steps - warmup_steps - 1)
    progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(peak_lr) * (
        min_lr_ratio + (1.0 - min_lr_ratio) * cosine
    )



def _build_procedural_optimizer(model, optimizer_config):
    """Create stable AdamW groups with optional embedding/inhibitory LR multipliers."""
    base_lr = float(optimizer_config["lr"])
    multipliers = {
        "core": 1.0,
        "embedding": float(optimizer_config.get("embedding_lr_multiplier", 1.0)),
        "inhibitory_stream": float(optimizer_config.get("inhibitory_lr_multiplier", 1.0)),
    }
    for name, value in multipliers.items():
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} learning-rate multiplier must be finite and positive")

    grouped = {name: [] for name in multipliers}
    for parameter_name, parameter in model.named_parameters():
        if parameter_name.startswith("token_embedding."):
            group_name = "embedding"
        elif ".inhibitory." in parameter_name:
            group_name = "inhibitory_stream"
        else:
            group_name = "core"
        grouped[group_name].append(parameter)

    parameter_groups = [
        {
            "params": parameters,
            "group_name": name,
            "lr_multiplier": multipliers[name],
            "lr": base_lr * multipliers[name],
        }
        for name, parameters in grouped.items() if parameters
    ]
    return torch.optim.AdamW(
        parameter_groups,
        lr=base_lr,
        betas=tuple(optimizer_config.get("betas", [0.9, 0.95])),
        eps=float(optimizer_config.get("eps", 1e-8)),
        weight_decay=float(optimizer_config.get("weight_decay", 0.0)),
    )


def _validate_procedural_manifest(manifest: dict, data_config: dict) -> None:
    """Validate supported procedural dataset profiles against the requested run."""
    supported = {
        16: (
            "procedural-goal-constraints-v3-rule-generalization",
            "run32_balanced_rule_composition_v1",
        ),
        32: (
            "procedural-goal-constraints-v4-state-space-scaling",
            "run35_state32_rule_composition_v1",
        ),
    }
    configured_state_count = data_config.get("state_count")
    if configured_state_count is None:
        # Legacy configs target the original 16-state procedural dataset.
        configured_state_count = 16
    if isinstance(configured_state_count, bool) or not isinstance(configured_state_count, int):
        raise ValueError("procedural config data.state_count must be an integer")
    expected = supported.get(configured_state_count)
    if expected is None:
        raise ValueError(f"unsupported procedural state_count={configured_state_count}")
    expected_version, expected_profile = expected
    if manifest.get("version") != expected_version:
        raise ValueError(
            f"procedural dataset version mismatch for state_count={configured_state_count}: "
            f"expected {expected_version!r}, got {manifest.get('version')!r}"
        )
    if manifest.get("experiment_profile") != expected_profile:
        raise ValueError(
            f"procedural dataset profile mismatch for state_count={configured_state_count}: "
            f"expected {expected_profile!r}"
        )
    if manifest.get("state_count") != configured_state_count:
        raise ValueError("procedural manifest state_count does not match the training config")
    if manifest.get("input_vocab_size") != 257 or manifest.get("output_vocab_size") != 256:
        raise ValueError("procedural manifest vocabulary must be 257 input / 256 output")
    primitive_values = manifest.get("primitive_step_values")
    if primitive_values != list(range(1, 16)):
        raise ValueError("procedural manifest must declare primitive step values 1..15")
    splits = manifest.get("splits")
    if not isinstance(splits, dict):
        raise ValueError("procedural manifest is missing split metadata")
    for split in ("train", "validation", "test", "held_out_test"):
        metadata = splits.get(split)
        if not isinstance(metadata, dict):
            raise ValueError(f"procedural manifest is missing {split} metadata")
        rows = metadata.get("rule_signatures")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"procedural manifest lacks {split} rule signatures")
        if any(
            not isinstance(row, dict)
            or row.get("state_count") != configured_state_count
            for row in rows
        ):
            raise ValueError(f"procedural {split} rules do not match state_count={configured_state_count}")
        if len({row.get("sha256") for row in rows}) != len(rows):
            raise ValueError(f"procedural {split} manifest contains duplicate rule signatures")
        if split in ("train", "held_out_test"):
            observed_steps = {
                value for row in rows for value in row.get("step_sizes", [])
            }
            if observed_steps != set(primitive_values):
                raise ValueError(
                    f"procedural {split} rules do not cover every primitive step value"
                )


def train_procedural(config_path: str | Path, data_dir: str | Path, resume: str | None = None):
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    data_root = Path(data_dir)
    manifest_path = data_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _validate_procedural_manifest(manifest, config.get("data", {}))
    model_config = ModelConfig(**config["model"])
    training = config["training"]
    optimizer_config = config["optimizer"]
    train_data = ProceduralNegativeDataset(data_root, "train")
    validation = ProceduralNegativeDataset(data_root, "validation")
    test = ProceduralNegativeDataset(data_root, "test")
    held_out_test = ProceduralNegativeDataset(data_root, "held_out_test")
    datasets = {
        "train": train_data, "validation": validation, "test": test,
        "held_out_test": held_out_test,
    }
    for split, dataset in datasets.items():
        declared = manifest.get("splits", {}).get(split)
        if declared is None or int(declared.get("samples", -1)) != len(dataset):
            raise ValueError(f"procedural manifest sample count mismatch in {split}")
        declared_rule_rows = declared.get("rule_signatures")
        if not isinstance(declared_rule_rows, list):
            raise ValueError(f"procedural manifest lacks rule-signature inventory in {split}")
        declared_rule_hashes = {
            str(row.get("sha256")) for row in declared_rule_rows
            if isinstance(row, dict) and row.get("sha256")
        }
        if declared_rule_hashes != dataset.rule_signatures:
            raise ValueError(f"procedural manifest rule-signature inventory mismatch in {split}")
        if int(declared.get("distinct_rule_signatures", -1)) != len(dataset.rule_signatures):
            raise ValueError(f"procedural manifest rule-signature count mismatch in {split}")
        if len(declared_rule_rows) != len(dataset.rule_signatures):
            raise ValueError(f"procedural manifest contains duplicate or missing rule signatures in {split}")
        if split in ("train", "held_out_test"):
            primitive_values = {
                int(value)
                for rule_row in declared_rule_rows
                for value in rule_row.get("step_sizes", [])
            }
            if primitive_values != set(range(1, 16)):
                raise ValueError(
                    f"Run #32 {split} rules do not cover every primitive step value 1..15"
                )
    rule_sample_counts_by_descriptor = {}
    for signature in sorted(train_data.rule_signatures):
        sample_index = train_data.rule_signature_by_sample.index(signature)
        descriptor = train_data.rule_descriptor_by_sample[sample_index]
        rule_sample_counts_by_descriptor[descriptor] = sum(
            1 for value in train_data.rule_signature_by_sample if value == signature
        )
    if len(set(rule_sample_counts_by_descriptor.values())) != 1:
        raise ValueError(
            "Run #32 training examples must be balanced across rule signatures; "
            "equal per-rule sampling would otherwise not be guaranteed"
        )
    for split in ("validation", "test"):
        if datasets[split].rule_signatures != train_data.rule_signatures:
            raise ValueError(f"{split} must reuse training rule signatures for in-distribution evaluation")
    if train_data.rule_signatures & held_out_test.rule_signatures:
        raise ValueError("held_out_test must contain only unseen rule signatures")
    if len(train_data.rule_signatures) != 24 or len(held_out_test.rule_signatures) != 12:
        raise ValueError("Run #32 requires exactly 24 seen and 12 held-out rule signatures")
    split_names = tuple(datasets)
    for left_index, left in enumerate(split_names):
        for right in split_names[left_index + 1:]:
            if datasets[left].context_hashes & datasets[right].context_hashes:
                raise ValueError(f"procedural context leakage between {left} and {right}")
    sequence_length = int(train_data.tokens.shape[1])
    if model_config.max_seq_len != sequence_length:
        raise ValueError(f"model max_seq_len={model_config.max_seq_len} but data length={sequence_length}")

    seed = int(config.get("seed", 1337))
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if training.get("require_cuda", False) and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by this procedural training configuration")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NOLFieldNetwork(model_config).to(device)
    generator = torch.Generator().manual_seed(seed + 101)
    curriculum_config = dict(training.get("curriculum", {}))
    if curriculum_config.get("enabled", False):
        # The count of explicitly forbidden bytes is used only as a staged
        # sampling proxy: rows with fewer forbidden classes enter first.
        # Sampling remains balanced within every rule signature.
        difficulty = [
            float(len(train_data.ids[index, -1][train_data.mask[index, -1]]))
            for index in range(len(train_data))
        ]
        sampler = BalancedConstraintCurriculumSampler(
            train_data,
            difficulty,
            train_data.rule_signature_by_sample,
            generator=generator,
            initial_fraction=float(curriculum_config.get("initial_fraction", 0.25)),
            progress=0.0,
        )
    else:
        sampler = StatefulRandomSampler(train_data, generator=generator)
    batch_size = int(training.get("batch_size", 2))
    accumulation = int(training.get("grad_accum", 1))
    max_steps = int(training["max_steps"])
    grad_clip = float(training.get("grad_clip", 1.0))
    gradient_clip_mode = str(training.get("gradient_clip_mode", "global"))
    learning_rate = float(optimizer_config["lr"])
    lr_schedule = str(training.get("lr_schedule", "constant"))
    min_lr_ratio = float(training.get("min_lr_ratio", 0.1))
    gradient_log_every = int(training.get("gradient_log_every", 25))
    if batch_size < 1 or accumulation < 1 or max_steps < 1:
        raise ValueError("batch_size, grad_accum, and max_steps must be positive")
    if gradient_log_every < 1:
        raise ValueError("gradient_log_every must be positive")
    # Validate the schedule once before allocating a long-running GPU job.
    _scheduled_learning_rate(
        0, max_steps=max_steps, peak_lr=learning_rate,
        warmup_steps=int(training.get("warmup_steps", 0)),
        schedule=lr_schedule, min_lr_ratio=min_lr_ratio,
    )
    if not math.isfinite(grad_clip) or grad_clip <= 0:
        raise ValueError("grad_clip must be finite and positive")
    if gradient_clip_mode not in {"global", "adaptive"}:
        raise ValueError("gradient_clip_mode must be 'global' or 'adaptive'")
    if gradient_clip_mode == "adaptive":
        clip_eps = float(training.get("gradient_clip_eps", 1.0e-3))
        if not math.isfinite(clip_eps) or clip_eps <= 0:
            raise ValueError("gradient_clip_eps must be finite and positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("optimizer learning rate must be finite and positive")
    loader = DataLoader(train_data, batch_size=batch_size, sampler=sampler, num_workers=0)
    optimizer = _build_procedural_optimizer(model, optimizer_config)
    amp = device.type == "cuda" and bool(training.get("amp", True))
    scaler = make_grad_scaler(amp)
    objective = dict(config.get("objective", {}))
    objective_name = str(objective.get("name", "negative_set_log_odds"))
    objective.setdefault("name", objective_name)
    loss_function = _procedural_loss_function(objective)
    mass_budget = float(objective.get("mass_budget", 0.01))
    if not math.isfinite(mass_budget) or not 0.0 < mass_budget < 1.0:
        raise ValueError("mass_budget must be finite and between 0 and 1")
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    dataset_file_hashes = {
        f"{split}/{filename}": sha256_file(data_root / filename)
        for split in ("train", "validation", "test", "held_out_test")
        for filename in (
            f"tokens_{split}.npy",
            f"negative_class_ids_{split}.npy",
            f"negative_id_mask_{split}.npy",
            f"constraints_{split}.jsonl",
        )
    }
    data_contract = {
        "manifest_sha256": manifest_hash,
        "dataset_file_sha256": dataset_file_hashes,
        "train_samples": len(train_data),
        "validation_samples": len(validation),
        "test_samples": len(test),
        "held_out_test_samples": len(held_out_test),
        "sequence_length": sequence_length,
        "model": config["model"],
        "objective": objective,
        "optimizer": optimizer_config,
        "training": {k: training.get(k) for k in (
            "batch_size", "grad_accum", "warmup_steps", "max_steps",
            "amp", "grad_clip", "gradient_clip_mode",
            "gradient_clip_eps", "gradient_clip_skip_1d",
            "lr_schedule", "min_lr_ratio", "gradient_log_every",
            "full_eval_every", "curriculum",
        )},
        "seed": seed,
    }
    start_step = 0
    if resume:
        state = load_checkpoint(
            resume, model, optimizer, scaler, map_location=device,
            loader_generator=generator, sampler=sampler, expected_metadata=data_contract,
        )
        start_step = int(state["step"]) + 1

    output_dir = Path(training.get("output_dir", "runs/procedural_negative_only"))
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    if resume and metrics_path.exists():
        retained = []
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            if line.strip() and int(json.loads(line)["step"]) < start_step:
                retained.append(line)
        metrics_path.write_text("\n".join(retained) + ("\n" if retained else ""), encoding="utf-8")

    if start_step > max_steps:
        raise ValueError(
            f"checkpoint resumes at step {start_step}, beyond configured max_steps={max_steps}"
        )
    accumulation = int(training.get("grad_accum", 1))
    warmup = max(0, int(training.get("warmup_steps", 0)))
    eval_every = int(training.get("eval_every", 0))
    full_eval_every = int(training.get("full_eval_every", eval_every))
    if eval_every < 0 or full_eval_every < 0:
        raise ValueError("evaluation intervals must be non-negative")
    starting_metrics = {
        "train": evaluate_procedural(model, train_data, batch_size, device, mass_budget=mass_budget, objective_config=objective),
        "validation": evaluate_procedural(model, validation, batch_size, device, mass_budget=mass_budget, objective_config=objective),
        "test_in_distribution": evaluate_procedural(model, test, batch_size, device, mass_budget=mass_budget, objective_config=objective),
        "test_held_out_rules": evaluate_procedural(model, held_out_test, batch_size, device, mass_budget=mass_budget, objective_config=objective),
    }
    best_validation_checkpoint_path = output_dir / "checkpoint_best_validation.pt"
    best_validation_record_path = output_dir / "best_validation.json"
    data_contract_sha256 = hashlib.sha256(
        json.dumps(data_contract, sort_keys=True).encode("utf-8")
    ).hexdigest()
    best_validation_record = None
    if resume and best_validation_record_path.exists() and best_validation_checkpoint_path.exists():
        candidate = json.loads(best_validation_record_path.read_text(encoding="utf-8"))
        if candidate.get("data_contract_sha256") == data_contract_sha256:
            best_validation_record = candidate
    if best_validation_record is None:
        best_validation_record = {
            "selection_metric": "validation.mean_negative_set_loss",
            "step": start_step - 1,
            "validation_loss": float(
                starting_metrics["validation"]["mean_negative_set_loss"]
            ),
            "data_contract_sha256": data_contract_sha256,
            "source": "initial_or_resume_state",
        }
        temporary_best_path = best_validation_checkpoint_path.with_suffix(".pt.tmp")
        torch.save(
            {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
            temporary_best_path,
        )
        temporary_best_path.replace(best_validation_checkpoint_path)
        best_validation_record_path.write_text(
            json.dumps(best_validation_record, indent=2), encoding="utf-8"
        )
    best_validation_loss = float(best_validation_record["validation_loss"])
    iterator = create_iterator_preserving_rng(loader)
    consecutive_amp_overflows = 0
    with metrics_path.open("a", encoding="utf-8") as log:
        for step in range(start_step, max_steps):
            micro_batches = []
            while len(micro_batches) < accumulation:
                try:
                    micro_batches.append(next(iterator))
                except StopIteration:
                    if isinstance(sampler, BalancedConstraintCurriculumSampler):
                        sampler.set_progress(
                            min(1.0, step / max(1, max_steps - 1))
                        )
                    iterator = create_iterator_preserving_rng(loader)
                    micro_batches.append(next(iterator))
            lr = _scheduled_learning_rate(
                step, max_steps=max_steps, peak_lr=learning_rate,
                warmup_steps=warmup, schedule=lr_schedule,
                min_lr_ratio=min_lr_ratio,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr * float(group.get("lr_multiplier", 1.0))
            parameter_group_learning_rates = {
                str(group.get("group_name", f"group_{index}")): float(group["lr"])
                for index, group in enumerate(optimizer.param_groups)
            }
            optimizer.zero_grad(set_to_none=True)
            losses = []
            forbidden_masses = []
            maximum_forbidden_masses = []
            active_fractions = []
            total_examples = sum(int(batch[0].shape[0]) for batch in micro_batches)
            for tokens, ids, mask in micro_batches:
                tokens, ids, mask = tokens.to(device), ids.to(device), mask.to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    logits = model(tokens)
                    stats = loss_function(
                        logits, ids, mask, mass_budget=mass_budget
                    )
                    # Weight microbatches by their actual sample count. This
                    # keeps the final partial batch from receiving the same
                    # influence as a full batch when accumulation crosses epochs.
                    sample_weight = tokens.shape[0] / total_examples
                    loss = stats.loss * sample_weight
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite sparse negative loss at step {step}")
                scaler.scale(loss).backward()
                losses.append(stats.loss.detach() * sample_weight)
                forbidden_masses.append(stats.negative_mass.detach() * sample_weight)
                maximum_forbidden_masses.append(stats.max_negative_mass.detach())
                active_fractions.append(stats.active_fraction.detach() * sample_weight)
            # Convert all scalar diagnostics to the host in one synchronization.
            step_values = torch.stack([
                torch.stack(losses).sum(),
                torch.stack(forbidden_masses).sum(),
                torch.stack(maximum_forbidden_masses).max(),
                torch.stack(active_fractions).sum(),
            ]).detach().cpu().tolist()
            mean_loss_value, mean_forbidden_value, max_forbidden_value, active_fraction_value = step_values
            scaler.unscale_(optimizer)
            # Detect AMP overflow before clipping: clip_grad_norm_ on Inf/NaN
            # gradients can obscure which parameter first became non-finite.
            nonfinite_gradient_names = _nonfinite_gradient_parameters(model)
            if nonfinite_gradient_names:
                if amp:
                    # GradScaler recorded the overflow during unscale_; step()
                    # will skip the optimizer update and update() will back off
                    # the scale. Never clip or apply contaminated gradients.
                    scale_before = float(scaler.get_scale())
                    scaler.step(optimizer)
                    scaler.update()
                    scale_after = float(scaler.get_scale())
                    optimizer.zero_grad(set_to_none=True)
                    row = {
                        "step": step,
                        "learning_rate": lr,
                        "loss": mean_loss_value,
                        "mean_forbidden_mass": mean_forbidden_value,
                        "max_forbidden_mass": max_forbidden_value,
                        "active_fraction_over_budget": active_fraction_value,
                        "gradient_norm": None,
                        "gradient_norm_pre_clip": None,
                        "gradient_norm_post_clip": None,
                        "gradient_group_norms": {},
                        "nonfinite_gradient_parameters": nonfinite_gradient_names[:32],
                        "nonfinite_gradient_parameter_count": len(nonfinite_gradient_names),
                        "amp_scale_before": scale_before,
                        "amp_scale": scale_after,
                        "optimizer_update_applied": False,
                        "skipped_due_to_amp_overflow": True,
                        "device": str(device),
                        "objective": f"strict_negative_{objective_name}",
                    }
                    log.write(json.dumps(row, sort_keys=True) + "\n")
                    log.flush()
                    consecutive_amp_overflows += 1
                    if scale_after >= scale_before or consecutive_amp_overflows >= 5:
                        raise FloatingPointError(
                            "repeated/non-recovering AMP overflow at step "
                            f"{step}; non-finite gradients in {nonfinite_gradient_names[:12]}"
                        )
                    continue
                optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError(
                    f"non-finite FP32 gradients at step {step}: "
                    f"{nonfinite_gradient_names[:12]}"
                )
            consecutive_amp_overflows = 0
            # Group-wise gradients are useful diagnostics but scanning every
            # parameter every step slows down a small-batch GPU experiment.
            # Sample them periodically (including the first and final steps).
            record_gradient_groups = (
                step % gradient_log_every == 0 or step + 1 == max_steps
            )
            group_gradient_norms = {}
            if record_gradient_groups:
                gradient_groups = {
                    "embedding": lambda name: name.startswith("token_embedding."),
                    "local_field": lambda name: ".local_field." in name,
                    "prefix_memory": lambda name: ".memory." in name,
                    "inhibitory_stream": lambda name: ".inhibitory." in name,
                    "unified_constraint_field": lambda name: ".constraint_field." in name,
                    "field_projection": lambda name: ".field_projection." in name or ".field_output." in name,
                    "feed_forward": lambda name: any(part in name for part in (".ff_gate.", ".ff_value.", ".ff_output.")),
                    "normalization": lambda name: "norm." in name,
                }
                group_squared_norms = {
                    name: torch.zeros((), device=device, dtype=torch.float32)
                    for name in gradient_groups
                }
                for parameter_name, parameter in model.named_parameters():
                    if parameter.grad is None:
                        continue
                    for group_name, matches in gradient_groups.items():
                        if matches(parameter_name):
                            group_squared_norms[group_name] = (
                                group_squared_norms[group_name]
                                + parameter.grad.detach().float().square().sum()
                            )
                group_names = list(gradient_groups)
                group_values = torch.stack([
                    group_squared_norms[name].sqrt() for name in group_names
                ]).detach().cpu().tolist()
                group_gradient_norms = dict(zip(group_names, group_values))
            clipping_mode = str(training.get("gradient_clip_mode", "global"))
            clipping = clip_gradients_(
                model.parameters(),
                mode=clipping_mode,
                max_norm=grad_clip,
                agc_clip_factor=grad_clip,
                eps=float(training.get("gradient_clip_eps", 1.0e-3)),
                skip_1d=bool(training.get("gradient_clip_skip_1d", True)),
            )
            grad_norm_value = clipping["pre_clip_global_norm"]
            gradient_was_clipped = clipping["clipped_parameter_count"] > 0
            gradient_clip_scale_estimate = clipping["min_clip_scale"]
            zero_gradient_batch = grad_norm_value <= 0.0
            if not math.isfinite(grad_norm_value):
                optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError(
                    f"non-finite global gradient norm at step {step} despite "
                    "all individual gradients passing the finiteness check; "
                    "inspect gradient magnitude and clipping diagnostics"
                )
            if grad_norm_value <= 0.0 and mean_loss_value > 0.0:
                optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError(
                    f"positive loss with zero gradient norm at step {step}; expected a usable training signal"
                )
            scaler_scale_before = float(scaler.get_scale()) if hasattr(scaler, "get_scale") else 1.0
            if grad_norm_value > 0.0:
                scaler.step(optimizer)
                update_applied = True
            else:
                # A zero-loss batch is already inside the constraint budget.
                # Do not let stale Adam momentum move parameters on a no-signal batch.
                update_applied = False
            scaler.update()
            scaler_scale_after = float(scaler.get_scale()) if hasattr(scaler, "get_scale") else scaler_scale_before
            if amp and scaler_scale_after < scaler_scale_before:
                raise FloatingPointError(f"AMP skipped optimizer update after overflow at step {step}")
            row = {
                "step": step,
                "learning_rate": lr,
                "parameter_group_learning_rates": parameter_group_learning_rates,
                "loss": mean_loss_value,
                "gradient_norm": grad_norm_value,
                "gradient_norm_pre_clip": grad_norm_value,
                "gradient_norm_post_clip": clipping["post_clip_global_norm"],
                "gradient_was_clipped": gradient_was_clipped,
                "gradient_clip_mode": clipping_mode,
                "gradient_min_parameter_clip_scale": gradient_clip_scale_estimate,
                "gradient_clip_scale_estimate": gradient_clip_scale_estimate,  # legacy alias
                "gradient_clipped_parameter_count": clipping["clipped_parameter_count"],
                "gradient_eligible_parameter_count": clipping["eligible_parameter_count"],
                "gradient_clipped_parameter_fraction": clipping["clipped_parameter_fraction"],
                "gradient_mean_clip_scale": clipping["mean_clip_scale"],
                "zero_gradient_batch": zero_gradient_batch,
                "gradient_group_norms": group_gradient_norms,
                "mean_forbidden_mass": mean_forbidden_value,
                "max_forbidden_mass": max_forbidden_value,
                "active_fraction_over_budget": active_fraction_value,
                "gradient_diagnostics_recorded": record_gradient_groups,
                "amp_scale": scaler_scale_after,
                "optimizer_update_applied": update_applied,
                "device": str(device),
                "objective": f"strict_negative_{objective_name}",
            }
            if eval_every > 0 and (step + 1) % eval_every == 0:
                validation_metrics = evaluate_procedural(
                    model, validation, batch_size, device,
                    mass_budget=mass_budget, objective_config=objective,
                )
                row["validation"] = validation_metrics
                validation_loss = float(validation_metrics["mean_negative_set_loss"])
                if validation_loss < best_validation_loss:
                    best_validation_loss = validation_loss
                    best_validation_record = {
                        "selection_metric": "validation.mean_negative_set_loss",
                        "step": step,
                        "validation_loss": validation_loss,
                        "data_contract_sha256": data_contract_sha256,
                        "source": "validation_only",
                    }
                    temporary_best_path = best_validation_checkpoint_path.with_suffix(".pt.tmp")
                    torch.save(
                        {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
                        temporary_best_path,
                    )
                    temporary_best_path.replace(best_validation_checkpoint_path)
                    best_validation_record_path.write_text(
                        json.dumps(best_validation_record, indent=2), encoding="utf-8"
                    )
            # Full train/test diagnostics are less frequent than validation so
            # expanded held-out evaluation does not dominate the GPU time budget.
            if full_eval_every > 0 and (step + 1) % full_eval_every == 0:
                row["train"] = evaluate_procedural(
                    model, train_data, batch_size, device,
                    mass_budget=mass_budget, objective_config=objective,
                )
                row["test_in_distribution"] = evaluate_procedural(
                    model, test, batch_size, device,
                    mass_budget=mass_budget, objective_config=objective,
                )
                row["test_held_out_rules"] = evaluate_procedural(
                    model, held_out_test, batch_size, device,
                    mass_budget=mass_budget, objective_config=objective,
                )
            log.write(json.dumps(row, sort_keys=True) + "\n")
            log.flush()
            if int(training.get("save_every", 0)) > 0 and (step + 1) % int(training["save_every"]) == 0:
                save_checkpoint(
                    output_dir / f"checkpoint_{step}.pt", model, optimizer, scaler,
                    step, config, seed, generator, sampler, data_contract,
                )

    save_checkpoint(
        output_dir / "checkpoint_final.pt", model, optimizer, scaler,
        max_steps - 1, config, seed, generator, sampler, data_contract,
    )
    final_metrics = {
        "train": evaluate_procedural(model, train_data, batch_size, device, mass_budget=mass_budget, objective_config=objective),
        "validation": evaluate_procedural(model, validation, batch_size, device, mass_budget=mass_budget, objective_config=objective),
        "test_in_distribution": evaluate_procedural(model, test, batch_size, device, mass_budget=mass_budget, objective_config=objective),
        "test_held_out_rules": evaluate_procedural(model, held_out_test, batch_size, device, mass_budget=mass_budget, objective_config=objective),
    }
    best_state = torch.load(
        best_validation_checkpoint_path, map_location=device, weights_only=True
    )
    model.load_state_dict(best_state, strict=True)
    best_checkpoint_metrics = {
        "train": evaluate_procedural(model, train_data, batch_size, device, mass_budget=mass_budget, objective_config=objective),
        "validation": evaluate_procedural(model, validation, batch_size, device, mass_budget=mass_budget, objective_config=objective),
        "test_in_distribution": evaluate_procedural(model, test, batch_size, device, mass_budget=mass_budget, objective_config=objective),
        "test_held_out_rules": evaluate_procedural(model, held_out_test, batch_size, device, mass_budget=mass_budget, objective_config=objective),
    }
    history = [
        json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    effective_batch_size = batch_size * accumulation
    zero_gradient_steps = sum(
        bool(row.get("zero_gradient_batch", False)) for row in history
    )
    clipped_steps = sum(
        bool(row.get("gradient_was_clipped", False)) for row in history
    )
    optimizer_update_count = sum(
        bool(row.get("optimizer_update_applied", False)) for row in history
    )
    clip_scale_values = [
        float(row.get("gradient_min_parameter_clip_scale", row.get("gradient_clip_scale_estimate")))
        for row in history if ("gradient_min_parameter_clip_scale" in row or "gradient_clip_scale_estimate" in row)
    ]
    training_plan = {
        "optimizer_steps": max_steps,
        "unique_training_examples": len(train_data),
        "training_rule_signatures": len(train_data.rule_signatures),
        "held_out_rule_signatures": len(held_out_test.rule_signatures),
        "rule_sample_counts": dict(sorted(rule_sample_counts_by_descriptor.items())),
        "rule_sampling_is_balanced": True,
        "validation_examples": len(validation),
        "in_distribution_test_examples": len(test),
        "held_out_test_examples": len(held_out_test),
        "microbatch_size": batch_size,
        "gradient_accumulation": accumulation,
        "effective_batch_size": effective_batch_size,
        "nominal_example_presentations": max_steps * effective_batch_size,
        "approximate_dataset_passes": (
            max_steps * effective_batch_size / len(train_data)
        ),
        "peak_learning_rate": learning_rate,
        "final_learning_rate": _scheduled_learning_rate(
            max_steps - 1, max_steps=max_steps, peak_lr=learning_rate,
            warmup_steps=warmup, schedule=lr_schedule,
            min_lr_ratio=min_lr_ratio,
        ),
        "learning_rate_schedule": lr_schedule,
        "minimum_learning_rate_ratio": min_lr_ratio,
        "validation_evaluation_interval": eval_every,
        "full_evaluation_interval": full_eval_every,
        "optimizer_update_count": optimizer_update_count,
        "zero_gradient_steps": zero_gradient_steps,
        "gradient_clipped_steps": clipped_steps,
        "gradient_clip_fraction": clipped_steps / max(1, len(history)),
        "gradient_clip_fraction_semantics": "fraction of optimizer steps where at least one eligible parameter tensor was clipped",
        "mean_clipped_parameter_fraction": float(np.mean([float(row.get("gradient_clipped_parameter_fraction", 0.0)) for row in history])) if history else None,
        "mean_parameter_clip_scale": float(np.mean([float(row["gradient_mean_clip_scale"]) for row in history if "gradient_mean_clip_scale" in row])) if history else None,
        "mean_min_parameter_clip_scale": float(np.mean(clip_scale_values)) if clip_scale_values else None,
        "mean_gradient_clip_scale_estimate": float(np.mean(clip_scale_values)) if clip_scale_values else None,  # legacy alias
    }
    test_report = {
        "objective": {**objective, "name": objective_name, "mass_budget": mass_budget},
        "position_supervision": {
            "constrained_positions": sorted(train_data.constrained_position_indices),
            "sequence_length": int(train_data.tokens.shape[1]),
            "interpretation": (
                "Only the final context position is supervised in the Run #32 procedural "
                "task. A multi-position error curve requires verified labels at multiple "
                "positions; unlabeled positions are not scored."
            ),
        },
        "training_plan": training_plan,
        "evaluation_only": True,
        "used_for_checkpoint_selection": False,
        "checkpoint_selection": {
            "metric": "validation.mean_negative_set_loss",
            "best_step": int(best_validation_record["step"]),
            "best_validation_loss": float(best_validation_record["validation_loss"]),
            "checkpoint_file": "checkpoint_best_validation.pt",
            "test_splits_used_for_selection": False,
        },
        "starting_metrics": starting_metrics,
        "training_history": history,
        "metrics": final_metrics,
        "best_checkpoint_metrics": best_checkpoint_metrics,
    }
    (output_dir / "test_report.json").write_text(json.dumps(test_report, indent=2), encoding="utf-8")
    (output_dir / "data_contract.json").write_text(json.dumps(data_contract, indent=2), encoding="utf-8")
    return {
        "status": "completed", "device": str(device), "steps": max_steps,
        "objective": objective_name,
        "training_plan": training_plan,
        "test": final_metrics["test_held_out_rules"],
        "in_distribution_test": final_metrics["test_in_distribution"],
        "best_checkpoint_test": best_checkpoint_metrics["test_held_out_rules"],
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()
    print(json.dumps(train_procedural(args.config, args.data_dir, args.resume), indent=2))


if __name__ == "__main__":
    main()
