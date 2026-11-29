"""Minimal, auditable Run #33 trainer for rule-hidden contextual tasks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import Dataset, DataLoader

from architecture.model import ModelConfig, NOLFieldNetwork
from data.procedural_constraints import TransitionRules, shortest_path_next_states, verify_path
from objectives.procedural import compute_procedural_objective
from training.procedural import _scheduled_learning_rate
from training.gradient_clipping import clip_gradients_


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
        self.rule_ids = None
        self.rule_descriptors = []
        self.active_demonstrations = None
        eval_records = None
        if include_evaluator:
            eval_records = [json.loads(x) for x in evaluator.read_text().splitlines() if x.strip()]
            if len(eval_records) != len(self.tokens):
                raise ValueError("contextual evaluator row count mismatch")
            self.legal_masks = np.zeros((len(eval_records), 256), dtype=np.bool_)
            rule_key_to_id = {}
            row_rule_ids = []
            for index, record in enumerate(eval_records):
                optimizer_record = self.records[index]
                if (
                    record.get("task_id") != optimizer_record.get("task_id")
                    or record.get("context_sha256") != optimizer_record.get("context_sha256")
                ):
                    raise ValueError("contextual evaluator row does not match optimizer row")
                segments = optimizer_record["context"].split(";")
                demo_records = record.get("demonstrations", [])
                if len(demo_records) != optimizer_record.get("demonstration_count"):
                    raise ValueError("evaluator demonstrations do not match optimizer context")
                rule_data = record["rules"]
                rules = TransitionRules(
                    state_count=rule_data["state_count"],
                    step_sizes=tuple(rule_data["step_sizes"]),
                    require_even_source_for_step=rule_data.get("require_even_source_for_step"),
                )
                for demo_index, demo in enumerate(demo_records):
                    fields = segments[demo_index].split(":")
                    pair = fields[1]
                    source, goal = ord(pair[0]) - ord("A"), ord(pair[2]) - ord("A")
                    if (
                        demo.get("source") != source or demo.get("goal") != goal
                        or source < 0 or goal < 0 or source >= rules.state_count
                        or goal >= rules.state_count or pair[1] != ">"
                    ):
                        raise ValueError("evaluator demonstration does not match serialized context")
                    legal_demo = set(shortest_path_next_states(rules, source, goal))
                    if not legal_demo:
                        raise ValueError("evaluator demonstration has no legal shortest-path successor")
                    expected_demo_forbidden = set(range(rules.state_count)) - legal_demo
                    raw_demo_forbidden = [int(x) for x in demo["forbidden_states"]]
                    actual_demo_forbidden = set(raw_demo_forbidden)
                    if len(raw_demo_forbidden) != len(actual_demo_forbidden):
                        raise ValueError("evaluator demonstration repeats forbidden states")
                    expected_bits = "".join(
                        "0" if state in legal_demo else "1"
                        for state in range(rules.state_count)
                    )
                    if (
                        fields[2] != expected_bits
                        or actual_demo_forbidden != expected_demo_forbidden
                    ):
                        raise ValueError("demonstration forbidden mask fails formal rule audit")
                query_fields = segments[-2].split(":")[1]
                query_source, query_goal = ord(query_fields[0]) - ord("A"), ord(query_fields[2]) - ord("A")
                query = record["query"]
                if (
                    query.get("source") != query_source or query.get("goal") != query_goal
                    or query_source < 0 or query_goal < 0
                    or query_source >= rules.state_count or query_goal >= rules.state_count
                    or query_fields[1] != ">"
                ):
                    raise ValueError("evaluator query does not match serialized context")
                legal_states = [int(state) for state in record["legal_next_states"]]
                expected_legal = list(shortest_path_next_states(rules, query_source, query_goal))
                if not legal_states or sorted(legal_states) != sorted(expected_legal):
                    raise ValueError("evaluator legal states fail formal query audit")
                solution_path = record["solution_path"]
                if (
                    not solution_path or int(solution_path[0]) != query_source
                    or not verify_path(rules, solution_path, query_goal)
                ):
                    raise ValueError("evaluator solution path is invalid")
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
                rule_key = json.dumps(rule_data, sort_keys=True)
                if rule_key not in rule_key_to_id:
                    rule_key_to_id[rule_key] = len(rule_key_to_id)
                    steps = ",".join(str(value) for value in rule_data["step_sizes"])
                    self.rule_descriptors.append(f"steps={steps}")
                row_rule_ids.append(rule_key_to_id[rule_key])
            self.rule_ids = np.asarray(row_rule_ids, dtype=np.int64)
        self.context_hashes = set()
        for index, record in enumerate(self.records):
            context = record["context"].encode("ascii")
            if context != self.tokens[index, 1:].astype(np.uint8).tobytes():
                raise ValueError(f"context/token mismatch at row {index}")
            digest = hashlib.sha256(context).hexdigest()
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

    def set_demonstration_count(self, count):
        count = int(count)
        maximum = int(self.records[0]["demonstration_count"])
        if count < 1 or count > maximum:
            raise ValueError(f"curriculum demonstration count must be between 1 and {maximum}")
        self.active_demonstrations = count

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, index):
        if self.active_demonstrations is None:
            tokens_array = self.tokens[index]
            ids_array = self.ids[index]
            mask_array = self.mask[index]
        else:
            segments = self.records[index]["context"].split(";")
            count = self.active_demonstrations
            context = ";".join(segments[:count] + [segments[-2]]) + ";"
            encoded = np.frombuffer(context.encode("ascii"), dtype=np.uint8)
            tokens_array = np.empty((len(encoded) + 1,), dtype=np.uint16)
            tokens_array[0] = 256
            tokens_array[1:] = encoded.astype(np.uint16)
            ids_array = np.zeros(
                (len(tokens_array), self.ids.shape[-1]), dtype=np.uint16
            )
            mask_array = np.zeros(
                (len(tokens_array), self.mask.shape[-1]), dtype=np.bool_
            )
            ids_array[-1] = self.ids[index, -1]
            mask_array[-1] = self.mask[index, -1]
        base = (
            torch.from_numpy(np.array(tokens_array, dtype=np.int64)),
            torch.from_numpy(np.array(ids_array, dtype=np.int64)),
            torch.from_numpy(np.array(mask_array, dtype=np.bool_)),
        )
        if self.legal_masks is None:
            return base
        return (
            *base,
            torch.from_numpy(np.array(self.legal_masks[index], dtype=np.bool_)),
            torch.tensor(int(self.rule_ids[index]), dtype=torch.long),
        )


@torch.no_grad()
def evaluate_contextual(model, dataset, batch_size, device, objective):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    total_loss = forbidden_mass = legal_mass = out_of_alphabet_mass = illegal_in_alphabet_mass = correct = 0.0
    count = 0
    per_rule = {}
    was_training = model.training
    model.eval()
    try:
        for tokens, ids, mask, legal, rule_ids in loader:
            tokens, ids, mask, legal = tokens.to(device), ids.to(device), mask.to(device), legal.to(device)
            logits = model(tokens)
            stats = compute_procedural_objective(logits, ids, mask, objective)
            probabilities = logits[:, -1].float().softmax(-1)
            forbidden_counts = torch.zeros_like(probabilities, dtype=torch.int32)
            forbidden_counts.scatter_add_(
                1, ids[:, -1].long(), mask[:, -1].to(torch.int32)
            )
            forbidden = forbidden_counts > 0
            alphabet = torch.zeros_like(probabilities, dtype=torch.bool)
            alphabet[:, ord("A"):ord("A") + 16] = True
            out_of_alphabet = ~alphabet
            illegal_in_alphabet = alphabet & ~legal
            row_forbidden = (probabilities * forbidden).sum(-1)
            row_legal = (probabilities * legal).sum(-1)
            row_oov = (probabilities * out_of_alphabet).sum(-1)
            row_illegal = (probabilities * illegal_in_alphabet).sum(-1)
            forbidden_mass += float(row_forbidden.sum().cpu())
            legal_mass += float(row_legal.sum().cpu())
            out_of_alphabet_mass += float(row_oov.sum().cpu())
            illegal_in_alphabet_mass += float(row_illegal.sum().cpu())
            predictions = probabilities.argmax(-1)
            correct_rows = legal.gather(1, predictions[:, None]).squeeze(1).float()
            correct += float(correct_rows.sum().cpu())
            row_forbidden_values = row_forbidden.detach().cpu().tolist()
            row_legal_values = row_legal.detach().cpu().tolist()
            row_oov_values = row_oov.detach().cpu().tolist()
            row_illegal_values = row_illegal.detach().cpu().tolist()
            row_correct = correct_rows.detach().cpu().tolist()
            for group_id, neg_mass, pos_mass, oov_mass, illegal_mass, is_correct in zip(
                rule_ids.tolist(), row_forbidden_values, row_legal_values,
                row_oov_values, row_illegal_values, row_correct
            ):
                item = per_rule.setdefault(int(group_id), {
                    "samples": 0, "forbidden_mass_sum": 0.0,
                    "legal_mass_sum": 0.0, "out_of_alphabet_mass_sum": 0.0,
                    "illegal_in_alphabet_mass_sum": 0.0, "top1_legal_sum": 0.0,
                })
                item["samples"] += 1
                item["forbidden_mass_sum"] += float(neg_mass)
                item["legal_mass_sum"] += float(pos_mass)
                item["out_of_alphabet_mass_sum"] += float(oov_mass)
                item["illegal_in_alphabet_mass_sum"] += float(illegal_mass)
                item["top1_legal_sum"] += float(is_correct)
            total_loss += float(stats.loss.cpu()) * tokens.shape[0]
            count += tokens.shape[0]
    finally:
        model.train(was_training)
    per_rule_report = {}
    for group_id, item in sorted(per_rule.items()):
        n = max(1, item["samples"])
        per_rule_report[dataset.rule_descriptors[group_id]] = {
            "samples": item["samples"],
            "mean_forbidden_mass": item["forbidden_mass_sum"] / n,
            "mean_legal_mass": item["legal_mass_sum"] / n,
            "mean_out_of_alphabet_mass": item["out_of_alphabet_mass_sum"] / n,
            "mean_illegal_in_alphabet_mass": item["illegal_in_alphabet_mass_sum"] / n,
            "top1_legal_accuracy": item["top1_legal_sum"] / n,
        }
    return {
        "samples": count,
        "negative_set_loss": total_loss / max(1, count),
        "mean_forbidden_mass": forbidden_mass / max(1, count),
        "mean_legal_mass": legal_mass / max(1, count),
        "mean_out_of_alphabet_mass": out_of_alphabet_mass / max(1, count),
        "mean_illegal_in_alphabet_mass": illegal_in_alphabet_mass / max(1, count),
        "top1_legal_accuracy": correct / max(1, count),
        "per_rule": per_rule_report,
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
        eps=float(config["optimizer"].get("eps", 1.0e-8)),
        weight_decay=float(config["optimizer"].get("weight_decay", 0.001)),
    )
    max_steps = int(training["max_steps"])
    curriculum = training.get("demonstration_curriculum", [])
    previous_end = 0.0
    for phase in curriculum:
        end_fraction = float(phase["end_fraction"])
        demo_count = int(phase["demonstrations"])
        if (
            end_fraction <= previous_end or end_fraction > 1.0
            or demo_count < 1 or demo_count > int(train.records[0]["demonstration_count"])
        ):
            raise ValueError("invalid demonstration curriculum phase")
        previous_end = end_fraction
    if curriculum and abs(previous_end - 1.0) > 1e-9:
        raise ValueError("demonstration curriculum must end at fraction 1.0")
    peak_lr = float(config["optimizer"]["lr"])
    warmup_steps = int(training.get("warmup_steps", 0))
    lr_schedule = str(training.get("lr_schedule", "constant"))
    min_lr_ratio = float(training.get("min_lr_ratio", 0.15))
    output = Path(training.get("output_dir", "runs/run33_contextual"))
    output.mkdir(parents=True, exist_ok=True)
    save_every = int(training.get("save_every", 0))
    if save_every < 0:
        raise ValueError("save_every must be non-negative")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    runtime_info = {
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "model_max_seq_len": model_config.max_seq_len,
        "dataset_sequence_length": int(train.tokens.shape[1]),
    }
    if runtime_info["dataset_sequence_length"] > model_config.max_seq_len:
        raise ValueError("Run #33 dataset sequence exceeds model max_seq_len")
    history = []
    demonstration_step_counts = {}
    nominal_token_presentations = 0
    initial_validation = evaluate_contextual(
        model, validation, batch_size, device, objective
    )
    best_validation_loss = float(initial_validation["negative_set_loss"])
    best_validation_step = -1
    best_state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }
    best_checkpoint_path = output / "checkpoint_best_validation.pt"
    torch.save({
        "model": best_state, "config": config, "seed": seed,
        "selection_metric": "validation.negative_set_loss",
        "validation_loss": best_validation_loss, "step": best_validation_step,
    }, best_checkpoint_path)
    for step in range(max_steps):
        active_demonstrations = None
        if curriculum:
            progress = step / max_steps
            active_demonstrations = next(
                int(phase["demonstrations"])
                for phase in curriculum
                if progress < float(phase["end_fraction"])
            )
            train.set_demonstration_count(active_demonstrations)
        try:
            tokens, ids, mask = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            tokens, ids, mask = next(iterator)
        tokens, ids, mask = tokens.to(device), ids.to(device), mask.to(device)
        actual_demonstrations = (
            active_demonstrations
            if active_demonstrations is not None
            else int(train.records[0]["demonstration_count"])
        )
        demonstration_step_counts[str(actual_demonstrations)] = (
            demonstration_step_counts.get(str(actual_demonstrations), 0) + 1
        )
        nominal_token_presentations += int(tokens.shape[0] * tokens.shape[1])
        model.train()
        lr = _scheduled_learning_rate(
            step, max_steps=max_steps, peak_lr=peak_lr,
            warmup_steps=warmup_steps, schedule=lr_schedule,
            min_lr_ratio=min_lr_ratio,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        logits = model(tokens)
        stats = compute_procedural_objective(logits, ids, mask, objective)
        if not torch.isfinite(stats.loss):
            raise FloatingPointError(f"non-finite contextual loss at step {step}")
        stats.loss.backward()
        clipping_mode = str(training.get("gradient_clip_mode", "global"))
        clip_value = float(training.get("grad_clip", 1.0))
        clipping = clip_gradients_(
            model.parameters(),
            mode=clipping_mode,
            max_norm=clip_value,
            agc_clip_factor=clip_value,
            eps=float(training.get("gradient_clip_eps", 1.0e-3)),
            skip_1d=bool(training.get("gradient_clip_skip_1d", True)),
        )
        gradient_norm_value = clipping["pre_clip_global_norm"]
        if not np.isfinite(gradient_norm_value) or not np.isfinite(clipping["post_clip_global_norm"]):
            raise FloatingPointError(f"non-finite contextual gradient at step {step}")
        update_applied = gradient_norm_value > 0.0
        # A zero-signal batch must not trigger AdamW weight decay or stale
        # optimizer momentum; no update is applied without negative gradient.
        if update_applied:
            optimizer.step()
        row = {"step": step, "demonstrations": actual_demonstrations, "learning_rate": lr, "train_loss": float(stats.loss.detach().cpu()),
               "train_forbidden_mass": float(stats.negative_mass.cpu()),
               "gradient_norm_pre_clip": gradient_norm_value,
               "gradient_norm_post_clip": clipping["post_clip_global_norm"],
               "gradient_was_clipped": clipping["clipped_parameter_count"] > 0,
               "gradient_clip_mode": clipping_mode,
               "gradient_clipped_parameter_count": clipping["clipped_parameter_count"],
               "gradient_eligible_parameter_count": clipping["eligible_parameter_count"],
               "gradient_clipped_parameter_fraction": clipping["clipped_parameter_fraction"],
               "gradient_mean_clip_scale": clipping["mean_clip_scale"],
               "gradient_min_clip_scale": clipping["min_clip_scale"],
               "optimizer_update_applied": update_applied}
        interval = int(training.get("eval_every", 0))
        if interval and (step + 1) % interval == 0:
            validation_metrics = evaluate_contextual(
                model, validation, batch_size, device, objective
            )
            row["validation"] = validation_metrics
            validation_loss = float(validation_metrics["negative_set_loss"])
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_validation_step = step
                best_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }
                torch.save({
                    "model": best_state, "config": config, "seed": seed,
                    "selection_metric": "validation.negative_set_loss",
                    "validation_loss": best_validation_loss, "step": best_validation_step,
                }, best_checkpoint_path)
        history.append(row)
        if save_every and (step + 1) % save_every == 0:
            torch.save({
                "model": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "config": config, "seed": seed, "step": step,
                "runtime": runtime_info,
            }, output / "checkpoint_latest.pt")
    torch.save({
        "model": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
        "config": config, "seed": seed, "step": max_steps - 1,
    }, output / "checkpoint_final.pt")
    model.load_state_dict(best_state)
    report = {
        "experiment": "run33_rule_hidden_contextual_inference",
        "seed": seed, "objective": objective,
        "runtime": {
            **runtime_info,
            "peak_cuda_memory_bytes": (
                int(torch.cuda.max_memory_allocated(device))
                if device.type == "cuda" else None
            ),
        },
        "training_examples": len(train), "validation_examples": len(validation),
        "test_examples": len(test), "held_out_rule_examples": len(heldout),
        "sequence_length": int(train.tokens.shape[1]),
        "demonstrations_per_context": int(train.records[0]["demonstration_count"]),
        "training_plan": {
            "optimizer_steps": max_steps,
            "batch_size": batch_size,
            "nominal_example_presentations": max_steps * batch_size,
            "approximate_dataset_passes": max_steps * batch_size / max(1, len(train)),
            "nominal_token_presentations": nominal_token_presentations,
            "demonstration_step_counts": demonstration_step_counts,
            "demonstration_curriculum": curriculum,
            "peak_learning_rate": peak_lr,
            "final_learning_rate": _scheduled_learning_rate(
                max_steps - 1, max_steps=max_steps, peak_lr=peak_lr,
                warmup_steps=warmup_steps, schedule=lr_schedule,
                min_lr_ratio=min_lr_ratio,
            ),
            "learning_rate_schedule": lr_schedule,
            "warmup_steps": warmup_steps,
            "selection_metric": "validation.negative_set_loss",
        },
        "model": model.architecture_report(),
        "metrics": {
            "validation": evaluate_contextual(model, validation, batch_size, device, objective),
            "test": evaluate_contextual(model, test, batch_size, device, objective),
            "held_out_rules": evaluate_contextual(model, heldout, batch_size, device, objective),
        },
        "training_history": history,
        "initial_validation": initial_validation,
        "checkpoint_selection": {
            "metric": "validation.negative_set_loss",
            "best_step": best_validation_step,
            "best_validation_loss": best_validation_loss,
            "checkpoint_file": best_checkpoint_path.name,
            "test_splits_used_for_selection": False,
        },
        "optimizer_update_count": sum(bool(row["optimizer_update_applied"]) for row in history),
        "zero_gradient_steps": sum(not bool(row["optimizer_update_applied"]) for row in history),
        "gradient_clipped_steps": sum(bool(row["gradient_was_clipped"]) for row in history),
        "positive_targets_used_for_optimization": False,
        "rule_descriptors_visible_to_optimizer": False,
    }
    (output / "best_validation.json").write_text(json.dumps({
        "selection_metric": "validation.negative_set_loss",
        "best_step": best_validation_step,
        "best_validation_loss": best_validation_loss,
        "test_splits_used_for_selection": False,
    }, indent=2), encoding="utf-8")
    (output / "test_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output / "metrics.jsonl").open("w", encoding="utf-8") as metrics_file:
        for metric_row in history:
            metrics_file.write(json.dumps(metric_row, sort_keys=True) + "\\n")
    return report
