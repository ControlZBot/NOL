"""Strict negative-only NOL training entry point."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import Dataset, DataLoader
from training.sampler import StatefulRandomSampler, ConstraintCurriculumSampler, create_iterator_preserving_rng
from training.gradient_geometry import GradientGeometryTracker
from tqdm import tqdm

from architecture.model import ModelConfig, NOLFieldNetwork
from objectives.negative import (masked_unlikelihood_loss, masked_log_probability_margin_loss,
                                 adaptive_negative_pressure_weights)
from objectives.set_mass import indexed_negative_set_mass_loss
from training.checkpoint import save_checkpoint, load_checkpoint
from training.amp import make_grad_scaler
from evaluation.diagnostics import field_diagnostics
from data.audit import audit_dataset, sha256_file





def compute_negative_rarity_difficulty(dataset, output_vocab_size: int, chunk_size: int = 8192):
    """Compute per-row negative-byte rarity without materializing full memmaps."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    row_count = len(dataset)
    class_counts = np.zeros(output_vocab_size, dtype=np.int64)
    total_marked = 0

    # First pass builds global class frequencies using bounded temporary arrays.
    for start in range(0, row_count, chunk_size):
        end = min(row_count, start + chunk_size)
        masks = np.asarray(dataset.masks[start:end], dtype=np.bool_)
        tokens = np.asarray(dataset.tokens[start:end], dtype=np.uint16)
        local_rows, positions = np.nonzero(masks)
        marked_ids = tokens[local_rows, positions].astype(np.int64, copy=False)
        if marked_ids.size and bool(((marked_ids < 0) | (marked_ids >= output_vocab_size)).any()):
            raise ValueError("curriculum found a marked target outside the byte output vocabulary")
        class_counts += np.bincount(marked_ids, minlength=output_vocab_size)
        total_marked += int(marked_ids.size)

    if total_marked == 0:
        raise ValueError("curriculum cannot rank a dataset with no marked negative targets")

    row_scores = np.zeros(row_count, dtype=np.float64)
    row_counts = np.zeros(row_count, dtype=np.int64)

    # Second pass converts each marked target's global frequency into a rarity score.
    for start in range(0, row_count, chunk_size):
        end = min(row_count, start + chunk_size)
        masks = np.asarray(dataset.masks[start:end], dtype=np.bool_)
        tokens = np.asarray(dataset.tokens[start:end], dtype=np.uint16)
        local_rows, positions = np.nonzero(masks)
        marked_ids = tokens[local_rows, positions].astype(np.int64, copy=False)
        frequencies = (class_counts[marked_ids] + 1.0) / (total_marked + output_vocab_size)
        rarity = -np.log(frequencies)
        row_scores[start:end] = np.bincount(
            local_rows, weights=rarity, minlength=end - start
        )
        row_counts[start:end] = np.bincount(local_rows, minlength=end - start)

    difficulty = row_scores / np.maximum(row_counts, 1)
    difficulty[row_counts == 0] = np.inf
    return difficulty.tolist()


class NegativeDataset(Dataset):
    def __init__(self, data_dir, split="train"):
        root = Path(data_dir)
        token_path = root / f"tokens_{split}.npy"
        mask_path = root / f"negative_mask_{split}.npy"
        # Backwards compatibility with the earliest alpha dataset layout.
        if split == "train" and not token_path.exists() and (root / "tokens.npy").exists():
            token_path, mask_path = root / "tokens.npy", root / "negative_mask.npy"
        if not token_path.exists() or not mask_path.exists():
            raise FileNotFoundError(f"Missing negative dataset split '{split}' in {root}")
        self.tokens = np.load(token_path, mmap_mode="r")
        self.masks = np.load(mask_path, mmap_mode="r")
        if self.tokens.shape != self.masks.shape:
            raise ValueError("tokens and negative masks must have identical shapes")

    def __len__(self):
        return self.tokens.shape[0]

    def __getitem__(self, idx):
        # Copy avoids read-only NumPy memmap warnings in torch.from_numpy.
        return (
            torch.from_numpy(np.array(self.tokens[idx], dtype=np.int64)),
            torch.from_numpy(np.array(self.masks[idx], dtype=np.bool_)),
        )



def build_resume_contract(config, dataset_audit, data_dir):
    """Fingerprint every setting that changes the optimizer's training trajectory.

    max_steps is included because the curriculum's progress schedule is
    calculated relative to the configured training horizon.
    """
    training_cfg = config["training"]
    dataset_audit_sha256 = hashlib.sha256(
        json.dumps(dataset_audit, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "dataset_manifest_sha256": sha256_file(Path(data_dir) / "manifest.json"),
        "dataset_audit_sha256": dataset_audit_sha256,
        "model": config["model"],
        "objective": config.get("objective", {"name": "log_probability_margin"}),
        "optimizer": config["optimizer"],
        "training_contract": {
            key: training_cfg.get(key) for key in
            ("batch_size", "grad_accum", "warmup_steps", "max_steps", "grad_clip",
             "amp", "require_first_divergence_negative_policy", "constraint_curriculum",
             "adaptive_negative_pressure", "gradient_geometry")
        },
        "seed": int(config.get("seed", 1337)),
    }


def evaluate_split(model, dataset, batch_size, device, max_batches=8, include_field_diagnostics=True):
    if dataset is None or len(dataset) == 0:
        return {}
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    totals, count = 0.0, 0
    max_p = 0.0
    entropies = []
    first_batch = None
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for index, (tokens, masks) in enumerate(loader):
            if max_batches is not None and index >= max_batches:
                break
            tokens, masks = tokens.to(device), masks.to(device)
            inputs, targets, mask = tokens[:, :-1], tokens[:, 1:], masks[:, 1:]
            logits = model(inputs).float()
            probs = logits.softmax(-1)
            selected = probs[mask].gather(-1, targets[mask].unsqueeze(-1)).squeeze(-1)
            if selected.numel():
                totals += float(selected.sum())
                count += selected.numel()
                max_p = max(max_p, float(selected.max()))
            entropies.append(float((-(probs * probs.clamp_min(1e-12).log()).sum(-1)).mean()))
            if first_batch is None:
                first_batch = inputs
    result = {
        "mean_negative_probability": totals / count if count else float("nan"),
        "max_negative_probability": max_p if count else float("nan"),
        "negative_count": count,
        "output_entropy_nats": sum(entropies) / len(entropies) if entropies else float("nan"),
    }
    if first_batch is not None and include_field_diagnostics:
        result.update(field_diagnostics(model, first_batch))
    model.train(was_training)
    return result


def prune_old_checkpoints(output_dir, keep=2):
    """Keep only the most recent full optimizer checkpoints to control disk use."""
    checkpoints = list(Path(output_dir).glob("checkpoint_[0-9]*.pt"))
    checkpoints.sort(key=lambda path: int(path.stem.split("_")[-1]))
    for old_path in checkpoints[:-max(1, int(keep))]:
        old_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    model_config = ModelConfig(**config["model"])
    training_cfg = config["training"]
    if config.get("data", {}).get("format") == "procedural_sparse":
        from training.procedural import train_procedural
        report = train_procedural(args.config, args.data_dir, args.resume)
        print(json.dumps({"procedural_training": report}, indent=2))
        return
    minimum_documents = int(training_cfg.get("min_source_documents", 30))
    dataset_audit = audit_dataset(
        args.data_dir, min_source_documents=minimum_documents,
        require_source_provenance=bool(training_cfg.get("require_source_provenance", False)),
    )
    if int(dataset_audit["sequence_length"]) != model_config.max_seq_len:
        raise ValueError(
            f"dataset sequence length {dataset_audit['sequence_length']} does not match "
            f"model max_seq_len {model_config.max_seq_len}"
        )
    if bool(training_cfg.get("require_first_divergence_negative_policy", False)) and dataset_audit.get("negative_position_policy") != "first_divergence":
        raise ValueError("this training configuration requires a first_divergence negative-position dataset")
    print(json.dumps({"dataset_preflight": dataset_audit}, indent=2))
    seed = int(config.get("seed", 1337))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if bool(training_cfg.get("require_cuda", False)) and not torch.cuda.is_available():
        raise RuntimeError(
            "This research configuration requires a CUDA GPU. CPU fallback is disabled; "
            "use a smoke configuration for CPU-only software tests."
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = NOLFieldNetwork(model_config).to(device)
    print(json.dumps(model.architecture_report(), indent=2))
    print(f"device={device}")

    train_dataset = NegativeDataset(args.data_dir, "train")
    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed + 101)
    # num_workers=0 is deliberate: worker prefetch would advance a stateful
    # sampler beyond the last optimizer-consumed batch and break exact resume.
    requested_workers = int(training_cfg.get("num_workers", 0))
    if requested_workers != 0:
        print("note: forcing num_workers=0 for exact mid-epoch sampler recovery")
    curriculum_cfg = training_cfg.get("constraint_curriculum", {})
    if curriculum_cfg.get("enabled", False):
        # Rank samples by the average rarity of their explicitly marked negative
        # byte IDs. Process the memmaps in bounded chunks to avoid allocating
        # multi-hundred-megabyte int64 copies of the full target dataset.
        difficulty = compute_negative_rarity_difficulty(
            train_dataset, model_config.output_vocab_size
        )
        sampler = ConstraintCurriculumSampler(
            train_dataset, difficulty, generator=loader_generator,
            initial_fraction=curriculum_cfg.get("initial_fraction", 0.25),
        )
    else:
        sampler = StatefulRandomSampler(train_dataset, generator=loader_generator)
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(training_cfg["batch_size"]),
        sampler=sampler,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    if len(train_loader) == 0:
        raise RuntimeError("Training dataset is empty")

    val_id = None
    val_ood = None
    test_dataset = None
    try:
        val_id = NegativeDataset(args.data_dir, "validation_id")
    except FileNotFoundError:
        pass
    try:
        val_ood = NegativeDataset(args.data_dir, "validation_ood")
    except FileNotFoundError:
        pass
    try:
        test_dataset = NegativeDataset(args.data_dir, "test")
    except FileNotFoundError:
        pass

    opt_cfg = config["optimizer"]
    inhibitory_parameters = [
        parameter for name, parameter in model.named_parameters()
        if ".inhibitory." in name
    ]
    inhibitory_ids = {id(parameter) for parameter in inhibitory_parameters}
    ordinary_parameters = [
        parameter for parameter in model.parameters() if id(parameter) not in inhibitory_ids
    ]
    parameter_groups = [{"params": ordinary_parameters, "lr_multiplier": 1.0}]
    inhibitory_lr_multiplier = float(opt_cfg.get("inhibitory_lr_multiplier", 1.0))
    if inhibitory_parameters:
        if inhibitory_lr_multiplier <= 0.0:
            raise ValueError("inhibitory_lr_multiplier must be positive")
        parameter_groups.append({
            "params": inhibitory_parameters,
            "lr_multiplier": inhibitory_lr_multiplier,
        })
    optimizer = torch.optim.AdamW(
        parameter_groups, lr=float(opt_cfg["lr"]),
        betas=tuple(opt_cfg.get("betas", [0.9, 0.95])),
        eps=float(opt_cfg.get("eps", 1e-8)),
        weight_decay=float(opt_cfg.get("weight_decay", 0.0)),
    )
    use_amp = device.type == "cuda" and bool(training_cfg.get("amp", True))
    scaler = make_grad_scaler(use_amp)
    geometry_cfg = training_cfg.get("gradient_geometry", {})
    geometry_tracker = GradientGeometryTracker(geometry_cfg.get("chunks", 16)) if geometry_cfg.get("enabled", False) else None
    geometry_interval = max(1, int(geometry_cfg.get("interval", 25)))

    resume_contract = build_resume_contract(config, dataset_audit, args.data_dir)
    start_step = 0
    if args.resume:
        state = load_checkpoint(
            args.resume, model, optimizer, scaler, map_location=device,
            loader_generator=loader_generator, sampler=sampler,
            expected_metadata=resume_contract,
        )
        start_step = int(state["step"]) + 1
        print(f"resumed at step {start_step}")

    max_steps = int(training_cfg["max_steps"])
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    if start_step > max_steps:
        raise ValueError(
            f"checkpoint resumes at step {start_step}, beyond configured max_steps={max_steps}"
        )

    output_dir = Path(training_cfg.get("output_dir", "runs/nol"))
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.csv"
    fields = [
        "step", "learning_rate", "loss", "mean_negative_probability", "max_negative_probability",
        "active_fraction", "gradient_norm", "val_id_negative_probability",
        "val_ood_negative_probability", "val_id_effective_rank_fraction",
        "val_id_active_channel_fraction", "val_id_inhibition_ratio",
        "val_id_local_rms", "val_id_memory_rms", "val_id_inhibition_rms",
        "val_id_constraint_activity_rms", "val_id_conflict_mean", "val_id_propagation_rms",
        "val_id_resonance_rms", "val_id_consolidated_rms", "val_id_competition_entropy",
        "val_id_constraint_delta_rms", "gradient_geometry_mean_cosine", "gradient_geometry_groups",
    ]
    if args.resume and metrics_path.exists():
        # A run may have been resumed from an older checkpoint after later rows
        # were already written. Retain only rows represented by that checkpoint.
        with metrics_path.open("r", newline="", encoding="utf-8") as existing_file:
            existing_rows = list(csv.DictReader(existing_file))
        retained = [row for row in existing_rows if int(row.get("step", -1)) < start_step]
        with metrics_path.open("w", newline="", encoding="utf-8") as reset_file:
            reset_writer = csv.DictWriter(reset_file, fieldnames=fields)
            reset_writer.writeheader()
            reset_writer.writerows(retained)
    new_log = not metrics_path.exists() or start_step == 0
    with metrics_path.open("w" if new_log else "a", newline="", encoding="utf-8") as log_file:
        writer = csv.DictWriter(log_file, fieldnames=fields)
        if new_log:
            writer.writeheader()

        accumulation = max(1, int(training_cfg.get("grad_accum", 1)))
        eval_every = int(training_cfg.get("eval_every", 200))
        save_every = int(training_cfg.get("save_every", 500))
        iterator = create_iterator_preserving_rng(train_loader)
        step = start_step
        progress = tqdm(total=max_steps, initial=start_step, desc="NOL negative-only")
        while step < max_steps:
            micro_batches = []
            while len(micro_batches) < accumulation:
                try:
                    batch = next(iterator)
                except StopIteration:
                    if isinstance(sampler, ConstraintCurriculumSampler):
                        sampler.set_progress(step / max(1, int(training_cfg["max_steps"])))
                    iterator = create_iterator_preserving_rng(train_loader)
                    batch = next(iterator)
                if bool(batch[1][:, 1:].any()):
                    micro_batches.append(batch)

            base_lr = float(opt_cfg["lr"])
            warmup_steps = max(0, int(training_cfg.get("warmup_steps", 0)))
            scheduled_lr = base_lr if warmup_steps == 0 else base_lr * min(1.0, (step + 1) / warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = scheduled_lr * float(group.get("lr_multiplier", 1.0))

            optimizer.zero_grad(set_to_none=True)
            losses, mean_probabilities, max_probabilities, active_fractions = [], [], [], []
            for token_batch, mask_batch in micro_batches:
                token_batch = token_batch.to(device, non_blocking=True)
                mask_batch = mask_batch.to(device, non_blocking=True)
                inputs = token_batch[:, :-1]
                negative_targets = token_batch[:, 1:]
                negative_mask = mask_batch[:, 1:]

                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    logits = model(inputs)
                    objective_cfg = config.get("objective", {"name": "log_probability_margin"})
                    objective_name = objective_cfg.get("name", "log_probability_margin")
                    pressure_cfg = training_cfg.get("adaptive_negative_pressure", {})
                    pressure_weights = None
                    if pressure_cfg.get("enabled", False) and objective_name in {"log_probability_margin", "unlikelihood"}:
                        pressure_weights = adaptive_negative_pressure_weights(
                            logits, negative_targets, negative_mask,
                            min_weight=pressure_cfg.get("min_weight", 0.5),
                            max_weight=pressure_cfg.get("max_weight", 2.0),
                            power=pressure_cfg.get("power", 0.5),
                        )
                    if objective_name == "log_probability_margin":
                        loss, diagnostics = masked_log_probability_margin_loss(
                            logits, negative_targets, negative_mask,
                            margin=objective_cfg.get("margin", 0.5 / model_config.output_vocab_size),
                            position_weights=pressure_weights,
                        )
                    elif objective_name == "unlikelihood":
                        loss, diagnostics = masked_unlikelihood_loss(
                            logits, negative_targets, negative_mask, position_weights=pressure_weights
                        )
                    elif objective_name == "negative_set_mass":
                        stats = indexed_negative_set_mass_loss(
                            logits, negative_targets, negative_mask,
                            mass_budget=objective_cfg.get("mass_budget", 0.5 / model_config.output_vocab_size),
                        )
                        loss = stats.loss
                        # Keep the existing logger/checkpoint schema compatible.
                        diagnostics = {
                            "negative_count": int(negative_mask.sum().item()),
                            "mean_negative_probability": stats.negative_mass.detach(),
                            "max_negative_probability": stats.max_negative_mass.detach(),
                            "active_fraction": stats.active_fraction,
                        }
                    else:
                        raise ValueError(f"Unknown negative-only objective: {objective_name}")
                    scaled_loss = loss / len(micro_batches)

                scaler.scale(scaled_loss).backward()
                losses.append(float(loss.detach()))
                mean_probabilities.append(float(diagnostics["mean_negative_probability"]))
                max_probabilities.append(float(diagnostics["max_negative_probability"]))
                if "active_fraction" in diagnostics:
                    active_fractions.append(float(diagnostics["active_fraction"]))

            scaler.unscale_(optimizer)
            if not all(torch.isfinite(torch.tensor(value)) for value in losses):
                raise FloatingPointError(f"non-finite objective at step {step}; optimizer step aborted")
            geometry_metrics = (geometry_tracker.observe(model)
                                if geometry_tracker is not None and step % geometry_interval == 0 else {})
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(training_cfg.get("grad_clip", 1.0))
            )
            if not torch.isfinite(torch.as_tensor(gradient_norm)):
                optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError(f"non-finite gradient norm at step {step}; optimizer step aborted")
            scaler.step(optimizer)
            scaler.update()

            mean_loss = sum(losses) / len(losses)
            mean_probability = sum(mean_probabilities) / len(mean_probabilities)
            max_probability = max(max_probabilities)
            active_fraction = sum(active_fractions) / len(active_fractions) if active_fractions else float("nan")
            row = {
                "step": step,
                "learning_rate": scheduled_lr,
                "loss": mean_loss,
                "mean_negative_probability": mean_probability,
                "max_negative_probability": max_probability,
                "active_fraction": active_fraction,
                "gradient_norm": float(gradient_norm),
                "val_id_negative_probability": "",
                "val_ood_negative_probability": "",
                "val_id_effective_rank_fraction": "",
                "val_id_active_channel_fraction": "",
                "val_id_inhibition_ratio": "",
                "val_id_local_rms": "",
                "val_id_memory_rms": "",
                "val_id_inhibition_rms": "",
                "val_id_constraint_activity_rms": "",
                "val_id_conflict_mean": "",
                "val_id_propagation_rms": "",
                "val_id_resonance_rms": "",
                "val_id_consolidated_rms": "",
                "val_id_competition_entropy": "",
                "val_id_constraint_delta_rms": "",
                "gradient_geometry_mean_cosine": geometry_metrics.get("gradient_geometry_mean_cosine", ""),
                "gradient_geometry_groups": geometry_metrics.get("gradient_geometry_groups", ""),
            }

            if eval_every > 0 and step > 0 and step % eval_every == 0:
                id_metrics = evaluate_split(model, val_id, batch_size=1, device=device, include_field_diagnostics=True)
                ood_metrics = evaluate_split(model, val_ood, batch_size=1, device=device, include_field_diagnostics=False)
                row["val_id_negative_probability"] = id_metrics.get("mean_negative_probability", "")
                row["val_ood_negative_probability"] = ood_metrics.get("mean_negative_probability", "")
                row["val_id_effective_rank_fraction"] = id_metrics.get("effective_rank_fraction", "")
                row["val_id_active_channel_fraction"] = id_metrics.get("active_channel_fraction", "")
                row["val_id_inhibition_ratio"] = id_metrics.get("mean_layer_inhibition_to_unconstrained_ratio", "")
                row["val_id_local_rms"] = id_metrics.get("mean_layer_local_rms", "")
                row["val_id_memory_rms"] = id_metrics.get("mean_layer_memory_rms", "")
                row["val_id_inhibition_rms"] = id_metrics.get("mean_layer_inhibition_rms", "")
                row["val_id_constraint_activity_rms"] = id_metrics.get("mean_layer_constraint_activity_rms", "")
                row["val_id_conflict_mean"] = id_metrics.get("mean_layer_conflict_mean", "")
                row["val_id_propagation_rms"] = id_metrics.get("mean_layer_propagation_rms", "")
                row["val_id_resonance_rms"] = id_metrics.get("mean_layer_resonance_rms", "")
                row["val_id_consolidated_rms"] = id_metrics.get("mean_layer_consolidated_rms", "")
                row["val_id_competition_entropy"] = id_metrics.get("mean_layer_competition_entropy", "")
                row["val_id_constraint_delta_rms"] = id_metrics.get("mean_layer_constraint_delta_rms", "")
                model.train()
                print(f"\nvalidation step={step}: in_distribution={id_metrics} out_of_distribution={ood_metrics}")

            writer.writerow(row)
            if step % 20 == 0:
                log_file.flush()
            if save_every > 0 and step > 0 and step % save_every == 0:
                save_checkpoint(
                    output_dir / f"checkpoint_{step}.pt", model, optimizer, scaler,
                    step, config, seed, loader_generator, sampler, resume_contract,
                )
                prune_old_checkpoints(output_dir, training_cfg.get("keep_checkpoints", 2))

            progress.update(1)
            progress.set_postfix(loss=f"{mean_loss:.4f}", pneg=f"{mean_probability:.5f}")
            step += 1

        save_checkpoint(
            output_dir / "checkpoint_final.pt", model, optimizer, scaler,
            step - 1, config, seed, loader_generator, sampler, resume_contract,
        )
        progress.close()
        log_file.flush()

    # The independent test split is evaluated once after training. It is never
    # used for checkpoint selection, scheduling, or optimizer updates.
    test_metrics = evaluate_split(
        model, test_dataset, batch_size=1, device=device,
        include_field_diagnostics=True, max_batches=None,
    ) if test_dataset is not None else {"status": "test split unavailable"}
    (output_dir / "test_report.json").write_text(json.dumps({
        "evaluation_only": True,
        "used_for_checkpoint_selection": False,
        "training_updates": "none",
        "metrics": test_metrics,
    }, indent=2), encoding="utf-8")
    (output_dir / "config_used.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output_dir / "dataset_preflight.json").write_text(json.dumps({
        "manifest_sha256": sha256_file(Path(args.data_dir) / "manifest.json"),
        "audit": dataset_audit,
    }, indent=2), encoding="utf-8")
    (output_dir / "architecture.json").write_text(json.dumps(model.architecture_report(), indent=2), encoding="utf-8")
    print("Training complete. Validation is negative-only; no clean-text metric selects checkpoints.")


if __name__ == "__main__":
    main()
