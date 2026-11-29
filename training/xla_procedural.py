"""Eight-replica PyTorch/XLA trainer for NOL procedural negative constraints.

This is replicated data-parallel training, not FSDP: each TPU core owns a full
model replica and DistributedSampler gives each replica disjoint examples.
Gradients are reduced by xm.optimizer_step. Checkpoints are written by ordinal
zero only after a rendezvous and contain CPU model/optimizer state.

The dataset's rule-derived negative sets are independently validated by
ProceduralNegativeDataset before any optimizer update. No positive targets are
passed to the objective.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from architecture.model import ModelConfig, NOLFieldNetwork
from objectives.procedural import compute_procedural_objective
from training.checkpoint import save_checkpoint
from training.gradient_clipping import clip_gradients_
from training.procedural import (
    ProceduralNegativeDataset,
    _build_procedural_optimizer,
    _scheduled_learning_rate,
    _validate_procedural_manifest,
    evaluate_procedural,
)


def _cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_tree(item) for item in value)
    return value


def _write_checkpoint(path, model, optimizer, step, epoch, batch_offset,
                      config, seed, contract_hash, xm, final=False):
    xm.rendezvous(f"nol-checkpoint-before-{step}")
    if xm.is_master_ordinal(local=False):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": _cpu_tree(model.state_dict()),
            "optimizer": _cpu_tree(optimizer.state_dict()),
            "step": int(step),
            "epoch": int(epoch),
            "batch_offset": int(batch_offset),
            "config": config,
            "seed": int(seed),
            "data_contract_sha256": contract_hash,
            "backend": "torch_xla_pjrt_replicated_data_parallel",
            "world_size": int(__import__("torch_xla.runtime", fromlist=["world_size"]).world_size()),
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        os.replace(temporary, path)
        if final:
            final_path = path.parent / "checkpoint_final.pt"
            final_tmp = final_path.with_suffix(".pt.tmp")
            torch.save(payload, final_tmp)
            os.replace(final_tmp, final_path)
    xm.rendezvous(f"nol-checkpoint-after-{step}")


def _worker(index, config_path, data_dir, resume_path):
    xm = importlib.import_module("torch_xla.core.xla_model")
    xr = importlib.import_module("torch_xla.runtime")

    config_path = Path(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_config = ModelConfig(**config["model"])
    training = config["training"]
    optimizer_config = config["optimizer"]
    objective = dict(config.get("objective", {}))
    objective_name = str(objective.get("name", "negative_set_log_odds"))
    seed = int(config.get("seed", 1337))
    rank = int(xr.global_ordinal())
    world_size = int(xr.world_size())
    if world_size != 8:
        raise RuntimeError(f"Expected 8 TPU replicas for v5e-8, found {world_size}")

    # Identical initialization on every replica; per-rank stochastic streams
    # are separated only after parameters have been initialized.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = xm.xla_device()
    model = NOLFieldNetwork(model_config).to(device)
    torch.manual_seed(seed + 100003 * (rank + 1))

    root = Path(data_dir)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _validate_procedural_manifest(manifest, config.get("data", {}))
    train_data = ProceduralNegativeDataset(root, "train")
    validation = ProceduralNegativeDataset(root, "validation")
    test = ProceduralNegativeDataset(root, "test")
    held_out = ProceduralNegativeDataset(root, "held_out_test")
    splits = {
        "train": train_data, "validation": validation,
        "test": test, "held_out_test": held_out,
    }
    for left_index, left_name in enumerate(splits):
        for right_name in list(splits)[left_index + 1:]:
            if splits[left_name].context_hashes & splits[right_name].context_hashes:
                raise ValueError(f"procedural context leakage: {left_name}/{right_name}")
    if len(train_data.rule_signatures) != 24 or len(held_out.rule_signatures) != 12:
        raise ValueError("expected 24 seen and 12 held-out rule signatures")

    batch_size = int(training.get("batch_size", 4))
    accumulation = int(training.get("grad_accum", 1))
    max_steps = int(training.get("max_steps", 100000))
    save_every = int(training.get("save_every", 500))
    eval_every = int(training.get("eval_every", 2000))
    full_eval_every = int(training.get("full_eval_every", 10000))
    wallclock_seconds = float(training.get("wallclock_seconds", 8 * 3600 + 20 * 60))
    if min(batch_size, accumulation, max_steps, save_every) < 1:
        raise ValueError("batch_size, grad_accum, max_steps, save_every must be positive")
    if wallclock_seconds <= 0 or not math.isfinite(wallclock_seconds):
        raise ValueError("wallclock_seconds must be finite and positive")

    sampler = DistributedSampler(
        train_data, num_replicas=world_size, rank=rank,
        shuffle=True, seed=seed, drop_last=True,
    )
    loader = DataLoader(
        train_data, batch_size=batch_size, sampler=sampler,
        num_workers=0, drop_last=True, pin_memory=False,
    )
    if len(loader) < accumulation:
        raise ValueError("per-replica dataset has fewer batches than gradient accumulation")

    optimizer = _build_procedural_optimizer(model, optimizer_config)
    objective.setdefault("name", objective_name)
    mass_budget = float(objective.get("mass_budget", 0.01))
    if not 0.0 < mass_budget < 1.0:
        raise ValueError("objective mass_budget must be between 0 and 1")

    contract = {
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "train_samples": len(train_data),
        "validation_samples": len(validation),
        "test_samples": len(test),
        "held_out_samples": len(held_out),
        "model": config["model"],
        "objective": objective,
        "optimizer": optimizer_config,
        "training": {
            key: training.get(key) for key in (
                "batch_size", "grad_accum", "max_steps", "grad_clip",
                "gradient_clip_mode", "gradient_clip_eps",
                "gradient_clip_skip_1d", "precision",
            )
        },
        "world_size": world_size,
        "seed": seed,
    }
    contract_hash = hashlib.sha256(
        json.dumps(contract, sort_keys=True).encode("utf-8")
    ).hexdigest()
    start_step, epoch, batch_offset = 0, 0, 0
    if resume_path:
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        if state.get("data_contract_sha256") != contract_hash:
            raise ValueError("resume checkpoint contract does not match data/model/objective/optimizer/world size")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"]) + 1
        epoch = int(state["epoch"])
        batch_offset = int(state["batch_offset"])

    output_dir = Path(training.get("output_dir", "runs/nol_tpu_v5e8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    if rank == 0 and start_step and metrics_path.exists():
        rows = [
            line for line in metrics_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and int(json.loads(line)["step"]) < start_step
        ]
        metrics_path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")

    def make_iterator(current_epoch, skip):
        sampler.set_epoch(current_epoch)
        iterator = iter(loader)
        for _ in range(skip):
            try:
                next(iterator)
            except StopIteration as exc:
                raise ValueError("checkpoint batch offset exceeds the epoch length") from exc
        return iterator

    iterator = make_iterator(epoch, batch_offset)
    epoch_batches = len(loader)
    step = start_step
    started = time.monotonic()
    last_checkpoint = started
    precision = str(training.get("precision", "bf16")).lower()
    use_bf16 = precision == "bf16"
    if precision not in {"bf16", "fp32"}:
        raise ValueError("TPU precision must be bf16 or fp32")
    grad_clip = float(training.get("grad_clip", 0.01))
    clip_mode = str(training.get("gradient_clip_mode", "adaptive"))
    clip_eps = float(training.get("gradient_clip_eps", 1e-3))
    skip_1d = bool(training.get("gradient_clip_skip_1d", True))
    warmup = int(training.get("warmup_steps", 0))
    peak_lr = float(optimizer_config["lr"])
    schedule = str(training.get("lr_schedule", "cosine"))
    min_lr_ratio = float(training.get("min_lr_ratio", 0.15))
    stop_reason = "max_steps_reached"

    best_path = output_dir / "checkpoint_best_validation.pt"
    best_validation_loss = float("inf")
    if rank == 0:
        initial_validation = evaluate_procedural(
            model, validation, batch_size, device,
            mass_budget=mass_budget, objective_config=objective,
        )
        best_validation_loss = float(initial_validation["mean_negative_set_loss"])
        temporary_best = best_path.with_suffix(".pt.tmp")
        torch.save(_cpu_tree(model.state_dict()), temporary_best)
        os.replace(temporary_best, best_path)
        (output_dir / "best_validation.json").write_text(
            json.dumps({
                "step": start_step - 1,
                "validation_loss": best_validation_loss,
                "selection_metric": "validation.mean_negative_set_loss",
            }, indent=2), encoding="utf-8"
        )
    xm.rendezvous("nol-initial-validation-complete")
    log = metrics_path.open("a", encoding="utf-8") if rank == 0 else None
    try:
        while step < max_steps:
            micro_batches = []
            for _ in range(accumulation):
                try:
                    batch = next(iterator)
                except StopIteration:
                    epoch += 1
                    batch_offset = 0
                    iterator = make_iterator(epoch, 0)
                    batch = next(iterator)
                batch_offset += 1
                micro_batches.append(batch)

            lr = _scheduled_learning_rate(
                step, max_steps=max_steps, peak_lr=peak_lr,
                warmup_steps=warmup, schedule=schedule,
                min_lr_ratio=min_lr_ratio,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr * float(group.get("lr_multiplier", 1.0))
            optimizer.zero_grad(set_to_none=True)
            loss_values, forbidden_values, active_values = [], [], []
            torch.manual_seed(seed + 100003 * (rank + 1) + step)
            for tokens, negative_ids, negative_mask in micro_batches:
                tokens = tokens.to(device)
                negative_ids = negative_ids.to(device)
                negative_mask = negative_mask.to(device)
                with torch.autocast(
                    device_type="xla", dtype=torch.bfloat16, enabled=use_bf16
                ):
                    logits = model(tokens)
                    stats = compute_procedural_objective(
                        logits, negative_ids, negative_mask, objective
                    )
                    loss = stats.loss / accumulation
                if not torch.isfinite(loss.detach()).all():
                    raise FloatingPointError(f"non-finite TPU loss at step {step}")
                loss.backward()
                loss_values.append(stats.loss.detach().float())
                forbidden_values.append(stats.negative_mass.detach().float())
                active_values.append(stats.active_fraction.detach().float())

            clipping = clip_gradients_(
                model.parameters(), mode=clip_mode, max_norm=grad_clip,
                agc_clip_factor=grad_clip, eps=clip_eps, skip_1d=skip_1d,
            )
            if not math.isfinite(clipping["pre_clip_global_norm"]):
                raise FloatingPointError(f"non-finite TPU gradient norm at step {step}")
            if clipping["pre_clip_global_norm"] <= 0.0:
                raise FloatingPointError(f"zero TPU gradient norm at step {step}")
            xm.optimizer_step(optimizer, barrier=True)

            values = torch.stack([
                torch.stack(loss_values).mean(),
                torch.stack(forbidden_values).mean(),
                torch.stack(active_values).mean(),
            ]).detach().cpu().tolist()
            row = {
                "step": step, "learning_rate": lr,
                "loss": values[0], "mean_forbidden_mass": values[1],
                "active_fraction_over_budget": values[2],
                "gradient_norm_pre_clip": clipping["pre_clip_global_norm"],
                "gradient_norm_post_clip": clipping["post_clip_global_norm"],
                "gradient_clipped_parameter_count": clipping["clipped_parameter_count"],
                "gradient_eligible_parameter_count": clipping["eligible_parameter_count"],
                "gradient_mean_clip_scale": clipping["mean_clip_scale"],
                "gradient_min_clip_scale": clipping["min_clip_scale"],
                "world_size": world_size, "device": str(device),
                "objective": objective_name,
            }
            if rank == 0:
                log.write(json.dumps(row, sort_keys=True) + "\n")
                if step % 10 == 0:
                    log.flush()

            if eval_every > 0 and (step + 1) % eval_every == 0:
                xm.rendezvous(f"nol-validation-before-{step}")
                if rank == 0:
                    validation_metrics = evaluate_procedural(
                        model, validation, batch_size, device,
                        mass_budget=mass_budget, objective_config=objective,
                    )
                    validation_loss = float(validation_metrics["mean_negative_set_loss"])
                    if validation_loss < best_validation_loss:
                        best_validation_loss = validation_loss
                        temporary_best = best_path.with_suffix(".pt.tmp")
                        torch.save(_cpu_tree(model.state_dict()), temporary_best)
                        os.replace(temporary_best, best_path)
                        (output_dir / "best_validation.json").write_text(
                            json.dumps({
                                "step": step,
                                "validation_loss": validation_loss,
                                "selection_metric": "validation.mean_negative_set_loss",
                            }, indent=2), encoding="utf-8"
                        )
                    log.write(json.dumps({
                        "step": step, "event": "validation",
                        "metrics": validation_metrics,
                        "best_validation_loss": best_validation_loss,
                    }, sort_keys=True) + "\\n")
                    log.flush()
                xm.rendezvous(f"nol-validation-after-{step}")

            if full_eval_every > 0 and (step + 1) % full_eval_every == 0:
                xm.rendezvous(f"nol-full-eval-before-{step}")
                if rank == 0:
                    full_metrics = {
                        "train": evaluate_procedural(model, train_data, batch_size, device, mass_budget=mass_budget, objective_config=objective),
                        "test_in_distribution": evaluate_procedural(model, test, batch_size, device, mass_budget=mass_budget, objective_config=objective),
                        "test_held_out_rules": evaluate_procedural(model, held_out, batch_size, device, mass_budget=mass_budget, objective_config=objective),
                    }
                    (output_dir / f"evaluation_step_{step}.json").write_text(
                        json.dumps(full_metrics, indent=2), encoding="utf-8"
                    )
                xm.rendezvous(f"nol-full-eval-after-{step}")

            step += 1
            if save_every > 0 and step % save_every == 0:
                _write_checkpoint(
                    output_dir / "checkpoint_latest.pt", model, optimizer,
                    step - 1, epoch, batch_offset, config, seed, contract_hash, xm,
                )
                last_checkpoint = time.monotonic()

            if step % 50 == 0:
                local_stop = (time.monotonic() - started) >= wallclock_seconds
                stop = xm.mesh_reduce(
                    f"nol-wallclock-stop-{step}", int(local_stop), lambda values: max(values)
                )
                if stop:
                    stop_reason = "wallclock_budget_reached"
                    break

        _write_checkpoint(
            output_dir / "checkpoint_latest.pt", model, optimizer,
            step - 1, epoch, batch_offset, config, seed, contract_hash, xm,
            final=True,
        )
        xm.rendezvous("nol-final-evaluation-before")
        final_metrics = None
        if rank == 0:
            final_metrics = {
                "validation": evaluate_procedural(model, validation, batch_size, device, mass_budget=mass_budget, objective_config=objective),
                "test_in_distribution": evaluate_procedural(model, test, batch_size, device, mass_budget=mass_budget, objective_config=objective),
                "test_held_out_rules": evaluate_procedural(model, held_out, batch_size, device, mass_budget=mass_budget, objective_config=objective),
            }
        xm.rendezvous("nol-final-evaluation-after")
        if rank == 0:
            report = {
                "status": "completed", "stop_reason": stop_reason,
                "steps_completed": step, "world_size": world_size,
                "device": str(device), "elapsed_seconds": time.monotonic() - started,
                "model_parameters": model.parameter_count(),
                "precision": precision, "objective": objective,
                "best_validation_loss": best_validation_loss,
                "global_batch_size": batch_size * accumulation * world_size,
                "nominal_example_presentations": step * batch_size * accumulation * world_size,
                "approximate_dataset_passes": (step * batch_size * accumulation * world_size) / len(train_data),
                "data_contract_sha256": contract_hash,
                "metrics": final_metrics,
            }
            (output_dir / "test_report.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8"
            )
            (output_dir / "run_metadata.json").write_text(
                json.dumps({
                    "backend": "torch_xla_pjrt_replicated_data_parallel",
                    "world_size": world_size, "seed": seed,
                    "config": config, "data_contract_sha256": contract_hash,
                }, indent=2), encoding="utf-8"
            )
    finally:
        if log is not None:
            log.close()


def train_tpu_procedural(config_path, data_dir, resume=None):
    try:
        importlib.import_module("torch_xla")
        xr = importlib.import_module("torch_xla.runtime")
        xmp = importlib.import_module("torch_xla.distributed.xla_multiprocessing")
    except Exception as exc:
        raise RuntimeError(
            "PyTorch/XLA is required. Select Kaggle TPU v5e-8 in the notebook UI."
        ) from exc
    if str(xr.device_type()).upper() != "TPU":
        raise RuntimeError(f"Expected TPU runtime, got {xr.device_type()}")
    if int(xr.global_runtime_device_count()) != 8:
        raise RuntimeError(
            f"Expected exactly eight TPU devices, found {xr.global_runtime_device_count()}"
        )
    xmp.spawn(
        _worker, args=(str(config_path), str(data_dir), resume),
        nprocs=None, start_method="spawn",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()
    train_tpu_procedural(args.config, args.data_dir, args.resume)


if __name__ == "__main__":
    main()
