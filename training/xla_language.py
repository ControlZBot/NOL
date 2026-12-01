"""Eight-replica TPU trainer for byte-level English plus formal logic constraints."""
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
from training.gradient_clipping import clip_gradients_
from training.language import (
    EnglishNegativeDataset, PaddedProceduralDataset, PaddedArithmeticDataset,
    BalancedLogicDataset, EnglishLogicMixture, evaluate_language_dataset,
)
from training.procedural import _build_procedural_optimizer, _scheduled_learning_rate


def _clip_gradients_xla_(parameters, *, mode, max_norm, agc_clip_factor, eps, skip_1d):
    """XLA-resident clipping; return scalar tensors and avoid host syncs."""
    params = [parameter for parameter in parameters if parameter.grad is not None]
    if mode not in {"global", "adaptive"}:
        raise ValueError("gradient clipping mode must be 'global' or 'adaptive'")
    if not math.isfinite(float(max_norm)) or max_norm <= 0:
        raise ValueError("max_norm must be finite and positive")
    if not math.isfinite(float(agc_clip_factor)) or agc_clip_factor <= 0:
        raise ValueError("agc_clip_factor must be finite and positive")
    if not math.isfinite(float(eps)) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    if not params:
        zero = torch.zeros((), dtype=torch.float32)
        return {
            "pre_clip_global_norm": zero, "post_clip_global_norm": zero,
            "clipped_parameter_count": zero, "eligible_parameter_count": zero,
            "mean_clip_scale": torch.ones_like(zero), "min_clip_scale": torch.ones_like(zero),
        }

    grad_norms = [torch.linalg.vector_norm(parameter.grad.detach().float()) for parameter in params]
    pre_norm = torch.linalg.vector_norm(torch.stack(grad_norms))
    if mode == "global":
        scale = torch.clamp(
            torch.as_tensor(float(max_norm), device=pre_norm.device) /
            pre_norm.clamp_min(1.0e-12), max=1.0,
        )
        for parameter in params:
            parameter.grad.mul_(scale.to(dtype=parameter.grad.dtype))
        clipped_count = (pre_norm > float(max_norm)).to(torch.float32)
        eligible_count = torch.as_tensor(float(len(params)), device=pre_norm.device)
        mean_scale = scale
        min_scale = scale
    else:
        eligible = [parameter for parameter in params if not (skip_1d and parameter.ndim <= 1)]
        if eligible:
            parameter_norms = torch.stack([
                torch.linalg.vector_norm(parameter.detach().float()) for parameter in eligible
            ])
            eligible_grad_norms = torch.stack([
                torch.linalg.vector_norm(parameter.grad.detach().float()) for parameter in eligible
            ])
            limits = parameter_norms.clamp_min(float(eps)) * float(agc_clip_factor)
            scales = torch.clamp(limits / eligible_grad_norms.clamp_min(1.0e-12), max=1.0)
            for parameter, scale in zip(eligible, scales):
                parameter.grad.mul_(scale.to(dtype=parameter.grad.dtype))
            clipped_count = (scales < 1.0).sum().to(torch.float32)
            eligible_count = torch.as_tensor(float(len(eligible)), device=pre_norm.device)
            mean_scale = scales.mean()
            min_scale = scales.min()
        else:
            clipped_count = torch.zeros((), device=pre_norm.device)
            eligible_count = torch.zeros((), device=pre_norm.device)
            mean_scale = torch.ones((), device=pre_norm.device)
            min_scale = torch.ones((), device=pre_norm.device)

    post_norm = torch.linalg.vector_norm(torch.stack([
        torch.linalg.vector_norm(parameter.grad.detach().float()) for parameter in params
    ]))
    return {
        "pre_clip_global_norm": pre_norm,
        "post_clip_global_norm": post_norm,
        "clipped_parameter_count": clipped_count,
        "eligible_parameter_count": eligible_count,
        "mean_clip_scale": mean_scale,
        "min_clip_scale": min_scale,
    }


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


def _checkpoint(path, model, optimizer, step, epoch, batch_offset,
                 config, seed, contract_hash, xm, best_validation_score,
                 elapsed_seconds, final=False):
    xm.rendezvous(f"nol-language-checkpoint-before-{step}")
    if xm.is_master_ordinal(local=False):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": _cpu_tree(model.state_dict()),
            "optimizer": _cpu_tree(optimizer.state_dict()),
            "step": int(step), "epoch": int(epoch),
            "batch_offset": int(batch_offset),
            "config": config, "seed": int(seed),
            "data_contract_sha256": contract_hash,
            "best_validation_score": float(best_validation_score),
            "elapsed_seconds": float(elapsed_seconds),
            "backend": "torch_xla_pjrt_replicated_data_parallel",
            "world_size": 8,
            "torch_rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        os.replace(temporary, path)
        if final:
            final_path = path.parent / "checkpoint_final.pt"
            final_tmp = final_path.with_suffix(".pt.tmp")
            torch.save(payload, final_tmp)
            os.replace(final_tmp, final_path)
    xm.rendezvous(f"nol-language-checkpoint-after-{step}")


def _worker(index, config_path, english_dir, logic_dir, arithmetic_dir, resume_path):
    xm = importlib.import_module("torch_xla.core.xla_model")
    xr = importlib.import_module("torch_xla.runtime")

    config_path = Path(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_config = ModelConfig(**config["model"])
    training = config["training"]
    optimizer_config = config["optimizer"]
    objective = dict(config.get("objective", {}))
    objective.setdefault("name", "negative_set_log_odds")
    seed = int(config.get("seed", 1337))
    if str(xr.device_type()).upper() != "TPU":
        raise RuntimeError(f"expected TPU runtime, got {xr.device_type()}")
    if int(xr.global_runtime_device_count()) != 8:
        raise RuntimeError(f"expected eight TPU devices, found {xr.global_runtime_device_count()}")
    rank = int(xr.global_ordinal())
    world_size = int(xr.world_size())
    if world_size != 8:
        raise RuntimeError(f"expected 8 TPU replicas, found {world_size}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = xm.xla_device()
    model = NOLFieldNetwork(model_config).to(device)
    torch.manual_seed(seed + 100003 * (rank + 1))

    english_train = EnglishNegativeDataset(english_dir, "train", validate_metadata=(rank == 0))
    english_validation = EnglishNegativeDataset(english_dir, "validation", validate_metadata=(rank == 0))
    english_test = EnglishNegativeDataset(english_dir, "test", validate_metadata=(rank == 0))
    transition_train = PaddedProceduralDataset(logic_dir, "train", model_config.max_seq_len)
    transition_validation = PaddedProceduralDataset(logic_dir, "validation", model_config.max_seq_len)
    transition_test = PaddedProceduralDataset(logic_dir, "test", model_config.max_seq_len)
    transition_held_out = PaddedProceduralDataset(logic_dir, "held_out_test", model_config.max_seq_len)
    arithmetic_train = PaddedArithmeticDataset(arithmetic_dir, "train", model_config.max_seq_len)
    arithmetic_validation = PaddedArithmeticDataset(arithmetic_dir, "validation", model_config.max_seq_len)
    arithmetic_test = PaddedArithmeticDataset(arithmetic_dir, "test", model_config.max_seq_len)
    arithmetic_held_out = PaddedArithmeticDataset(arithmetic_dir, "held_out_test", model_config.max_seq_len)
    logic_train = BalancedLogicDataset((transition_train, arithmetic_train))
    logic_validation = BalancedLogicDataset((transition_validation, arithmetic_validation))
    logic_test = BalancedLogicDataset((transition_test, arithmetic_test))
    logic_held_out = BalancedLogicDataset((transition_held_out, arithmetic_held_out))

    mixture_ratio = int(config.get("data", {}).get("english_per_logic", 19))
    train_data = EnglishLogicMixture(english_train, logic_train, mixture_ratio)
    batch_size = int(training.get("batch_size", 1))
    eval_batch_size = int(training.get("eval_batch_size", 16))
    eval_sample_limit = int(training.get("eval_sample_limit", 4096))
    accumulation = int(training.get("grad_accum", 1))
    max_steps = int(training.get("max_steps", 100000))
    save_every = int(training.get("save_every", 250))
    eval_every = int(training.get("eval_every", 2000))
    wallclock_seconds = float(training.get("wallclock_seconds", 27000))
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
        num_workers=0, drop_last=True,
    )
    if len(loader) < accumulation:
        raise ValueError("training mixture has too few batches for gradient accumulation")

    english_manifest = Path(english_dir) / "manifest.json"
    logic_manifest = Path(logic_dir) / "manifest.json"
    arithmetic_manifest = Path(arithmetic_dir) / "manifest.json"
    english_manifest_data = json.loads(english_manifest.read_text(encoding="utf-8"))
    logic_manifest_data = json.loads(logic_manifest.read_text(encoding="utf-8"))
    arithmetic_manifest_data = json.loads(arithmetic_manifest.read_text(encoding="utf-8"))
    contract = {
        "english_manifest_sha256": hashlib.sha256(english_manifest.read_bytes()).hexdigest(),
        "english_prepared_file_sha256": english_manifest_data.get("prepared_file_sha256", {}),
        "logic_manifest_sha256": hashlib.sha256(logic_manifest.read_bytes()).hexdigest(),
        "logic_prepared_file_sha256": logic_manifest_data.get("prepared_file_sha256", {}),
        "arithmetic_manifest_sha256": hashlib.sha256(arithmetic_manifest.read_bytes()).hexdigest(),
        "arithmetic_prepared_file_sha256": arithmetic_manifest_data.get("prepared_file_sha256", {}),
        # Bind resume to the entire effective config, not a hand-picked subset.
        "full_config": config,
        "world_size": world_size,
        "english_per_logic": mixture_ratio,
    }
    contract_hash = hashlib.sha256(
        json.dumps(contract, sort_keys=True).encode("utf-8")
    ).hexdigest()

    optimizer = _build_procedural_optimizer(model, optimizer_config)
    start_step, epoch, batch_offset = 0, 0, 0
    best_validation_score = float("inf")
    prior_elapsed_seconds = 0.0
    if resume_path:
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        if state.get("data_contract_sha256") != contract_hash:
            raise ValueError("resume checkpoint does not match data/model/objective/optimizer contract")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"]) + 1
        epoch = int(state["epoch"])
        batch_offset = int(state["batch_offset"])
        best_validation_score = float(state.get("best_validation_score", float("inf")))
        prior_elapsed_seconds = float(state.get("elapsed_seconds", 0.0))
        if not math.isfinite(prior_elapsed_seconds) or prior_elapsed_seconds < 0:
            raise ValueError("resume checkpoint contains invalid elapsed_seconds")
        if state.get("torch_rng_state") is not None:
            torch.set_rng_state(state["torch_rng_state"])
        if state.get("numpy_rng_state") is not None:
            np.random.set_state(state["numpy_rng_state"])
        if state.get("python_rng_state") is not None:
            random.setstate(state["python_rng_state"])

    output_dir = Path(training.get("output_dir", "/kaggle/working/nol_english_logic"))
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
                raise ValueError("checkpoint batch offset exceeds epoch length") from exc
        return iterator

    iterator = make_iterator(epoch, batch_offset)
    step = start_step
    started = time.monotonic()

    def elapsed_total():
        return prior_elapsed_seconds + max(0.0, time.monotonic() - started)

    precision = str(training.get("precision", "bf16")).lower()
    if precision not in {"bf16", "fp32"}:
        raise ValueError("precision must be bf16 or fp32")
    use_bf16 = precision == "bf16"
    grad_clip = float(training.get("grad_clip", 0.01))
    clip_mode = str(training.get("gradient_clip_mode", "adaptive"))
    clip_eps = float(training.get("gradient_clip_eps", 1e-3))
    skip_1d = bool(training.get("gradient_clip_skip_1d", True))
    warmup = int(training.get("warmup_steps", 2000))
    peak_lr = float(optimizer_config["lr"])
    schedule = str(training.get("lr_schedule", "cosine"))
    min_lr_ratio = float(training.get("min_lr_ratio", 0.15))
    stop_reason = "max_steps_reached"
    log = metrics_path.open("a", encoding="utf-8") if rank == 0 else None

    # Same-session TPU preflight: compile a real 1024-byte batch, verify finite
    # loss/gradients and exercise adaptive clipping without updating weights.
    preflight_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=False, num_workers=0
    )
    preflight_tokens, preflight_ids, preflight_mask = next(iter(preflight_loader))
    preflight_tokens = preflight_tokens.to(device)
    preflight_ids = preflight_ids.to(device)
    preflight_mask = preflight_mask.to(device)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="xla", dtype=torch.bfloat16, enabled=use_bf16):
        preflight_logits = model(preflight_tokens)[:, -1:, :]
        preflight_stats = compute_procedural_objective(
            preflight_logits, preflight_ids, preflight_mask, objective
        )
    if not bool(torch.isfinite(preflight_stats.loss.detach()).all().item()):
        raise FloatingPointError("TPU preflight produced a non-finite loss")
    preflight_stats.loss.backward()
    xm.reduce_gradients(optimizer)
    preflight_grads = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    if not preflight_grads:
        raise FloatingPointError("TPU preflight produced no gradients")
    finite_gradient_flags = torch.stack([
        torch.isfinite(gradient).all() for gradient in preflight_grads
    ])
    if not bool(finite_gradient_flags.all().item()):
        raise FloatingPointError("TPU preflight produced non-finite gradients")
    preflight_clipping = clip_gradients_(
        model.parameters(), mode=clip_mode, max_norm=grad_clip,
        agc_clip_factor=grad_clip, eps=clip_eps, skip_1d=skip_1d,
    )
    preflight_report = {
        "status": "passed",
        "world_size": world_size,
        "sequence_bytes": model_config.max_seq_len,
        "global_batch_size": batch_size * world_size,
        "loss": float(preflight_stats.loss.detach().float().cpu()),
        "forbidden_mass": float(preflight_stats.negative_mass.detach().float().cpu()),
        "gradient_tensors_checked": len(preflight_grads),
        "gradient_norm_pre_clip": preflight_clipping["pre_clip_global_norm"],
        "gradient_norm_post_clip": preflight_clipping["post_clip_global_norm"],
        "weights_updated": False,
        "optimizer_step_called": False,
    }
    optimizer.zero_grad(set_to_none=True)
    if rank == 0:
        (output_dir / "preflight.json").write_text(
            json.dumps(preflight_report, indent=2), encoding="utf-8"
        )
    xm.rendezvous("nol-language-tpu-preflight-complete")

    def bounded_eval_subset(dataset):
        count = min(len(dataset), eval_sample_limit)
        indices = np.linspace(0, len(dataset) - 1, count, dtype=np.int64).tolist()
        return torch.utils.data.Subset(dataset, indices)

    def evaluate_all():
        en_data = bounded_eval_subset(english_validation)
        lg_data = bounded_eval_subset(logic_validation)
        en = evaluate_language_dataset(model, en_data, eval_batch_size, device, objective)
        lg = evaluate_language_dataset(model, lg_data, eval_batch_size, device, objective)
        score = 0.95 * en["mean_forbidden_mass"] + 0.05 * lg["mean_forbidden_mass"]
        return en, lg, score

    try:
        if rank == 0:
            initial_en, initial_logic, initial_score = evaluate_all()
            best_path = output_dir / "checkpoint_best_validation.pt"
            if start_step == 0 or not best_path.is_file() or initial_score < best_validation_score:
                best_validation_score = initial_score
                torch.save(_cpu_tree(model.state_dict()), best_path)
                (output_dir / "best_validation.json").write_text(json.dumps({
                    "step": start_step - 1,
                    "selection_metric": "0.95*english_forbidden_mass+0.05*logic_forbidden_mass",
                    "score": best_validation_score, "english": initial_en, "logic": initial_logic,
                    "source": "initial_or_resumed_validation_only",
                }, indent=2), encoding="utf-8")
        xm.rendezvous("nol-language-initial-validation")

        if elapsed_total() >= wallclock_seconds:
            stop_reason = "wallclock_budget_reached"
        while step < max_steps and elapsed_total() < wallclock_seconds:
            step_started = time.monotonic()
            batches = []
            for _ in range(accumulation):
                try:
                    batch = next(iterator)
                except StopIteration:
                    epoch += 1
                    batch_offset = 0
                    iterator = make_iterator(epoch, 0)
                    batch = next(iterator)
                batch_offset += 1
                batches.append(batch)

            lr = _scheduled_learning_rate(
                step, max_steps=max_steps, peak_lr=peak_lr,
                warmup_steps=warmup, schedule=schedule,
                min_lr_ratio=min_lr_ratio,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr * float(group.get("lr_multiplier", 1.0))
            optimizer.zero_grad(set_to_none=True)
            losses, negative_masses = [], []
            torch.manual_seed(seed + 100003 * (rank + 1) + step)
            for tokens, negative_ids, negative_mask in batches:
                tokens = tokens.to(device)
                negative_ids = negative_ids.to(device)
                negative_mask = negative_mask.to(device)
                with torch.autocast(device_type="xla", dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(tokens)[:, -1:, :]
                    stats = compute_procedural_objective(
                        logits, negative_ids, negative_mask, objective
                    )
                    loss = stats.loss / accumulation
                loss.backward()
                losses.append(stats.loss.detach().float())
                negative_masses.append(stats.negative_mass.detach().float())

            # Aggregate gradients across all eight replicas before clipping.
            # Clipping each replica independently and then averaging would
            # produce a different, data-order-dependent effective update.
            xm.reduce_gradients(optimizer)
            clipping = _clip_gradients_xla_(
                model.parameters(), mode=clip_mode, max_norm=grad_clip,
                agc_clip_factor=grad_clip, eps=clip_eps, skip_1d=skip_1d,
            )
            loss_values_finite = torch.stack([
                torch.isfinite(value).all() for value in losses
            ]).all()
            gradient_norm_valid = (
                loss_values_finite
                & torch.isfinite(clipping["pre_clip_global_norm"])
                & (clipping["pre_clip_global_norm"] > 0)
            )
            if not bool(gradient_norm_valid.detach().cpu()):
                raise FloatingPointError(f"non-finite loss or invalid global gradient norm at step {step}")
            optimizer.step()
            xm.mark_step()

            # Transfer all scalar diagnostics together after the optimizer step.
            metric_tensor = torch.stack([
                torch.stack(losses).mean(),
                torch.stack(negative_masses).mean(),
                clipping["pre_clip_global_norm"],
                clipping["post_clip_global_norm"],
                clipping["clipped_parameter_count"],
                clipping["eligible_parameter_count"],
                clipping["mean_clip_scale"],
                clipping["min_clip_scale"],
            ]).detach().float().cpu()
            (
                train_loss_value, train_forbidden_value, grad_pre_value,
                grad_post_value, clipped_count_value, eligible_count_value,
                mean_clip_value, min_clip_value,
            ) = [float(value) for value in metric_tensor.tolist()]
            step_seconds = max(time.monotonic() - step_started, 1e-9)
            elapsed_seconds = max(elapsed_total(), 1e-9)
            global_batch_size = batch_size * accumulation * world_size
            completed_updates = step + 1
            steps_per_second = completed_updates / elapsed_seconds
            examples_per_second = completed_updates * global_batch_size / elapsed_seconds

            row = {
                "step": step, "learning_rate": lr,
                "step_seconds": step_seconds,
                "elapsed_seconds": elapsed_seconds,
                "steps_per_second": steps_per_second,
                "examples_per_second": examples_per_second,
                "context_bytes_per_second": examples_per_second * model_config.max_seq_len,
                "train_loss": train_loss_value,
                "train_forbidden_mass": train_forbidden_value,
                "gradient_norm_pre_clip": grad_pre_value,
                "gradient_norm_post_clip": grad_post_value,
                "gradient_clipped_parameter_count": int(clipped_count_value),
                "gradient_eligible_parameter_count": int(eligible_count_value),
                "gradient_mean_clip_scale": mean_clip_value,
                "gradient_min_clip_scale": min_clip_value,
                "world_size": world_size, "precision": precision,
                "english_per_logic": mixture_ratio,
            }
            if rank == 0:
                log.write(json.dumps(row, sort_keys=True) + "\n")
                if step % 10 == 0:
                    log.flush()

            step += 1
            if eval_every > 0 and step % eval_every == 0:
                xm.rendezvous(f"nol-language-eval-before-{step}")
                if rank == 0:
                    en_metrics, logic_metrics, score = evaluate_all()
                    if score < best_validation_score:
                        best_validation_score = score
                        temporary = output_dir / "checkpoint_best_validation.pt.tmp"
                        torch.save(_cpu_tree(model.state_dict()), temporary)
                        os.replace(temporary, output_dir / "checkpoint_best_validation.pt")
                        (output_dir / "best_validation.json").write_text(json.dumps({
                            "step": step - 1, "selection_metric": "0.95*english_forbidden_mass+0.05*logic_forbidden_mass",
                            "score": score, "english": en_metrics, "logic": logic_metrics,
                        }, indent=2), encoding="utf-8")
                    log.write(json.dumps({
                        "step": step - 1, "event": "validation",
                        "english": en_metrics, "logic": logic_metrics,
                        "selection_score": score, "best_selection_score": best_validation_score,
                    }, sort_keys=True) + "\n")
                    log.flush()
                xm.rendezvous(f"nol-language-eval-after-{step}")

            if save_every > 0 and step % save_every == 0:
                _checkpoint(
                    output_dir / "checkpoint_latest.pt", model, optimizer,
                    step - 1, epoch, batch_offset, config, seed, contract_hash, xm,
                    best_validation_score, elapsed_total(),
                )

            if step % 50 == 0:
                local_stop = elapsed_total() >= wallclock_seconds
                stop = xm.mesh_reduce(
                    f"nol-language-wallclock-{step}", int(local_stop),
                    lambda values: max(values),
                )
                if stop:
                    stop_reason = "wallclock_budget_reached"
                    break

        if step < max_steps and elapsed_total() >= wallclock_seconds:
            stop_reason = "wallclock_budget_reached"
        _checkpoint(
            output_dir / "checkpoint_latest.pt", model, optimizer,
            step - 1, epoch, batch_offset, config, seed, contract_hash, xm,
            best_validation_score, elapsed_total(), final=True,
        )
        xm.rendezvous("nol-language-final-eval-before")
        final_metrics = None
        if rank == 0:
            final_metrics = {
                "english_validation": evaluate_language_dataset(model, bounded_eval_subset(english_validation), eval_batch_size, device, objective),
                "english_test": evaluate_language_dataset(model, bounded_eval_subset(english_test), eval_batch_size, device, objective),
                "logic_validation": evaluate_language_dataset(model, bounded_eval_subset(logic_validation), eval_batch_size, device, objective),
                "logic_test": evaluate_language_dataset(model, bounded_eval_subset(logic_test), eval_batch_size, device, objective),
                "logic_held_out_rules": evaluate_language_dataset(model, bounded_eval_subset(logic_held_out), eval_batch_size, device, objective),
                "transition_logic_test": evaluate_language_dataset(model, bounded_eval_subset(transition_test), eval_batch_size, device, objective),
                "arithmetic_test": evaluate_language_dataset(model, bounded_eval_subset(arithmetic_test), eval_batch_size, device, objective),
                "arithmetic_held_out": evaluate_language_dataset(model, bounded_eval_subset(arithmetic_held_out), eval_batch_size, device, objective),
            }
            best_state = torch.load(
                output_dir / "checkpoint_best_validation.pt",
                map_location="cpu", weights_only=True,
            )
            model.load_state_dict(best_state, strict=True)
            best_checkpoint_metrics = {
                "english_validation": evaluate_language_dataset(model, bounded_eval_subset(english_validation), eval_batch_size, device, objective),
                "english_test": evaluate_language_dataset(model, bounded_eval_subset(english_test), eval_batch_size, device, objective),
                "logic_validation": evaluate_language_dataset(model, bounded_eval_subset(logic_validation), eval_batch_size, device, objective),
                "logic_test": evaluate_language_dataset(model, bounded_eval_subset(logic_test), eval_batch_size, device, objective),
                "logic_held_out_rules": evaluate_language_dataset(model, bounded_eval_subset(logic_held_out), eval_batch_size, device, objective),
                "transition_logic_test": evaluate_language_dataset(model, bounded_eval_subset(transition_test), eval_batch_size, device, objective),
                "arithmetic_test": evaluate_language_dataset(model, bounded_eval_subset(arithmetic_test), eval_batch_size, device, objective),
                "arithmetic_held_out": evaluate_language_dataset(model, bounded_eval_subset(arithmetic_held_out), eval_batch_size, device, objective),
            }
            report = {
                "status": "completed", "stop_reason": stop_reason,
                "steps_completed": step, "world_size": world_size,
                "elapsed_seconds": elapsed_total(),
                "model_parameters": model.parameter_count(),
                "precision": precision, "objective": objective,
                "english_train_examples": len(english_train),
                "logic_train_examples": len(logic_train),
                "transition_train_examples": len(transition_train),
                "arithmetic_train_examples": len(arithmetic_train),
                "mixture_train_examples_per_epoch": len(train_data),
                "global_batch_size": batch_size * accumulation * world_size,
                "nominal_example_presentations": step * batch_size * accumulation * world_size,
                "nominal_context_bytes_processed": step * batch_size * accumulation * world_size * model_config.max_seq_len,
                "observed_steps_per_second": step / max(elapsed_total(), 1e-9),
                "estimated_steps_at_wallclock_budget": (
                    step / max(elapsed_total(), 1e-9)
                ) * wallclock_seconds,
                "approximate_mixture_passes": (step * batch_size * accumulation * world_size) / len(train_data),
                "data_contract_sha256": contract_hash,
                "metrics": {"final_checkpoint": final_metrics, "best_validation_checkpoint": best_checkpoint_metrics},
                "preflight": preflight_report,
                "limitations": [
                    "English objective constrains lexicon spelling and word boundaries, not complete syntax or semantics",
                    "transition logic objective is local next-transition legality, not multi-step reasoning",
                    "arithmetic/comparison objective constrains only the first output byte, not full multi-digit answer generation",
                    "negative-only loss does not directly teach probability preferences among permitted continuations",
                ],
            }
            (output_dir / "test_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            (output_dir / "run_metadata.json").write_text(json.dumps({
                "backend": "torch_xla_pjrt_replicated_data_parallel",
                "world_size": world_size, "seed": seed, "config": config,
                "data_contract_sha256": contract_hash,
            }, indent=2), encoding="utf-8")
    finally:
        if log is not None:
            log.close()
        xm.rendezvous("nol-language-worker-finished")


def train_tpu_language(config_path, english_dir, logic_dir, arithmetic_dir, resume=None):
    # Do not initialize/query the XLA runtime in the parent process. Each
    # spawned worker validates the TPU runtime after it owns its device.
    xmp = importlib.import_module("torch_xla.distributed.xla_multiprocessing")
    xmp.spawn(
        _worker, args=(str(config_path), str(english_dir), str(logic_dir), str(arithmetic_dir), resume),
        nprocs=None, start_method="spawn",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--english_dir", required=True)
    parser.add_argument("--logic_dir", required=True)
    parser.add_argument("--arithmetic_dir", required=True)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()
    train_tpu_language(args.config, args.english_dir, args.logic_dir, args.arithmetic_dir, args.resume)


if __name__ == "__main__":
    main()
