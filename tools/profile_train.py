"""Short disposable training-step benchmark for the actual Kaggle accelerator.

Uses synthetic byte inputs and negative masks only, performs a few updates on a
throwaway random model, and writes no checkpoint. It is a resource benchmark,
not a research run.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from architecture.model import ModelConfig, NOLFieldNetwork
from objectives.negative import masked_log_probability_margin_loss, masked_unlikelihood_loss
from objectives.set_mass import indexed_negative_set_mass_loss, sparse_negative_set_log_odds_loss
from training.amp import make_grad_scaler


def compute_profile_objective(logits, targets, mask, objective, output_vocab_size):
    """Use the same objective dispatch as the real trainer for disposable profiles."""
    name = objective.get("name", "log_probability_margin")
    if name == "unlikelihood":
        loss, diagnostics = masked_unlikelihood_loss(logits, targets, mask)
    elif name == "log_probability_margin":
        loss, diagnostics = masked_log_probability_margin_loss(
            logits, targets, mask,
            margin=objective.get("margin", 0.5 / output_vocab_size),
        )
    elif name == "negative_set_mass":
        stats = indexed_negative_set_mass_loss(
            logits, targets, mask,
            mass_budget=objective.get("mass_budget", 0.5 / output_vocab_size),
        )
        loss = stats.loss
        diagnostics = {
            "negative_count": int(mask.sum().item()),
            "mean_negative_probability": stats.negative_mass.detach(),
            "max_negative_probability": stats.max_negative_mass.detach(),
            "active_fraction": stats.active_fraction,
        }
    elif name == "negative_set_log_odds":
        stats = sparse_negative_set_log_odds_loss(
            logits, targets.unsqueeze(-1), mask.unsqueeze(-1),
            mass_budget=objective.get("mass_budget", 0.5 / output_vocab_size),
        )
        loss = stats.loss
        diagnostics = {
            "negative_count": int(mask.sum().item()),
            "mean_negative_probability": stats.negative_mass.detach(),
            "max_negative_probability": stats.max_negative_mass.detach(),
            "active_fraction": stats.active_fraction,
        }
    else:
        raise ValueError(f"Unsupported profiling objective: {name}")
    return loss, diagnostics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--require_cuda", action="store_true", help="Fail unless a CUDA GPU is available")
    parser.add_argument("--output", default="profile_report.json")
    args = parser.parse_args()
    if args.steps < 1:
        raise SystemExit("steps must be >=1")

    config_path = Path(args.config)
    config_bytes = config_path.read_bytes()
    config = yaml.safe_load(config_bytes.decode("utf-8"))
    model_cfg = ModelConfig(**config["model"])
    train_cfg = config["training"]
    profile_seed = int(config.get("seed", 1337))
    torch.manual_seed(profile_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(profile_seed)
    batch_size = int(train_cfg["batch_size"])
    seq_len = int(model_cfg.max_seq_len)
    if args.require_cuda and not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this profile, but torch.cuda.is_available() is false")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model = NOLFieldNetwork(model_cfg).to(device)
    optimizer_cfg = config["optimizer"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(optimizer_cfg["lr"]),
        betas=tuple(optimizer_cfg.get("betas", [0.9, 0.95])),
        eps=float(optimizer_cfg.get("eps", 1e-8)),
        weight_decay=float(optimizer_cfg.get("weight_decay", 0.0)),
    )
    use_amp = device.type == "cuda" and bool(train_cfg.get("amp", True))
    scaler = make_grad_scaler(use_amp)
    accumulation = max(1, int(train_cfg.get("grad_accum", 1)))
    generator = torch.Generator(device=device).manual_seed(20261127)
    # Match the real trainer's microbatch/gradient-accumulation schedule.
    inputs = torch.randint(
        0, 256, (accumulation, batch_size, seq_len), device=device, generator=generator
    )
    inputs[:, :, 0] = 256  # BOS input; output candidates remain bytes only.
    targets = torch.randint(
        0, model_cfg.output_vocab_size,
        (accumulation, batch_size, seq_len), device=device, generator=generator,
    )
    mask = torch.rand(
        (accumulation, batch_size, seq_len), device=device, generator=generator
    ) < 0.08
    mask[:, :, 0] = True
    objective = config.get("objective", {"name": "log_probability_margin"})

    def optimizer_step():
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        step_losses = []
        step_active = []
        for micro_index in range(accumulation):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(inputs[micro_index])
                loss, diagnostics = compute_profile_objective(
                    logits, targets[micro_index], mask[micro_index],
                    objective, model_cfg.output_vocab_size,
                )
                scaled_loss = loss / accumulation
            if not torch.isfinite(loss.detach()):
                raise FloatingPointError("non-finite synthetic profile loss")
            scaler.scale(scaled_loss).backward()
            step_losses.append(float(loss.detach().float().cpu()))
            if "active_fraction" in diagnostics:
                step_active.append(float(torch.as_tensor(diagnostics["active_fraction"]).detach().float().cpu()))

        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(train_cfg.get("grad_clip", 1.0))
        )
        if not torch.isfinite(torch.as_tensor(grad_norm)):
            raise FloatingPointError("non-finite synthetic profile gradient norm")
        scaler.step(optimizer)
        scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        return (
            elapsed,
            sum(step_losses) / len(step_losses),
            float(torch.as_tensor(grad_norm).detach().float().cpu()),
            sum(step_active) / len(step_active) if step_active else None,
        )

    # Exclude first-use kernel/allocator initialization from steady-state timing.
    warmup_steps = max(2, int(train_cfg.get("profile_warmup_steps", 2)))
    for _ in range(warmup_steps):
        optimizer_step()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    durations = []
    losses = []
    gradient_norms = []
    active_fractions = []
    for _ in range(args.steps):
        elapsed, loss_value, gradient_norm, active_fraction = optimizer_step()
        durations.append(elapsed)
        losses.append(loss_value)
        gradient_norms.append(gradient_norm)
        if active_fraction is not None:
            active_fractions.append(active_fraction)

    mean_seconds = sum(durations) / len(durations)
    effective_batch = batch_size * accumulation
    total_memory_gib = (torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)) if device.type == "cuda" else None
    free_memory_gib = (torch.cuda.mem_get_info(device)[0] / (1024 ** 3)) if device.type == "cuda" else None
    report = {
        "device": str(device),
        "device_type": device.type,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
        "parameters": model.parameter_count(),
        "microbatch_size": batch_size,
        "gradient_accumulation": accumulation,
        "effective_sequences_per_optimizer_step": effective_batch,
        "sequence_length": seq_len,
        "profile_steps": args.steps,
        "warmup_steps": warmup_steps,
        "objective": objective,
        "mean_optimizer_step_seconds": mean_seconds,
        "mean_microbatch_seconds": mean_seconds / accumulation,
        "losses": losses,
        "gradient_norms_before_clip": gradient_norms,
        "active_fractions": active_fractions,
        "all_steps_had_nonzero_gradient": all(value > 0.0 for value in gradient_norms),
        "all_losses_finite": all(torch.isfinite(torch.tensor(value)).item() for value in losses),
        "all_gradient_norms_finite": all(torch.isfinite(torch.tensor(value)).item() for value in gradient_norms),
        "sequences_per_second": effective_batch / mean_seconds,
        "input_positions_per_second": effective_batch * seq_len / mean_seconds,
        "amp_enabled": use_amp,
        "peak_cuda_allocated_gib": (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else None,
        "peak_cuda_reserved_gib": (torch.cuda.max_memory_reserved(device) / (1024 ** 3)) if device.type == "cuda" else None,
        "total_cuda_memory_gib": total_memory_gib,
        "free_cuda_memory_after_profile_gib": free_memory_gib,
        "warning": "Disposable synthetic negative-only resource profile; not a research run. Throughput is based on the configured gradient-accumulation schedule.",
    }
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
