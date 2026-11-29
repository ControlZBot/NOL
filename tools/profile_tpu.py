"""Single-core TPU/XLA disposable resource profile for NOL-100.

This is deliberately separate from the CUDA profiler. It runs the configured
NCFN and negative-only objective on one XLA device, with BF16 autocast by
 default. It is a bring-up/profile tool, not a distributed 8-core training run.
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
from objectives.set_mass import indexed_negative_set_mass_loss


def _objective(logits, targets, mask, objective, vocab):
    name = objective.get("name", "log_probability_margin")
    if name == "unlikelihood":
        return masked_unlikelihood_loss(logits, targets, mask)[0]
    if name == "log_probability_margin":
        return masked_log_probability_margin_loss(
            logits, targets, mask, margin=float(objective.get("margin", 0.5 / vocab))
        )[0]
    if name == "negative_set_mass":
        return indexed_negative_set_mass_loss(
            logits, targets, mask,
            mass_budget=float(objective.get("mass_budget", 0.5 / vocab)),
        ).loss
    raise ValueError(f"Unsupported objective: {name}")


def _memory_info(xm, device):
    info = xm.get_memory_info(str(device))
    total = float(info["kb_total"]) / (1024 ** 2)
    free = float(info["kb_free"]) / (1024 ** 2)
    return total, free


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, default=5,
                        help="Measured optimizer steps after two compilation/warmup steps")
    parser.add_argument("--output", default="tpu_profile_report.json")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    args = parser.parse_args()
    if args.steps < 5:
        raise SystemExit("TPU research preflight requires at least five measured steps")

    try:
        import torch_xla
        import torch_xla.core.xla_model as xm
    except Exception as exc:
        raise SystemExit(
            "TPU profile requires a working torch_xla installation and an attached TPU. "
            f"Import failed: {type(exc).__name__}: {exc}"
        )

    config_path = Path(args.config)
    config_bytes = config_path.read_bytes()
    config = yaml.safe_load(config_bytes.decode("utf-8"))
    model_cfg = ModelConfig(**config["model"])
    train_cfg = config["training"]
    batch = int(train_cfg["batch_size"])
    seq = int(model_cfg.max_seq_len)
    accumulation = max(1, int(train_cfg.get("grad_accum", 1)))

    # Keep host-side random generation deterministic and transfer fixed inputs
    # once. This avoids backend-specific Generator behavior in the profile.
    seed = int(config.get("seed", 1337))
    torch.manual_seed(seed)
    device = xm.xla_device()
    model = NOLFieldNetwork(model_cfg).to(device)
    optimizer_cfg = config["optimizer"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(optimizer_cfg["lr"]),
        betas=tuple(optimizer_cfg.get("betas", [0.9, 0.95])),
        eps=float(optimizer_cfg.get("eps", 1e-8)),
        weight_decay=float(optimizer_cfg.get("weight_decay", 0.0)),
    )

    gen = torch.Generator(device="cpu").manual_seed(seed + 17)
    inputs = torch.randint(0, 256, (accumulation, batch, seq), generator=gen)
    inputs[:, :, 0] = 256
    targets = torch.randint(0, model_cfg.output_vocab_size,
                            (accumulation, batch, seq), generator=gen)
    masks = torch.rand((accumulation, batch, seq), generator=gen) < 0.08
    masks[:, :, 0] = True
    inputs, targets, masks = inputs.to(device), targets.to(device), masks.to(device)
    objective = config.get("objective", {"name": "log_probability_margin"})

    def one_step():
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for micro in range(accumulation):
            if args.precision == "bf16":
                with torch.autocast(device_type="xla", dtype=torch.bfloat16):
                    logits = model(inputs[micro])
                    loss = _objective(logits, targets[micro], masks[micro], objective,
                                      model_cfg.output_vocab_size)
            else:
                logits = model(inputs[micro])
                loss = _objective(logits, targets[micro], masks[micro], objective,
                                  model_cfg.output_vocab_size)
            if not torch.isfinite(loss.detach()).all():
                raise FloatingPointError("non-finite loss during TPU profile")
            (loss / accumulation).backward()
            losses.append(loss.detach().float())
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(train_cfg.get("grad_clip", 1.0))
        )
        if not torch.isfinite(torch.as_tensor(grad_norm)).all():
            raise FloatingPointError("non-finite gradient norm during TPU profile")
        xm.optimizer_step(optimizer, barrier=True)
        return torch.stack(losses).mean(), torch.as_tensor(grad_norm).detach().float()

    # XLA compiles lazily. Do not mix compile time into steady-state throughput.
    warmup_started = time.perf_counter()
    one_step()
    one_step()
    warmup_seconds = time.perf_counter() - warmup_started

    durations, losses, grad_norms = [], [], []
    for _ in range(args.steps):
        started = time.perf_counter()
        loss, grad_norm = one_step()
        # optimizer_step(barrier=True) ensures queued work has completed.
        durations.append(time.perf_counter() - started)
        losses.append(float(loss.cpu()))
        grad_norms.append(float(grad_norm.cpu()))

    total_gib, free_gib = _memory_info(xm, device)
    mean_seconds = sum(durations) / len(durations)
    effective_sequences = batch * accumulation
    runtime_device = None
    try:
        import torch_xla.runtime as xr
        runtime_device = str(xr.device_type())
    except Exception:
        runtime_device = "unknown"

    report = {
        "backend": "torch_xla",
        "device_type": "xla",
        "runtime_device_type": runtime_device,
        "device": str(device),
        "device_name": runtime_device,
        "torch_version": torch.__version__,
        "torch_xla_version": getattr(torch_xla, "__version__", "unknown"),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "parameters": model.parameter_count(),
        "sequence_length": seq,
        "microbatch_size": batch,
        "gradient_accumulation": accumulation,
        "effective_sequences_per_optimizer_step": effective_sequences,
        "objective": objective,
        "precision": args.precision,
        "warmup_compile_seconds": warmup_seconds,
        "profile_steps": args.steps,
        "mean_optimizer_step_seconds": mean_seconds,
        "sequences_per_second": effective_sequences / mean_seconds,
        "input_positions_per_second": effective_sequences * seq / mean_seconds,
        "losses": losses,
        "gradient_norms_before_clip": grad_norms,
        "all_losses_finite": all(torch.isfinite(torch.tensor(v)).item() for v in losses),
        "all_gradient_norms_finite": all(torch.isfinite(torch.tensor(v)).item() for v in grad_norms),
        "all_steps_had_nonzero_gradient": all(v > 0.0 for v in grad_norms),
        "total_accelerator_memory_gib": total_gib,
        "free_accelerator_memory_after_profile_gib": free_gib,
        "memory_source": "torch_xla.core.xla_model.get_memory_info",
        "distributed_cores_used": 1,
        "warning": (
            "Single-XLA-device disposable synthetic profile only. This is not an 8-core TPU run, "
            "not a full trainer compatibility test, and not a research training run."
        ),
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
