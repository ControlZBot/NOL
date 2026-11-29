"""Disposable target-shape profile using the current TorchTPU PyTorch backend.

Requires torch_tpu on a supported Google Cloud TPU VM. This is a single-device
profile; distributed throughput and full-trainer checkpoint recovery are separate gates.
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


def objective_loss(logits, targets, mask, objective, vocab):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, default=5,
                        help="Measured optimizer steps after two warmup steps")
    parser.add_argument("--output", default="torch_tpu_profile_report.json")
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    args = parser.parse_args()
    if args.steps < 5:
        raise SystemExit("TPU research preflight requires at least five measured steps")

    try:
        import torch_tpu  # noqa: F401 - registers the `tpu` device backend
    except Exception as exc:
        raise SystemExit(
            "Current TorchTPU backend is unavailable. This profile requires torch_tpu "
            "on a supported Cloud TPU VM. "
            f"Import failed: {type(exc).__name__}: {exc}"
        )

    if not hasattr(torch, "accelerator") or not torch.accelerator.is_available():
        raise SystemExit("TorchTPU imported, but PyTorch reports no active accelerator")
    active = torch.accelerator.current_accelerator()
    if active is None or active.type != "tpu":
        raise SystemExit(f"Expected a TPU accelerator, detected: {active}")

    config_path = Path(args.config)
    config_bytes = config_path.read_bytes()
    config = yaml.safe_load(config_bytes.decode("utf-8"))
    model_cfg = ModelConfig(**config["model"])
    train_cfg = config["training"]
    batch = int(train_cfg["batch_size"])
    seq = int(model_cfg.max_seq_len)
    accumulation = max(1, int(train_cfg.get("grad_accum", 1)))
    seed = int(config.get("seed", 1337))
    torch.manual_seed(seed)

    device = torch.device("tpu")
    props = torch.tpu.get_device_properties(device)
    model = NOLFieldNetwork(model_cfg).to(device)
    optimizer_cfg = config["optimizer"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(optimizer_cfg["lr"]),
        betas=tuple(optimizer_cfg.get("betas", [0.9, 0.95])),
        eps=float(optimizer_cfg.get("eps", 1e-8)),
        weight_decay=float(optimizer_cfg.get("weight_decay", 0.0)),
    )

    gen = torch.Generator(device="cpu").manual_seed(seed + 19)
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
                with torch.amp.autocast("tpu", dtype=torch.bfloat16):
                    logits = model(inputs[micro])
                    loss = objective_loss(logits, targets[micro], masks[micro], objective,
                                          model_cfg.output_vocab_size)
            else:
                logits = model(inputs[micro])
                loss = objective_loss(logits, targets[micro], masks[micro], objective,
                                      model_cfg.output_vocab_size)
            if not torch.isfinite(loss.detach()).all():
                raise FloatingPointError("non-finite loss during TorchTPU profile")
            (loss / accumulation).backward()
            losses.append(loss.detach().float())
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(train_cfg.get("grad_clip", 1.0))
        )
        if not torch.isfinite(torch.as_tensor(grad_norm)).all():
            raise FloatingPointError("non-finite gradient norm during TorchTPU profile")
        optimizer.step()
        torch.accelerator.synchronize()
        return torch.stack(losses).mean(), torch.as_tensor(grad_norm).detach().float()

    # Warm up eager dispatch and compilation/cache paths before timing.
    warmup_started = time.perf_counter()
    one_step()
    one_step()
    warmup_seconds = time.perf_counter() - warmup_started

    durations, losses, grad_norms = [], [], []
    for _ in range(args.steps):
        started = time.perf_counter()
        loss, grad_norm = one_step()
        durations.append(time.perf_counter() - started)
        losses.append(float(loss.cpu()))
        grad_norms.append(float(grad_norm.cpu()))

    mean_seconds = sum(durations) / len(durations)
    effective_sequences = batch * accumulation
    hbm_per_device = getattr(props, "hbm_bytes_per_device", None)
    hbm_per_chip = getattr(props, "hbm_bytes_per_chip", None)
    report = {
        "backend": "torch_tpu",
        "device_type": "tpu",
        "device": str(device),
        "device_name": getattr(props, "name", "unknown"),
        "torch_version": torch.__version__,
        "torch_tpu_version": getattr(torch_tpu, "__version__", "unknown"),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "parameters": model.parameter_count(),
        "sequence_length": seq,
        "microbatch_size": batch,
        "gradient_accumulation": accumulation,
        "effective_sequences_per_optimizer_step": effective_sequences,
        "objective": objective,
        "precision": args.precision,
        "warmup_seconds": warmup_seconds,
        "profile_steps": args.steps,
        "mean_optimizer_step_seconds": mean_seconds,
        "sequences_per_second": effective_sequences / mean_seconds,
        "input_positions_per_second": effective_sequences * seq / mean_seconds,
        "losses": losses,
        "gradient_norms_before_clip": grad_norms,
        "all_losses_finite": all(torch.isfinite(torch.tensor(v)).item() for v in losses),
        "all_gradient_norms_finite": all(torch.isfinite(torch.tensor(v)).item() for v in grad_norms),
        "all_steps_had_nonzero_gradient": all(v > 0.0 for v in grad_norms),
        "hbm_per_device_gib": (float(hbm_per_device) / (1024 ** 3)) if hbm_per_device else None,
        "hbm_per_chip_gib": (float(hbm_per_chip) / (1024 ** 3)) if hbm_per_chip else None,
        "peak_hbm_usage_gib": None,
        "memory_headroom_status": "requires XProf trace review; runtime peak API not assumed",
        "visible_devices": torch.accelerator.device_count(),
        "distributed_cores_used": 1,
        "warning": (
            "Single-device TorchTPU disposable profile only. HBM capacity is reported, "
            "but peak usage must be measured from an XProf trace. This is not a distributed "
            "or full research training run."
        ),
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
