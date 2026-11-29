"""Run a tiny strict-negative smoke test on generated rule constraints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from architecture.model import ModelConfig, NOLFieldNetwork
from objectives.set_mass import sparse_negative_set_log_odds_loss


def run_smoke(data_dir: str | Path, *, steps: int = 2, device: str = "cpu") -> dict:
    root = Path(data_dir)
    tokens = np.load(root / "tokens_train.npy")
    ids = np.load(root / "negative_class_ids_train.npy")
    masks = np.load(root / "negative_id_mask_train.npy")
    if tokens.ndim != 2 or ids.ndim != 3 or masks.shape != ids.shape:
        raise ValueError("procedural dataset arrays have invalid shapes")
    if ids.shape[:2] != tokens.shape:
        raise ValueError("sparse negative arrays do not align with token contexts")
    if not masks.any():
        raise ValueError("procedural dataset contains no explicit negative labels")
    if steps < 1:
        raise ValueError("steps must be positive")

    target_device = torch.device(device)
    model = NOLFieldNetwork(ModelConfig(
        dim=32,
        n_layers=2,
        max_seq_len=tokens.shape[1],
        local_kernels=(3, 5, 9),
    )).to(target_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    inputs = torch.from_numpy(tokens.astype(np.int64)).to(target_device)
    negative_ids = torch.from_numpy(ids.astype(np.int64)).to(target_device)
    negative_mask = torch.from_numpy(masks.astype(bool)).to(target_device)

    losses = []
    model.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        stats = sparse_negative_set_log_odds_loss(
            logits, negative_ids, negative_mask, mass_budget=0.01
        )
        if not torch.isfinite(stats.loss):
            raise RuntimeError("negative-only smoke loss is non-finite")
        stats.loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if not gradients or not all(torch.isfinite(grad).all() for grad in gradients):
            raise RuntimeError("model gradients are missing or non-finite")
        optimizer.step()
        losses.append(float(stats.loss.detach().cpu()))

    model.eval()
    with torch.no_grad():
        activations = model.forward_activation_trace(inputs[:1])
        naps = model.make_naps(layer_index=-1, steps=2, branches=2)
        paths = naps(activations[-1])
        if paths.shape != (3, 1, 2, inputs.shape[1], model.cfg.dim):
            raise RuntimeError("NAPS activation trajectory shape mismatch")
        if not torch.isfinite(paths).all():
            raise RuntimeError("NAPS produced non-finite activations")

    return {
        "status": "passed",
        "device": str(target_device),
        "samples": int(tokens.shape[0]),
        "sequence_length": int(inputs.shape[1]),
        "negative_labels": int(negative_mask.sum().item()),
        "optimizer_steps": steps,
        "losses": losses,
        "naps_uses_shared_transition": naps.uses_shared_transition,
        "naps_trajectory_shape": list(paths.shape),
        "objective": "negative_set_log_odds",
        "mass_budget": 0.01,
        "supervision": "explicit negative classes only; no positive target or reward",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(run_smoke(args.data_dir, steps=args.steps, device=args.device), indent=2))


if __name__ == "__main__":
    main()
