"""Numerical audit for NOL's strict-negative procedural objectives.

This is an evaluation-only audit. It constructs logits and explicit forbidden-ID
sets, checks finite losses/gradients, and verifies that the optimizer-facing
inputs contain no positive target. Unmarked classes participate only through
softmax/group-normalization coupling; they are never passed as target IDs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from objectives.procedural import compute_procedural_objective


OBJECTIVES = (
    {"name": "negative_set_mass", "mass_budget": 0.01},
    {"name": "negative_set_log_odds", "mass_budget": 0.01},
    {"name": "log_probability_margin", "margin": 0.5 / 256.0},
    {"name": "unlikelihood"},
    {"name": "per_class_negative_hinge"},
)


def _batch(device: torch.device, negative_count: int, scale: float):
    # Deterministic, deliberately non-uniform logits exercise ordinary and
    # saturated regimes. IDs are the only labels passed to the objective.
    generator = torch.Generator(device="cpu").manual_seed(4100 + negative_count)
    logits = torch.randn((4, 1, 256), generator=generator, dtype=torch.float32)
    logits = logits * scale
    ids = torch.zeros((4, 1, negative_count), dtype=torch.long)
    mask = torch.ones_like(ids, dtype=torch.bool)
    for row in range(4):
        # Disjoint, explicit negative IDs; no positive/valid IDs are supplied.
        ids[row, 0] = torch.arange(row * negative_count, (row + 1) * negative_count)
        ids[row, 0] %= 256
    return logits.to(device).requires_grad_(True), ids.to(device), mask.to(device)


def audit_case(objective: dict, negative_count: int, scale: float, device: torch.device):
    logits, negative_ids, negative_mask = _batch(device, negative_count, scale)
    stats = compute_procedural_objective(logits, negative_ids, negative_mask, objective)
    if not torch.isfinite(stats.loss):
        raise AssertionError(f"non-finite loss: {objective['name']}")
    stats.loss.backward()
    gradient = logits.grad
    if gradient is None or not torch.isfinite(gradient).all():
        raise AssertionError(f"missing/non-finite gradient: {objective['name']}")
    if float(gradient.abs().sum()) == 0.0 and float(stats.loss.detach()) > 0.0:
        raise AssertionError(f"positive loss with zero gradient: {objective['name']}")
    marked = torch.zeros(256, dtype=torch.bool, device=device)
    marked[negative_ids[negative_mask]] = True
    marked_gradient = float(gradient[..., marked].abs().sum().detach().cpu())
    unmarked_gradient = float(gradient[..., ~marked].abs().sum().detach().cpu())
    return {
        "objective": objective["name"],
        "negative_count": negative_count,
        "logit_scale": scale,
        "loss": float(stats.loss.detach().cpu()),
        "mean_forbidden_mass": float(stats.negative_mass.detach().cpu()),
        "gradient_l1": float(gradient.abs().sum().detach().cpu()),
        "marked_gradient_l1": marked_gradient,
        "unmarked_gradient_l1_softmax_coupling": unmarked_gradient,
        "finite": True,
    }


def run_audit(device: torch.device):
    rows = []
    for objective in OBJECTIVES:
        for negative_count in (1, 8, 64, 224, 255):
            for scale in (1.0, 20.0):
                rows.append(audit_case(objective, negative_count, scale, device))
    return {
        "status": "passed",
        "device": str(device),
        "objective_count": len(OBJECTIVES),
        "case_count": len(rows),
        "training_updates": 0,
        "positive_targets_supplied": False,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", default="negative_objective_audit.json")
    args = parser.parse_args()
    device = torch.device(args.device)
    report = run_audit(device)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}, indent=2))
    print(f"Detailed report: {output}")


if __name__ == "__main__":
    main()
