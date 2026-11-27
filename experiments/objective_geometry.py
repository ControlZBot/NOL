"""Deterministic geometry probe for negative-only objective variants.

This is not model training. It uses synthetic logits to inspect how objective
values and gradients behave as the marked negative-set cardinality changes.
"""
from __future__ import annotations
import json
from pathlib import Path
import torch
from objectives.set_mass import negative_set_mass_loss
from objectives.per_class_hinge import per_class_negative_hinge_loss


def run() -> dict:
    classes = 256
    rows = []
    for k in (1, 2, 4, 8, 16, 32, 64, 128):
        logits = torch.zeros((1, classes), dtype=torch.float64, requires_grad=True)
        mask = torch.zeros((1, classes), dtype=torch.bool)
        mask[0, :k] = True
        set_stats = negative_set_mass_loss(logits, mask, mass_budget=0.01)
        set_grad, = torch.autograd.grad(set_stats.loss, logits, retain_graph=True)
        class_stats = per_class_negative_hinge_loss(logits, mask)
        class_grad, = torch.autograd.grad(class_stats.loss, logits)
        rows.append({
            "negative_count": k,
            "initial_negative_mass": k / classes,
            "set_mass_loss": float(set_stats.loss.detach()),
            "set_mass_grad_l2": float(set_grad.norm()),
            "per_class_loss": float(class_stats.loss.detach()),
            "per_class_grad_l2": float(class_grad.norm()),
            "set_mass_active": float(set_stats.active_fraction),
            "per_class_active": float(class_stats.active_fraction),
        })
    return {
        "kind": "synthetic_objective_geometry_not_training",
        "classes": classes,
        "set_mass_budget": 0.01,
        "per_class_budget": 0.5 / 256,
        "rows": rows,
    }

if __name__ == "__main__":
    result = run()
    out = Path(__file__).with_name("objective_geometry.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
