import torch

from research.negative_objective_audit import run_audit


def test_strict_negative_objective_audit_is_finite_and_uses_no_positive_targets():
    report = run_audit(torch.device("cpu"))
    assert report["status"] == "passed"
    assert report["training_updates"] == 0
    assert report["positive_targets_supplied"] is False
    assert report["case_count"] == 50
    assert all(row["finite"] for row in report["rows"])
    assert all(row["gradient_l1"] >= 0.0 for row in report["rows"])
