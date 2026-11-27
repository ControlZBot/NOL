from data.procedural_constraints import write_dataset
from tools.smoke_procedural_constraints import run_smoke


def test_procedural_negative_only_smoke_runs_optimizer_and_shared_naps(tmp_path):
    write_dataset(tmp_path, seed=13, per_rule=2)
    report = run_smoke(tmp_path, steps=2, device="cpu")
    assert report["status"] == "passed"
    assert report["optimizer_steps"] == 2\n    assert all(loss > 0.0 for loss in report["losses"])
    assert report["negative_labels"] > 0
    assert report["naps_uses_shared_transition"] is True
    assert report["supervision"].startswith("explicit negative classes only")
