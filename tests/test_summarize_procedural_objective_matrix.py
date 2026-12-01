import json

from tools.summarize_procedural_objective_matrix import collect_rows, summarize


def _split(top1, forbidden, entropy=2.0):
    return {
        "top1_legal_rate": top1,
        "mean_forbidden_set_mass": forbidden,
        "mean_legal_state_mass": 1.0 - forbidden,
        "output_entropy_nats": entropy,
        "unique_top1_classes": 20,
        "max_top1_class_fraction": 0.1,
    }


def test_matrix_summarizer_collects_best_and_starting_metrics(tmp_path):
    root = tmp_path / "results"
    report_dir = root / "negative_set_log_odds" / "seed_1337" / "run"
    report_dir.mkdir(parents=True)
    report = {
        "starting_metrics": {
            "test_held_out_rules": _split(0.03, 0.99),
            "test_in_distribution": _split(0.04, 0.98),
        },
        "best_checkpoint_metrics": {
            "test_held_out_rules": _split(0.15, 0.85),
            "test_in_distribution": _split(0.55, 0.45),
        },
    }
    (report_dir / "test_report.json").write_text(json.dumps(report), encoding="utf-8")
    rows, missing = collect_rows(root)
    assert len(rows) == 2
    assert len(missing) == 8
    summary = summarize(rows, missing)
    held = summary["conditions"]["negative_set_log_odds"]["held_out"]
    assert held["seed_count"] == 1
    assert held["metrics"]["top1_legal_rate"]["mean"] == 0.15
    assert held["metrics"]["top1_legal_rate"]["sample_std"] == 0.0
