import numpy as np

from tools.probe_procedural_representations import _binary_metrics
from tools.export_per_rule_curves import extract_curves


def test_linear_probe_metrics_report_imbalance_and_exact_set_match():
    truth = np.asarray([[1, 0, 1], [0, 1, 0]], dtype=np.float32)
    metrics = _binary_metrics(truth.copy(), truth)
    assert metrics["micro_f1"] == 1.0
    assert metrics["macro_f1_over_labels"] == 1.0
    assert metrics["exact_set_match"] == 1.0
    assert metrics["positive_label_fraction"] == 0.5


def test_per_rule_curves_extract_validation_and_heldout_history():
    report = {
        "training_history": [
            {
                "step": 599,
                "validation": {
                    "per_rule": {
                        "sig-a": {
                            "rule_descriptor": "steps=1,3",
                            "samples": 32,
                            "top1_legal_rate": 0.5,
                            "mean_forbidden_set_mass": 0.4,
                            "mean_legal_state_mass": 0.6,
                            "mean_out_of_alphabet_mass": 0.1,
                        }
                    }
                },
                "test_held_out_rules": {
                    "per_rule": {
                        "sig-b": {
                            "rule_descriptor": "steps=2,4",
                            "samples": 32,
                            "top1_legal_rate": 0.25,
                            "mean_forbidden_set_mass": 0.7,
                            "mean_legal_state_mass": 0.3,
                            "mean_out_of_alphabet_mass": 0.05,
                        }
                    }
                },
            }
        ]
    }
    rows = extract_curves(report)
    assert len(rows) == 2
    assert {row["split"] for row in rows} == {"validation", "held_out"}
    assert rows[0]["step"] == rows[1]["step"] == 599
