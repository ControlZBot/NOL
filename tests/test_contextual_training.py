import json
import yaml
import pytest

from data.contextual_inference import write_contextual_dataset
from training.contextual import ContextualNegativeDataset, train_contextual


def test_contextual_dataset_loader_keeps_evaluator_labels_out_of_optimizer_view(tmp_path):
    write_contextual_dataset(tmp_path / "data", seed=201, per_rule=6)
    train = ContextualNegativeDataset(tmp_path / "data", "train")
    evaluation = ContextualNegativeDataset(tmp_path / "data", "test", include_evaluator=True)
    assert len(train) == 144
    assert len(evaluation[0]) == 5
    assert len(train[0]) == 3


def test_contextual_negative_only_training_smoke(tmp_path):
    write_contextual_dataset(tmp_path / "data", seed=202, per_rule=6)
    config = {
        "seed": 7, "device": "cpu",
        "objective": {"name": "negative_set_log_odds", "mass_budget": 0.01},
        "model": {
            "vocab_size": 257, "output_vocab_size": 256, "dim": 32,
            "n_layers": 1, "ffn_mult": 2, "max_seq_len": 128,
            "local_kernels": [3, 5], "memory_eps": 1e-5, "dropout": 0.0,
            "tie_embeddings": True, "checkpoint_layers": False,
            "use_local_field": True, "use_prefix_memory": True,
            "use_inhibitory_stream": True, "use_unified_constraint_field": True,
        },
        "optimizer": {"lr": 1e-4, "betas": [0.9, 0.95], "weight_decay": 0.0},
        "training": {"batch_size": 4, "max_steps": 2, "eval_every": 1,
                     "grad_clip": 1.0, "output_dir": str(tmp_path / "run")},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    report = train_contextual(path, tmp_path / "data")
    assert report["experiment"] == "run33_rule_hidden_contextual_inference"
    assert report["positive_targets_used_for_optimization"] is False
    assert report["rule_descriptors_visible_to_optimizer"] is False
    assert report["metrics"]["held_out_rules"]["samples"] == 72
    assert len(report["metrics"]["held_out_rules"]["per_rule"]) == 12
    heldout_metrics = report["metrics"]["held_out_rules"]
    assert abs(
        heldout_metrics["mean_forbidden_mass"]
        - heldout_metrics["mean_out_of_alphabet_mass"]
        - heldout_metrics["mean_illegal_in_alphabet_mass"]
    ) < 1e-5
    assert all(
        item["samples"] == 6
        and abs(
            item["mean_forbidden_mass"]
            - item["mean_out_of_alphabet_mass"]
            - item["mean_illegal_in_alphabet_mass"]
        ) < 1e-5
        for item in heldout_metrics["per_rule"].values()
    )
    assert report["optimizer_update_count"] + report["zero_gradient_steps"] == 2
    assert report["training_plan"]["nominal_token_presentations"] == 2 * 4 * 103
    assert report["training_plan"]["learning_rate_schedule"] == "constant"
    assert report["checkpoint_selection"]["metric"] == "validation.negative_set_loss"
    assert report["checkpoint_selection"]["test_splits_used_for_selection"] is False
    assert (tmp_path / "run" / "checkpoint_final.pt").exists()
    assert (tmp_path / "run" / "checkpoint_best_validation.pt").exists()
    assert (tmp_path / "run" / "best_validation.json").exists()


def test_contextual_evaluator_rejects_tampered_demonstration_constraints(tmp_path):
    write_contextual_dataset(tmp_path / "data", seed=203, per_rule=6)
    path = tmp_path / "data" / "contextual_evaluator_test.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["demonstrations"][0]["forbidden_states"] = []
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    with pytest.raises(ValueError, match="demonstration forbidden mask"):
        ContextualNegativeDataset(tmp_path / "data", "test", include_evaluator=True)



def test_contextual_demonstration_curriculum_trains_on_progressively_longer_contexts(tmp_path):
    write_contextual_dataset(
        tmp_path / "data", seed=204, per_rule=9, train_per_rule=9,
        demonstrations=8,
    )
    config = {
        "seed": 9, "device": "cpu",
        "objective": {"name": "negative_set_log_odds", "mass_budget": 0.01},
        "model": {
            "vocab_size": 257, "output_vocab_size": 256, "dim": 32,
            "n_layers": 1, "ffn_mult": 2, "max_seq_len": 256,
            "local_kernels": [3, 5], "memory_eps": 1e-5, "dropout": 0.0,
            "tie_embeddings": True, "checkpoint_layers": False,
            "use_local_field": True, "use_prefix_memory": True,
            "use_inhibitory_stream": True, "use_unified_constraint_field": True,
        },
        "optimizer": {"lr": 1e-4, "betas": [0.9, 0.95], "weight_decay": 0.0},
        "training": {
            "batch_size": 4, "max_steps": 3, "eval_every": 1,
            "grad_clip": 1.0, "output_dir": str(tmp_path / "curriculum_run"),
            "demonstration_curriculum": [
                {"end_fraction": 1 / 3, "demonstrations": 2},
                {"end_fraction": 2 / 3, "demonstrations": 4},
                {"end_fraction": 1.0, "demonstrations": 8},
            ],
        },
    }
    path = tmp_path / "curriculum.yaml"
    path.write_text(yaml.safe_dump(config))
    report = train_contextual(path, tmp_path / "data")
    assert [row["demonstrations"] for row in report["training_history"]] == [2, 4, 8]
    assert report["training_plan"]["demonstration_step_counts"] == {"2": 1, "4": 1, "8": 1}
    assert report["training_plan"]["nominal_token_presentations"] == 4 * (55 + 103 + 199)
    assert report["positive_targets_used_for_optimization"] is False
    assert report["rule_descriptors_visible_to_optimizer"] is False


def test_contextual_dataset_can_rebuild_shorter_demo_prefixes(tmp_path):
    write_contextual_dataset(
        tmp_path / "data", seed=205, per_rule=9, train_per_rule=9,
        demonstrations=8,
    )
    dataset = ContextualNegativeDataset(tmp_path / "data", "train")
    expected_lengths = {2: 55, 4: 103, 8: 199}
    for demonstrations, expected_length in expected_lengths.items():
        dataset.set_demonstration_count(demonstrations)
        tokens, ids, mask = dataset[0]
        assert tokens.shape[0] == expected_length
        assert mask[-1].any()
        assert not mask[:-1].any()
        assert ids.shape == mask.shape
