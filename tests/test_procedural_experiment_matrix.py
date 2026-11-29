from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = ROOT / "configs" / "procedural_experiments"


def _load(name):
    return yaml.safe_load((CONFIG_ROOT / name).read_text(encoding="utf-8"))


def test_objective_matrix_keeps_run32_model_optimizer_and_training_budget_fixed():
    baseline = yaml.safe_load(
        (ROOT / "configs" / "procedural_gpu.yaml").read_text(encoding="utf-8")
    )
    names = [
        "objective_negative_set_mass.yaml",
        "objective_log_probability_margin.yaml",
        "objective_unlikelihood.yaml",
        "objective_per_class_hinge.yaml",
        "objective_log_odds_temperature_1_5.yaml",
    ]
    for name in names:
        config = _load(name)
        assert config["seed"] == baseline["seed"]
        assert config["model"] == baseline["model"]
        assert config["optimizer"] == baseline["optimizer"]
        training = dict(config["training"])
        reference_training = dict(baseline["training"])
        assert training.pop("output_dir") != reference_training.pop("output_dir")
        assert training == reference_training
    assert _load("objective_negative_set_mass.yaml")["objective"]["name"] == "negative_set_mass"
    assert _load("objective_log_probability_margin.yaml")["objective"]["name"] == "log_probability_margin"
    assert _load("objective_unlikelihood.yaml")["objective"]["name"] == "unlikelihood"
    assert _load("objective_per_class_hinge.yaml")["objective"]["name"] == "per_class_negative_hinge"


def test_architecture_ablation_configs_remove_exactly_one_component():
    baseline = yaml.safe_load(
        (ROOT / "configs" / "procedural_gpu.yaml").read_text(encoding="utf-8")
    )
    mapping = {
        "architecture_no_local_field.yaml": "use_local_field",
        "architecture_no_prefix_memory.yaml": "use_prefix_memory",
        "architecture_no_inhibitory_stream.yaml": "use_inhibitory_stream",
        "architecture_no_unified_constraint_field.yaml": "use_unified_constraint_field",
    }
    for name, disabled in mapping.items():
        config = _load(name)
        changed = [
            key for key, value in baseline["model"].items()
            if config["model"].get(key) != value
        ]
        assert changed == [disabled]
        assert config["model"][disabled] is False
        assert config["objective"] == baseline["objective"]


def test_learning_rate_ablation_configs_change_one_parameter_group_only():
    baseline = yaml.safe_load(
        (ROOT / "configs" / "procedural_gpu.yaml").read_text(encoding="utf-8")
    )
    for name, expected_key in (
        ("lr_embedding_0_25.yaml", "embedding_lr_multiplier"),
        ("lr_inhibitory_0_25.yaml", "inhibitory_lr_multiplier"),
    ):
        config = _load(name)
        changes = {
            key for key in set(config["optimizer"]) | set(baseline["optimizer"])
            if config["optimizer"].get(key) != baseline["optimizer"].get(key)
        }
        assert changes == {expected_key}
        assert config["optimizer"][expected_key] == 0.25
        assert config["model"] == baseline["model"]
        assert config["objective"] == baseline["objective"]
