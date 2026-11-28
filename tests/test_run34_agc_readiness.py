from pathlib import Path

import yaml


def test_run34_uses_run31_recipe_with_adaptive_gradient_clipping():
    root = Path(__file__).resolve().parents[1]
    config_path = root / "configs" / "run34_procedural_agc_gpu.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert config["objective"] == {
        "name": "negative_set_log_odds",
        "mass_budget": 0.01,
    }
    assert config["model"]["dim"] == 768
    assert config["model"]["n_layers"] == 14
    assert config["model"]["max_seq_len"] == 27
    assert config["optimizer"]["lr"] == 3.0e-5
    assert config["training"]["max_steps"] == 6000
    assert config["training"]["amp"] is False
    assert config["training"]["gradient_clip_mode"] == "adaptive"
    assert config["training"]["grad_clip"] == 0.01
    assert config["training"]["gradient_clip_eps"] == 1.0e-3
    assert config["training"]["gradient_clip_skip_1d"] is True

    workflow = (root / ".github" / "workflows" / "kaggle-runner.yml").read_text(
        encoding="utf-8"
    )
    assert "configs/run34_procedural_agc_gpu.yaml" in workflow
