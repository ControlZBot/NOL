from pathlib import Path
import json
import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_procedural_configs_select_matching_state_space_and_dataset_scale():
    run34 = yaml.safe_load(
        (ROOT / "configs" / "run34_procedural_agc_gpu.yaml").read_text(encoding="utf-8")
    )
    run35 = yaml.safe_load(
        (ROOT / "configs" / "run35_state32_data_scale_gpu.yaml").read_text(encoding="utf-8")
    )
    assert run34["data"] == {
        "format": "procedural_sparse",
        "state_count": 16,
        "per_rule": 32,
        "train_per_rule": 48,
    }
    assert run35["data"] == {
        "format": "procedural_sparse",
        "state_count": 32,
        "per_rule": 96,
        "train_per_rule": 256,
    }
    for key in ("model", "objective", "optimizer", "seed"):
        assert run34[key] == run35[key]
    run34_training = dict(run34["training"])
    run35_training = dict(run35["training"])
    run34_training.pop("output_dir")
    run35_training.pop("output_dir")
    assert run34_training == run35_training
    assert run34["training"]["max_steps"] == run35["training"]["max_steps"] == 6000

    workflow = (ROOT / ".github" / "workflows" / "kaggle-runner.yml").read_text(encoding="utf-8")
    assert "configs/run35_state32_data_scale_gpu.yaml" in workflow

    notebook = json.loads(
        (ROOT / "notebooks" / "kaggle_train.ipynb").read_text(encoding="utf-8")
    )
    code = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )
    assert "procedural_data_config = yaml.safe_load(" in code
    assert "state_count = int(procedural_data_config.get('state_count', 16))" in code
    assert "train_per_rule = int(procedural_data_config.get('train_per_rule', 48))" in code
