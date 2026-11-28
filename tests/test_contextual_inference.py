import json
from pathlib import Path


def test_run33_contextual_mode_is_wired_into_kaggle_runner():
    root = Path(__file__).resolve().parents[1]
    workflow = (root / ".github" / "workflows" / "kaggle-runner.yml").read_text()
    notebook = json.loads((root / "notebooks" / "kaggle_train.ipynb").read_text())
    sources = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"] if cell.get("cell_type") == "code"
    )
    assert "          - contextual" in workflow
    assert "INPUT_CONTEXTUAL_CONFIG" in workflow
    assert "configs/run33_contextual_gpu.yaml" in workflow
    assert "CONTEXTUAL_CONFIG = 'LOCAL_CONTEXTUAL_CONFIG'" in sources
    assert "tools/generate_contextual_dataset.py" in sources
    assert "tools/train_contextual.py" in sources
    for name in (
        "run33_contextual_2demo_gpu.yaml",
        "run33_contextual_gpu.yaml",
        "run33_contextual_8demo_gpu.yaml",
        "run33_contextual_curriculum_gpu.yaml",
    ):
        assert (root / "configs" / name).is_file()



def test_context_length_gpu_profiles_have_matched_token_budgets():
    import yaml
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    profiles = [
        ("run33_contextual_2demo_gpu.yaml", 55),
        ("run33_contextual_gpu.yaml", 103),
        ("run33_contextual_8demo_gpu.yaml", 199),
    ]
    budgets = []
    for name, sequence_length in profiles:
        config = yaml.safe_load((root / "configs" / name).read_text())
        assert config["model"]["max_seq_len"] >= sequence_length
        budgets.append(
            config["training"]["max_steps"]
            * config["training"]["batch_size"]
            * sequence_length
        )
    assert max(budgets) / min(budgets) < 1.12
