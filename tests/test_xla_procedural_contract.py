import ast
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_xla_procedural_trainer_compiles_without_importing_torch_xla():
    source = (ROOT / "training" / "xla_procedural.py").read_text(encoding="utf-8")
    compile(source, "training/xla_procedural.py", "exec")
    tree = ast.parse(source)
    imported = {
        alias.name
        for node in ast.walk(tree) if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "torch_xla" not in imported


def test_v5e8_profile_is_eight_replica_strict_negative_only():
    config = yaml.safe_load(
        (ROOT / "configs" / "run36_state32_tpu_v5e8.yaml").read_text(encoding="utf-8")
    )
    assert config["data"]["format"] == "procedural_sparse"
    assert config["data"]["state_count"] == 32
    assert config["model"]["output_vocab_size"] == 256
    assert config["training"]["max_steps"] == 1_000_000
    assert config["training"]["wallclock_seconds"] <= 7 * 3600 + 30 * 60
    assert config["training"]["precision"] == "bf16"
    assert config["training"]["gradient_clip_mode"] == "adaptive"
    assert config["training"]["batch_size"] * config["training"]["grad_accum"] * 8 == 8


def test_xla_trainer_requires_eight_devices_and_uses_gradient_reduction():
    source = (ROOT / "training" / "xla_procedural.py").read_text(encoding="utf-8")
    assert "global_runtime_device_count()) != 8" in source
    assert "xm.optimizer_step(optimizer, barrier=True)" in source
    assert "DistributedSampler(" in source
    assert "checkpoint_latest.pt" in source
    assert "checkpoint_final.pt" in source
    assert "checkpoint_best_validation.pt" in source



def test_kaggle_tpu_notebook_code_cells_compile():
    import json

    notebook = json.loads(
        (ROOT / "notebooks" / "kaggle_tpu_v5e8.ipynb").read_text(encoding="utf-8")
    )
    assert notebook["nbformat"] == 4
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") == "code":
            compile(
                "".join(cell.get("source", [])),
                f"kaggle_tpu_v5e8.ipynb:cell-{index}",
                "exec",
            )
