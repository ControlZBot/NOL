"""Static contracts for the Kaggle notebook and controlled runner workflow."""
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_kaggle_notebook_code_cells_compile():
    notebook = json.loads((ROOT / "notebooks" / "kaggle_train.ipynb").read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    for index, cell in enumerate(notebook["cells"]):
        if cell.get("cell_type") == "code":
            compile("".join(cell.get("source", [])), f"kaggle_train.ipynb:cell-{index}", "exec")


def test_reviewed_data_smoke_profiles_target_and_runs_small_trainer():
    notebook = json.loads((ROOT / "notebooks" / "kaggle_train.ipynb").read_text(encoding="utf-8"))
    code = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )
    assert "elif RUN_MODE in ('smoke', 'smoke_unlikelihood'):" in code
    assert "'configs/nol100.yaml'" in code
    assert "'--require_cuda'" in code
    assert "'--require_source_provenance'" in code
    assert "negative_position_policy') != 'first_divergence'" in code
    assert "'-m', 'training.train'" in code


def test_kaggle_api_key_is_scoped_to_credential_setup_step():
    workflow = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "kaggle-runner.yml").read_text(encoding="utf-8")
    )
    job = workflow["jobs"]["run"]
    assert "KAGGLE_KEY" not in job.get("env", {})
    credential_step = next(step for step in job["steps"] if step["name"] == "Configure Kaggle credentials")
    assert "KAGGLE_KEY" not in credential_step["env"]
    assert credential_step["env"]["KAGGLE_API_TOKEN"] == "${{ secrets.KAGGLE_API_TOKEN }}"
    assert credential_step["env"]["KAGGLE_USERNAME"] == "${{ secrets.KAGGLE_USERNAME }}"
    workflow_text = (ROOT / ".github" / "workflows" / "kaggle-runner.yml").read_text(encoding="utf-8")
    assert 'access_token' in workflow_text
    assert 'KAGGLE_API_TOKEN' in workflow_text


def test_full_target_run_requires_explicit_confirmation():
    workflow_text = (ROOT / ".github" / "workflows" / "kaggle-runner.yml").read_text(encoding="utf-8")
    assert "confirm_full_training" in workflow_text
    assert 'CONFIRM_FULL_TRAINING" == "true"' in workflow_text
    assert 'MODE="profile"' in workflow_text

def test_long_training_submission_waits_and_collect_mode_is_guarded():
    workflow_text = (ROOT / ".github" / "workflows" / "kaggle-runner.yml").read_text(encoding="utf-8")
    workflow = yaml.safe_load(workflow_text)
    steps = workflow["jobs"]["run"]["steps"]
    by_name = {step["name"]: step for step in steps}

    assert "          - collect" in workflow_text
    assert "KAGGLE_TIMEOUT=18000" in workflow_text
    assert "objective_matrix_results[.]zip" in workflow_text
    assert "matrix_manifest[.]json" in workflow_text
    assert by_name["Wait for Kaggle completion"]["if"] == (
        "env.SELECTED_MODE != 'train' && env.SELECTED_MODE != 'collect'"
    )
    assert by_name["Download compact evaluation report only"]["if"] == (
        "always() && env.SELECTED_MODE != 'train' && env.SELECTED_MODE != 'collect'"
    )
    assert by_name["Verify Kaggle run completed before collecting"]["if"] == (
        "env.SELECTED_MODE == 'collect'"
    )
    assert "refusing to collect partial outputs" in by_name[
        "Verify Kaggle run completed before collecting"
    ]["run"]
    assert by_name["Upload experiment outputs"]["if"] == (
        "always() && env.SELECTED_MODE != 'train' && env.SELECTED_MODE != 'collect'"
    )




def test_procedural_fallback_and_cpu_smoke_use_log_odds_objective():
    notebook = json.loads((ROOT / "notebooks" / "kaggle_train.ipynb").read_text(encoding="utf-8"))
    code = "\\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )
    assert "PROCEDURAL_CONFIG = 'LOCAL_PROCEDURAL_CONFIG'" in code
    baseline = yaml.safe_load(
        (ROOT / "configs" / "procedural_gpu.yaml").read_text(encoding="utf-8")
    )
    assert baseline["objective"]["name"] == "negative_set_log_odds"
    assert "config_root = (PROJECT / 'configs').resolve()" in code

    smoke = (ROOT / "tools" / "smoke_procedural_constraints.py").read_text(encoding="utf-8")
    assert "sparse_negative_set_log_odds_loss" in smoke
    assert "sparse_negative_set_mass_loss" not in smoke
    assert '"objective": "negative_set_log_odds"' in smoke


def test_kaggle_runner_waits_for_and_verifies_exact_source_bundle():
    workflow_text = (ROOT / ".github" / "workflows" / "kaggle-runner.yml").read_text(encoding="utf-8")
    workflow = yaml.safe_load(workflow_text)
    steps = workflow["jobs"]["run"]["steps"]
    names = [step["name"] for step in steps]
    assert names.index("Publish or update private source dataset") < names.index("Select bounded experiment and prepare Kaggle notebook")
    assert "kaggle datasets status \"$DATASET_ID\" --format json" in workflow_text
    assert "Verified Kaggle source dataset is ready before kernel submission." in workflow_text
    assert "BUILD_INFO.json" in workflow_text
    assert "SOURCE_SHA=\"$(git rev-parse HEAD)\"" in workflow_text
    assert '"github_sha": os.environ["SOURCE_SHA"]' in workflow_text
    assert '"branch": os.environ["SOURCE_BRANCH"]' in workflow_text
    assert "GITHUB_SHA" not in workflow_text

    notebook = json.loads((ROOT / "notebooks" / "kaggle_train.ipynb").read_text(encoding="utf-8"))
    code = "\\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )
    assert "EXPECTED_SOURCE_SHA = 'LOCAL_SOURCE_SHA'" in code
    assert "Mounted NOL source bundle SHA mismatch" in code
    assert "BUILD_INFO.json" in code


def test_procedural_gpu_config_uses_run32_defaults_and_selectable_config():
    config = yaml.safe_load((ROOT / "configs" / "procedural_gpu.yaml").read_text(encoding="utf-8"))
    assert config["optimizer"]["lr"] == 0.00003
    assert config["training"]["warmup_steps"] == 100
    assert config["training"]["eval_every"] == 200
    assert config["training"]["full_eval_every"] == 600
    assert config["objective"]["name"] == "negative_set_log_odds"

    notebook = json.loads((ROOT / "notebooks" / "kaggle_train.ipynb").read_text(encoding="utf-8"))
    code = "\\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )
    assert "PROCEDURAL_CONFIG = 'LOCAL_PROCEDURAL_CONFIG'" in code
    assert "CONFIG = (PROJECT / PROCEDURAL_CONFIG).resolve()" in code
    assert "config_root = (PROJECT / 'configs').resolve()" in code



def test_run34_procedural_runner_has_queue_and_execution_budget():
    workflow_text = (ROOT / ".github" / "workflows" / "kaggle-runner.yml").read_text(encoding="utf-8")
    workflow = yaml.safe_load(workflow_text)
    steps = workflow["jobs"]["run"]["steps"]
    mode_step = next(
        step for step in steps
        if step["name"] == "Select bounded experiment and prepare Kaggle notebook"
    )
    assert "KAGGLE_TIMEOUT=10800" in mode_step["run"]
    wait_step = next(
        step for step in steps
        if step["name"] == "Wait for Kaggle completion"
    )
    assert "MAX_POLLS=$((KAGGLE_TIMEOUT / 60 + QUEUE_GRACE_MINUTES))" in wait_step["run"]
    assert "QUEUE_GRACE_MINUTES=15" in wait_step["run"]
    assert workflow["jobs"]["run"]["timeout-minutes"] == 360
    assert "best_validation[.]json" in workflow_text



def test_procedural_experiment_configs_are_selectable_and_run34_default_is_preserved():
    workflow = yaml.safe_load(
        (ROOT / ".github" / "workflows" / "kaggle-runner.yml").read_text(encoding="utf-8")
    )
    events = workflow.get("on", workflow.get(True))
    inputs = events["workflow_dispatch"]["inputs"]
    choices = inputs["procedural_config"]["options"]
    assert inputs["procedural_config"]["default"] == "configs/run34_procedural_agc_gpu.yaml"
    assert "configs/procedural_experiments/objective_unlikelihood.yaml" in choices
    assert "configs/procedural_experiments/architecture_no_prefix_memory.yaml" in choices

    notebook = json.loads((ROOT / "notebooks" / "kaggle_train.ipynb").read_text(encoding="utf-8"))
    code = "\\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )
    assert "PROCEDURAL_CONFIG = 'LOCAL_PROCEDURAL_CONFIG'" in code
    assert "config_root = (PROJECT / 'configs').resolve()" in code
    assert "probe_procedural_representations.py" in code
    assert "export_per_rule_curves.py" in code



def test_objective_matrix_mode_is_explicitly_approval_gated_and_pinned_to_run35():
    workflow_text = (ROOT / ".github" / "workflows" / "kaggle-runner.yml").read_text(encoding="utf-8")
    workflow = yaml.safe_load(workflow_text)
    events = workflow.get("on", workflow.get(True))
    inputs = events["workflow_dispatch"]["inputs"]
    assert "objective_matrix" in inputs["mode"]["options"]
    assert inputs["confirm_experiment"]["default"] is False
    assert "objective_condition" not in inputs
    assert "Objective matrix execution is approval-gated" in workflow_text
    assert "INPUT_PROCEDURAL_CONFIG=\"configs/run35_state32_data_scale_gpu.yaml\"" in workflow_text

    notebook = json.loads((ROOT / "notebooks" / "kaggle_train.ipynb").read_text(encoding="utf-8"))
    code = "\\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )
    assert "OBJECTIVE_CONDITION" not in code
    assert "CONFIRM_EXPERIMENT = False" in code
    assert "tools/run_procedural_objective_matrix.py" in code
    assert "objective_matrix_results.zip" in code
    assert "'--confirm_experiment'" in code
    assert "'--objectives', 'negative_set_mass,negative_set_log_odds,log_probability_margin'" in code
