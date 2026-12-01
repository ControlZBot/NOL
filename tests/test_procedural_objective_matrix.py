from pathlib import Path

import yaml

from tools.run_procedural_objective_matrix import (
    DEFAULT_SEEDS,
    OBJECTIVES,
    build_matrix_jobs,
)


ROOT = Path(__file__).resolve().parents[1]


def test_objective_matrix_changes_only_objective_seed_and_output_directory(tmp_path):
    base = yaml.safe_load(
        (ROOT / "configs" / "run35_state32_data_scale_gpu.yaml").read_text(encoding="utf-8")
    )
    jobs = build_matrix_jobs(
        base,
        tmp_path,
        ["negative_set_mass", "negative_set_log_odds", "log_probability_margin"],
        list(DEFAULT_SEEDS),
    )
    assert len(jobs) == 9
    assert len({str(job["output_dir"]) for job in jobs}) == 9
    for job in jobs:
        config = job["config"]
        assert config["seed"] == job["seed"]
        assert config["objective"] == OBJECTIVES[job["objective"]]
        assert config["model"] == base["model"]
        assert config["optimizer"] == base["optimizer"]
        for key, value in base["training"].items():
            if key != "output_dir":
                assert config["training"][key] == value
        assert config["data"] == base["data"]
    assert base["seed"] == 1337
    assert base["objective"]["name"] == "negative_set_log_odds"


def test_matrix_requires_three_unique_seeds(tmp_path):
    base = {"training": {}}
    try:
        build_matrix_jobs(base, tmp_path, ["negative_set_log_odds"], [1337, 1337])
    except ValueError as exc:
        assert "three unique seeds" in str(exc)
    else:
        raise AssertionError("duplicate/insufficient seeds should be rejected")


def test_matrix_rejects_unknown_objectives(tmp_path):
    base = {"training": {}}
    try:
        build_matrix_jobs(base, tmp_path, ["positive_cross_entropy"], list(DEFAULT_SEEDS))
    except ValueError as exc:
        assert "unsupported objective" in str(exc)
    else:
        raise AssertionError("unknown objective should be rejected")
