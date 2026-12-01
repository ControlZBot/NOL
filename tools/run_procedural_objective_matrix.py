"""Run a preregistered objective × seed matrix on one fixed Run #35 dataset."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import yaml


ROOT = Path(__file__).resolve().parents[1]
OBJECTIVES = {
    "negative_set_mass": {"name": "negative_set_mass", "mass_budget": 0.01},
    "negative_set_log_odds": {"name": "negative_set_log_odds", "mass_budget": 0.01},
    "log_probability_margin": {
        "name": "log_probability_margin",
        "margin": 0.5 / 256.0,
    },
}
DEFAULT_SEEDS = (1337, 2027, 3037)
EXPECTED_SPLITS = {
    "train": 6144,
    "validation": 2304,
    "test": 2304,
    "held_out_test": 1152,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_fixed_inputs(base_config: dict, data_dir: Path) -> dict:
    """Reject accidental changes to the fixed Run #35 benchmark contract."""
    data_config = base_config.get("data", {})
    training = base_config.get("training", {})
    if data_config.get("format") != "procedural_sparse":
        raise ValueError("matrix requires data.format=procedural_sparse")
    if int(data_config.get("state_count", -1)) != 32:
        raise ValueError("matrix requires the Run #35 32-state benchmark")
    if int(data_config.get("per_rule", -1)) != 96 or int(data_config.get("train_per_rule", -1)) != 256:
        raise ValueError("matrix requires per_rule=96 and train_per_rule=256")
    if int(training.get("max_steps", -1)) != 6000:
        raise ValueError("matrix requires exactly 6,000 optimizer steps")
    if training.get("gradient_clip_mode") != "adaptive":
        raise ValueError("matrix requires Run #35 adaptive gradient clipping")
    if float(training.get("grad_clip", -1)) != 0.01:
        raise ValueError("matrix requires the Run #35 AGC factor 0.01")
    if base_config.get("objective", {}).get("name") != "negative_set_log_odds":
        raise ValueError("base config must be the Run #35 log-odds baseline")

    manifest_path = Path(data_dir) / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing fixed benchmark manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("experiment_profile") != "run35_state32_rule_composition_v1":
        raise ValueError("dataset is not the pinned Run #35 state-32 rule-composition profile")
    if int(manifest.get("state_count", -1)) != 32:
        raise ValueError("dataset manifest state_count must be 32")
    actual_splits = {
        name: int(details.get("samples", -1))
        for name, details in manifest.get("splits", {}).items()
    }
    if actual_splits != EXPECTED_SPLITS:
        raise ValueError(
            f"unexpected Run #35 split sizes: expected {EXPECTED_SPLITS}, got {actual_splits}"
        )
    return {
        "manifest": manifest,
        "manifest_sha256": sha256_file(manifest_path),
    }


def build_matrix_jobs(base_config, output_root, objectives, seeds):
    """Build configs that differ only by objective, seed, and output directory."""
    if len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise ValueError("provide at least three unique seeds")
    if not objectives or len(set(objectives)) != len(objectives):
        raise ValueError("provide a non-empty list of unique objective names")
    unknown = sorted(set(objectives) - set(OBJECTIVES))
    if unknown:
        raise ValueError(f"unsupported objective conditions: {unknown}")

    root = Path(output_root)
    jobs = []
    for objective_name in objectives:
        for seed in seeds:
            config = copy.deepcopy(base_config)
            config["seed"] = int(seed)
            config["objective"] = copy.deepcopy(OBJECTIVES[objective_name])
            run_dir = root / objective_name / f"seed_{seed}" / "run"
            config.setdefault("training", {})["output_dir"] = str(run_dir)
            config_path = root / objective_name / f"seed_{seed}" / "config.yaml"
            jobs.append({
                "objective": objective_name,
                "seed": int(seed),
                "config": config,
                "config_path": config_path,
                "output_dir": run_dir,
            })
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/run35_state32_data_scale_gpu.yaml")
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--output_root", default="runs/negative_constraint_objective_matrix_v1")
    parser.add_argument("--objectives", default="negative_set_mass,negative_set_log_odds,log_probability_margin")
    parser.add_argument("--seeds", default="1337,2027,3037")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument(
        "--confirm_experiment", action="store_true",
        help="Required before starting the full 9-run accelerator experiment.",
    )
    args = parser.parse_args()

    base_path = Path(args.config)
    base_config = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    objectives = [value.strip() for value in args.objectives.split(",") if value.strip()]
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    dataset = validate_fixed_inputs(base_config, Path(args.data_dir))
    jobs = build_matrix_jobs(base_config, args.output_root, objectives, seeds)

    if not args.dry_run and not args.confirm_experiment:
        raise SystemExit("Refusing to start accelerator jobs without --confirm_experiment.")

    root = Path(args.output_root)
    matrix_manifest = {
        "experiment": "negative_constraint_objective_matrix_v1",
        "base_config": str(base_path),
        "base_config_sha256": sha256_file(base_path),
        "dataset_manifest_sha256": dataset["manifest_sha256"],
        "dataset_profile": dataset["manifest"]["experiment_profile"],
        "seeds": seeds,
        "objective_conditions": objectives,
        "optimizer_steps_per_run": int(base_config["training"]["max_steps"]),
        "run_count": len(jobs),
        "checkpoint_selection": "validation.mean_negative_set_loss within each condition; no test split selection",
        "jobs": [],
    }

    for job in jobs:
        config_text = yaml.safe_dump(job["config"], sort_keys=False)
        config_hash = hashlib.sha256(config_text.encode("utf-8")).hexdigest()
        matrix_manifest["jobs"].append({
            "objective": job["objective"],
            "seed": job["seed"],
            "config_path": str(job["config_path"]),
            "config_sha256": config_hash,
            "output_dir": str(job["output_dir"]),
        })
        if args.dry_run:
            print(
                f"DRY RUN objective={job['objective']} seed={job['seed']} "
                f"steps={base_config['training']['max_steps']} output={job['output_dir']}"
            )
            continue
        job["config_path"].parent.mkdir(parents=True, exist_ok=True)
        job["config_path"].write_text(config_text, encoding="utf-8")

    if args.dry_run:
        print(f"Validated {len(jobs)} jobs; no files written and no accelerator jobs started.")
        return

    root.mkdir(parents=True, exist_ok=True)
    (root / "matrix_manifest.json").write_text(
        json.dumps(matrix_manifest, indent=2), encoding="utf-8"
    )
    for index, job in enumerate(jobs, start=1):
        command = [
            sys.executable, "-m", "training.procedural",
            "--config", str(job["config_path"]),
            "--data_dir", args.data_dir,
        ]
        print(
            f"\n=== [{index}/{len(jobs)}] objective={job['objective']} "
            f"seed={job['seed']} ===",
            flush=True,
        )
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
