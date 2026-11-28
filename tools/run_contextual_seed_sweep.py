"""Repeat Run #33 across independent data/model seeds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, pstdev

import yaml

from data.contextual_inference import write_contextual_dataset
from training.contextual import train_contextual


def run_contextual_seed_sweep(
    config_path, output_dir, *, seeds=(1337, 2027, 31415),
    per_rule=16, train_per_rule=48, demonstrations=4,
):
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in seeds:
        seed = int(seed)
        run_root = root / f"seed_{seed}"
        data_dir = run_root / "data"
        run_root.mkdir(parents=True, exist_ok=True)
        manifest = write_contextual_dataset(
            data_dir, seed=seed, per_rule=per_rule,
            train_per_rule=train_per_rule, demonstrations=demonstrations,
        )
        config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        config["seed"] = seed
        config.setdefault("training", {})["output_dir"] = str(run_root / "training")
        runtime_config = run_root / "config.yaml"
        runtime_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        report = train_contextual(runtime_config, data_dir)
        results.append({
            "seed": seed,
            "dataset_seed": manifest["seed"],
            "context_hashes_disjoint": manifest["cross_split_context_hashes_disjoint"],
            "training_plan": report["training_plan"],
            "checkpoint_selection": report["checkpoint_selection"],
            "optimizer_update_count": report["optimizer_update_count"],
            "zero_gradient_steps": report["zero_gradient_steps"],
            "validation": report["metrics"]["validation"],
            "test": report["metrics"]["test"],
            "held_out_rules": report["metrics"]["held_out_rules"],
            "report_file": str(run_root / "training" / "test_report.json"),
        })
    heldout_metrics = {
        "top1_legal_accuracy": [row["held_out_rules"]["top1_legal_accuracy"] for row in results],
        "mean_legal_mass": [row["held_out_rules"]["mean_legal_mass"] for row in results],
        "mean_forbidden_mass": [row["held_out_rules"]["mean_forbidden_mass"] for row in results],
        "mean_out_of_alphabet_mass": [
            row["held_out_rules"]["mean_out_of_alphabet_mass"] for row in results
        ],
        "mean_illegal_in_alphabet_mass": [
            row["held_out_rules"]["mean_illegal_in_alphabet_mass"] for row in results
        ],
    }
    aggregate = {
        metric: {
            "mean": mean(values),
            "population_stddev": pstdev(values),
            "minimum": min(values),
            "maximum": max(values),
            "per_seed": values,
        }
        for metric, values in heldout_metrics.items()
    }
    summary = {
        "experiment": "run33_independent_seed_sweep",
        "seeds": [int(seed) for seed in seeds],
        "profile_config": str(config_path),
        "held_out_aggregate": aggregate,
        "runs": results,
        "interpretation": (
            "Independent initializations and generated datasets. Compare per-rule "
            "held-out results across seeds; do not select a method from one seed."
        ),
    }
    (root / "seed_sweep_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1337, 2027, 31415])
    parser.add_argument("--per_rule", type=int, default=16)
    parser.add_argument("--train_per_rule", type=int, default=48)
    parser.add_argument("--demonstrations", type=int, choices=(2, 4, 8), default=4)
    args = parser.parse_args()
    print(json.dumps(run_contextual_seed_sweep(
        args.config, args.output_dir, seeds=args.seeds,
        per_rule=args.per_rule, train_per_rule=args.train_per_rule,
        demonstrations=args.demonstrations,
    ), indent=2))
