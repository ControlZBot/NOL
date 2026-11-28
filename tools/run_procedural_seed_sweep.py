"""Repeat a fixed procedural dataset/config at independent initialization seeds."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import subprocess
import sys

import yaml


ROOT = Path(__file__).resolve().parents[1]


def build_seed_configs(base_config, output_root, seeds):
    output_root = Path(output_root)
    results = []
    for seed in seeds:
        config = copy.deepcopy(base_config)
        config["seed"] = int(seed)
        config.setdefault("training", {})["output_dir"] = str(
            output_root / f"seed_{seed}" / "run"
        )
        results.append((
            int(seed),
            config,
            output_root / f"seed_{seed}" / "config.yaml",
        ))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--seeds", default="1337,2027,3037")
    parser.add_argument("--output_root", default="runs/procedural_seed_sweep")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    if len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise SystemExit("Provide at least three unique seeds for the reproducibility sweep.")
    base = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    jobs = build_seed_configs(base, args.output_root, seeds)
    for seed, config, config_path in jobs:
        command = [
            sys.executable, "-m", "training.procedural",
            "--config", str(config_path),
            "--data_dir", args.data_dir,
        ]
        if args.dry_run:
            print(f"seed={seed} output={config['training']['output_dir']}")
            continue
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        print(f"Starting procedural seed {seed}: {' '.join(command)}", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
