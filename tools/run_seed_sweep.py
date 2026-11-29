"""Run the same negative-only experiment across independent initialization seeds."""
import argparse
import copy
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]


def build_seed_configs(base_config, output_root, seeds):
    """Return per-seed configs with isolated output directories."""
    output_root = Path(output_root)
    results = []
    for seed in seeds:
        config = copy.deepcopy(base_config)
        config["seed"] = int(seed)
        config.setdefault("training", {})["output_dir"] = str(output_root / f"seed_{seed}" / "checkpoints")
        results.append((int(seed), config, output_root / f"seed_{seed}" / "config.yaml"))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--seeds", default="1337,2027,3037")
    parser.add_argument("--output_root", default="runs/seed_sweep")
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise SystemExit("Provide at least two unique seeds")
    base = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    root = Path(args.output_root)
    jobs = build_seed_configs(base, root, seeds)
    for seed, config, config_path in jobs:
        if args.dry_run:
            print(f"seed={seed} config={config_path} output={config['training']['output_dir']}")
            continue
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        command = [sys.executable, "-m", "training.train", "--config", str(config_path),
                   "--data_dir", args.data_dir]
        print(f"\n=== Starting seed {seed}: {' '.join(command)} ===", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
