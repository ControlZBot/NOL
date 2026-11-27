"""Instantiate and report an NOL architecture configuration without training."""
import argparse
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from architecture.model import ModelConfig, NOLFieldNetwork


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None, help="Optional YAML config; defaults to ModelConfig defaults")
    args = parser.parse_args()

    if args.config:
        raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        model_cfg = ModelConfig(**raw["model"])
    else:
        model_cfg = ModelConfig()

    model = NOLFieldNetwork(model_cfg)
    report = model.architecture_report()
    report["self_attention_modules"] = sum(
        1 for module in model.modules() if isinstance(module, torch.nn.MultiheadAttention)
    )
    print(yaml.safe_dump(report, sort_keys=False))
    print(f"Trainable parameters: {model.parameter_count():,}")
    print(f"Millions: {model.parameter_count() / 1_000_000:.3f}M")


if __name__ == "__main__":
    main()
