"""Evaluate whether NOL ranks an original byte above its corrupted alternative.

This evaluation re-reads only TEST-split clean source documents. It is offline,
gradient-free, and never participates in optimizer updates or checkpoint choice.
"""
import argparse
import json
from pathlib import Path
import random
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from architecture.model import ModelConfig, NOLFieldNetwork
from data.prepare import iter_documents
from data.corruption import CORRUPTION_FAMILIES
from evaluation.counterfactual import make_counterfactual_pair, score_counterfactual_pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir", required=True, help="Prepared dataset directory with manifest.json")
    parser.add_argument("--raw_text_dir", required=True, help="Original .txt corpus used to build the dataset")
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", default="counterfactual_report.json")
    args = parser.parse_args()

    if args.samples < 1 or args.batch_size < 1:
        raise SystemExit("samples and batch_size must be positive")
    data_dir = Path(args.data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    test_paths = set(manifest["document_level_splits"]["test"])
    seq_len = int(manifest["seq_len_bytes"])

    docs = []
    for path, payload, _ in iter_documents(Path(args.raw_text_dir), seq_len):
        try:
            relative = str(path.relative_to(Path(args.raw_text_dir)))
        except ValueError:
            continue
        if relative in test_paths:
            docs.append((relative, payload))
    if not docs:
        raise SystemExit("No matching held-out test documents found in raw_text_dir")

    rng = random.Random(args.seed)
    pairs = []
    attempts = 0
    while len(pairs) < args.samples and attempts < args.samples * 20:
        attempts += 1
        _, raw = rng.choice(docs)
        if len(raw) < seq_len:
            continue
        start = rng.randrange(0, len(raw) - seq_len + 1)
        segment = raw[start:start + seq_len]
        pairs.append(make_counterfactual_pair(segment, rng, CORRUPTION_FAMILIES))
    if not pairs:
        raise SystemExit("Could not construct counterfactual evaluation pairs")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_cfg = ModelConfig(**state["config"]["model"])
    model = NOLFieldNetwork(model_cfg)
    model.load_state_dict(state["model"])
    model.to(device).eval()

    report = score_counterfactual_pairs(model, pairs, batch_size=args.batch_size, device=device)
    report.update({
        "architecture": model.architecture_report(),
        "checkpoint": str(args.checkpoint),
        "test_documents": len(docs),
        "sequence_bytes": seq_len,
        "seed": args.seed,
        "training_updates": "none; evaluation only",
        "checkpoint_selection": "not performed",
    })
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
