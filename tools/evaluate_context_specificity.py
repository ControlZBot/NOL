"""Offline NOL context-selectivity evaluation on held-out documents."""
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
from evaluation.context_specificity import make_context_specificity_pairs, evaluate_context_specificity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--raw_text_dir", required=True)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", default="context_specificity_report.json")
    args = parser.parse_args()

    data_dir, raw_dir = Path(args.data_dir), Path(args.raw_text_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    test_paths = set(manifest["document_level_splits"]["test"])
    seq_len = int(manifest["seq_len_bytes"])
    documents = []
    for path, payload, _ in iter_documents(raw_dir, seq_len):
        relative = str(path.relative_to(raw_dir))
        if relative in test_paths:
            documents.append((relative, payload))
    if len(documents) < 2:
        raise SystemExit(
            "Context-specificity evaluation needs at least two independent test documents. "
            "Use a larger corpus (preferably dozens or hundreds of documents)."
        )

    pairs = make_context_specificity_pairs(documents, args.samples, seq_len, args.seed)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_cfg = ModelConfig(**state["config"]["model"])
    model = NOLFieldNetwork(model_cfg)
    model.load_state_dict(state["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    report = evaluate_context_specificity(model, pairs, args.batch_size, device)
    report.update({
        "architecture": model.architecture_report(),
        "checkpoint": str(args.checkpoint),
        "held_out_documents": len(documents),
        "sequence_bytes": seq_len,
        "seed": args.seed,
    })
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
