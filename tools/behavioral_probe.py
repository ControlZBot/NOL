"""Compare trained NOL checkpoints with their deterministic untrained baseline.

Uses only inference. The baseline is reconstructed from the run's original seed
and model configuration; it is not trained and receives no positive labels.
The best-validation weights are loaded from the sibling weights-only file when
available, using the full final checkpoint for configuration metadata.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from architecture.model import ModelConfig, NOLFieldNetwork
from tools.generate import sample_bytes


DEFAULT_PROMPTS = (
    "NOL experimental output:\n",
    "A simple example: ",
    "The next step is ",
)


def _load_model(state_dict, config, device):
    model = NOLFieldNetwork(config)
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()


def _summary(raw: bytes):
    decoded = raw.decode("utf-8", errors="replace")
    printable = sum(byte in (9, 10, 13) or 32 <= byte < 127 for byte in raw)
    trigrams = [raw[index:index + 3] for index in range(max(0, len(raw) - 2))]
    repeated = 1.0 - (len(set(trigrams)) / max(1, len(trigrams)))
    return {
        "raw_hex": raw.hex(),
        "decoded": decoded,
        "byte_count": len(raw),
        "printable_ascii_fraction": printable / max(1, len(raw)),
        "utf8_replacement_count": decoded.count("\ufffd"),
        "repeated_trigram_fraction": repeated,
        "unique_bytes": len(set(raw)),
    }


def run_probe(checkpoint_path: Path, prompts, samples: int, max_new_bytes: int,
              temperature: float, top_k: int, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "model" not in checkpoint or "config" not in checkpoint:
        raise ValueError("expected a full training checkpoint with model and config")
    model_config = ModelConfig(**checkpoint["config"]["model"])
    seed = int(checkpoint.get("seed", checkpoint["config"].get("seed", 1337)))

    # Recreate the initial model from the same seed used before training.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    baseline = NOLFieldNetwork(model_config).to(device).eval()

    final_model = _load_model(checkpoint["model"], model_config, device)
    best_model = None
    best_path = checkpoint_path.parent / "checkpoint_best_validation.pt"
    if best_path.exists():
        best_state = torch.load(best_path, map_location="cpu", weights_only=True)
        best_model = _load_model(best_state, model_config, device)

    models = {"untrained_baseline": baseline, "final": final_model}
    if best_model is not None:
        models["best_validation"] = best_model

    report = {
        "checkpoint": str(checkpoint_path),
        "best_validation_checkpoint": str(best_path) if best_model is not None else None,
        "seed": seed,
        "device": str(device),
        "training_step": int(checkpoint.get("step", -1)),
        "prompts": {},
        "interpretation_note": (
            "Behavioral inspection only. Printable bytes or short content-like fragments "
            "do not establish language competence or prove that negative-only learning works."
        ),
    }
    for prompt_index, prompt in enumerate(prompts):
        prompt_bytes = prompt.encode("utf-8")
        prompt_result = {}
        for model_name, model in models.items():
            generations = []
            for sample_index in range(samples):
                generator = torch.Generator(device=device)
                generator.manual_seed(9000 + prompt_index * 100 + sample_index)
                raw = sample_bytes(
                    model, prompt_bytes, model_config, device, generator,
                    max_new_bytes, temperature, top_k,
                )
                generations.append(_summary(raw))
            prompt_result[model_name] = generations
        report["prompts"][prompt] = prompt_result
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--prompt", action="append", dest="prompts")
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--max_new_bytes", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--output", default="behavioral_probe.json")
    args = parser.parse_args()
    if args.samples < 1 or args.max_new_bytes < 1 or args.temperature <= 0 or args.top_k < 0:
        raise SystemExit("samples/max_new_bytes must be positive, temperature >0, top_k >=0")
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    prompts = tuple(args.prompts) if args.prompts else DEFAULT_PROMPTS
    report = run_probe(
        Path(args.checkpoint), prompts, args.samples, args.max_new_bytes,
        args.temperature, args.top_k, device,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "checkpoint": report["checkpoint"],
        "models_compared": list(next(iter(report["prompts"].values())).keys()),
        "prompt_count": len(prompts),
        "samples_per_model_prompt": args.samples,
        "output": str(output),
    }, indent=2))


if __name__ == "__main__":
    main()
