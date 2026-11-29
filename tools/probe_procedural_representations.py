"""Offline linear probes for rule information in a trained procedural NOL model.

The probe is a separate evaluation model. It does not update NOL parameters and
is never part of the NOL objective. Since Run #32 exposes symbolic rule fields
in its input, successful decoding is evidence of information availability in
representations, not proof that the network inferred hidden rules.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from architecture.model import ModelConfig, NOLFieldNetwork
from training.procedural import ProceduralNegativeDataset


def _targets(dataset: ProceduralNegativeDataset):
    forbidden = np.zeros((len(dataset), 256), dtype=np.float32)
    steps = np.zeros((len(dataset), 15), dtype=np.float32)
    for index in range(len(dataset)):
        ids = np.asarray(dataset.ids[index, -1])
        mask = np.asarray(dataset.mask[index, -1], dtype=bool)
        forbidden[index, ids[mask].astype(np.int64)] = 1.0
        for value in dataset.rule_step_values_by_sample[index]:
            steps[index, int(value) - 1] = 1.0
    return {"forbidden_bytes": forbidden, "primitive_steps": steps}


def _extract_features(model, dataset, batch_size: int, device):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    captured = None
    with torch.inference_mode():
        for tokens, _ids, _mask in loader:
            trace = model.forward_activation_trace(tokens.to(device))
            # [layers + embedding, batch, time, dim] -> final-position states.
            values = trace[:, :, -1, :].float().cpu()
            if captured is None:
                captured = [[] for _ in range(values.shape[0])]
            for layer in range(values.shape[0]):
                captured[layer].append(values[layer])
    if captured is None:
        raise ValueError("cannot probe an empty procedural split")
    return [torch.cat(parts, dim=0).numpy().astype(np.float64) for parts in captured]


def _ridge_fit_predict(train_x, train_y, test_x, alpha: float):
    mean = train_x.mean(axis=0, keepdims=True)
    scale = train_x.std(axis=0, keepdims=True)
    scale = np.maximum(scale, 1.0e-6)
    train_z = (train_x - mean) / scale
    test_z = (test_x - mean) / scale
    train_design = np.concatenate(
        [train_z, np.ones((train_z.shape[0], 1), dtype=np.float64)], axis=1
    )
    test_design = np.concatenate(
        [test_z, np.ones((test_z.shape[0], 1), dtype=np.float64)], axis=1
    )
    gram = train_design.T @ train_design
    regularizer = np.eye(gram.shape[0], dtype=np.float64) * alpha
    regularizer[-1, -1] = 0.0  # Do not regularize the intercept.
    weights = np.linalg.solve(gram + regularizer, train_design.T @ train_y)
    return test_design @ weights


def _binary_metrics(scores, targets):
    prediction = scores >= 0.5
    truth = targets.astype(bool)
    tp = np.logical_and(prediction, truth).sum(axis=0).astype(np.float64)
    fp = np.logical_and(prediction, ~truth).sum(axis=0).astype(np.float64)
    fn = np.logical_and(~prediction, truth).sum(axis=0).astype(np.float64)
    precision = tp / np.maximum(tp + fp, 1.0)
    recall = tp / np.maximum(tp + fn, 1.0)
    f1 = 2.0 * precision * recall / np.maximum(precision + recall, 1.0e-12)
    micro_tp, micro_fp, micro_fn = tp.sum(), fp.sum(), fn.sum()
    micro_precision = micro_tp / max(micro_tp + micro_fp, 1.0)
    micro_recall = micro_tp / max(micro_tp + micro_fn, 1.0)
    micro_f1 = (
        2.0 * micro_precision * micro_recall /
        max(micro_precision + micro_recall, 1.0e-12)
    )
    return {
        "threshold": 0.5,
        "micro_precision": float(micro_precision),
        "micro_recall": float(micro_recall),
        "micro_f1": float(micro_f1),
        "macro_f1_over_labels": float(f1.mean()),
        "exact_set_match": float(np.all(prediction == truth, axis=1).mean()),
        "hamming_accuracy": float((prediction == truth).mean()),
        "positive_label_fraction": float(truth.mean()),
    }


def run_probe(checkpoint, config_path, data_dir, *, batch_size=16, alpha=1.0):
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    model = NOLFieldNetwork(ModelConfig(**config["model"]))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    datasets = {
        split: ProceduralNegativeDataset(data_dir, split)
        for split in ("train", "validation", "test", "held_out_test")
    }
    features = {
        split: _extract_features(model, dataset, batch_size, device)
        for split, dataset in datasets.items()
    }
    targets = {split: _targets(dataset) for split, dataset in datasets.items()}

    result = {
        "evaluation_only": True,
        "updates_to_nol_parameters": 0,
        "probe": "closed_form_ridge_linear_readout",
        "ridge_alpha": float(alpha),
        "trained_on": "train split only",
        "input_rule_descriptors_are_explicit": True,
        "interpretation_limit": (
            "A successful probe shows that rule/constraint information is decodable "
            "from hidden states. Run #32 places symbolic rule descriptors directly in "
            "the input, so this is not evidence of inference from demonstrations."
        ),
        "layers": {},
        "direct_symbolic_baseline": {
            "primitive_step_membership_accuracy": 1.0,
            "note": "The input metadata explicitly contains both rule step values."
        },
    }
    layer_count = len(features["train"])
    for layer_index in range(layer_count):
        train_x = features["train"][layer_index]
        layer_report = {}
        for target_name in ("primitive_steps", "forbidden_bytes"):
            train_y = targets["train"][target_name]
            layer_report[target_name] = {}
            for split in ("validation", "test", "held_out_test"):
                scores = _ridge_fit_predict(
                    train_x, train_y, features[split][layer_index], alpha
                )
                layer_report[target_name][split] = _binary_metrics(
                    scores, targets[split][target_name]
                )
        result["layers"][str(layer_index)] = layer_report
    result["layer_convention"] = (
        "0=token embedding; 1..N=successive NCFN layer outputs; N is final-normalized."
    )
    result["model_device"] = str(device)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--output", default="representation_probe.json")
    args = parser.parse_args()
    if args.batch_size < 1 or args.alpha <= 0.0:
        raise SystemExit("batch_size and alpha must be positive")
    result = run_probe(
        args.checkpoint, args.config, args.data_dir,
        batch_size=args.batch_size, alpha=args.alpha,
    )
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": args.output,
        "layers": len(result["layers"]),
        "device": result["model_device"],
        "note": result["interpretation_limit"],
    }, indent=2))


if __name__ == "__main__":
    main()
