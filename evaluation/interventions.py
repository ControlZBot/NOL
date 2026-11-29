"""Causal inference-time interventions for NOL's subtractive field."""
import json
from pathlib import Path


def inhibitory_intervention_report(model, input_ids):
    """Return per-layer effect of zeroing inhibition at inference time."""
    return model.inspect_inhibitory_interventions(input_ids)


def write_report(rows, output_path):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "diagnostic": "single_layer_inhibition_zero_intervention",
        "interpretation": (
            "Inference-time causal sensitivity only; not a matched retraining ablation, "
            "not evidence of language quality, and not a training/checkpoint-selection signal."
        ),
        "layers": rows,
    }, indent=2) + "\n")
    return path
