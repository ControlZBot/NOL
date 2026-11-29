"""Validate that full-scale component and objective ablations are properly matched."""
from pathlib import Path
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.research_preflight import configured_parameter_count

BASE = yaml.safe_load((ROOT / "configs/nol100.yaml").read_text())
EXPECTED_FLAGS = {
    "nol100_no_local_field.yaml": ("use_local_field", False),
    "nol100_no_prefix_memory.yaml": ("use_prefix_memory", False),
    "nol100_no_inhibitory_stream.yaml": ("use_inhibitory_stream", False),
    "nol100_no_unified_constraint_field.yaml": ("use_unified_constraint_field", False),
}
OBJECTIVE_ABLATIONS = {
    "nol100_unlikelihood.yaml": "unlikelihood",
    "nol100_set_mass.yaml": "negative_set_mass",
}


def _training_contract(config):
    training = dict(config["training"])
    training.pop("output_dir", None)
    return training


def main():
    errors = []
    reports = []
    for filename, (flag, expected) in EXPECTED_FLAGS.items():
        path = ROOT / "configs/ablations" / filename
        candidate = yaml.safe_load(path.read_text())
        if candidate.get("seed") != BASE.get("seed"):
            errors.append(f"{filename}: seed differs from primary run")
        for section in ("objective", "optimizer"):
            if candidate.get(section) != BASE.get(section):
                errors.append(f"{filename}: unmatched {section} settings")
        if _training_contract(candidate) != _training_contract(BASE):
            errors.append(f"{filename}: unmatched training settings")
        for key in BASE["model"]:
            expected_value = expected if key == flag else BASE["model"][key]
            if candidate["model"].get(key) != expected_value:
                errors.append(f"{filename}: model.{key} is not matched")
        reports.append({
            "config": filename,
            "disabled_component": flag,
            "trainable_parameters": configured_parameter_count(candidate),
        })

    # Objective ablations keep architecture, optimizer, seed, and training schedule fixed.
    for filename, expected_objective in OBJECTIVE_ABLATIONS.items():
        candidate = yaml.safe_load((ROOT / "configs" / filename).read_text())
        if candidate.get("seed") != BASE.get("seed"):
            errors.append(f"{filename}: seed differs from primary run")
        if candidate.get("model") != BASE.get("model"):
            errors.append(f"{filename}: architecture differs from primary run")
        if candidate.get("optimizer") != BASE.get("optimizer"):
            errors.append(f"{filename}: optimizer differs from primary run")
        if _training_contract(candidate) != _training_contract(BASE):
            errors.append(f"{filename}: training schedule differs from primary run")
        if candidate.get("objective", {}).get("name") != expected_objective:
            errors.append(f"{filename}: objective is not {expected_objective}")
        reports.append({
            "config": filename,
            "objective": expected_objective,
            "trainable_parameters": configured_parameter_count(candidate),
        })

    if errors:
        raise SystemExit("Experiment matrix validation failed:\n- " + "\n- ".join(errors))
    print("Matched experiment matrix validated:")
    for row in reports:
        if "disabled_component" in row:
            print(
                f"- {row['config']}: disables {row['disabled_component']} "
                f"({row['trainable_parameters']:,} parameters)"
            )
        else:
            print(
                f"- {row['config']}: objective={row['objective']} "
                f"({row['trainable_parameters']:,} parameters)"
            )


if __name__ == "__main__":
    main()
