"""Validate that full-scale component ablations are properly matched."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE = yaml.safe_load((ROOT / "configs/nol100.yaml").read_text())
EXPECTED_FLAGS = {
    "nol100_no_local_field.yaml": ("use_local_field", False),
    "nol100_no_prefix_memory.yaml": ("use_prefix_memory", False),
    "nol100_no_inhibitory_stream.yaml": ("use_inhibitory_stream", False),
}


def main():
    errors = []
    reports = []
    for filename, (flag, expected) in EXPECTED_FLAGS.items():
        path = ROOT / "configs/ablations" / filename
        candidate = yaml.safe_load(path.read_text())
        for section in ("objective", "optimizer", "training"):
            a, b = dict(BASE[section]), dict(candidate[section])
            if section == "training":
                a.pop("output_dir", None); b.pop("output_dir", None)
            if a != b:
                errors.append(f"{filename}: unmatched {section} settings")
        for key in BASE["model"]:
            expected_value = expected if key == flag else BASE["model"][key]
            if candidate["model"].get(key) != expected_value:
                errors.append(f"{filename}: model.{key} is not matched")
        reports.append({"config": filename, "disabled_component": flag,
                        "parameters": candidate["model"]["dim"]})
    # The objective comparison changes only the objective, not architecture or optimizer.
    objective_path = ROOT / "configs/nol100_unlikelihood.yaml"
    objective = yaml.safe_load(objective_path.read_text())
    if objective["model"] != BASE["model"] or objective["optimizer"] != BASE["optimizer"]:
        errors.append("nol100_unlikelihood.yaml: architecture or optimizer differs from primary run")
    if objective["objective"].get("name") != "unlikelihood":
        errors.append("nol100_unlikelihood.yaml: objective is not unlikelihood")
    if errors:
        raise SystemExit("Experiment matrix validation failed:\n- " + "\n- ".join(errors))
    print("Matched experiment matrix validated:")
    for row in reports:
        print(f"- {row['config']}: disables {row['disabled_component']}")
    print("- nol100_unlikelihood.yaml: objective-only ablation")


if __name__ == "__main__":
    main()
