"""Export per-rule training/evaluation trajectories from a procedural run report."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


SPLIT_KEYS = {
    "train": "train",
    "validation": "validation",
    "in_distribution": "test_in_distribution",
    "held_out": "test_held_out_rules",
}


def extract_curves(report):
    rows = []
    for checkpoint in report.get("training_history", []):
        step = int(checkpoint.get("step", -1))
        for display_split, report_key in SPLIT_KEYS.items():
            split_report = checkpoint.get(report_key)
            if not isinstance(split_report, dict):
                continue
            for signature, values in split_report.get("per_rule", {}).items():
                rows.append({
                    "step": step,
                    "split": display_split,
                    "rule_signature": signature,
                    "rule_descriptor": values.get("rule_descriptor", ""),
                    "samples": int(values.get("samples", 0)),
                    "top1_legal_rate": values.get("top1_legal_rate"),
                    "mean_forbidden_set_mass": values.get("mean_forbidden_set_mass"),
                    "mean_legal_state_mass": values.get("mean_legal_state_mass"),
                    "mean_out_of_alphabet_mass": values.get("mean_out_of_alphabet_mass"),
                })
    return sorted(rows, key=lambda row: (row["split"], row["rule_descriptor"], row["step"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True)
    parser.add_argument("--output_prefix", default="per_rule_curves")
    args = parser.parse_args()
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    rows = extract_curves(report)
    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = prefix.with_suffix(".json")
    csv_path = prefix.with_suffix(".csv")
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    fieldnames = list(rows[0]) if rows else [
        "step", "split", "rule_signature", "rule_descriptor", "samples",
        "top1_legal_rate", "mean_forbidden_set_mass", "mean_legal_state_mass",
        "mean_out_of_alphabet_mass",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({
        "rows": len(rows),
        "json": str(json_path),
        "csv": str(csv_path),
        "splits": sorted({row["split"] for row in rows}),
    }, indent=2))


if __name__ == "__main__":
    main()
