"""Summarize objective-matrix reports without selecting the best seed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics


OBJECTIVES = (
    "negative_set_mass",
    "negative_set_log_odds",
    "log_probability_margin",
)
SEEDS = (1337, 2027, 3037)


def _metric(report, section, split, key):
    value = report.get(section, {}).get(split, {}).get(key)
    if value is None:
        raise ValueError(f"missing report metric: {section}.{split}.{key}")
    return float(value)


def collect_rows(root: Path):
    rows = []
    missing = []
    for objective in OBJECTIVES:
        for seed in SEEDS:
            report_path = root / objective / f"seed_{seed}" / "run" / "test_report.json"
            if not report_path.is_file():
                missing.append(f"{objective}/seed_{seed}")
                continue
            report = json.loads(report_path.read_text(encoding="utf-8"))
            for split, label in (
                ("test_held_out_rules", "held_out"),
                ("test_in_distribution", "in_distribution"),
            ):
                rows.append({
                    "objective": objective,
                    "seed": seed,
                    "split": label,
                    "top1_legal_rate": _metric(report, "best_checkpoint_metrics", split, "top1_legal_rate"),
                    "mean_forbidden_set_mass": _metric(report, "best_checkpoint_metrics", split, "mean_forbidden_set_mass"),
                    "mean_legal_state_mass": _metric(report, "best_checkpoint_metrics", split, "mean_legal_state_mass"),
                    "output_entropy_nats": _metric(report, "best_checkpoint_metrics", split, "output_entropy_nats"),
                    "unique_top1_classes": int(_metric(report, "best_checkpoint_metrics", split, "unique_top1_classes")),
                    "max_top1_class_fraction": _metric(report, "best_checkpoint_metrics", split, "max_top1_class_fraction"),
                    "starting_top1_legal_rate": _metric(report, "starting_metrics", split, "top1_legal_rate"),
                    "starting_forbidden_mass": _metric(report, "starting_metrics", split, "mean_forbidden_set_mass"),
                })
    return rows, missing


def _mean_std(values):
    if not values:
        return None, None
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def summarize(rows, missing):
    summary = {"runs": rows, "missing_runs": missing, "conditions": {}}
    for objective in OBJECTIVES:
        condition = {}
        for split in ("held_out", "in_distribution"):
            selected = [
                row for row in rows
                if row["objective"] == objective and row["split"] == split
            ]
            metrics = {}
            for key in (
                "top1_legal_rate", "mean_forbidden_set_mass",
                "mean_legal_state_mass", "output_entropy_nats",
                "unique_top1_classes", "max_top1_class_fraction",
                "starting_top1_legal_rate", "starting_forbidden_mass",
            ):
                mean, std = _mean_std([float(row[key]) for row in selected])
                metrics[key] = {"mean": mean, "sample_std": std}
            condition[split] = {
                "seed_count": len(selected),
                "metrics": metrics,
            }
        summary["conditions"][objective] = condition
    return summary


def render_markdown(summary):
    lines = [
        "# NOL negative-constraint objective matrix",
        "",
        "Means and sample standard deviations across available seeds. Three seeds are exploratory, not a basis for broad statistical claims.",
        "",
        "| Objective | Held-out top-1 legal | Held-out forbidden mass | ID top-1 legal | ID forbidden mass | Seeds |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for objective in OBJECTIVES:
        condition = summary["conditions"][objective]
        held = condition["held_out"]
        ind = condition["in_distribution"]
        def fmt(split, key):
            metric = split["metrics"][key]
            if metric["mean"] is None:
                return "missing"
            return f"{metric['mean']:.4f} ± {metric['sample_std']:.4f}"
        lines.append(
            f"| {objective} | {fmt(held, 'top1_legal_rate')} | "
            f"{fmt(held, 'mean_forbidden_set_mass')} | "
            f"{fmt(ind, 'top1_legal_rate')} | "
            f"{fmt(ind, 'mean_forbidden_set_mass')} | "
            f"{held['seed_count']} |"
        )
    lines.extend(["", "## Missing runs", ""])
    lines.extend([f"- {item}" for item in summary["missing_runs"]] or ["- None"])
    lines.extend([
        "",
        "Do not compare raw objective losses across conditions. Inspect per-seed results, output diversity, and starting-metric deltas before interpreting the aggregate table.",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="Extracted objective-matrix result directory")
    args = parser.parse_args()
    root = Path(args.root)
    rows, missing = collect_rows(root)
    summary = summarize(rows, missing)
    (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (root / "summary.md").write_text(render_markdown(summary), encoding="utf-8")
    print(render_markdown(summary))


if __name__ == "__main__":
    main()
