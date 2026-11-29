"""Strict data + target-shape + TorchTPU profile + XProf memory-review gate."""
import argparse
import hashlib
import json
from pathlib import Path

import yaml

from data.audit import audit_dataset
from tools.research_preflight import configured_parameter_count


def assess(config, dataset_audit, profile, config_sha256, xprof_review,
           expected_parameters=99_761_664):
    training = config["training"]
    model = config["model"]
    total_hbm = profile.get("hbm_per_device_gib")
    peak_hbm = xprof_review.get("peak_hbm_usage_gib")
    reviewer_fields = all(str(xprof_review.get(key, "")).strip()
                          for key in ("trace_reference", "reviewed_by", "reviewed_on"))
    checks = {
        "target_parameter_count": profile.get("parameters") == expected_parameters,
        "target_context_length": profile.get("sequence_length") == model.get("max_seq_len"),
        "gradient_accumulation_match": profile.get("gradient_accumulation") == training.get("grad_accum", 1),
        "profile_config_matches": profile.get("config_sha256") == config_sha256,
        "actual_torch_tpu_device": profile.get("device_type") == "tpu",
        "at_least_five_measured_steps": int(profile.get("profile_steps", 0)) >= 5,
        "finite_losses": bool(profile.get("all_losses_finite")),
        "finite_gradients": bool(profile.get("all_gradient_norms_finite")),
        "nonzero_gradients": bool(profile.get("all_steps_had_nonzero_gradient")),
        "xprof_memory_review_present": reviewer_fields,
        "xprof_peak_hbm_within_headroom": (
            isinstance(total_hbm, (int, float)) and isinstance(peak_hbm, (int, float))
            and total_hbm > 0 and peak_hbm > 0 and peak_hbm <= total_hbm * 0.90
        ),
        "dataset_audit_passed": dataset_audit.get("status") == "passed",
        "dataset_sequence_length_matches": dataset_audit.get("sequence_length") == model.get("max_seq_len"),
        "minimum_source_documents": dataset_audit.get("source_document_count", 0) >= training.get("min_source_documents", 30),
        "reviewed_source_provenance": bool(training.get("require_source_provenance", False))
            and bool(dataset_audit.get("source_provenance_reviewed", False)),
    }
    steps = int(training.get("max_steps", 10000))
    step_seconds = profile.get("mean_optimizer_step_seconds")
    return {
        "status": "GO_SINGLE_DEVICE_TPU_PROFILE_ONLY" if all(checks.values()) else "NO_GO",
        "checks": checks,
        "passed_checks": sum(checks.values()),
        "total_checks": len(checks),
        "target_parameters": expected_parameters,
        "device": profile.get("device"),
        "device_name": profile.get("device_name"),
        "estimated_hours_at_single_device_rate": (
            step_seconds * steps / 3600 if isinstance(step_seconds, (int, float)) else None
        ),
        "limitations": [
            "Single device only; distributed multi-device training remains unverified.",
            "Main trainer integration, optimizer state, RNG restore, and checkpoint recovery remain unverified.",
            "A GO here does not authorize v1.0 or a full research run.",
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--profile_report", required=True)
    parser.add_argument("--xprof_review", required=True,
                        help="Human-reviewed JSON containing trace_reference, reviewed_by, reviewed_on, peak_hbm_usage_gib")
    parser.add_argument("--output", default="torch_tpu_preflight.json")
    args = parser.parse_args()
    config_path = Path(args.config)
    config_bytes = config_path.read_bytes()
    config = yaml.safe_load(config_bytes.decode("utf-8"))
    training = config["training"]
    dataset = audit_dataset(
        args.data_dir,
        min_source_documents=int(training.get("min_source_documents", 30)),
        require_source_provenance=bool(training.get("require_source_provenance", False)),
    )
    profile = json.loads(Path(args.profile_report).read_text(encoding="utf-8"))
    xprof_review = json.loads(Path(args.xprof_review).read_text(encoding="utf-8"))
    report = assess(
        config, dataset, profile, hashlib.sha256(config_bytes).hexdigest(), xprof_review,
        expected_parameters=configured_parameter_count(config),
    )
    rendered = json.dumps(report, indent=2)
    Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if report["status"] == "NO_GO":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
