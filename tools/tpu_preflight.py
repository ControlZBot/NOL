"""Strict data + target-shape + single-device TPU profile gate."""
import argparse
import hashlib
import json
from pathlib import Path

import yaml

from tools.research_preflight import configured_parameter_count
from data.audit import audit_dataset


def assess_tpu_preflight(config, dataset_audit, profile, config_sha256,
                         expected_parameters=99_761_664):
    train = config["training"]
    model = config["model"]
    total = profile.get("total_accelerator_memory_gib")
    free = profile.get("free_accelerator_memory_after_profile_gib")
    checks = {
        "target_parameter_count": profile.get("parameters") == expected_parameters,
        "target_context_length": profile.get("sequence_length") == model.get("max_seq_len"),
        "gradient_accumulation_match": profile.get("gradient_accumulation") == train.get("grad_accum", 1),
        "profile_config_matches": profile.get("config_sha256") == config_sha256,
        "actual_xla_device": profile.get("device_type") == "xla",
        "runtime_identifies_tpu": str(profile.get("runtime_device_type", "")).upper() == "TPU",
        "at_least_five_measured_steps": int(profile.get("profile_steps", 0)) >= 5,
        "finite_losses": bool(profile.get("all_losses_finite")),
        "finite_gradients": bool(profile.get("all_gradient_norms_finite")),
        "nonzero_gradients": bool(profile.get("all_steps_had_nonzero_gradient")),
        "accelerator_memory_headroom": (
            isinstance(total, (int, float)) and isinstance(free, (int, float))
            and total > 0 and free >= total * 0.10
        ),
        "dataset_audit_passed": dataset_audit.get("status") == "passed",
        "dataset_sequence_length_matches": dataset_audit.get("sequence_length") == model.get("max_seq_len"),
        "minimum_source_documents": dataset_audit.get("source_document_count", 0) >= train.get("min_source_documents", 30),
        "reviewed_source_provenance": bool(train.get("require_source_provenance", False))
            and bool(dataset_audit.get("source_provenance_reviewed", False)),
    }
    steps = int(train.get("max_steps", 10000))
    step_seconds = profile.get("mean_optimizer_step_seconds")
    return {
        "status": "GO_SINGLE_CORE_PROFILE_ONLY" if all(checks.values()) else "NO_GO",
        "checks": checks,
        "passed_checks": sum(checks.values()),
        "total_checks": len(checks),
        "target_parameters": expected_parameters,
        "device": profile.get("device"),
        "runtime_device_type": profile.get("runtime_device_type"),
        "distributed_cores_used": profile.get("distributed_cores_used"),
        "estimated_hours_at_measured_single_core_rate": (
            step_seconds * steps / 3600 if isinstance(step_seconds, (int, float)) else None
        ),
        "limitations": [
            "Single XLA device only; an 8-core TPU v3-8 distributed profile is still required.",
            "The main trainer has not yet been ported and validated for XLA checkpoint/recovery semantics.",
            "A GO here does not authorize v1.0 or a full research run.",
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--profile_report", required=True)
    parser.add_argument("--output", default="tpu_preflight.json")
    args = parser.parse_args()
    config_path = Path(args.config)
    raw = config_path.read_bytes()
    config = yaml.safe_load(raw.decode("utf-8"))
    training = config["training"]
    dataset = audit_dataset(
        args.data_dir,
        min_source_documents=int(training.get("min_source_documents", 30)),
        require_source_provenance=bool(training.get("require_source_provenance", False)),
    )
    profile = json.loads(Path(args.profile_report).read_text(encoding="utf-8"))
    report = assess_tpu_preflight(
        config, dataset, profile, hashlib.sha256(raw).hexdigest(),
        expected_parameters=configured_parameter_count(config),
    )
    rendered = json.dumps(report, indent=2)
    Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if report["status"] == "NO_GO":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
