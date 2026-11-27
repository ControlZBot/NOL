"""Strict go/no-go gate for the unified 103.66M NOL research target."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EXPECTED_TARGET_PARAMETERS = 103_659_376


def configured_parameter_count(config):
    """Count the configured architecture on meta tensors without allocating weights."""
    from architecture.model import ModelConfig, NOLFieldNetwork
    model_config = ModelConfig(**config["model"])
    with torch.device("meta"):
        model = NOLFieldNetwork(model_config)
    return model.parameter_count()


def assess_preflight(config, dataset_audit, profile_report, config_sha256,
                     expected_parameters=EXPECTED_TARGET_PARAMETERS):
    model_cfg = config["model"]
    train_cfg = config["training"]
    checks = {}
    # The target is a fixed research scale, not whatever size the supplied YAML happens to describe.
    checks["configured_target_parameter_count"] = configured_parameter_count(config) == expected_parameters
    checks["profile_target_parameter_count"] = profile_report.get("parameters") == expected_parameters
    checks["target_context_length"] = profile_report.get("sequence_length") == model_cfg.get("max_seq_len")
    checks["gradient_accumulation_match"] = profile_report.get("gradient_accumulation") == train_cfg.get("grad_accum", 1)
    checks["microbatch_size_match"] = profile_report.get("microbatch_size") == train_cfg.get("batch_size", 1)
    checks["effective_batch_match"] = (
        profile_report.get("effective_sequences_per_optimizer_step")
        == int(train_cfg.get("batch_size", 1)) * int(train_cfg.get("grad_accum", 1))
    )
    checks["amp_setting_match"] = profile_report.get("amp_enabled") == bool(train_cfg.get("amp", False))
    checks["objective_match"] = profile_report.get("objective") == config.get("objective", {"name": "log_probability_margin"})
    checks["profile_config_matches"] = profile_report.get("config_sha256") == config_sha256
    checks["training_requires_cuda"] = bool(train_cfg.get("require_cuda", False))
    checks["actual_cuda_profile"] = profile_report.get("device_type") == "cuda"
    checks["at_least_five_profile_steps"] = int(profile_report.get("profile_steps", 0)) >= 5
    checks["profile_warmup_steps"] = int(profile_report.get("warmup_steps", 0)) >= 2
    checks["finite_profile_losses"] = bool(profile_report.get("all_losses_finite"))
    checks["finite_profile_gradients"] = bool(profile_report.get("all_gradient_norms_finite"))
    checks["nonzero_profile_gradients"] = bool(profile_report.get("all_steps_had_nonzero_gradient"))
    total_mem = profile_report.get("total_cuda_memory_gib")
    peak_reserved = profile_report.get("peak_cuda_reserved_gib")
    free_after = profile_report.get("free_cuda_memory_after_profile_gib")
    checks["gpu_memory_headroom"] = (
        isinstance(total_mem, (int, float)) and isinstance(peak_reserved, (int, float))
        and isinstance(free_after, (int, float)) and total_mem > 0
        and peak_reserved <= total_mem * 0.90 and free_after >= total_mem * 0.10
    )
    checks["dataset_sequence_length_matches"] = dataset_audit.get("sequence_length") == model_cfg.get("max_seq_len")
    checks["minimum_source_documents"] = dataset_audit.get("source_document_count", 0) >= train_cfg.get("min_source_documents", 30)
    checks["reviewed_source_provenance"] = (
        bool(train_cfg.get("require_source_provenance", False))
        and bool(dataset_audit.get("source_provenance_reviewed", False))
    )
    checks["first_divergence_negative_policy"] = (
        not bool(train_cfg.get("require_first_divergence_negative_policy", False))
        or dataset_audit.get("negative_position_policy") == "first_divergence"
    )
    checks["dataset_audit_passed"] = dataset_audit.get("status") == "passed"
    planned_steps = int(train_cfg.get("max_steps", 10000))
    return {
        "status": "GO" if all(checks.values()) else "NO_GO",
        "checks": checks,
        "passed_checks": sum(checks.values()),
        "total_checks": len(checks),
        "target_parameters": expected_parameters,
        "profile_device": profile_report.get("device"),
        "profile_steps": profile_report.get("profile_steps"),
        "planned_training_steps": planned_steps,
        "mean_optimizer_step_seconds": profile_report.get("mean_optimizer_step_seconds"),
        "estimated_optimizer_compute_hours": (
            profile_report.get("mean_optimizer_step_seconds") * planned_steps / 3600
            if isinstance(profile_report.get("mean_optimizer_step_seconds"), (int, float)) else None
        ),
        "runtime_estimate_scope": "Optimizer compute only. Excludes validation, checkpoint serialization, data loading, curriculum setup, adaptive-pressure and gradient-geometry overhead, startup, interruptions, and accelerator-session limits.",
        "note": "GO means software, provenance, and target-GPU preflight checks passed. It is not evidence of learned capability. The compute-hours figure is a lower-bound estimate, not an end-to-end wall-clock forecast.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--profile_report", required=True)
    parser.add_argument("--output", default="research_preflight.json")
    args = parser.parse_args()

    from data.audit import audit_dataset
    config_path = Path(args.config)
    config_bytes = config_path.read_bytes()
    config = yaml.safe_load(config_bytes.decode("utf-8"))
    training_cfg = config["training"]
    dataset_audit = audit_dataset(
        args.data_dir,
        min_source_documents=int(training_cfg.get("min_source_documents", 30)),
        require_source_provenance=bool(training_cfg.get("require_source_provenance", False)),
    )
    profile_report = json.loads(Path(args.profile_report).read_text(encoding="utf-8"))
    report = assess_preflight(
        config, dataset_audit, profile_report, hashlib.sha256(config_bytes).hexdigest(),
        expected_parameters=EXPECTED_TARGET_PARAMETERS,
    )
    rendered = json.dumps(report, indent=2)
    Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if report["status"] != "GO":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
