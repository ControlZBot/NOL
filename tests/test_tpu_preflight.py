from tools.tpu_preflight import assess_tpu_preflight


def fixtures():
    config = {
        "model": {"max_seq_len": 1024},
        "training": {"grad_accum": 8, "min_source_documents": 30,
                     "require_source_provenance": True, "max_steps": 10000},
    }
    dataset = {
        "status": "passed", "sequence_length": 1024,
        "source_document_count": 30, "source_provenance_reviewed": True,
    }
    profile = {
        "parameters": 99_761_664, "sequence_length": 1024,
        "gradient_accumulation": 8, "config_sha256": "abc",
        "device_type": "xla", "runtime_device_type": "TPU",
        "profile_steps": 5, "all_losses_finite": True,
        "all_gradient_norms_finite": True, "all_steps_had_nonzero_gradient": True,
        "total_accelerator_memory_gib": 16.0,
        "free_accelerator_memory_after_profile_gib": 4.0,
        "mean_optimizer_step_seconds": 2.0, "device": "xla:0",
        "distributed_cores_used": 1,
    }
    return config, dataset, profile


def test_tpu_preflight_only_passes_single_core_profile_with_all_requirements():
    config, dataset, profile = fixtures()
    report = assess_tpu_preflight(config, dataset, profile, "abc")
    assert report["status"] == "GO_SINGLE_CORE_PROFILE_ONLY"
    assert report["passed_checks"] == report["total_checks"]
    assert report["estimated_hours_at_measured_single_core_rate"] == 2 * 10000 / 3600


def test_tpu_preflight_rejects_gpu_runtime_or_low_memory():
    config, dataset, profile = fixtures()
    profile["runtime_device_type"] = "GPU"
    profile["free_accelerator_memory_after_profile_gib"] = 0.1
    report = assess_tpu_preflight(config, dataset, profile, "abc")
    assert report["status"] == "NO_GO"
    assert not report["checks"]["runtime_identifies_tpu"]
    assert not report["checks"]["accelerator_memory_headroom"]


def test_tpu_preflight_rejects_single_core_as_full_training_approval():
    config, dataset, profile = fixtures()
    report = assess_tpu_preflight(config, dataset, profile, "abc")
    assert report["status"] != "GO"
    assert report["distributed_cores_used"] == 1
    assert any("8-core" in item for item in report["limitations"])
