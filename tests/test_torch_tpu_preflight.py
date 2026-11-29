from tools.torch_tpu_preflight import assess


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
        "device_type": "tpu", "profile_steps": 5,
        "all_losses_finite": True, "all_gradient_norms_finite": True,
        "all_steps_had_nonzero_gradient": True, "hbm_per_device_gib": 32.0,
        "mean_optimizer_step_seconds": 1.5, "device": "tpu",
        "device_name": "TPU v6e",
    }
    review = {
        "trace_reference": "xprof-run-001", "reviewed_by": "researcher",
        "reviewed_on": "2026-11-27", "peak_hbm_usage_gib": 20.0,
    }
    return config, dataset, profile, review


def test_torch_tpu_preflight_requires_complete_profile_and_memory_review():
    config, dataset, profile, review = fixtures()
    report = assess(config, dataset, profile, "abc", review)
    assert report["status"] == "GO_SINGLE_DEVICE_TPU_PROFILE_ONLY"
    assert report["passed_checks"] == report["total_checks"]


def test_torch_tpu_preflight_rejects_missing_or_excessive_hbm_review():
    config, dataset, profile, review = fixtures()
    review["peak_hbm_usage_gib"] = 31.0
    report = assess(config, dataset, profile, "abc", review)
    assert report["status"] == "NO_GO"
    assert not report["checks"]["xprof_peak_hbm_within_headroom"]


def test_torch_tpu_preflight_rejects_stale_profile_and_unreviewed_data():
    config, dataset, profile, review = fixtures()
    dataset["source_provenance_reviewed"] = False
    report = assess(config, dataset, profile, "different", review)
    assert report["status"] == "NO_GO"
    assert not report["checks"]["profile_config_matches"]
    assert not report["checks"]["reviewed_source_provenance"]
