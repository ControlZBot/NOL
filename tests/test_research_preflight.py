from pathlib import Path

import yaml

from tools.research_preflight import assess_preflight, EXPECTED_TARGET_PARAMETERS


def _fixtures():
    config_path = Path(__file__).resolve().parents[1] / "configs" / "nol100.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    dataset = {
        "status": "passed", "sequence_length": 1024,
        "source_document_count": 30, "source_provenance_reviewed": True,
        "negative_position_policy": "first_divergence",
    }
    profile = {
        "parameters": EXPECTED_TARGET_PARAMETERS,
        "sequence_length": 1024,
        "gradient_accumulation": 8,
        "microbatch_size": 1,
        "effective_sequences_per_optimizer_step": 8,
        "amp_enabled": True,
        "objective": config["objective"],
        "config_sha256": "abc",
        "device_type": "cuda",
        "profile_steps": 5,
        "warmup_steps": 2,
        "all_losses_finite": True,
        "all_gradient_norms_finite": True,
        "all_steps_had_nonzero_gradient": True,
        "total_cuda_memory_gib": 16.0,
        "peak_cuda_reserved_gib": 8.0,
        "free_cuda_memory_after_profile_gib": 4.0,
        "device": "cuda:0",
        "mean_optimizer_step_seconds": 2.0,
    }
    return config, dataset, profile


def test_research_preflight_goes_only_with_matching_target_gpu_profile():
    config, dataset, profile = _fixtures()
    report = assess_preflight(config, dataset, profile, "abc")
    assert report["status"] == "GO"
    assert report["passed_checks"] == report["total_checks"]
    assert report["estimated_optimizer_compute_hours"] == 2.0 * 10000 / 3600
    assert "Optimizer compute only" in report["runtime_estimate_scope"]
    assert "lower-bound" in report["note"]


def test_research_preflight_rejects_cpu_or_stale_profile():
    config, dataset, profile = _fixtures()
    profile["device_type"] = "cpu"
    profile["config_sha256"] = "stale"
    report = assess_preflight(config, dataset, profile, "abc")
    assert report["status"] == "NO_GO"
    assert not report["checks"]["actual_cuda_profile"]
    assert not report["checks"]["profile_config_matches"]

def test_research_preflight_rejects_profile_without_warmup():
    config, dataset, profile = _fixtures()
    profile["warmup_steps"] = 0
    report = assess_preflight(config, dataset, profile, "abc")
    assert report["status"] == "NO_GO"
    assert not report["checks"]["profile_warmup_steps"]


def test_research_preflight_rejects_missing_provenance_and_low_gradient():
    config, dataset, profile = _fixtures()
    dataset["source_provenance_reviewed"] = False
    profile["all_steps_had_nonzero_gradient"] = False
    report = assess_preflight(config, dataset, profile, "abc")
    assert report["status"] == "NO_GO"
    assert not report["checks"]["reviewed_source_provenance"]
    assert not report["checks"]["nonzero_profile_gradients"]



def test_research_preflight_rejects_profile_schedule_or_objective_mismatch():
    config, dataset, profile = _fixtures()
    profile["microbatch_size"] = 2
    report = assess_preflight(config, dataset, profile, "abc")
    assert report["status"] == "NO_GO"
    assert not report["checks"]["microbatch_size_match"]

    config, dataset, profile = _fixtures()
    profile["amp_enabled"] = False
    report = assess_preflight(config, dataset, profile, "abc")
    assert report["status"] == "NO_GO"
    assert not report["checks"]["amp_setting_match"]

    config, dataset, profile = _fixtures()
    profile["objective"] = {"name": "unlikelihood"}
    report = assess_preflight(config, dataset, profile, "abc")
    assert report["status"] == "NO_GO"
    assert not report["checks"]["objective_match"]


def test_parameter_counter_matches_config_without_materializing_weights():
    from tools.research_preflight import configured_parameter_count
    config = {"model": {
        "vocab_size": 257, "output_vocab_size": 256, "dim": 32,
        "n_layers": 1, "ffn_mult": 2, "max_seq_len": 32,
        "local_kernels": [3, 5, 9], "tie_embeddings": True,
    }}
    count = configured_parameter_count(config)
    assert isinstance(count, int) and count > 0


def test_research_preflight_rejects_small_config_even_if_profile_claims_target_count():
    config, dataset, profile = _fixtures()
    config["model"].update({"vocab_size": 257, "output_vocab_size": 256, "dim": 32,
                            "n_layers": 1, "ffn_mult": 2, "local_kernels": [3, 5, 9],
                            "tie_embeddings": True})
    # Spoofing the report's parameter field must not bypass the fixed target gate.
    profile["parameters"] = EXPECTED_TARGET_PARAMETERS
    report = assess_preflight(config, dataset, profile, "abc")
    assert report["status"] == "NO_GO"
    assert not report["checks"]["configured_target_parameter_count"]


def test_research_preflight_rejects_all_changed_policy_when_first_divergence_is_required():
    config, dataset, profile = _fixtures()
    config["training"]["require_first_divergence_negative_policy"] = True
    dataset["negative_position_policy"] = "all_changed"
    report = assess_preflight(config, dataset, profile, "abc")
    assert report["status"] == "NO_GO"
    assert not report["checks"]["first_divergence_negative_policy"]



def test_research_preflight_honors_explicit_parameter_target(monkeypatch):
    import tools.research_preflight as preflight
    config, dataset, profile = _fixtures()
    monkeypatch.setattr(preflight, "configured_parameter_count", lambda _: 123)
    profile["parameters"] = 123
    report = preflight.assess_preflight(
        config, dataset, profile, "abc", expected_parameters=123
    )
    assert report["status"] == "GO"
    assert report["target_parameters"] == 123
