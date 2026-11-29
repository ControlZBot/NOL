from pathlib import Path

import yaml


def test_run33_gpu_profile_is_full_architecture_3000_step_diagnostic():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs" / "run33_contextual_gpu.yaml").read_text())

    assert config["device"] == "cuda"
    assert config["objective"]["name"] == "negative_set_log_odds"
    assert config["objective"]["mass_budget"] == 0.01

    model = config["model"]
    assert model["vocab_size"] == 257
    assert model["output_vocab_size"] == 256
    assert model["dim"] == 768
    assert model["n_layers"] == 14
    assert model["ffn_mult"] == 2
    assert model["max_seq_len"] == 128
    assert model["local_kernels"] == [3, 9, 27]
    assert model["tie_embeddings"] is True
    assert model["checkpoint_layers"] is True
    for component in (
        "use_local_field",
        "use_prefix_memory",
        "use_inhibitory_stream",
        "use_unified_constraint_field",
    ):
        assert model[component] is True

    optimizer = config["optimizer"]
    assert optimizer["lr"] == 3e-5
    assert optimizer["betas"] == [0.9, 0.95]
    assert optimizer["eps"] == 1e-8
    assert optimizer["weight_decay"] == 0.001

    training = config["training"]
    assert training["max_steps"] == 3000
    assert training["batch_size"] == 4
    assert training["eval_every"] == 100
    assert training["save_every"] == 500
    assert training["warmup_steps"] == 100
    assert training["lr_schedule"] == "cosine"
    assert training["min_lr_ratio"] == 0.15
    assert training["grad_clip"] == 1.0


def test_run33_gpu_trainer_emits_recovery_and_diagnostic_artifacts():
    root = Path(__file__).resolve().parents[1]
    source = (root / "training" / "contextual.py").read_text()
    assert 'output / "checkpoint_latest.pt"' in source
    assert 'output / "checkpoint_final.pt"' in source
    assert 'output / "checkpoint_best_validation.pt"' in source
    assert 'output / "metrics.jsonl"' in source
    assert '"peak_cuda_memory_bytes"' in source
    assert '"parameter_count"' in source
    assert '"dataset_sequence_length"' in source
