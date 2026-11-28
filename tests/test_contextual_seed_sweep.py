import yaml

from tools.run_contextual_seed_sweep import run_contextual_seed_sweep


def test_contextual_seed_sweep_records_independent_seed_reports(tmp_path):
    config = {
        "seed": 1, "device": "cpu",
        "objective": {"name": "negative_set_log_odds", "mass_budget": 0.01},
        "model": {
            "vocab_size": 257, "output_vocab_size": 256, "dim": 32,
            "n_layers": 1, "ffn_mult": 2, "max_seq_len": 128,
            "local_kernels": [3, 5], "memory_eps": 1e-5, "dropout": 0.0,
            "tie_embeddings": True, "checkpoint_layers": False,
            "use_local_field": True, "use_prefix_memory": True,
            "use_inhibitory_stream": True, "use_unified_constraint_field": True,
        },
        "optimizer": {"lr": 1e-4, "betas": [0.9, 0.95], "weight_decay": 0.0},
        "training": {"batch_size": 4, "max_steps": 1, "eval_every": 1,
                     "grad_clip": 1.0},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    summary = run_contextual_seed_sweep(
        config_path, tmp_path / "sweep", seeds=(11, 22),
        per_rule=6, train_per_rule=6, demonstrations=4,
    )
    assert summary["seeds"] == [11, 22]
    assert len(summary["runs"]) == 2
    assert [row["seed"] for row in summary["runs"]] == [11, 22]
    assert all(row["context_hashes_disjoint"] for row in summary["runs"])
    assert all(row["held_out_rules"]["samples"] == 72 for row in summary["runs"])
    assert "top1_legal_accuracy" in summary["held_out_aggregate"]
    assert summary["held_out_aggregate"]["top1_legal_accuracy"]["minimum"] <= summary["held_out_aggregate"]["top1_legal_accuracy"]["maximum"]
    assert (tmp_path / "sweep" / "seed_sweep_summary.json").is_file()
