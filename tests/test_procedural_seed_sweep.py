from tools.run_procedural_seed_sweep import build_seed_configs


def test_procedural_seed_sweep_changes_only_seed_and_output_directory(tmp_path):
    base = {
        "seed": 1337,
        "objective": {"name": "negative_set_log_odds", "mass_budget": 0.01},
        "model": {"dim": 768, "n_layers": 14},
        "optimizer": {"lr": 3.0e-5},
        "training": {"max_steps": 6000, "output_dir": "runs/base"},
    }
    jobs = build_seed_configs(base, tmp_path, [1337, 2027, 3037])
    assert [job[0] for job in jobs] == [1337, 2027, 3037]
    assert len({job[1]["training"]["output_dir"] for job in jobs}) == 3
    for seed, config, path in jobs:
        assert config["seed"] == seed
        assert config["objective"] == base["objective"]
        assert config["model"] == base["model"]
        assert config["optimizer"] == base["optimizer"]
        assert config["training"]["max_steps"] == 6000
        assert path.name == "config.yaml"
    assert base["seed"] == 1337
    assert base["training"]["output_dir"] == "runs/base"
