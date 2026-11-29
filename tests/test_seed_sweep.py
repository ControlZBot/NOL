from tools.run_seed_sweep import build_seed_configs


def test_seed_sweep_keeps_experiment_fixed_and_outputs_separate(tmp_path):
    base = {
        "seed": 1337,
        "model": {"dim": 768, "n_layers": 14},
        "objective": {"name": "log_probability_margin"},
        "training": {"max_steps": 100, "output_dir": "runs/base"},
    }
    jobs = build_seed_configs(base, tmp_path, [11, 22, 33])
    assert [job[0] for job in jobs] == [11, 22, 33]
    assert len({job[1]["training"]["output_dir"] for job in jobs}) == 3
    for seed, config, path in jobs:
        assert config["seed"] == seed
        assert config["model"] == base["model"]
        assert config["objective"] == base["objective"]
        assert config["training"]["max_steps"] == 100
        assert path.name == "config.yaml"
    assert base["seed"] == 1337
    assert base["training"]["output_dir"] == "runs/base"
