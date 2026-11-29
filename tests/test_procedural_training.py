import json
import numpy as np
import pytest
import torch

from data.procedural_constraints import write_dataset
from training.procedural import ProceduralNegativeDataset, evaluate_procedural, train_procedural


def test_procedural_dataset_loads_sparse_multi_negative_batches(tmp_path):
    manifest = write_dataset(tmp_path, seed=18, per_rule=2)
    for split in ("train", "validation", "test", "held_out_test"):
        assert manifest["splits"][split]["samples"] == manifest["splits"][split]["tasks"]
    dataset = ProceduralNegativeDataset(tmp_path, "train")
    tokens, ids, mask = dataset[0]
    assert tokens.ndim == 1
    assert ids.ndim == 2 and ids.shape == mask.shape
    assert ids.shape[0] == tokens.shape[0]
    assert tokens[-1].item() == ord(';')
    assert mask[-1].any() and not mask[:-1].any()
    assert mask.dtype == torch.bool
    assert mask.any()
    assert int(mask.sum()) > 1


def test_procedural_training_entry_runs_optimizer_validation_and_test(tmp_path, monkeypatch):
    write_dataset(tmp_path / "data", seed=19, per_rule=2)
    config_path = tmp_path / "config.yaml"
    config_path.write_text("""seed: 5
objective:
  name: negative_set_log_odds
  mass_budget: 0.01
model:
  vocab_size: 257
  output_vocab_size: 256
  dim: 32
  n_layers: 2
  ffn_mult: 2
  max_seq_len: 27
  local_kernels: [3, 5, 9]
  memory_eps: 1.0e-5
  dropout: 0.0
  tie_embeddings: true
  checkpoint_layers: false
  use_local_field: true
  use_prefix_memory: true
  use_inhibitory_stream: true
optimizer:
  lr: 0.0001
  betas: [0.9, 0.95]
  eps: 1.0e-8
  weight_decay: 0.0
training:
  batch_size: 2
  grad_accum: 1
  warmup_steps: 1
  max_steps: 2
  eval_every: 1
  save_every: 1
  grad_clip: 1.0
  amp: false
  output_dir: """ + str(tmp_path / "run") + """
""")
    report = train_procedural(config_path, tmp_path / "data")
    assert report["status"] == "completed"
    assert report["steps"] == 2
    assert report["training_plan"]["optimizer_steps"] == 2
    assert report["training_plan"]["unique_training_examples"] == 48
    assert report["training_plan"]["effective_batch_size"] == 2
    assert report["training_plan"]["nominal_example_presentations"] == 4
    assert report["training_plan"]["approximate_dataset_passes"] == pytest.approx(4 / 48)
    assert report["test"]["explicit_negative_class_count"] > 0
    assert (tmp_path / "run" / "checkpoint_final.pt").exists()
    test_report = json.loads((tmp_path / "run" / "test_report.json").read_text())
    assert test_report["evaluation_only"] is True
    assert test_report["objective"]["name"] == "negative_set_log_odds"
    assert test_report["checkpoint_selection"]["metric"] == "validation.mean_negative_set_loss"
    assert test_report["checkpoint_selection"]["test_splits_used_for_selection"] is False
    expected_best_validation = min(
        [test_report["starting_metrics"]["validation"]["mean_negative_set_loss"]]
        + [
            row["validation"]["mean_negative_set_loss"]
            for row in test_report["training_history"]
            if "validation" in row
        ]
    )
    assert test_report["checkpoint_selection"]["best_validation_loss"] == pytest.approx(
        expected_best_validation
    )
    assert (tmp_path / "run" / "checkpoint_best_validation.pt").exists()
    assert (tmp_path / "run" / "best_validation.json").exists()
    assert test_report["training_plan"]["optimizer_update_count"] >= 1
    assert test_report["training_plan"]["rule_sampling_is_balanced"] is True
    assert set(test_report["training_plan"]["rule_sample_counts"].values()) == {2}
    assert test_report["training_plan"]["zero_gradient_steps"] >= 0
    assert test_report["training_plan"]["gradient_clipped_steps"] >= 0
    assert set(test_report["metrics"]) == {
        "train", "validation", "test_in_distribution", "test_held_out_rules"
    }
    assert set(test_report["starting_metrics"]) == set(test_report["metrics"])
    assert test_report["training_history"]
    # Held-out-rule measurements are recorded during training for diagnosis only.
    # They are not consumed by the optimizer or checkpoint-selection logic.
    assert "test_held_out_rules" in test_report["training_history"][0]
    first_step = test_report["training_history"][0]
    assert first_step["optimizer_update_applied"] is True
    assert first_step["gradient_norm_pre_clip"] > 0
    assert first_step["gradient_norm_post_clip"] <= 1.0 + 1.0e-5
    assert "gradient_was_clipped" in first_step
    assert 0.0 < first_step["gradient_clip_scale_estimate"] <= 1.0
    assert "zero_gradient_batch" in first_step
    assert first_step["mean_forbidden_mass"] >= 0.0
    assert first_step["max_forbidden_mass"] >= first_step["mean_forbidden_mass"]
    assert 0.0 <= first_step["active_fraction_over_budget"] <= 1.0
    assert set(first_step["gradient_group_norms"]) == {
        "embedding", "local_field", "prefix_memory", "inhibitory_stream",
        "unified_constraint_field", "field_projection", "feed_forward", "normalization"
    }
    assert all(np.isfinite(value) for value in first_step["gradient_group_norms"].values())
    assert "top1_legal_rate" in test_report["metrics"]["test_in_distribution"]
    assert "top1_class_counts" in test_report["metrics"]["test_in_distribution"]
    assert "max_top1_class_fraction" in test_report["metrics"]["test_in_distribution"]
    assert "forbidden_mass_quantiles" in test_report["metrics"]["test_in_distribution"]
    assert "legal_mass_quantiles" in test_report["metrics"]["test_in_distribution"]
    assert "top1_confidence_quantiles" in test_report["metrics"]["test_in_distribution"]
    assert "top1_expected_calibration_error" in test_report["metrics"]["test_in_distribution"]
    assert "top1_brier_score" in test_report["metrics"]["test_in_distribution"]
    assert "confidence_calibration_bins" in test_report["metrics"]["test_in_distribution"]
    assert "macro_mean_per_rule_top1_legal_rate" in test_report["metrics"]["test_in_distribution"]
    assert "minimum_per_rule_top1_legal_rate" in test_report["metrics"]["test_in_distribution"]
    assert "rule_descriptor" in next(iter(test_report["metrics"]["test_in_distribution"]["per_rule"].values()))
    assert "output_entropy_quantiles_nats" in test_report["metrics"]["test_in_distribution"]
    assert "test_in_distribution" in first_step
    assert first_step["test_in_distribution"]["sample_count"] > 0

    # Resume from the first optimizer checkpoint and require exact equality
    # with the uninterrupted two-step run.
    full_state = torch.load(
        tmp_path / "run" / "checkpoint_final.pt", map_location="cpu", weights_only=False
    )["model"]
    resumed = train_procedural(
        config_path, tmp_path / "data", resume=str(tmp_path / "run" / "checkpoint_0.pt")
    )
    resumed_state = torch.load(
        tmp_path / "run" / "checkpoint_final.pt", map_location="cpu", weights_only=False
    )["model"]
    assert resumed["steps"] == 2
    assert all(torch.equal(full_state[name], resumed_state[name]) for name in full_state)
    metric_rows = [
        json.loads(line) for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()
    ]
    assert [row["step"] for row in metric_rows] == [0, 1]


def test_procedural_evaluation_reports_set_mass_not_individual_class_probability(tmp_path):
    write_dataset(tmp_path, seed=20, per_rule=2)
    dataset = ProceduralNegativeDataset(tmp_path, "test")
    model = torch.nn.Identity()
    # Evaluation requires a model producing vocab logits; exercise with a tiny stub.
    class UniformModel(torch.nn.Module):
        def forward(self, tokens):
            return torch.zeros((*tokens.shape, 256), device=tokens.device)
    model = UniformModel()
    model.train()
    metrics = evaluate_procedural(model, dataset, 2, torch.device("cpu"))
    assert model.training is True
    assert metrics["mean_forbidden_set_mass"] > 0.0
    assert 0.0 <= metrics["top1_legal_rate"] <= 1.0
    assert metrics["mean_legal_class_count"] > 0
    assert metrics["mean_negative_set_loss"] > 0.0
    assert len(metrics["per_rule"]) == len(dataset.rule_signatures)
    assert all(item["samples"] == 2 for item in metrics["per_rule"].values())
    assert all("top1_legal_rate" in item for item in metrics["per_rule"].values())
    assert 0.0 <= metrics["top1_confidence_accuracy_gap"] <= 1.0
    assert 0.0 <= metrics["top1_expected_calibration_error"] <= 1.0
    assert 0.0 <= metrics["top1_brier_score"] <= 1.0
    assert 0.0 <= metrics["macro_mean_per_rule_top1_legal_rate"] <= 1.0
    assert list(metrics["forbidden_mass_by_position"]) == [str(dataset.tokens.shape[1] - 1)]
    assert metrics["constraint_position_indices"] == [dataset.tokens.shape[1] - 1]
    assert "only the final context position" in metrics["position_diagnostic_note"].lower()
    assert 0.0 <= metrics["minimum_per_rule_top1_legal_rate"] <= 1.0
    assert all(0.0 <= item["absolute_calibration_error"] <= 1.0 for item in metrics["confidence_calibration_bins"])
    assert metrics["explicit_negative_class_count"] > metrics["negative_positions"]
    assert metrics["mean_out_of_alphabet_mass"] > 0.0
    assert metrics["mean_illegal_in_alphabet_mass"] > 0.0
    # The full forbidden set is exactly the complement of legal transitions.
    assert (
        metrics["mean_forbidden_set_mass"] + metrics["mean_legal_state_mass"]
    ) == pytest.approx(1.0, abs=1e-6)
    # The diagnostic partition separates illegal in-alphabet bytes from
    # bytes outside the finite-state alphabet.
    accounted_mass = (
        metrics["mean_legal_state_mass"]
        + metrics["mean_illegal_in_alphabet_mass"]
        + metrics["mean_out_of_alphabet_mass"]
    )
    assert accounted_mass == pytest.approx(1.0, abs=1e-6)
    assert metrics["mean_forbidden_set_mass"] == pytest.approx(
        metrics["mean_illegal_in_alphabet_mass"] + metrics["mean_out_of_alphabet_mass"],
        abs=1e-6,
    )


def test_sparse_dataset_rejects_misaligned_labels(tmp_path):
    write_dataset(tmp_path, seed=21, per_rule=2)
    tokens = np.load(tmp_path / "tokens_train.npy")
    ids = np.load(tmp_path / "negative_class_ids_train.npy")
    masks = np.load(tmp_path / "negative_id_mask_train.npy")
    np.save(tmp_path / "negative_id_mask_train.npy", masks[:, :-1])
    with pytest.raises(ValueError, match="align"):
        ProceduralNegativeDataset(tmp_path, "train")
    np.save(tmp_path / "negative_id_mask_train.npy", masks)


def test_procedural_dataset_rejects_a_label_that_violates_its_rule(tmp_path):
    write_dataset(tmp_path, seed=22, per_rule=2)
    ids = np.load(tmp_path / "negative_class_ids_train.npy")
    masks = np.load(tmp_path / "negative_id_mask_train.npy")
    # Replace one explicitly forbidden state with a legal transition at the same context.
    metadata = [json.loads(line) for line in (tmp_path / "constraints_train.jsonl").read_text().splitlines()]
    row = 0
    from data.procedural_constraints import TransitionRules
    rules = TransitionRules(**metadata[row]["rules"])
    source = metadata[row]["source_state"]
    from data.procedural_constraints import shortest_path_next_states
    goal = metadata[row]["goal_state"]
    legal = [ord("A") + state for state in shortest_path_next_states(rules, source, goal)]
    ids[row, -1, 0] = legal[0]
    metadata[row]["forbidden_next_byte_ids"] = sorted(
        int(value) for value in ids[row, -1][masks[row, -1]]
    )
    (tmp_path / "constraints_train.jsonl").write_text(
        "\n".join(json.dumps(item, sort_keys=True) for item in metadata) + "\n"
    )
    np.save(tmp_path / "negative_class_ids_train.npy", ids)
    with pytest.raises(ValueError, match="forbidden set is incomplete"):
        ProceduralNegativeDataset(tmp_path, "train")



@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("state_count", 12.5),
        ("step_sizes", [1.5, 3]),
        ("require_even_source_for_step", 1.5),
        ("source_state", 0.5),
    ],
)
def test_procedural_dataset_rejects_fractional_rule_metadata(tmp_path, field, value):
    write_dataset(tmp_path, seed=26, per_rule=2)
    metadata_path = tmp_path / "constraints_train.jsonl"
    metadata = [json.loads(line) for line in metadata_path.read_text().splitlines()]
    if field == "source_state":
        metadata[0][field] = value
    else:
        metadata[0]["rules"][field] = value
    metadata_path.write_text(
        "\n".join(json.dumps(item, sort_keys=True) for item in metadata) + "\n"
    )
    with pytest.raises(ValueError):
        ProceduralNegativeDataset(tmp_path, "train")


def test_procedural_dataset_rejects_out_of_range_source_state(tmp_path):
    write_dataset(tmp_path, seed=23, per_rule=2)
    metadata_path = tmp_path / "constraints_train.jsonl"
    metadata = [json.loads(line) for line in metadata_path.read_text().splitlines()]
    metadata[0]["source_state"] = 99
    metadata_path.write_text(
        "\n".join(json.dumps(item, sort_keys=True) for item in metadata) + "\n"
    )
    with pytest.raises(ValueError, match="source state outside"):
        ProceduralNegativeDataset(tmp_path, "train")



def test_procedural_dataset_rejects_context_rule_mismatch(tmp_path):
    write_dataset(tmp_path, seed=24, per_rule=2)
    metadata_path = tmp_path / "constraints_train.jsonl"
    metadata = [json.loads(line) for line in metadata_path.read_text().splitlines()]
    metadata[0]["source_state"] = (metadata[0]["source_state"] + 1) % 12
    metadata_path.write_text(
        "\n".join(json.dumps(item, sort_keys=True) for item in metadata) + "\n"
    )
    with pytest.raises(ValueError, match="context does not encode"):
        ProceduralNegativeDataset(tmp_path, "train")



def test_procedural_dataset_rejects_incomplete_forbidden_complement(tmp_path):
    write_dataset(tmp_path, seed=25, per_rule=2)
    metadata_path = tmp_path / "constraints_train.jsonl"
    metadata = [json.loads(line) for line in metadata_path.read_text().splitlines()]
    ids_path = tmp_path / "negative_class_ids_train.npy"
    mask_path = tmp_path / "negative_id_mask_train.npy"
    ids = np.load(ids_path)
    mask = np.load(mask_path)
    removed = metadata[0]["forbidden_next_byte_ids"].pop()
    slot = int(np.flatnonzero(mask[0, -1] & (ids[0, -1] == removed))[0])
    mask[0, -1, slot] = False
    np.save(ids_path, ids)
    np.save(mask_path, mask)
    metadata_path.write_text(
        "\n".join(json.dumps(item, sort_keys=True) for item in metadata) + "\n"
    )
    with pytest.raises(ValueError, match="forbidden set is incomplete"):
        ProceduralNegativeDataset(tmp_path, "train")


def test_negative_set_loss_gradient_moves_probability_away_from_forbidden_classes():
    from objectives.set_mass import sparse_negative_set_mass_loss

    logits = torch.zeros((1, 1, 4), requires_grad=True)
    ids = torch.tensor([[[0, 1, 2]]], dtype=torch.long)
    mask = torch.ones_like(ids, dtype=torch.bool)
    before = logits.detach().softmax(-1)[0, 0, :3].sum()
    stats = sparse_negative_set_mass_loss(logits, ids, mask, mass_budget=0.1)
    stats.loss.backward()
    assert torch.all(logits.grad[0, 0, :3] > 0)
    assert logits.grad[0, 0, 3] < 0
    with torch.no_grad():
        updated = logits - 0.5 * logits.grad
    after = updated.softmax(-1)[0, 0, :3].sum()
    assert after < before


def test_seen_rule_splits_have_disjoint_contexts_and_heldout_rules_are_separate(tmp_path):
    write_dataset(tmp_path, seed=31, per_rule=24)
    contexts = {}
    signatures = {}
    for split in ("train", "validation", "test", "held_out_test"):
        records = [
            json.loads(line)
            for line in (tmp_path / f"constraints_{split}.jsonl").read_text().splitlines()
        ]
        contexts[split] = {record["context"] for record in records}
        signatures[split] = {record["rule_sha256"] for record in records}
    assert contexts["train"].isdisjoint(contexts["validation"])
    assert contexts["train"].isdisjoint(contexts["test"])
    assert contexts["validation"].isdisjoint(contexts["test"])
    assert signatures["train"] == signatures["validation"] == signatures["test"]
    assert signatures["train"].isdisjoint(signatures["held_out_test"])


def test_procedural_dataset_rejects_duplicate_contexts_within_a_split(tmp_path):
    write_dataset(tmp_path, seed=41, per_rule=2)
    tokens_path = tmp_path / "tokens_train.npy"
    tokens = np.load(tokens_path)
    tokens[1] = tokens[0]
    np.save(tokens_path, tokens)
    metadata_path = tmp_path / "constraints_train.jsonl"
    metadata = [json.loads(line) for line in metadata_path.read_text().splitlines()]
    metadata[1]["context"] = metadata[0]["context"]
    metadata_path.write_text(
        "\n".join(json.dumps(item, sort_keys=True) for item in metadata) + "\n"
    )
    with pytest.raises(ValueError, match="duplicate procedural context"):
        ProceduralNegativeDataset(tmp_path, "train")


def test_ncfn_negative_only_loss_reaches_every_core_field_path(tmp_path):
    from architecture.model import ModelConfig, NOLFieldNetwork
    from objectives.set_mass import sparse_negative_set_log_odds_loss

    torch.manual_seed(711)
    write_dataset(tmp_path, seed=71, per_rule=2)
    dataset = ProceduralNegativeDataset(tmp_path, "train")
    batch = [dataset[i] for i in range(4)]
    tokens = torch.stack([row[0] for row in batch])
    ids = torch.stack([row[1] for row in batch])
    mask = torch.stack([row[2] for row in batch])
    config = ModelConfig(
        vocab_size=257, output_vocab_size=256, dim=32, n_layers=2,
        ffn_mult=2, max_seq_len=27, local_kernels=(3, 5, 9),
        memory_eps=1e-5, dropout=0.0, tie_embeddings=True,
        checkpoint_layers=False, use_local_field=True,
        use_prefix_memory=True, use_inhibitory_stream=True,
        use_unified_constraint_field=True,
    )
    model = NOLFieldNetwork(config)
    logits = model(tokens)
    loss = sparse_negative_set_log_odds_loss(
        logits, ids, mask, mass_budget=0.01
    ).loss
    assert torch.isfinite(loss) and loss.item() > 0
    loss.backward()

    required = {
        "embedding": model.token_embedding.weight,
        "local_field": model.layers[0].local_field.filters[0].weight,
        "prefix_memory": model.layers[0].memory.write.weight,
        "inhibitory_stream": model.layers[0].inhibitory.proposal.weight,
        "unified_constraint_field": model.layers[0].constraint_field.encode.weight,
        "field_projection": model.layers[0].field_projection.weight,
        "feed_forward": model.layers[0].ff_gate.weight,
        "final_norm": model.final_norm.weight,
    }
    for name, parameter in required.items():
        assert parameter.grad is not None, f"missing gradient for {name}"
        assert torch.isfinite(parameter.grad).all(), f"non-finite gradient for {name}"
        assert parameter.grad.norm().item() > 0, f"zero gradient for {name}"



def test_nonfinite_gradient_detector_identifies_only_bad_parameters():
    from training.procedural import _nonfinite_gradient_parameters

    model = torch.nn.Sequential(
        torch.nn.Linear(2, 2, bias=False),
        torch.nn.Linear(2, 1, bias=False),
    )
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    second_name, second_parameter = list(model.named_parameters())[1]
    second_parameter.grad[0, 0] = float("inf")

    assert _nonfinite_gradient_parameters(model) == [second_name]



def test_cosine_learning_rate_warms_up_then_decays_smoothly():
    from training.procedural import _scheduled_learning_rate

    rates = [
        _scheduled_learning_rate(
            step, max_steps=1800, peak_lr=3e-5,
            warmup_steps=30, schedule="cosine", min_lr_ratio=0.15,
        )
        for step in (0, 14, 29, 30, 100, 900, 1799)
    ]
    assert rates[0] == pytest.approx(3e-5 / 30)
    assert rates[1] < rates[2]
    assert rates[2] == pytest.approx(3e-5)
    assert rates[3] == pytest.approx(3e-5)
    assert rates[4] < rates[3]
    assert rates[5] < rates[4]
    assert rates[6] == pytest.approx(3e-5 * 0.15)


def test_constant_learning_rate_preserves_previous_warmup_behavior():
    from training.procedural import _scheduled_learning_rate

    assert _scheduled_learning_rate(
        0, max_steps=100, peak_lr=1e-4,
        warmup_steps=10, schedule="constant",
    ) == pytest.approx(1e-5)
    assert _scheduled_learning_rate(
        9, max_steps=100, peak_lr=1e-4,
        warmup_steps=10, schedule="constant",
    ) == pytest.approx(1e-4)
    assert _scheduled_learning_rate(
        99, max_steps=100, peak_lr=1e-4,
        warmup_steps=10, schedule="constant",
    ) == pytest.approx(1e-4)


def test_balanced_constraint_curriculum_preserves_rule_balance_and_expands(tmp_path):
    from training.sampler import BalancedConstraintCurriculumSampler

    class Rows:
        def __len__(self):
            return 12

    groups = ["a"] * 4 + ["b"] * 4 + ["c"] * 4
    difficulty = [1, 2, 3, 4] * 3
    generator = torch.Generator().manual_seed(17)
    sampler = BalancedConstraintCurriculumSampler(
        Rows(), difficulty, groups, generator=generator,
        initial_fraction=0.25, progress=0.0,
    )
    first = list(iter(sampler))
    assert len(first) == 3
    assert {groups[index] for index in first} == {"a", "b", "c"}
    assert all(difficulty[index] == 1 for index in first)
    sampler.set_progress(0.5)
    middle = list(iter(sampler))
    assert len(middle) == 9
    state = sampler.state_dict()
    restored = BalancedConstraintCurriculumSampler(
        Rows(), difficulty, groups,
        generator=torch.Generator().manual_seed(17),
        initial_fraction=0.25, progress=0.0,
    )
    restored.load_state_dict(state)
    assert restored.state_dict() == state
    assert {groups[index] for index in middle} == {"a", "b", "c"}
    assert all(sum(groups[index] == group for index in middle) == 3 for group in "abc")

    sampler.set_progress(1.0)
    full = list(iter(sampler))
    assert len(full) == 12
    assert set(full) == set(range(12))


def test_balanced_constraint_curriculum_rejects_unequal_rule_groups():
    from training.sampler import BalancedConstraintCurriculumSampler

    class Rows:
        def __len__(self):
            return 3

    with pytest.raises(ValueError, match="equal examples per group"):
        BalancedConstraintCurriculumSampler(
            Rows(), [1, 2, 3], ["a", "a", "b"]
        )



@pytest.mark.parametrize(
    ("state_count", "expected_version", "expected_profile"),
    [
        (16, "procedural-goal-constraints-v3-rule-generalization", "run32_balanced_rule_composition_v1"),
        (32, "procedural-goal-constraints-v4-state-space-scaling", "run35_state32_rule_composition_v1"),
    ],
)
def test_procedural_manifest_accepts_supported_state_space_profiles(
    tmp_path, state_count, expected_version, expected_profile
):
    from training.procedural import _validate_procedural_manifest

    manifest = write_dataset(
        tmp_path / str(state_count),
        seed=1337,
        per_rule=2,
        train_per_rule=3,
        state_count=state_count,
    )
    assert manifest["version"] == expected_version
    assert manifest["experiment_profile"] == expected_profile
    _validate_procedural_manifest(manifest, {"state_count": state_count})


def test_procedural_manifest_rejects_config_dataset_state_count_mismatch(tmp_path):
    from training.procedural import _validate_procedural_manifest

    manifest = write_dataset(
        tmp_path / "state32",
        seed=1337,
        per_rule=2,
        train_per_rule=3,
        state_count=32,
    )
    with pytest.raises(ValueError, match="version mismatch"):
        _validate_procedural_manifest(manifest, {"state_count": 16})


def test_procedural_manifest_rejects_tampered_rule_state_count(tmp_path):
    from training.procedural import _validate_procedural_manifest

    manifest = write_dataset(
        tmp_path / "state32",
        seed=1337,
        per_rule=2,
        train_per_rule=3,
        state_count=32,
    )
    manifest["splits"]["train"]["rule_signatures"][0]["state_count"] = 16
    with pytest.raises(ValueError, match="rules do not match state_count"):
        _validate_procedural_manifest(manifest, {"state_count": 32})



def test_run35_state32_dataset_loader_uses_extended_symbol_alphabet(tmp_path):
    from data.procedural_constraints import SYMBOLS

    write_dataset(
        tmp_path,
        seed=1337,
        per_rule=2,
        train_per_rule=3,
        state_count=32,
    )
    dataset = ProceduralNegativeDataset(tmp_path, "train")
    assert len(dataset) == 24 * 3
    assert dataset.state_alphabet_ids[0] == tuple(
        ord(symbol) for symbol in SYMBOLS[:32]
    )
    assert all(
        ord(SYMBOLS[state]) in dataset.state_alphabet_ids[index]
        for index, legal_states in enumerate(dataset.legal_class_ids)
        for state in range(32)
        if ord(SYMBOLS[state]) in dataset.state_alphabet_ids[index]
    )
