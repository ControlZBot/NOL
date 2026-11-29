import json

from data.procedural_constraints import (
    TransitionRules, generate_tasks, shortest_path_next_states, verify_negative_labels, verify_path, write_dataset,
)


def test_generated_negative_labels_are_rule_proven(tmp_path):
    tasks = generate_tasks(seed=21, per_rule=3)
    assert tasks["train"] and tasks["validation"] and tasks["test"]
    for split_tasks in tasks.values():
        for task in split_tasks:
            expected_legal = shortest_path_next_states(task.rules, task.start, task.goal)
            assert task.legal_next_states == expected_legal
            assert verify_negative_labels(
                task.rules, task.start, task.forbidden_next_states, task.goal
            )
            legal_byte_ids = {ord("A") + state for state in expected_legal}
            assert set(task.forbidden_next_byte_ids) == set(range(256)) - legal_byte_ids
            assert verify_path(task.rules, task.solution_path, task.goal)
            assert len(task.solution_path) >= 2
            assert task.solution_path[1] in expected_legal


def test_seen_rule_splits_and_held_out_rule_combinations_are_separated():
    tasks = generate_tasks(seed=22, per_rule=2)
    signatures = {
        split: {json.dumps(task.rules.__dict__, sort_keys=True) for task in rows}
        for split, rows in tasks.items()
    }
    assert signatures["train"] == signatures["validation"] == signatures["test"]
    assert signatures["train"].isdisjoint(signatures["held_out_test"])
    assert signatures["held_out_test"]


def test_goal_conditioned_labels_forbid_rule_legal_moves_that_do_not_advance():
    rules = TransitionRules(16, (1, 3))
    start, goal = 0, 1
    legal = shortest_path_next_states(rules, start, goal)
    assert legal
    assert 1 in legal
    assert 3 not in legal
    assert rules.allows(start, 3)
    assert verify_negative_labels(rules, start, [3], goal)
    assert not verify_negative_labels(rules, start, [1], goal)


def test_heldout_pairs_recombine_only_step_values_seen_during_training():
    tasks = generate_tasks(seed=24, per_rule=2)
    train_rules = {task.rules for task in tasks["train"]}
    heldout_rules = {task.rules for task in tasks["held_out_test"]}
    train_steps = {step for rule in train_rules for step in rule.step_sizes}
    heldout_steps = {step for rule in heldout_rules for step in rule.step_sizes}
    assert len(train_rules) == 24
    assert len(heldout_rules) == 12
    assert train_rules.isdisjoint(heldout_rules)
    assert train_steps == heldout_steps == set(range(1, 16))
    assert all(rule.require_even_source_for_step is None for rule in train_rules | heldout_rules)


def test_generator_separates_optimizer_negatives_from_evaluator_answers(tmp_path):
    summary = write_dataset(tmp_path, seed=4, per_rule=2)
    assert summary["splits"]["train"]["tasks"] > 0
    training = [json.loads(line) for line in (tmp_path / "constraints_train.jsonl").read_text().splitlines()]
    evaluator = [json.loads(line) for line in (tmp_path / "evaluator_train.jsonl").read_text().splitlines()]
    assert len(training) == len(evaluator)
    assert "solution_path" not in training[0]
    assert "legal_next_states" not in training[0]
    assert "forbidden_next_byte_ids" in training[0]
    assert "solution_path" in evaluator[0]



def test_transition_rules_reject_invalid_alphabets_and_steps():
    import pytest
    with pytest.raises(ValueError, match="state_count"):
        TransitionRules(1, (1,))
    with pytest.raises(ValueError, match="step_sizes"):
        TransitionRules(12, ())
    with pytest.raises(ValueError, match="duplicates"):
        TransitionRules(12, (1, 1))
    with pytest.raises(ValueError, match="one of step_sizes"):
        TransitionRules(12, (1, 3), 2)
    with pytest.raises(ValueError, match="state_count must be an integer"):
        TransitionRules(12.5, (1, 3))
    with pytest.raises(ValueError, match="step_sizes must contain integers"):
        TransitionRules(12, (1.5, 3))


def test_heldout_rules_recombine_seen_rule_grammar_without_new_operators():
    tasks = generate_tasks(seed=23, per_rule=2)
    train_rules = {task.rules for task in tasks["train"]}
    heldout_rules = {task.rules for task in tasks["held_out_test"]}
    assert heldout_rules.isdisjoint(train_rules)
    assert all(rule.require_even_source_for_step is None for rule in train_rules)
    assert all(rule.require_even_source_for_step is None for rule in heldout_rules)
    assert {rule.state_count for rule in heldout_rules} == {16}


def test_training_split_can_expand_without_reusing_evaluation_contexts(tmp_path):
    summary = write_dataset(
        tmp_path, seed=52, per_rule=24, train_per_rule=40
    )
    assert summary["splits"]["train"]["samples"] == 24 * 40
    assert summary["splits"]["validation"]["samples"] == 24 * 24
    assert summary["splits"]["test"]["samples"] == 24 * 24
    assert summary["splits"]["held_out_test"]["samples"] == 12 * 24

    contexts = {}
    for split in ("train", "validation", "test", "held_out_test"):
        records = [
            json.loads(line)
            for line in (tmp_path / f"constraints_{split}.jsonl").read_text().splitlines()
        ]
        contexts[split] = {record["context"] for record in records}
        assert len(contexts[split]) == len(records)

    for left, right in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
        ("train", "held_out_test"),
    ):
        assert contexts[left].isdisjoint(contexts[right])



def test_run32_uses_balanced_rule_diversity_and_disjoint_contexts(tmp_path):
    summary = write_dataset(
        tmp_path, seed=1337, per_rule=32, train_per_rule=48
    )
    assert summary["version"] == "procedural-goal-constraints-v3-rule-generalization"
    assert summary["experiment_profile"] == "run32_balanced_rule_composition_v1"
    assert summary["splits"]["train"]["samples"] == 24 * 48
    assert summary["splits"]["validation"]["samples"] == 24 * 32
    assert summary["splits"]["test"]["samples"] == 24 * 32
    assert summary["splits"]["held_out_test"]["samples"] == 12 * 32
    assert summary["splits"]["train"]["distinct_rule_signatures"] == 24
    assert summary["splits"]["held_out_test"]["distinct_rule_signatures"] == 12
    assert summary["splits"]["train"]["rule_pair_parity_counts"] == {
        "odd_odd": 8, "even_even": 8, "mixed": 8
    }
    assert summary["splits"]["held_out_test"]["rule_pair_parity_counts"] == {
        "odd_odd": 4, "even_even": 4, "mixed": 4
    }

    contexts = {}
    signatures = {}
    for split in ("train", "validation", "test", "held_out_test"):
        records = [
            json.loads(line)
            for line in (tmp_path / f"constraints_{split}.jsonl").read_text().splitlines()
        ]
        contexts[split] = {record["context"] for record in records}
        signatures[split] = {record["rule_sha256"] for record in records}
        assert len(contexts[split]) == len(records)

    assert signatures["train"] == signatures["validation"] == signatures["test"]
    assert len(signatures["train"]) == 24
    assert len(signatures["held_out_test"]) == 12
    assert signatures["train"].isdisjoint(signatures["held_out_test"])
    for left, right in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
        ("train", "held_out_test"),
        ("validation", "held_out_test"),
        ("test", "held_out_test"),
    ):
        assert contexts[left].isdisjoint(contexts[right])

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    train_values = {
        value
        for rule in manifest["splits"]["train"]["rule_signatures"]
        for value in rule["step_sizes"]
    }
    heldout_values = {
        value
        for rule in manifest["splits"]["held_out_test"]["rule_signatures"]
        for value in rule["step_sizes"]
    }
    assert train_values == heldout_values == set(range(1, 16))


def test_run35_state32_dataset_scale_has_disjoint_contexts_and_expected_coverage(tmp_path):
    from data.procedural_constraints import SYMBOLS

    summary = write_dataset(
        tmp_path, seed=1337, per_rule=96, train_per_rule=256, state_count=32
    )
    assert len(SYMBOLS) == 32
    assert summary["version"] == "procedural-goal-constraints-v4-state-space-scaling"
    assert summary["experiment_profile"] == "run35_state32_rule_composition_v1"
    assert summary["state_count"] == 32
    assert summary["splits"]["train"]["samples"] == 24 * 256
    assert summary["splits"]["validation"]["samples"] == 24 * 96
    assert summary["splits"]["test"]["samples"] == 24 * 96
    assert summary["splits"]["held_out_test"]["samples"] == 12 * 96
    assert summary["splits"]["train"]["distinct_rule_signatures"] == 24
    assert summary["splits"]["held_out_test"]["distinct_rule_signatures"] == 12

    contexts = {}
    for split in ("train", "validation", "test", "held_out_test"):
        records = [
            json.loads(line)
            for line in (tmp_path / f"constraints_{split}.jsonl").read_text().splitlines()
        ]
        contexts[split] = {record["context"] for record in records}
        assert len(contexts[split]) == len(records)
        assert all(record["rules"]["state_count"] == 32 for record in records)
        assert all(len(record["context"].encode("utf-8")) == 26 for record in records)

    for left, right in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
        ("train", "held_out_test"),
        ("validation", "held_out_test"),
        ("test", "held_out_test"),
    ):
        assert contexts[left].isdisjoint(contexts[right])
