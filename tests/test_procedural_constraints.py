import json

from data.procedural_constraints import (
    TransitionRules, generate_tasks, verify_negative_labels, verify_path, write_dataset,
)


def test_generated_negative_labels_are_rule_proven(tmp_path):
    tasks = generate_tasks(seed=21, per_rule=3)
    assert tasks["train"] and tasks["validation"] and tasks["test"]
    for split_tasks in tasks.values():
        for task in split_tasks:
            assert verify_negative_labels(task.rules, task.start, task.forbidden_next_states)
            assert all(not task.rules.allows(task.start, byte - ord("A")) for byte in task.forbidden_next_byte_ids)
            legal_byte_ids = {
                ord("A") + state for state in range(task.rules.state_count)
                if task.rules.allows(task.start, state)
            }
            assert set(task.forbidden_next_byte_ids) == set(range(256)) - legal_byte_ids
            assert verify_path(task.rules, task.solution_path, task.goal)


def test_seen_rule_splits_and_held_out_rule_combinations_are_separated():
    tasks = generate_tasks(seed=22, per_rule=2)
    signatures = {
        split: {json.dumps(task.rules.__dict__, sort_keys=True) for task in rows}
        for split, rows in tasks.items()
    }
    assert signatures["train"] == signatures["validation"] == signatures["test"]
    assert signatures["train"].isdisjoint(signatures["held_out_test"])
    assert signatures["held_out_test"]


def test_heldout_pairs_recombine_only_step_values_seen_during_training():
    tasks = generate_tasks(seed=24, per_rule=2)
    train_rules = {task.rules for task in tasks["train"]}
    heldout_rules = {task.rules for task in tasks["held_out_test"]}
    train_steps = {step for rule in train_rules for step in rule.step_sizes}
    heldout_steps = {step for rule in heldout_rules for step in rule.step_sizes}
    assert len(train_rules) == 6
    assert len(heldout_rules) == 6
    assert train_rules.isdisjoint(heldout_rules)
    assert train_steps == heldout_steps == {1, 2, 3, 4, 5, 6}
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
