import json
import numpy as np
from data.contextual_inference import generate_contextual_tasks, write_contextual_dataset


def test_contextual_tasks_hide_rule_descriptors_and_query_answers():
    tasks = generate_contextual_tasks(seed=101, per_rule=6)
    assert len(tasks["train"]) == 144
    assert len(tasks["held_out_test"]) == 72
    for rows in tasks.values():
        for row in rows:
            context = row["context"]
            assert "D0:" in context and "Q:" in context
            assert "steps=" not in context and "N=" not in context
            query_text = context.split("Q:", 1)[1]
            assert ":" not in query_text
            assert len(row["demonstrations"]) == 4
            assert set(row["forbidden_states"]).isdisjoint(row["legal_next_states"])


def test_contextual_dataset_separates_optimizer_and_evaluator_information(tmp_path):
    manifest = write_contextual_dataset(tmp_path, seed=102, per_rule=6)
    assert manifest["version"] == "nol-run33-contextual-inference-v1"
    assert manifest["rule_descriptor_in_input"] is False
    assert manifest["positive_targets_in_optimizer_data"] is False
    assert manifest["cross_split_context_hashes_disjoint"] is True
    train = [json.loads(x) for x in (tmp_path / "contextual_constraints_train.jsonl").read_text().splitlines()]
    evaluator = [json.loads(x) for x in (tmp_path / "contextual_evaluator_train.jsonl").read_text().splitlines()]
    assert len(train) == len(evaluator)
    for record in train:
        assert "rules" not in record and "legal_next_states" not in record
        assert "solution_path" not in record and "forbidden_byte_ids" in record
    assert evaluator[0]["solution_verified"] is True
    tokens = np.load(tmp_path / "contextual_tokens_train.npy")
    ids = np.load(tmp_path / "contextual_negative_ids_train.npy")
    mask = np.load(tmp_path / "contextual_negative_mask_train.npy")
    assert tokens.shape[0] == ids.shape[0] == mask.shape[0]
    assert np.all(mask[:, :-1] == 0) and np.all(mask[:, -1].any(axis=-1))
    assert np.all(tokens[:, 0] == 256)



def test_contextual_generator_requires_enough_examples_for_disjoint_demos():
    import pytest
    with pytest.raises(ValueError, match="at least 5 contexts per rule"):
        generate_contextual_tasks(seed=105, per_rule=4, train_per_rule=8)



def test_contextual_context_lengths_scale_with_demonstration_count():
    expected = {2: 55, 4: 103, 8: 199}  # Includes BOS.
    for demonstrations, sequence_length in expected.items():
        tasks = generate_contextual_tasks(
            seed=106, per_rule=9, train_per_rule=9,
            demonstrations=demonstrations,
        )
        assert len(tasks["train"][0]["demonstrations"]) == demonstrations
        assert len(tasks["train"][0]["context"]) + 1 == sequence_length
