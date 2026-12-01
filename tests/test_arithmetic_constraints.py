import json

import numpy as np
import pytest

from data.arithmetic_constraints import generate_tasks, solve, write_dataset


def test_arithmetic_oracle_and_input_validation():
    assert solve("ADD", 17, 5) == "22"
    assert solve("SUB", 17, 5) == "12"
    assert solve("CMP", 5, 17) == "L"
    assert solve("CMP", 17, 5) == "G"
    assert solve("CMP", 17, 17) == "E"
    with pytest.raises(ValueError):
        solve("SUB", 2, 3)
    with pytest.raises(ValueError):
        solve("ADD", 100, 1)
    with pytest.raises(ValueError):
        solve("MUL", 2, 3)


def test_arithmetic_splits_are_disjoint_and_hold_out_unseen_operand_region():
    tasks = generate_tasks(seed=41)
    identities = {
        split: {(row["operation"], row["a"], row["b"]) for row in rows}
        for split, rows in tasks.items()
    }
    for left, right in (
        ("train", "validation"), ("train", "test"),
        ("validation", "test"), ("train", "held_out_test"),
        ("validation", "held_out_test"), ("test", "held_out_test"),
    ):
        assert identities[left].isdisjoint(identities[right])
    assert all(a >= 80 and b >= 80 for _, a, b in identities["held_out_test"])
    assert {row["operation"] for row in tasks["held_out_test"]} == {"ADD", "SUB", "CMP"}


def test_only_negative_complement_enters_training_arrays(tmp_path):
    summary = write_dataset(tmp_path, seed=7)
    assert summary["format"] == "nol_arithmetic_negative_v1"
    for split in ("train", "validation", "test", "held_out_test"):
        tokens = np.load(tmp_path / f"tokens_{split}.npy")
        ids = np.load(tmp_path / f"negative_class_ids_{split}.npy")
        mask = np.load(tmp_path / f"negative_id_mask_{split}.npy")
        records = [
            json.loads(line)
            for line in (tmp_path / f"constraints_{split}.jsonl").read_text().splitlines()
        ]
        evaluator = [
            json.loads(line)
            for line in (tmp_path / f"evaluator_{split}.jsonl").read_text().splitlines()
        ]
        assert tokens.shape[0] == ids.shape[0] == mask.shape[0] == len(records) == len(evaluator)
        assert np.all(tokens[:, 0] == 256)
        assert np.all(mask)
        assert ids.shape[1:] == (1, 255)
        for index, (record, answer) in enumerate(zip(records, evaluator)):
            assert "answer" not in record
            assert answer["task_id"] == record["task_id"]
            expected = solve(record["operation"], record["a"], record["b"])
            assert answer["answer"] == expected
            forbidden = set(int(value) for value in ids[index, 0])
            assert forbidden == set(range(256)) - {ord(expected[0])}
            assert sorted(record["forbidden_next_byte_ids"]) == sorted(forbidden)



def test_padded_arithmetic_dataset_revalidates_oracle_and_emits_language_shape(tmp_path):
    from training.language import PaddedArithmeticDataset, BalancedLogicDataset

    write_dataset(tmp_path, seed=13)
    train = PaddedArithmeticDataset(tmp_path, "train", sequence_bytes=1024)
    validation = PaddedArithmeticDataset(tmp_path, "validation", sequence_bytes=1024)
    held_out = PaddedArithmeticDataset(tmp_path, "held_out_test", sequence_bytes=1024)
    tokens, ids, mask = train[0]
    assert tokens.shape == (1024,)
    assert tokens[0].item() == 256
    assert tokens[-1].item() == ord("=")
    assert ids.shape == (1, 255)
    assert mask.shape == (1, 255)
    assert bool(mask.all())
    balanced = BalancedLogicDataset((train, validation))
    assert len(balanced) == 2 * max(len(train), len(validation))
    assert len(held_out) > 0
