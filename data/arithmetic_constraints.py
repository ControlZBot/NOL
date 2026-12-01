"""Deterministic, oracle-verified arithmetic and comparison constraints.

Only the complement of the single permitted first output byte is written to
training arrays. Full answers are kept in a separate evaluator file.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np

OPS = ("ADD", "SUB", "CMP")
SPLITS = ("train", "validation", "test", "held_out_test")


def solve(operation: str, a: int, b: int) -> str:
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, int) or not isinstance(b, int):
        raise ValueError("operands must be integers")
    if not (0 <= a <= 99 and 0 <= b <= 99):
        raise ValueError("operands must be between 0 and 99")
    if operation == "ADD":
        return str(a + b)
    if operation == "SUB":
        if a < b:
            raise ValueError("SUB tasks require a >= b")
        return str(a - b)
    if operation == "CMP":
        return "L" if a < b else ("G" if a > b else "E")
    raise ValueError(f"unsupported operation: {operation}")


def _context(operation: str, a: int, b: int) -> str:
    return f"TYPE=ARITH;OP={operation};A={a:02d};B={b:02d};OUT="


def generate_tasks(seed: int = 1337):
    """Split by operand pair; hold out pairs whose two operands are >= 80."""
    rng = random.Random(seed)
    result = {name: [] for name in SPLITS}
    for operation in OPS:
        candidates = []
        held_out = []
        for a in range(100):
            for b in range(100):
                if operation == "SUB" and a < b:
                    continue
                if operation == "CMP" and a == b:
                    # Equality is still represented by diagonal pairs below.
                    pass
                item = (operation, a, b)
                (held_out if a >= 80 and b >= 80 else candidates).append(item)
        rng.shuffle(candidates)
        n = len(candidates)
        n_train = int(n * 0.8)
        n_validation = int(n * 0.1)
        allocations = {
            "train": candidates[:n_train],
            "validation": candidates[n_train:n_train + n_validation],
            "test": candidates[n_train + n_validation:],
            "held_out_test": held_out,
        }
        for split, rows in allocations.items():
            for operation_name, a, b in rows:
                answer = solve(operation_name, a, b)
                context = _context(operation_name, a, b)
                allowed = ord(answer[0])
                forbidden = [value for value in range(256) if value != allowed]
                task_id = f"{split}-{operation_name}-{a:02d}-{b:02d}"
                result[split].append({
                    "task_id": task_id,
                    "split": split,
                    "operation": operation_name,
                    "a": a,
                    "b": b,
                    "context": context,
                    "forbidden_next_byte_ids": forbidden,
                    "answer": answer,
                })
    for split in SPLITS:
        rng.shuffle(result[split])
        if not result[split]:
            raise RuntimeError(f"arithmetic split is empty: {split}")
    identities = {
        split: {(row["operation"], row["a"], row["b"]) for row in rows}
        for split, rows in result.items()
    }
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1:]:
            if identities[left] & identities[right]:
                raise RuntimeError(f"arithmetic operand leakage between {left} and {right}")
    return result


def write_dataset(output_dir: str | Path, *, seed: int = 1337) -> dict:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    tasks = generate_tasks(seed)
    summary = {
        "format": "nol_arithmetic_negative_v1",
        "seed": seed,
        "input_vocab_size": 257,
        "output_vocab_size": 256,
        "answer_scope": "first output byte only; full answer is evaluator-only",
        "splits": {},
    }
    for split, rows in tasks.items():
        context_bytes = len(rows[0]["context"].encode("ascii"))
        tokens = np.zeros((len(rows), context_bytes + 1), dtype=np.uint16)
        ids = np.zeros((len(rows), 1, 255), dtype=np.uint16)
        mask = np.ones((len(rows), 1, 255), dtype=np.bool_)
        with (root / f"constraints_{split}.jsonl").open("w", encoding="utf-8") as train_file, (root / f"evaluator_{split}.jsonl").open("w", encoding="utf-8") as eval_file:
            for index, row in enumerate(rows):
                encoded = row["context"].encode("ascii")
                if len(encoded) != context_bytes:
                    raise RuntimeError("arithmetic contexts must have fixed byte length")
                tokens[index, 0] = 256
                tokens[index, 1:] = np.frombuffer(encoded, dtype=np.uint8).astype(np.uint16)
                forbidden = row["forbidden_next_byte_ids"]
                ids[index, 0] = np.asarray(forbidden, dtype=np.uint16)
                train_file.write(json.dumps({
                    "task_id": row["task_id"],
                    "split": split,
                    "operation": row["operation"],
                    "a": row["a"],
                    "b": row["b"],
                    "context": row["context"],
                    "forbidden_next_byte_ids": forbidden,
                    "negative_label_rule": "all_byte_ids_except_oracle_verified_first_answer_byte",
                }, sort_keys=True) + "\n")
                eval_file.write(json.dumps({
                    "task_id": row["task_id"],
                    "operation": row["operation"],
                    "a": row["a"],
                    "b": row["b"],
                    "answer": row["answer"],
                    "answer_sha256": hashlib.sha256(row["answer"].encode("ascii")).hexdigest(),
                }, sort_keys=True) + "\n")
        np.save(root / f"tokens_{split}.npy", tokens)
        np.save(root / f"negative_class_ids_{split}.npy", ids)
        np.save(root / f"negative_id_mask_{split}.npy", mask)
        summary["splits"][split] = {
            "samples": len(rows),
            "sequence_length": context_bytes + 1,
            "operations": {op: sum(row["operation"] == op for row in rows) for op in OPS},
        }
    hashes = {}
    for path in sorted(root.iterdir()):
        if path.is_file() and path.name != "manifest.json":
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    summary["prepared_file_sha256"] = hashes
    (root / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    print(json.dumps(write_dataset(args.output_dir, seed=args.seed), indent=2))
