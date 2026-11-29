"""Procedural, rule-verifiable transition constraints for NOL research."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

SYMBOLS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef"


@dataclass(frozen=True)
class TransitionRules:
    state_count: int
    step_sizes: tuple[int, ...]
    require_even_source_for_step: int | None = None

    def __post_init__(self):
        state_count = int(self.state_count)
        if isinstance(self.state_count, bool) or state_count != self.state_count:
            raise ValueError("state_count must be an integer")
        if not 2 <= state_count <= len(SYMBOLS):
            raise ValueError(f"state_count must be between 2 and {len(SYMBOLS)}")
        raw_steps = tuple(self.step_sizes)
        normalized_steps = tuple(int(value) for value in raw_steps)
        if any(isinstance(value, bool) or normalized != value
               for value, normalized in zip(raw_steps, normalized_steps)):
            raise ValueError("step_sizes must contain integers")
        if not normalized_steps or len(normalized_steps) > 2 or any(
            value < 1 or value >= state_count for value in normalized_steps
        ):
            raise ValueError("step_sizes must contain one or two values inside the state range")
        if len(set(normalized_steps)) != len(normalized_steps):
            raise ValueError("step_sizes must not contain duplicates")
        object.__setattr__(self, "state_count", state_count)
        object.__setattr__(self, "step_sizes", normalized_steps)
        if self.require_even_source_for_step is not None:
            required = int(self.require_even_source_for_step)
            if isinstance(self.require_even_source_for_step, bool) or required != self.require_even_source_for_step:
                raise ValueError("require_even_source_for_step must be an integer")
            if required not in normalized_steps:
                raise ValueError("require_even_source_for_step must be one of step_sizes")
            object.__setattr__(self, "require_even_source_for_step", required)

    def allows(self, source: int, target: int) -> bool:
        if not (0 <= source < self.state_count and 0 <= target < self.state_count):
            return False
        delta = (target - source) % self.state_count
        if delta not in self.step_sizes:
            return False
        if self.require_even_source_for_step == delta and source % 2:
            return False
        return source != target


@dataclass(frozen=True)
class ConstraintTask:
    task_id: str
    split: str
    rules: TransitionRules
    start: int
    goal: int
    context: str
    forbidden_next_states: tuple[int, ...]
    forbidden_next_byte_ids: tuple[int, ...]
    legal_next_states: tuple[int, ...]
    solution_path: tuple[int, ...]


def _shortest_path(rules: TransitionRules, start: int, goal: int) -> tuple[int, ...] | None:
    queue = [(start, (start,))]
    seen = {start}
    while queue:
        node, path = queue.pop(0)
        if node == goal:
            return path
        for nxt in range(rules.state_count):
            if rules.allows(node, nxt) and nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, path + (nxt,)))
    return None


def verify_path(rules: TransitionRules, path: Iterable[int], goal: int) -> bool:
    values = tuple(int(x) for x in path)
    return bool(values) and values[-1] == goal and all(
        rules.allows(a, b) for a, b in zip(values, values[1:])
    )


def shortest_path_next_states(
    rules: TransitionRules, source: int, goal: int
) -> tuple[int, ...]:
    """Return every legal successor that preserves a shortest route to goal.

    Distances are computed by traversing the directed transition graph backward.
    This makes the goal part of the constraint: a rule-legal move that increases
    the remaining shortest-path distance is forbidden for this task.
    """
    if not (0 <= source < rules.state_count and 0 <= goal < rules.state_count):
        return ()
    distance_to_goal = {goal: 0}
    queue = [goal]
    while queue:
        target = queue.pop(0)
        next_distance = distance_to_goal[target] + 1
        for predecessor in range(rules.state_count):
            if predecessor not in distance_to_goal and rules.allows(predecessor, target):
                distance_to_goal[predecessor] = next_distance
                queue.append(predecessor)
    if source not in distance_to_goal or source == goal:
        return ()
    remaining = distance_to_goal[source]
    return tuple(
        candidate for candidate in range(rules.state_count)
        if rules.allows(source, candidate)
        and distance_to_goal.get(candidate) == remaining - 1
    )


def verify_negative_labels(
    rules: TransitionRules,
    source: int,
    forbidden_states: Iterable[int],
    goal: int | None = None,
) -> bool:
    """Check that every marked state violates the task's next-step constraint."""
    if goal is None:
        allowed = {
            candidate for candidate in range(rules.state_count)
            if rules.allows(source, candidate)
        }
    else:
        allowed = set(shortest_path_next_states(rules, source, goal))
    return all(int(candidate) not in allowed for candidate in forbidden_states)


def _rule_splits(state_count: int = 16) -> dict[str, list[TransitionRules]]:
    """Return a balanced compositional split for Run #32.

    The same 15 primitive step values (1..15) occur in both train and held-out
    partitions. The split holds out pairs, not primitive values or operators.
    Each partition is balanced across odd/odd, even/even, and mixed-parity pairs.

    With 16 states, every seen pair has at least 112 reachable ordered
    start/goal contexts. With 32 states, even/even pairs have at least 480.
    Run #32 uses 48/32/32 contexts per seen pair; Run #35 uses 256/96/96.
    """
    seen_pairs = [
        # Odd / odd: 8 pairs.
        (1, 3), (3, 5), (5, 7), (7, 9),
        (9, 11), (11, 13), (1, 15), (5, 15),
        # Even / even: 8 pairs. Each has gcd(state_count, a, b) == 2.
        (2, 4), (4, 6), (6, 8), (8, 10),
        (10, 12), (12, 14), (2, 14), (4, 10),
        # Mixed parity: 8 pairs.
        (1, 2), (3, 4), (5, 6), (7, 8),
        (9, 10), (11, 12), (13, 14), (1, 14),
    ]
    held_out_pairs = [
        # Odd / odd: 4 unseen pairings.
        (1, 7), (3, 9), (5, 11), (13, 15),
        # Even / even: 4 unseen pairings.
        (2, 6), (4, 8), (6, 10), (8, 14),
        # Mixed parity: 4 unseen pairings.
        (1, 4), (3, 8), (5, 12), (9, 14),
    ]
    if len(set(seen_pairs)) != len(seen_pairs):
        raise RuntimeError("training rule-pair split contains duplicates")
    if len(set(held_out_pairs)) != len(held_out_pairs):
        raise RuntimeError("held-out rule-pair split contains duplicates")
    if set(seen_pairs) & set(held_out_pairs):
        raise RuntimeError("seen and held-out rule pairs must be disjoint")

    primitive_values = set(range(1, 16))
    seen_values = {value for pair in seen_pairs for value in pair}
    held_out_values = {value for pair in held_out_pairs for value in pair}
    if seen_values != primitive_values or held_out_values != primitive_values:
        raise RuntimeError("every primitive step value must occur in both partitions")

    def parity_bucket(pair):
        a, b = pair
        if a % 2 and b % 2:
            return "odd_odd"
        if a % 2 == 0 and b % 2 == 0:
            return "even_even"
        return "mixed"

    expected_seen = {"odd_odd": 8, "even_even": 8, "mixed": 8}
    expected_held_out = {"odd_odd": 4, "even_even": 4, "mixed": 4}
    seen_counts = {
        key: sum(parity_bucket(pair) == key for pair in seen_pairs)
        for key in expected_seen
    }
    held_out_counts = {
        key: sum(parity_bucket(pair) == key for pair in held_out_pairs)
        for key in expected_held_out
    }
    if seen_counts != expected_seen:
        raise RuntimeError("training rule pairs are not parity balanced")
    if held_out_counts != expected_held_out:
        raise RuntimeError("held-out rule pairs are not parity balanced")

    seen_rules = [TransitionRules(state_count, pair) for pair in seen_pairs]
    held_out_rules = [TransitionRules(state_count, pair) for pair in held_out_pairs]
    return {
        "train": seen_rules,
        "validation": seen_rules,
        "test": seen_rules,
        "held_out_test": held_out_rules,
    }


def generate_tasks(
    *, seed: int = 1337, per_rule: int = 12,
    train_per_rule: int | None = None, state_count: int = 16,
) -> dict[str, list[ConstraintTask]]:
    """Generate disjoint splits, optionally giving training more unique contexts.

    ``per_rule`` remains the validation/test/held-out count for backwards
    compatibility. ``train_per_rule`` can increase only the optimizer's unique
    examples, without duplicating evaluation contexts or changing the task.
    """
    if isinstance(state_count, bool) or int(state_count) != state_count:
        raise ValueError("state_count must be an integer")
    state_count = int(state_count)
    if not 2 <= state_count <= len(SYMBOLS):
        raise ValueError(f"state_count must be between 2 and {len(SYMBOLS)}")
    if per_rule < 1:
        raise ValueError("per_rule must be positive")
    if train_per_rule is None:
        train_per_rule = per_rule
    if train_per_rule < 1:
        raise ValueError("train_per_rule must be positive")
    rng = random.Random(seed)
    result: dict[str, list[ConstraintTask]] = {
        "train": [], "validation": [], "test": [], "held_out_test": []
    }
    split_rules = _rule_splits(state_count)
    # Generate a single shuffled pool of distinct (start, goal) contexts per
    # rule signature, then allocate disjoint slices to train/validation/test.
    # The earlier independent random sampling could silently duplicate most
    # contexts across splits when per_rule approached the small state space.
    pair_pools: dict[str, list[tuple[int, int]]] = {}
    pair_offsets: dict[str, int] = {}
    for rule_sets in split_rules.values():
        for rules in rule_sets:
            signature = json.dumps(asdict(rules), sort_keys=True)
            if signature not in pair_pools:
                pairs = [
                    (start, goal)
                    for start in range(rules.state_count)
                    for goal in range(rules.state_count)
                    if goal != start and _shortest_path(rules, start, goal) is not None
                ]
                rng.shuffle(pairs)
                pair_pools[signature] = pairs
                pair_offsets[signature] = 0

    for split, rule_sets in split_rules.items():
        for rule_index, rules in enumerate(rule_sets):
            signature = json.dumps(asdict(rules), sort_keys=True)
            offset = pair_offsets[signature]
            split_count = train_per_rule if split == "train" else per_rule
            selected_pairs = pair_pools[signature][offset:offset + split_count]
            if len(selected_pairs) != split_count:
                raise ValueError(
                    f"requested {split_count} unique contexts for {split} exceeds the "
                    f"remaining pool for rule signature {signature}; available="
                    f"{len(pair_pools[signature]) - offset}"
                )
            pair_offsets[signature] += split_count
            for sample_index, (start, goal) in enumerate(selected_pairs):
                path = _shortest_path(rules, start, goal)
                legal = shortest_path_next_states(rules, start, goal)
                if not legal:
                    raise RuntimeError("generated reachable task has no shortest-path next state")
                forbidden = tuple(i for i in range(rules.state_count) if i not in legal)
                step_a = rules.step_sizes[0]
                step_b = rules.step_sizes[1] if len(rules.step_sizes) > 1 else 0
                even = rules.require_even_source_for_step
                context = (
                    f"N={rules.state_count:02d};D={step_a:02d},{step_b:02d};"
                    f"E={even if even is not None else -1:02d};"
                    f"S={SYMBOLS[start]};G={SYMBOLS[goal]};"
                )
                task_id = f"{split}-{rule_index}-{sample_index}-{seed}"
                result[split].append(ConstraintTask(
                    task_id=task_id,
                    split=split,
                    rules=rules,
                    start=start,
                    goal=goal,
                    context=context,
                    forbidden_next_states=forbidden,
                    # The output head predicts all 256 byte IDs. Mark every
                    # byte outside the explicitly legal next-state set negative.
                    # This closes the out-of-alphabet escape route seen in the
                    # first GPU run without adding any positive target or reward.
                    forbidden_next_byte_ids=tuple(
                        byte_id for byte_id in range(256)
                        if byte_id not in {ord(SYMBOLS[state]) for state in legal}
                    ),
                    legal_next_states=legal,
                    solution_path=tuple(path),
                ))
    return result


def write_dataset(
    output_dir: str | Path, *, seed: int = 1337, per_rule: int = 12,
    train_per_rule: int | None = None, state_count: int = 16,
) -> dict:
    import numpy as np

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    tasks = generate_tasks(
        seed=seed, per_rule=per_rule, train_per_rule=train_per_rule,
        state_count=state_count,
    )
    summary = {
        "version": (
            "procedural-goal-constraints-v4-state-space-scaling"
            if state_count != 16 else
            "procedural-goal-constraints-v3-rule-generalization"
        ),
        "seed": seed,
        "input_vocab_size": 257,
        "output_vocab_size": 256,
        "experiment_profile": (
            "run35_state32_rule_composition_v1"
            if state_count == 32 else
            "run32_balanced_rule_composition_v1"
        ),
        "state_count": state_count,
        "primitive_step_values": list(range(1, 16)),
        "splits": {},
    }
    for split, rows in tasks.items():
        if not rows:
            raise RuntimeError(f"no tasks generated for split {split}")
        train_path = root / f"constraints_{split}.jsonl"
        eval_path = root / f"evaluator_{split}.jsonl"
        seq_len = len(rows[0].context.encode("utf-8"))
        max_negatives = max(len(row.forbidden_next_byte_ids) for row in rows)
        tokens = np.zeros((len(rows), seq_len + 1), dtype=np.uint16)
        sparse_ids = np.zeros((len(rows), seq_len + 1, max_negatives), dtype=np.uint16)
        sparse_mask = np.zeros((len(rows), seq_len + 1, max_negatives), dtype=np.bool_)

        with train_path.open("w", encoding="utf-8") as train_file, eval_path.open("w", encoding="utf-8") as eval_file:
            for index, task in enumerate(rows):
                encoded = task.context.encode("utf-8")
                if len(encoded) != seq_len:
                    raise RuntimeError("contexts must have equal byte length")
                tokens[index, 0] = 256
                tokens[index, 1:] = np.frombuffer(encoded, dtype=np.uint8).astype(np.uint16)
                forbidden = task.forbidden_next_byte_ids
                sparse_ids[index, -1, :len(forbidden)] = forbidden
                sparse_mask[index, -1, :len(forbidden)] = True

                training_record = {
                    "task_id": task.task_id,
                    "context": task.context,
                    "forbidden_next_byte_ids": list(forbidden),
                    "negative_label_rule": "complement_of_shortest_path_next_states",
                    "goal_state": task.goal,
                    "rules": asdict(task.rules),
                    "source_state": task.start,
                    "rule_sha256": hashlib.sha256(
                        json.dumps(asdict(task.rules), sort_keys=True).encode()
                    ).hexdigest(),
                    "seed": seed,
                    "split": split,
                }
                evaluator_record = {
                    "task_id": task.task_id,
                    "rules": asdict(task.rules),
                    "start": task.start,
                    "goal": task.goal,
                    "legal_next_states": list(task.legal_next_states),
                    "solution_path": list(task.solution_path),
                    "solution_verified": verify_path(task.rules, task.solution_path, task.goal),
                }
                train_file.write(json.dumps(training_record, sort_keys=True) + chr(10))
                eval_file.write(json.dumps(evaluator_record, sort_keys=True) + chr(10))

        np.save(root / f"tokens_{split}.npy", tokens)
        np.save(root / f"negative_class_ids_{split}.npy", sparse_ids)
        np.save(root / f"negative_id_mask_{split}.npy", sparse_mask)
        signature_rows = {}
        parity_counts = {"odd_odd": 0, "even_even": 0, "mixed": 0}
        for row in rows:
            rule_payload = json.dumps(asdict(row.rules), sort_keys=True)
            rule_hash = hashlib.sha256(rule_payload.encode("utf-8")).hexdigest()
            a = row.rules.step_sizes[0]
            b = row.rules.step_sizes[1] if len(row.rules.step_sizes) > 1 else 0
            parity = (
                "odd_odd" if a % 2 and b % 2 else
                "even_even" if a % 2 == 0 and b % 2 == 0 else
                "mixed"
            )
            signature_rows[rule_hash] = {
                "sha256": rule_hash,
                "step_sizes": list(row.rules.step_sizes),
                "state_count": row.rules.state_count,
                "parity_bucket": parity,
            }
        for details in signature_rows.values():
            parity_counts[details["parity_bucket"]] += 1

        summary["splits"][split] = {
            "tasks": len(rows),
            "samples": len(rows),
            "sequence_length": seq_len + 1,
            "context_byte_length": seq_len,
            "max_negatives_per_position": max_negatives,
            "training_file": train_path.name,
            "evaluator_file": eval_path.name,
            "tokens_file": f"tokens_{split}.npy",
            "negative_class_ids_file": f"negative_class_ids_{split}.npy",
            "negative_id_mask_file": f"negative_id_mask_{split}.npy",
            "distinct_rule_signatures": len(signature_rows),
            "rule_pair_parity_counts": parity_counts,
            "rule_signatures": [signature_rows[key] for key in sorted(signature_rows)],
        }

    prepared_hashes = {}
    for path in sorted(root.iterdir()):
        if not path.is_file() or path.name == "manifest.json":
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        prepared_hashes[path.name] = digest.hexdigest()
    summary["prepared_file_sha256"] = prepared_hashes
    (root / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--per_rule", type=int, default=12)
    parser.add_argument("--state_count", type=int, default=16)
    parser.add_argument(
        "--train_per_rule", type=int, default=None,
        help="Optional larger number of unique optimizer examples per seen rule pair.",
    )
    args = parser.parse_args()
    print(json.dumps(write_dataset(
        args.output_dir, seed=args.seed, per_rule=args.per_rule,
        train_per_rule=args.train_per_rule, state_count=args.state_count,
    ), indent=2))


if __name__ == "__main__":
    main()
