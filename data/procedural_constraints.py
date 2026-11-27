"""Procedural, rule-verifiable transition constraints for NOL research."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

SYMBOLS = "ABCDEFGHIJKLMNOP"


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


def _rule_splits() -> dict[str, list[TransitionRules]]:
    # First establish whether the objective learns the task at all:
    # train/validation/test use the same rule signatures but independently
    # generated examples. A separate held_out_test split measures rule
    # composition generalization without conflating it with basic learning.
    # Balanced compositional split over six primitive step values.
    # Every step value (1..6) occurs exactly twice in both the seen and held-out
    # pair sets; only the pairings differ. This tests recombination rather than
    # introducing unseen step values or a new operator.
    seen_rules = [
        TransitionRules(16, (1, 2)),
        TransitionRules(16, (2, 3)),
        TransitionRules(16, (3, 4)),
        TransitionRules(16, (4, 5)),
        TransitionRules(16, (5, 6)),
        TransitionRules(16, (1, 6)),
    ]
    held_out_rules = [
        TransitionRules(16, (1, 3)),
        TransitionRules(16, (2, 4)),
        TransitionRules(16, (3, 5)),
        TransitionRules(16, (4, 6)),
        TransitionRules(16, (1, 5)),
        TransitionRules(16, (2, 6)),
    ]
    return {
        "train": seen_rules,
        "validation": seen_rules,
        "test": seen_rules,
        "held_out_test": held_out_rules,
    }


def generate_tasks(
    *, seed: int = 1337, per_rule: int = 12, train_per_rule: int | None = None
) -> dict[str, list[ConstraintTask]]:
    """Generate disjoint splits, optionally giving training more unique contexts.

    ``per_rule`` remains the validation/test/held-out count for backwards
    compatibility. ``train_per_rule`` can increase only the optimizer's unique
    examples, without duplicating evaluation contexts or changing the task.
    """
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
    split_rules = _rule_splits()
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
    train_per_rule: int | None = None,
) -> dict:
    import numpy as np

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    tasks = generate_tasks(
        seed=seed, per_rule=per_rule, train_per_rule=train_per_rule
    )
    summary = {
        "version": "procedural-goal-constraints-v2",
        "seed": seed,
        "input_vocab_size": 257,
        "output_vocab_size": 256,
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
            "distinct_rule_signatures": len({
                json.dumps(asdict(row.rules), sort_keys=True) for row in rows
            }),
        }

    (root / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--per_rule", type=int, default=12)
    parser.add_argument(
        "--train_per_rule", type=int, default=None,
        help="Optional larger number of unique optimizer examples per seen rule pair.",
    )
    args = parser.parse_args()
    print(json.dumps(write_dataset(
        args.output_dir, seed=args.seed, per_rule=args.per_rule,
        train_per_rule=args.train_per_rule,
    ), indent=2))


if __name__ == "__main__":
    main()
