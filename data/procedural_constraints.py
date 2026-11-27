"""Procedural, rule-verifiable constraint tasks for NOL research.

The generator creates small directed state-transition systems. Every forbidden
candidate is derived as the complement of an explicitly defined legal-edge
rule. It never labels an unobserved outcome negative merely because it was not
seen in a corpus. Evaluator solution paths are kept in a separate file.
"""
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
    if len(values) < 1 or values[-1] != goal:
        return False
    return all(rules.allows(a, b) for a, b in zip(values, values[1:]))


def verify_negative_labels(rules: TransitionRules, source: int, forbidden: Iterable[int]) -> bool:
    """True only if every supplied forbidden transition violates the rules."""
    return all(not rules.allows(source, int(candidate)) for candidate in forbidden)


def _rule_splits() -> dict[str, list[TransitionRules]]:
    # Hold out complete rule signatures, not random rows from seen signatures.
    return {
        "train": [
            TransitionRules(12, (1, 3)),
            TransitionRules(12, (2, 5)),
            TransitionRules(12, (1, 4), 1),
        ],
        "validation": [
            TransitionRules(12, (1, 5), 1),
        ],
        "test": [
            TransitionRules(12, (2, 3), 2),
            TransitionRules(12, (3, 5)),
        ],
    }


def generate_tasks(*, seed: int = 1337, per_rule: int = 12) -> dict[str, list[ConstraintTask]]:
    if per_rule < 1:
        raise ValueError("per_rule must be positive")
    rng = random.Random(seed)
    result: dict[str, list[ConstraintTask]] = {"train": [], "validation": [], "test": []}
    for split, rule_sets in _rule_splits().items():
        for rule_index, rules in enumerate(rule_sets):
            for sample_index in range(per_rule):
                start = rng.randrange(rules.state_count)
                candidates = [i for i in range(rules.state_count) if i != start]
                rng.shuffle(candidates)
                reachable = [goal for goal in candidates if _shortest_path(rules, start, goal)]
                if not reachable:
                    continue
                goal = reachable[0]
                path = _shortest_path(rules, start, goal)
                legal = tuple(i for i in range(rules.state_count) if rules.allows(start, i))
                forbidden = tuple(i for i in range(rules.state_count) if not rules.allows(start, i))
                rule_text = (
                    f"STATES={rules.state_count};STEPS={','.join(map(str, rules.step_sizes))};"
                    f"EVEN_SOURCE_STEP={rules.require_even_source_for_step};"
                    f"FROM={SYMBOLS[start]};GOAL={SYMBOLS[goal]};"
                )
                task_key = f"{split}-{rule_index}-{sample_index}-{seed}"
                result[split].append(ConstraintTask(
                    task_id=task_key,
                    split=split,
                    rules=rules,
                    start=start,
                    goal=goal,
                    context=rule_text,
                    forbidden_next_byte_ids=tuple(ord(SYMBOLS[i]) for i in forbidden),
                    legal_next_states=legal,
                    solution_path=tuple(path),
                ))
    return result


def write_dataset(output_dir: str | Path, *, seed: int = 1337, per_rule: int = 12) -> dict:
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    tasks = generate_tasks(seed=seed, per_rule=per_rule)
    summary = {"version": "procedural-constraints-v1", "seed": seed, "splits": {}}
    for split, split_tasks in tasks.items():
        training_path = root / f"constraints_{split}.jsonl"
        evaluator_path = root / f"evaluator_{split}.jsonl"
        with training_path.open("w", encoding="utf-8") as train_file, evaluator_path.open("w", encoding="utf-8") as eval_file:
            for task in split_tasks:
                train_record = {
                    "task_id": task.task_id,
                    "context": task.context,
                    "context_byte_ids": list(task.context.encode("utf-8")),
                    "forbidden_next_byte_ids": list(task.forbidden_next_byte_ids),\n                    "forbidden_next_states": list(task.forbidden_next_states),
                    "negative_label_rule": "complement_of_explicit_transition_rule",
                    "rule_sha256": hashlib.sha256(json.dumps(asdict(task.rules), sort_keys=True).encode()).hexdigest(),
                    "seed": seed,
                    "split": split,
                }
                eval_record = {
                    "task_id": task.task_id,
                    "rules": asdict(task.rules),
                    "start": task.start,
                    "goal": task.goal,
                    "legal_next_states": list(task.legal_next_states),
                    "solution_path": list(task.solution_path),
                    "solution_verified": verify_path(task.rules, task.solution_path, task.goal),
                }
                train_file.write(json.dumps(train_record, sort_keys=True) + "\n")
                eval_file.write(json.dumps(eval_record, sort_keys=True) + "\n")
        summary["splits"][split] = {
            "tasks": len(split_tasks),
            "training_file": training_path.name,
            "evaluator_file": evaluator_path.name,
            "distinct_rule_signatures": len({json.dumps(asdict(t.rules), sort_keys=True) for t in split_tasks}),
        }
    (root / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--per_rule", type=int, default=12)
    args = parser.parse_args()
    print(json.dumps(write_dataset(args.output_dir, seed=args.seed, per_rule=args.per_rule), indent=2))


if __name__ == "__main__":
    main()
