"""Rule-hidden contextual constraint tasks for Run #33."""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np

from data.procedural_constraints import (
    SYMBOLS, TransitionRules, _rule_splits, _shortest_path,
    shortest_path_next_states, verify_path,
)

SCHEMA = "nol-run33-contextual-inference-v1"
DEMONSTRATIONS = 4


def _forbidden_bits(rules, source, goal):
    legal = set(shortest_path_next_states(rules, source, goal))
    if not legal:
        raise ValueError("demonstration/query must have a reachable successor")
    return "".join("0" if state in legal else "1" for state in range(rules.state_count))


def _encode_context(rules, rng, start, goal, split_pairs, demonstrations):
    if (start, goal) not in split_pairs:
        raise ValueError("query pair is not in this split's context pool")
    candidates = [pair for pair in split_pairs if pair != (start, goal)]
    if len(candidates) < demonstrations:
        raise ValueError("split pool is too small for disjoint demonstrations")
    chosen = rng.sample(candidates, demonstrations)
    rows, records = [], []
    for index, (source, target) in enumerate(chosen):
        bits = _forbidden_bits(rules, source, target)
        rows.append(f"D{index}:{SYMBOLS[source]}>{SYMBOLS[target]}:{bits};")
        records.append({
            "source": source, "goal": target,
            "forbidden_states": [i for i, bit in enumerate(bits) if bit == "1"],
        })
    rows.append(f"Q:{SYMBOLS[start]}>{SYMBOLS[goal]};")
    return "".join(rows), records


def generate_contextual_tasks(*, seed=1337, per_rule=16, train_per_rule=None, demonstrations=DEMONSTRATIONS):
    raw_demonstrations = demonstrations
    demonstrations = int(demonstrations)
    if isinstance(raw_demonstrations, bool) or demonstrations != raw_demonstrations or demonstrations < 1:
        raise ValueError("demonstrations must be a positive integer")
    if per_rule < 1:
        raise ValueError("per_rule must be positive")
    if train_per_rule is None:
        train_per_rule = per_rule
    if train_per_rule < demonstrations + 1 or per_rule < demonstrations + 1:
        raise ValueError(
            f"each split needs at least {demonstrations + 1} contexts per rule "
            f"to keep {demonstrations} distinct demonstrations separate from each query"
        )
    rng = random.Random(seed)
    result = {name: [] for name in ("train", "validation", "test", "held_out_test")}
    split_rules = _rule_splits()
    # Allocate disjoint source/goal pairs to each split for every seen rule.
    # Demonstrations are sampled only from the same split's pool, preventing
    # a training demonstration from reappearing as an evaluation query.
    pair_pools = {}
    pair_offsets = {}
    for rule_list in split_rules.values():
        for rules in rule_list:
            signature = json.dumps(asdict(rules), sort_keys=True)
            if signature not in pair_pools:
                pairs = [
                    (source, goal)
                    for source in range(rules.state_count)
                    for goal in range(rules.state_count)
                    if source != goal and _shortest_path(rules, source, goal) is not None
                ]
                rng.shuffle(pairs)
                pair_pools[signature] = pairs
                pair_offsets[signature] = 0
    for split, rule_list in split_rules.items():
        count = train_per_rule if split == "train" else per_rule
        for rule_index, rules in enumerate(rule_list):
            signature = json.dumps(asdict(rules), sort_keys=True)
            offset = pair_offsets[signature]
            split_pairs = pair_pools[signature][offset:offset + count]
            if len(split_pairs) != count:
                raise ValueError(f"requested {count} disjoint query pairs for {split}; available={len(split_pairs)}")
            pair_offsets[signature] += count
            for sample_index, (start, goal) in enumerate(split_pairs):
                context, demonstrations = _encode_context(rules, rng, start, goal, split_pairs, demonstrations)
                legal = shortest_path_next_states(rules, start, goal)
                path = _shortest_path(rules, start, goal)
                if not legal or path is None:
                    raise RuntimeError("generated query lacks a verified solution")
                forbidden = [state for state in range(rules.state_count) if state not in legal]
                result[split].append({
                    "task_id": f"{split}-{rule_index}-{sample_index}-{seed}",
                    "split": split, "context": context,
                    "context_sha256": hashlib.sha256(context.encode("ascii")).hexdigest(),
                    "demonstrations": demonstrations,
                    "query": {"source": start, "goal": goal},
                    "forbidden_states": forbidden,
                    "forbidden_byte_ids": sorted(
                        set(range(256)) - {ord(SYMBOLS[state]) for state in legal}
                    ),
                    "legal_next_states": list(legal),
                    "solution_path": list(path), "rules": asdict(rules),
                })
    return result


def write_contextual_dataset(output_dir, *, seed=1337, per_rule=16, train_per_rule=None, demonstrations=DEMONSTRATIONS):
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    tasks = generate_contextual_tasks(seed=seed, per_rule=per_rule, train_per_rule=train_per_rule, demonstrations=demonstrations)
    all_hashes = {}
    manifest = {
        "version": SCHEMA, "seed": seed, "state_count": 16,
        "demonstrations_per_context": demonstrations,
        "rule_descriptor_in_input": False, "positive_targets_in_optimizer_data": False,
        "splits": {},
    }
    for split, rows in tasks.items():
        contexts = [row["context"] for row in rows]
        hashes = [row["context_sha256"] for row in rows]
        if len(set(hashes)) != len(hashes):
            raise RuntimeError(f"duplicate contexts inside {split}")
        all_hashes[split] = set(hashes)
        encoded = [value.encode("ascii") for value in contexts]
        lengths = {len(value) for value in encoded}
        if len(lengths) != 1:
            raise RuntimeError("context serialization must have fixed semantic length")
        seq_len = lengths.pop()
        tokens = np.zeros((len(rows), seq_len + 1), dtype=np.uint16)
        max_neg = max(len(row["forbidden_byte_ids"]) for row in rows)
        ids = np.zeros((len(rows), seq_len + 1, max_neg), dtype=np.uint16)
        mask = np.zeros((len(rows), seq_len + 1, max_neg), dtype=np.bool_)
        train_path = root / f"contextual_constraints_{split}.jsonl"
        eval_path = root / f"contextual_evaluator_{split}.jsonl"
        with train_path.open("w", encoding="utf-8") as train_file, eval_path.open("w", encoding="utf-8") as eval_file:
            for index, row in enumerate(rows):
                tokens[index, 0] = 256
                tokens[index, 1:] = np.frombuffer(encoded[index], dtype=np.uint8).astype(np.uint16)
                forbidden_ids = row["forbidden_byte_ids"]
                ids[index, -1, :len(forbidden_ids)] = forbidden_ids
                mask[index, -1, :len(forbidden_ids)] = True
                optimizer_record = {
                    "schema": SCHEMA, "task_id": row["task_id"], "split": split,
                    "context": row["context"], "context_sha256": row["context_sha256"],
                    "demonstration_count": demonstrations,
                    "forbidden_byte_ids": forbidden_ids,
                    "negative_label_source": "formal_transition_graph_query_complement",
                }
                evaluator_record = {
                    "schema": SCHEMA, "task_id": row["task_id"], "rules": row["rules"],
                    "query": row["query"], "demonstrations": row["demonstrations"],
                    "forbidden_states": row["forbidden_states"],
                    "legal_next_states": row["legal_next_states"],
                    "solution_path": row["solution_path"],
                    "solution_verified": verify_path(
                        TransitionRules(
                            state_count=row["rules"]["state_count"],
                            step_sizes=tuple(row["rules"]["step_sizes"]),
                            require_even_source_for_step=row["rules"].get("require_even_source_for_step"),
                        ), row["solution_path"], row["query"]["goal"]
                    ),
                    "context_sha256": row["context_sha256"],
                }
                train_file.write(json.dumps(optimizer_record, sort_keys=True) + "\n")
                eval_file.write(json.dumps(evaluator_record, sort_keys=True) + "\n")
        np.save(root / f"contextual_tokens_{split}.npy", tokens)
        np.save(root / f"contextual_negative_ids_{split}.npy", ids)
        np.save(root / f"contextual_negative_mask_{split}.npy", mask)
        manifest["splits"][split] = {
            "samples": len(rows), "sequence_length": seq_len + 1,
            "optimizer_file": train_path.name, "evaluator_file": eval_path.name,
            "tokens_file": f"contextual_tokens_{split}.npy",
            "negative_ids_file": f"contextual_negative_ids_{split}.npy",
            "negative_mask_file": f"contextual_negative_mask_{split}.npy",
            "rule_signatures": len({json.dumps(row["rules"], sort_keys=True) for row in rows}),
            "context_hashes": sorted(hashes),
        }
    for left, right in (
        ("train", "validation"), ("train", "test"), ("train", "held_out_test"),
        ("validation", "test"), ("validation", "held_out_test"), ("test", "held_out_test"),
    ):
        if all_hashes[left] & all_hashes[right]:
            raise RuntimeError(f"context leakage between {left} and {right}")
    manifest["cross_split_context_hashes_disjoint"] = True
    (root / "contextual_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
