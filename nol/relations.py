"""Experimental relational closure over explicitly typed constraint facts.

This is a deterministic research/evaluation utility, not a learned semantic
parser and not an optimizer target. It makes assumptions explicit so that
inference tests do not silently treat arbitrary prose as formal logic.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Tuple

Fact = Tuple[str, str, str]


@dataclass(frozen=True)
class DerivedFact:
    subject: str
    relation: str
    object: str
    rule: str
    parents: Tuple[Fact, ...]


@dataclass
class ClosureResult:
    facts: set[Fact]
    derived: List[DerivedFact]
    contradictions: List[Tuple[str, str, str]]


SYMMETRIC_RELATIONS = {"not_equal", "mutually_excludes"}


def derive_constraint_closure(
    facts: Iterable[Fact],
    *,
    max_rounds: int = 32,
    max_facts: int = 10000,
) -> ClosureResult:
    """Derive symmetry and transitivity under declared relation semantics.

    Rules:
      * not_equal(A, B) -> not_equal(B, A)
      * mutually_excludes(A, B) -> mutually_excludes(B, A)
      * precedes(A, B) and precedes(B, C) -> precedes(A, C)

    A cycle in strict 'precedes' is reported as a contradiction. No reverse
    ordering, category-membership, or natural-language inference is assumed.
    """
    if max_rounds < 1 or max_facts < 1:
        raise ValueError("max_rounds and max_facts must be positive")
    known: set[Fact] = set()
    for fact in facts:
        if len(fact) != 3 or not all(isinstance(part, str) and part for part in fact):
            raise ValueError(f"invalid relation fact: {fact!r}")
        known.add(tuple(fact))
    if len(known) > max_facts:
        raise ValueError("initial fact set exceeds max_facts")

    derived: List[DerivedFact] = []
    for _ in range(max_rounds):
        additions: List[DerivedFact] = []
        snapshot = tuple(known)
        for subject, relation, obj in snapshot:
            if relation in SYMMETRIC_RELATIONS:
                candidate = (obj, relation, subject)
                if candidate not in known:
                    additions.append(DerivedFact(*candidate, "symmetry", ((subject, relation, obj),)))

        precedes = [(s, o) for s, r, o in snapshot if r == "precedes"]
        outgoing = {}
        for left, right in precedes:
            outgoing.setdefault(left, []).append(right)
        for left, middle in precedes:
            for right in outgoing.get(middle, ()):
                candidate = (left, "precedes", right)
                if candidate not in known:
                    additions.append(DerivedFact(
                        *candidate, "transitivity",
                        ((left, "precedes", middle), (middle, "precedes", right)),
                    ))

        if not additions:
            break
        # Deterministic order makes experiment artifacts reproducible.
        additions.sort(key=lambda item: (item.subject, item.relation, item.object, item.rule))
        for item in additions:
            fact = (item.subject, item.relation, item.object)
            if fact not in known:
                known.add(fact)
                derived.append(item)
                if len(known) > max_facts:
                    raise ValueError("derived fact set exceeds max_facts")
    else:
        raise RuntimeError("constraint closure did not converge within max_rounds")

    contradictions = sorted({
        (subject, "precedes", subject)
        for subject, relation, obj in known
        if relation == "precedes" and subject == obj
    })
    return ClosureResult(known, derived, contradictions)
