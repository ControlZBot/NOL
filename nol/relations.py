"""Experimental relational closure over explicitly typed constraint facts.

This is a deterministic research/evaluation utility, not a learned semantic
parser and not an optimizer target. It makes assumptions explicit so that
inference tests do not silently treat arbitrary prose as formal logic.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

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
    total_order: bool = False,
    domains: Dict[str, Iterable[str]] | None = None,
) -> ClosureResult:
    """Derive symmetry and transitivity under declared relation semantics.

    Rules:
      * not_equal(A, B) -> not_equal(B, A)
      * mutually_excludes(A, B) -> mutually_excludes(B, A)
      * precedes(A, B) and precedes(B, C) -> precedes(A, C)
      * with total_order=True and an explicit not_equal(A, B):
        not_before(A, B) -> precedes(B, A), not_after(A, B) -> precedes(A, B)
      * with total_order=True and an explicit distinct-member domain:
        minimum_of(A, D) -> precedes(A, each other member of D)

    A cycle in strict 'precedes' is reported as a contradiction. No reverse
    ordering, category-membership, or natural-language inference is assumed.
    """
    if max_rounds < 1 or max_facts < 1:
        raise ValueError("max_rounds and max_facts must be positive")
    known: set[Fact] = set()
    normalized_domains = {}
    for domain_name, members in (domains or {}).items():
        if not isinstance(domain_name, str) or not domain_name:
            raise ValueError("domain names must be non-empty strings")
        if isinstance(members, (str, bytes)):
            raise ValueError("domain members must be supplied as an iterable of distinct strings")
        member_list = list(members)
        if any(not isinstance(member, str) or not member for member in member_list):
            raise ValueError("domain members must be non-empty strings")
        if len(set(member_list)) != len(member_list):
            raise ValueError(f"domain {domain_name!r} contains duplicate members")
        normalized_domains[domain_name] = tuple(member_list)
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
            if total_order and subject != obj:
                distinct = ((subject, "not_equal", obj) in known or
                            (obj, "not_equal", subject) in known)
                if distinct and relation == "not_before":
                    candidate = (obj, "precedes", subject)
                    if candidate not in known:
                        additions.append(DerivedFact(
                            *candidate, "total_order_complement", ((subject, relation, obj),)
                        ))
                elif distinct and relation == "not_after":
                    candidate = (subject, "precedes", obj)
                    if candidate not in known:
                        additions.append(DerivedFact(
                            *candidate, "total_order_complement", ((subject, relation, obj),)
                        ))
            if total_order and relation in {"minimum_of", "maximum_of"}:
                if obj not in normalized_domains:
                    raise ValueError(f"domain {obj!r} must be explicitly supplied")
                domain_members = normalized_domains[obj]
                if subject not in domain_members:
                    raise ValueError(f"{subject!r} is not a member of domain {obj!r}")
                for member in domain_members:
                    if member == subject:
                        continue
                    candidate = ((subject, "precedes", member) if relation == "minimum_of"
                                 else (member, "precedes", subject))
                    if candidate not in known:
                        additions.append(DerivedFact(
                            *candidate, "domain_extremum", ((subject, relation, obj),)
                        ))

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
