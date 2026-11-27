from nol.relations import derive_constraint_closure


def test_symmetric_and_transitive_constraint_derivation():
    result = derive_constraint_closure([
        ("A", "not_equal", "B"),
        ("A", "precedes", "B"),
        ("B", "precedes", "C"),
        ("C", "precedes", "D"),
    ])
    assert ("B", "not_equal", "A") in result.facts
    assert ("A", "precedes", "C") in result.facts
    assert ("A", "precedes", "D") in result.facts
    assert not result.contradictions
    assert any(item.rule == "transitivity" for item in result.derived)


def test_strict_order_cycle_is_reported():
    result = derive_constraint_closure([
        ("A", "precedes", "B"),
        ("B", "precedes", "A"),
    ])
    assert ("A", "precedes", "A") in result.facts
    assert ("B", "precedes", "B") in result.facts
    assert result.contradictions


def test_relation_closure_does_not_invent_unlicensed_rules():
    result = derive_constraint_closure([("cat", "not_equal", "apple")])
    assert ("apple", "not_equal", "cat") in result.facts
    assert ("cat", "precedes", "apple") not in result.facts
    assert ("apple", "is_a", "cat") not in result.facts
