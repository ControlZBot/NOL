import random
from data.corruption import corrupt_bytes, CORRUPTION_FAMILIES, TRAIN_FAMILIES, OOD_FAMILIES


def test_corruption_mask_matches_changed_bytes():
    original = b"The quick brown fox jumps over the lazy dog. " * 4
    corrupted, mask, _ = corrupt_bytes(original, random.Random(12))
    assert len(corrupted) == len(original) == len(mask)
    assert list(mask) == [int(a != b) for a, b in zip(original, corrupted)]
    assert any(mask)


def test_corruption_is_length_preserving_for_each_family():
    original = bytes(range(64))
    for i, family in enumerate(CORRUPTION_FAMILIES):
        corrupted, mask, selected = corrupt_bytes(original, random.Random(i), [family])
        assert len(corrupted) == len(original)
        assert len(mask) == len(original)
        assert selected == family
        assert any(mask)


def test_train_and_ood_corruption_families_are_disjoint():
    assert set(TRAIN_FAMILIES).isdisjoint(OOD_FAMILIES)


def test_splice_uses_external_donor_when_provided():
    original = bytes([10] * 64)
    donor = bytes([200] * 64)
    corrupted, mask, family = corrupt_bytes(
        original, random.Random(31), families=("splice",), donor=donor
    )
    assert family == "splice"
    assert any(mask)
    assert all(corrupted[i] == 200 for i, changed in enumerate(mask) if changed)


def test_fallback_substitution_is_explicitly_reported_for_identity_corruptions():
    original = bytes([7] * 64)
    corrupted, mask, family, fallback = corrupt_bytes(
        original, random.Random(12), families=("reverse",), return_metadata=True
    )
    assert family == "reverse"
    assert fallback is True
    assert any(mask)
    assert corrupted != original


def test_nonidentity_splice_does_not_report_fallback():
    original = bytes([10] * 64)
    donor = bytes([200] * 64)
    _, _, _, fallback = corrupt_bytes(
        original, random.Random(31), families=("splice",), donor=donor, return_metadata=True
    )
    assert fallback is False
