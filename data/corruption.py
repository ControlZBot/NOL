"""Length-preserving corruptions with exact byte-position provenance."""
import random
from typing import Optional, Sequence, Tuple

CORRUPTION_FAMILIES = ("substitute", "repeat", "shuffle", "splice", "reverse")
TRAIN_FAMILIES = ("substitute", "repeat", "splice")
OOD_FAMILIES = ("shuffle", "reverse")


def corrupt_bytes(
    raw: bytes,
    rng: random.Random,
    families: Optional[Sequence[str]] = None,
    donor: Optional[bytes] = None,
    return_metadata: bool = False,
):
    if len(raw) < 8:
        return raw, bytearray(len(raw)), "none"
    choices = tuple(families or CORRUPTION_FAMILIES)
    if not choices or any(name not in CORRUPTION_FAMILIES for name in choices):
        raise ValueError(f"families must be selected from {CORRUPTION_FAMILIES}")

    out = bytearray(raw)
    family = rng.choice(choices)

    if family == "substitute":
        n = max(1, len(out) // 20)
        for _ in range(n):
            i = rng.randrange(len(out))
            delta = rng.randrange(1, 256)
            out[i] = (out[i] + delta) % 256
    elif family == "repeat":
        start = rng.randrange(0, len(out) - 3)
        width = min(rng.randrange(2, 8), len(out) - start)
        end = min(len(out), start + width * 2)
        pattern = out[start:start + width]
        for i in range(start, end):
            out[i] = pattern[(i - start) % width]
    elif family == "shuffle":
        start = rng.randrange(0, len(out) - 3)
        width = min(rng.randrange(3, 12), len(out) - start)
        segment = out[start:start + width]
        shuffled = segment[:]
        rng.shuffle(shuffled)
        out[start:start + width] = shuffled
    elif family == "splice":
        pivot = rng.randrange(1, len(out) - 1)
        donor_start = rng.randrange(0, len(out) - 1)
        width = min(rng.randrange(1, 8), len(out) - pivot)
        donor_source = donor if donor is not None and len(donor) >= width else bytes(out)
        donor_start = min(donor_start, len(donor_source) - width)
        chunk = donor_source[donor_start:donor_start + width]
        out[pivot:pivot + width] = chunk
    elif family == "reverse":
        start = rng.randrange(0, len(out) - 3)
        width = min(rng.randrange(3, 12), len(out) - start)
        out[start:start + width] = reversed(out[start:start + width])

    mask = bytearray(int(a != b) for a, b in zip(raw, out))
    # Some permutations/splices can be identity operations for repetitive text.
    # Record the fallback explicitly so held-out-family results can be audited.
    fallback_substitution = False
    if not any(mask):
        i = rng.randrange(len(out))
        out[i] = (out[i] + rng.randrange(1, 256)) % 256
        mask[i] = 1
        fallback_substitution = True
    result = (bytes(out), mask, family)
    return (*result, fallback_substitution) if return_metadata else result
