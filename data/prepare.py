"""Build train/validation/test files containing only corrupted sequences + masks.

Clean source text is read only by this data-preparation process. It is not written
into the training dataset and is never passed to the optimizer as a target.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .corruption import TRAIN_FAMILIES, OOD_FAMILIES, CORRUPTION_FAMILIES, corrupt_bytes
from .source_manifest import load_source_manifest, match_source_records

BOS = 256


def strip_gutenberg_boilerplate(text: str) -> str:
    """Remove standard Project Gutenberg start/end delimiters when present."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    start_markers = ("*** START OF THE PROJECT GUTENBERG EBOOK", "*** START OF THIS PROJECT GUTENBERG EBOOK")
    end_markers = ("*** END OF THE PROJECT GUTENBERG EBOOK", "*** END OF THIS PROJECT GUTENBERG EBOOK")
    start_index = next((i for i, line in enumerate(lines) if line.strip().startswith(start_markers)), None)
    end_index = next((i for i, line in enumerate(lines) if line.strip().startswith(end_markers)), None)
    if start_index is not None:
        lines = lines[start_index + 1:]
        if end_index is not None:
            end_index -= start_index + 1
    if end_index is not None and end_index >= 0:
        lines = lines[:end_index]
    return "\n".join(line.rstrip() for line in lines).strip().lstrip("\ufeff")


def iter_documents(input_dir: Path, min_bytes: int):
    seen_content_hashes = set()
    for path in sorted(input_dir.rglob("*.txt")):
        try:
            raw = path.read_bytes()
            text = strip_gutenberg_boilerplate(raw.decode("utf-8", errors="replace"))
            payload = text.encode("utf-8")
        except OSError:
            continue
        content_hash = hashlib.sha256(payload).hexdigest()
        if len(payload) >= min_bytes and content_hash not in seen_content_hashes:
            seen_content_hashes.add(content_hash)
            yield path, payload, hashlib.sha256(raw).hexdigest()


def split_documents(docs, seed):
    if len(docs) < 3:
        raise ValueError(
            f"Need at least 3 sufficiently long source documents for document-level splits; found {len(docs)}. "
            "Use multiple independent public-domain books/documents."
        )
    shuffled = list(docs)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_train = max(1, int(n * 0.8))
    n_val = max(1, int(n * 0.1))
    if n_train + n_val >= n:
        n_train = n - 2
        n_val = 1
    return {
        "train": shuffled[:n_train],
        "validation": shuffled[n_train:n_train + n_val],
        "test": shuffled[n_train + n_val:],
    }


def write_split(out_dir, name, docs, sample_count, seq_len, seed, families, negative_position_policy="first_divergence"):
    if negative_position_policy not in {"first_divergence", "all_changed"}:
        raise ValueError("negative_position_policy must be first_divergence or all_changed")
    if sample_count <= 0:
        return {"samples": 0, "families": list(families), "negative_position_policy": negative_position_policy}
    if not docs:
        raise ValueError(f"No documents available for split {name}")

    token_path = out_dir / f"tokens_{name}.npy"
    mask_path = out_dir / f"negative_mask_{name}.npy"
    tokens = np.lib.format.open_memmap(
        token_path, mode="w+", dtype=np.uint16, shape=(sample_count, seq_len + 1)
    )
    masks = np.lib.format.open_memmap(
        mask_path, mode="w+", dtype=np.uint8, shape=(sample_count, seq_len + 1)
    )

    rng = random.Random(seed)
    metadata_path = out_dir / f"metadata_{name}.jsonl"
    evaluation_metadata_dir = out_dir / "evaluation_only"
    evaluation_metadata_dir.mkdir(parents=True, exist_ok=True)
    evaluation_metadata_path = evaluation_metadata_dir / f"counterfactual_{name}.jsonl"
    family_counts = {family: 0 for family in families}
    # Shuffled round-robin guarantees near-equal family exposure per split.
    family_cycle = list(families)
    rng.shuffle(family_cycle)
    with metadata_path.open("w", encoding="utf-8") as metadata_file, evaluation_metadata_path.open("w", encoding="utf-8") as evaluation_file:
        pbar = tqdm(total=sample_count, desc=f"Generating {name}")
        for row in range(sample_count):
            path, raw, source_hash = rng.choice(docs)
            start = rng.randrange(0, len(raw) - seq_len + 1)
            clean_segment = raw[start:start + seq_len]
            donor_path, donor_raw, donor_hash = (path, raw, source_hash)
            if len(docs) > 1:
                donor_candidates = [doc for doc in docs if doc[0] != path]
                donor_path, donor_raw, donor_hash = rng.choice(donor_candidates)
            donor_start = rng.randrange(0, len(donor_raw) - seq_len + 1)
            donor_segment = donor_raw[donor_start:donor_start + seq_len]
            selected_family = family_cycle[row % len(family_cycle)]
            corrupted, byte_mask, family, fallback_substitution = corrupt_bytes(
                clean_segment, rng, (selected_family,), donor=donor_segment, return_metadata=True
            )

            sample = np.empty(seq_len + 1, dtype=np.uint16)
            negative_mask = np.zeros(seq_len + 1, dtype=np.uint8)
            sample[0] = BOS
            sample[1:] = np.frombuffer(corrupted, dtype=np.uint8).astype(np.uint16)
            changed_positions = [index for index, changed in enumerate(byte_mask) if changed]
            if not changed_positions:
                raise RuntimeError("corruption generator returned no changed byte positions")
            supervised_positions = (
                changed_positions[:1] if negative_position_policy == "first_divergence"
                else changed_positions
            )
            negative_mask[np.asarray(supervised_positions, dtype=np.int64) + 1] = 1
            tokens[row] = sample
            masks[row] = negative_mask
            family_counts[family] += 1
            metadata_file.write(json.dumps({
                "source_name": path.name,
                "source_sha256": source_hash,
                "source_byte_offset": start,
                "donor_name": donor_path.name if family == "splice" else None,
                "donor_sha256": donor_hash if family == "splice" else None,
                "donor_byte_offset": donor_start if family == "splice" else None,
                "splice_is_cross_document": bool(family == "splice" and donor_path != path),
                "corruption_family": family,
                "negative_positions": len(supervised_positions),
                "changed_positions": len(changed_positions),
                "source_normalized_sha256": hashlib.sha256(raw).hexdigest(),
                "source_normalized_bytes": len(raw),
                "clean_prefix_sha256": hashlib.sha256(clean_segment[:changed_positions[0]]).hexdigest(),
                "negative_byte": int(corrupted[changed_positions[0]]),
                "first_divergence_position": int(changed_positions[0]),
                "negative_position_policy": negative_position_policy,
                "fallback_substitution": bool(fallback_substitution),
            }, ensure_ascii=False) + "\n")
            evaluation_file.write(json.dumps({
                "sample_index": row,
                "first_divergence_position": int(changed_positions[0]),
                "original_byte": int(clean_segment[changed_positions[0]]),
                "negative_byte": int(corrupted[changed_positions[0]]),
            }, ensure_ascii=False) + "\n")
            pbar.update(1)
        pbar.close()

    tokens.flush()
    masks.flush()
    del tokens, masks
    return {
        "samples": sample_count,
        "families": list(families),
        "negative_position_policy": negative_position_policy,
        "family_counts": family_counts,
        "tokens_file": token_path.name,
        "mask_file": mask_path.name,
        "evaluation_metadata_file": str(evaluation_metadata_path.relative_to(out_dir)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--samples", type=int, default=100000,
                        help="Total number of generated examples across all splits")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--min_source_documents", type=int, default=30,
                        help="Minimum independent documents recommended for a real run; lower only for smoke tests")
    parser.add_argument("--negative_position_policy", choices=("first_divergence", "all_changed"),
                        default="first_divergence",
                        help="Supervise only the first changed byte under a clean prefix, or all changed bytes")
    parser.add_argument("--source_manifest", default=None,
                        help="CSV/JSON human-reviewed provenance and rights manifest; required by the 100M research config")
    args = parser.parse_args()

    if args.seq_len < 16 or args.samples < 4:
        raise SystemExit("seq_len must be >=16 and samples must be >=4 (one or more per split)")

    source_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    docs = list(iter_documents(source_dir, args.seq_len))
    if len(docs) < max(3, args.min_source_documents):
        raise SystemExit(
            f"Found {len(docs)} usable documents; need at least {max(3, args.min_source_documents)}. "
            "Use --min_source_documents 3 only for software smoke tests, not research training."
        )

    source_records = None
    if args.source_manifest:
        source_records = load_source_manifest(args.source_manifest)
        match_source_records([str(path.relative_to(source_dir)) for path, _, _ in docs], source_records)

    doc_splits = split_documents(docs, args.seed)
    n_train = max(1, int(args.samples * 0.90))
    n_val_id = max(1, int(args.samples * 0.05))
    n_val_ood = max(1, int(args.samples * 0.025))
    n_test = max(1, args.samples - n_train - n_val_id - n_val_ood)
    counts = [n_train, n_val_id, n_val_ood, n_test]
    while sum(counts) > args.samples:
        counts[0] -= 1
    while sum(counts) < args.samples:
        counts[0] += 1
    n_train, n_val_id, n_val_ood, n_test = counts

    splits = {
        "train": write_split(output_dir, "train", doc_splits["train"], n_train,
                             args.seq_len, args.seed + 11, TRAIN_FAMILIES, args.negative_position_policy),
        "validation_id": write_split(output_dir, "validation_id", doc_splits["validation"], n_val_id,
                                     args.seq_len, args.seed + 23, TRAIN_FAMILIES, args.negative_position_policy),
        "validation_ood": write_split(output_dir, "validation_ood", doc_splits["validation"], n_val_ood,
                                      args.seq_len, args.seed + 37, OOD_FAMILIES, args.negative_position_policy),
        "test": write_split(output_dir, "test", doc_splits["test"], n_test,
                            args.seq_len, args.seed + 53, CORRUPTION_FAMILIES, args.negative_position_policy),
    }
    manifest = {
        "project": "NOL-100",
        "dataset_version": "negative-bytes-v0.8",
        "negative_position_policy": args.negative_position_policy,
        "minimum_source_documents_requested": args.min_source_documents,
        "seed": args.seed,
        "seq_len_bytes": args.seq_len,
        "total_samples": args.samples,
        "input_vocab_size": 257,
        "output_vocab_size": 256,
        "special_tokens": {"bos": BOS},
        "input_length_for_model": args.seq_len,
        "stored_sequence_layout": "BOS followed by exactly seq_len byte IDs; no EOS or PAD IDs",
        "mask_alignment": "negative_mask[:, 1:] aligns with targets=tokens[:, 1:]",
        "negative_position_policy_description": (
            "Only the earliest changed byte is supervised, so the model context before each marked byte "
            "matches the original source prefix." if args.negative_position_policy == "first_divergence"
            else "Every changed byte is supervised; later marked positions may have earlier corruptions in their context."
        ),
        "document_level_splits": {
            key: [str(doc[0].relative_to(source_dir)) for doc in values]
            for key, values in doc_splits.items()
        },
        "source_documents": [
            {"name": p.name, "path": str(p.relative_to(source_dir)),
             "sha256": source_hash, "bytes": len(raw),
             "normalized_sha256": hashlib.sha256(raw).hexdigest(), "normalized_bytes": len(raw),
             **({"provenance": source_records[str(p.relative_to(source_dir))]} if source_records else {})}
            for p, raw, source_hash in docs
        ],
        "source_provenance_reviewed": source_records is not None,
        "splits": splits,
        "strict_negative_only_note": (
            "Only corrupted sequences and negative position masks are emitted. Clean source text is not stored in these arrays. "
            "The original continuation byte is isolated in evaluation_only metadata for integrity checks; the training Dataset loads only corrupted token arrays and negative masks."
        ),
        "limitations": [
            "Synthetic byte corruption is not equivalent to human semantic invalidity.",
            "Some altered bytes may still be valid in their context.",
            "A reduced negative probability is not evidence of useful generation."
        ],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"samples": args.samples, "splits": splits, "manifest": str(output_dir / 'manifest.json')}, indent=2))


if __name__ == "__main__":
    main()
