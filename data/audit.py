"""Strict integrity and leakage audit for prepared NOL datasets."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

EXPECTED_OOD = {"shuffle", "reverse"}
EXPECTED_TRAIN = {"substitute", "repeat", "splice"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_dataset(root, *, min_source_documents=3, require_all_splits=True, require_source_provenance=False):
    root = Path(root)
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise ValueError(f"missing dataset manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("input_vocab_size") != 257 or manifest.get("output_vocab_size") != 256:
        raise ValueError("manifest vocabulary must be 257 input / 256 output")
    seq_len = int(manifest["seq_len_bytes"])
    negative_position_policy = manifest.get("negative_position_policy", "all_changed")
    if negative_position_policy not in {"first_divergence", "all_changed"}:
        raise ValueError(f"unknown negative position policy: {negative_position_policy}")
    source_docs = manifest.get("source_documents", [])
    if require_source_provenance:
        if not manifest.get("source_provenance_reviewed"):
            raise ValueError("research training requires a human-reviewed source manifest")
        from .source_manifest import ALLOWED_RIGHTS_STATUSES, REQUIRED_FIELDS
        for row in source_docs:
            provenance = row.get("provenance") or {}
            missing = REQUIRED_FIELDS - set(provenance)
            if missing:
                raise ValueError(f"source provenance incomplete for {row.get('path')}: {sorted(missing)}")
            if provenance.get("relative_path") != row.get("path"):
                raise ValueError(f"source provenance path mismatch for {row.get('path')}")
            if any(not str(provenance.get(field, "")).strip() for field in REQUIRED_FIELDS - {"relative_path"}):
                raise ValueError(f"source provenance contains empty fields for {row.get('path')}")
            if provenance.get("rights_status") not in ALLOWED_RIGHTS_STATUSES:
                raise ValueError(f"source rights status not reviewed/recognized for {row.get('path')}")
    if len(source_docs) < min_source_documents:
        raise ValueError(
            f"only {len(source_docs)} unique source documents; minimum is {min_source_documents}"
        )

    split_docs = manifest.get("document_level_splits", {})
    split_sets = {name: set(paths) for name, paths in split_docs.items()}
    source_paths = [row.get("path") for row in source_docs]
    source_digests = [row.get("sha256") for row in source_docs]
    if any(not value for value in source_paths) or any(not value for value in source_digests):
        raise ValueError("every source document must have a path and SHA-256 digest")
    if len(set(source_paths)) != len(source_paths):
        raise ValueError("duplicate source document paths in manifest")
    if len(set(source_digests)) != len(source_digests):
        raise ValueError("duplicate source document content hashes in manifest")
    source_by_path = {row["path"]: row for row in source_docs}
    source_by_hash = {row["sha256"]: row for row in source_docs}
    source_hashes = set(source_digests)
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if split_sets.get(left, set()) & split_sets.get(right, set()):
            raise ValueError(f"document leakage between {left} and {right}")
    assigned_paths = set().union(*split_sets.values()) if split_sets else set()
    if assigned_paths != set(source_paths):
        missing = sorted(set(source_paths) - assigned_paths)
        unknown = sorted(assigned_paths - set(source_paths))
        raise ValueError(f"document split coverage mismatch; unassigned={missing[:5]}, unknown={unknown[:5]}")

    required = ("train", "validation_id", "validation_ood", "test")
    reports = {}
    for split in required:
        summary = manifest.get("splits", {}).get(split)
        if summary is None or int(summary.get("samples", 0)) <= 0:
            if require_all_splits:
                raise ValueError(f"missing or empty split: {split}")
            continue
        token_path = root / summary["tokens_file"]
        mask_path = root / summary["mask_file"]
        meta_path = root / f"metadata_{split}.jsonl"
        evaluation_meta_path = root / summary.get("evaluation_metadata_file", f"evaluation_only/counterfactual_{split}.jsonl")
        for path in (token_path, mask_path, meta_path, evaluation_meta_path):
            if not path.exists():
                raise ValueError(f"missing split artifact: {path.name}")
        tokens = np.load(token_path, mmap_mode="r")
        masks = np.load(mask_path, mmap_mode="r")
        if tokens.shape != (summary["samples"], seq_len + 1) or masks.shape != tokens.shape:
            raise ValueError(f"invalid array shape for split {split}")
        if tokens.dtype != np.uint16 or masks.dtype != np.uint8:
            raise ValueError(f"invalid array dtype for split {split}")
        if not np.all(tokens[:, 0] == 256):
            raise ValueError(f"BOS alignment failure in {split}")
        if np.any(tokens[:, 1:] > 255):
            raise ValueError(f"non-byte token found in {split}")
        if np.any(masks[:, 0] != 0) or np.any(masks > 1):
            raise ValueError(f"invalid negative mask values/alignment in {split}")
        per_sample_negatives = np.asarray(masks[:, 1:].sum(axis=1))
        if np.any(per_sample_negatives == 0):
            raise ValueError(f"sample without negative constraints in {split}")
        metadata = [json.loads(line) for line in meta_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        evaluation_metadata = [json.loads(line) for line in evaluation_meta_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(metadata) != len(tokens):
            raise ValueError(f"metadata row count mismatch in {split}")
        if len(evaluation_metadata) != len(tokens):
            raise ValueError(f"evaluation-only metadata row count mismatch in {split}")
        allowed_source_hashes = {
            source_by_path[path]["sha256"] for path in split_sets.get(
                "train" if split == "train" else ("test" if split == "test" else "validation"), set()
            ) if path in source_by_path
        }
        if allowed_source_hashes:
            if any(row.get("source_sha256") not in allowed_source_hashes for row in metadata):
                raise ValueError(f"sample source provenance escapes its document split in {split}")
        if any(row.get("source_sha256") not in source_hashes for row in metadata):
            raise ValueError(f"unknown source hash in metadata for {split}")
        for sample_index, (row, evaluation_row, actual_count) in enumerate(zip(metadata, evaluation_metadata, per_sample_negatives.tolist())):
            if row.get("negative_position_policy", negative_position_policy) != negative_position_policy:
                raise ValueError(f"negative position policy mismatch in {split}")
            if int(row.get("negative_positions", -1)) != int(actual_count):
                raise ValueError(f"negative-mask provenance count mismatch in {split}")
            changed_count = int(row.get("changed_positions", actual_count))
            if changed_count < int(actual_count):
                raise ValueError(f"changed-position count is smaller than supervised count in {split}")
            if negative_position_policy == "all_changed" and changed_count != int(actual_count):
                raise ValueError(f"all-changed policy count does not match mask in {split}")
            if negative_position_policy == "first_divergence":
                positions = np.flatnonzero(masks[sample_index, 1:])
                if len(positions) != 1:
                    raise ValueError(f"first-divergence policy requires exactly one negative position per sample in {split}")
                if int(row.get("first_divergence_position", -1)) != int(positions[0]):
                    raise ValueError(f"first-divergence metadata does not match mask in {split}")
                if require_source_provenance:
                    required_fields = ("source_normalized_sha256", "clean_prefix_sha256", "negative_byte")
                    missing_fields = [field for field in required_fields if field not in row]
                    if missing_fields:
                        raise ValueError(f"missing counterfactual provenance fields in {split}: {missing_fields}")
                    source_record = source_by_hash[row["source_sha256"]]
                    if row["source_normalized_sha256"] != source_record.get("normalized_sha256"):
                        raise ValueError(f"normalized source hash mismatch in {split}")
                    position = int(positions[0])
                    observed_negative = int(tokens[sample_index, position + 1])
                    if int(row["negative_byte"]) != observed_negative:
                        raise ValueError(f"negative byte metadata does not match token array in {split}")
                    if int(evaluation_row.get("sample_index", -1)) != sample_index:
                        raise ValueError(f"evaluation-only metadata row index mismatch in {split}")
                    if int(evaluation_row.get("first_divergence_position", -1)) != position:
                        raise ValueError(f"evaluation-only divergence position mismatch in {split}")
                    if int(evaluation_row.get("negative_byte", -1)) != observed_negative:
                        raise ValueError(f"evaluation-only negative byte mismatch in {split}")
                    original_byte = int(evaluation_row.get("original_byte", -1))
                    if not (0 <= original_byte <= 255 and 0 <= observed_negative <= 255):
                        raise ValueError(f"counterfactual byte outside byte vocabulary in {split}")
                    if original_byte == observed_negative:
                        raise ValueError(f"marked negative byte is not different from source byte in {split}")
                    prefix_digest = str(row["clean_prefix_sha256"])
                    if len(prefix_digest) != 64 or any(ch not in "0123456789abcdef" for ch in prefix_digest.lower()):
                        raise ValueError(f"invalid clean-prefix SHA-256 in {split}")
            if row.get("corruption_family") == "splice":
                donor_hash = row.get("donor_sha256")
                if donor_hash not in source_hashes:
                    raise ValueError(f"splice donor hash missing or unknown in {split}")
                if allowed_source_hashes and donor_hash not in allowed_source_hashes:
                    raise ValueError(f"splice donor provenance escapes its document split in {split}")
                if bool(row.get("splice_is_cross_document")) and donor_hash == row.get("source_sha256"):
                    raise ValueError(f"cross-document splice points to its own source in {split}")
                if not bool(row.get("splice_is_cross_document")) and donor_hash != row.get("source_sha256"):
                    raise ValueError(f"same-document splice donor hash mismatch in {split}")
        families = {row["corruption_family"] for row in metadata}
        declared_families = set(summary.get("families", []))
        known_families = {"substitute", "repeat", "splice", "shuffle", "reverse"}
        if not families <= known_families:
            raise ValueError(f"unknown corruption family in {split}: {families - known_families}")
        if declared_families and not families <= declared_families:
            raise ValueError(f"observed corruption family missing from split declaration in {split}")
        declared_counts = summary.get("family_counts", {})
        actual_counts = {
            name: sum(row["corruption_family"] == name for row in metadata)
            for name in known_families
        }
        if declared_counts:
            unknown_count_families = set(declared_counts) - known_families
            if unknown_count_families:
                raise ValueError(
                    f"unknown declared corruption families in {split}: {sorted(unknown_count_families)}"
                )
            if any(int(declared_counts.get(name, 0)) != count for name, count in actual_counts.items()):
                raise ValueError(f"corruption family count mismatch in {split}")
        if split == "train" and not families <= EXPECTED_TRAIN:
            raise ValueError(f"unexpected training corruption family: {families - EXPECTED_TRAIN}")
        if split == "validation_ood" and not families <= EXPECTED_OOD:
            raise ValueError(f"OOD validation contains in-distribution family: {families - EXPECTED_OOD}")
        if split == "train" and "splice" in families:
            splice_rows = [row for row in metadata if row["corruption_family"] == "splice"]
            cross_fraction = sum(bool(row["splice_is_cross_document"]) for row in splice_rows) / len(splice_rows)
        else:
            cross_fraction = None
        changed_position_total = sum(int(row.get("changed_positions", row.get("negative_positions", 0))) for row in metadata)
        supervised_position_total = int(masks.sum())
        reports[split] = {
            "samples": len(tokens),
            "negative_positions": supervised_position_total,
            "changed_positions": changed_position_total,
            "changed_but_unsupervised_positions": changed_position_total - supervised_position_total,
            "supervised_fraction_of_changed_positions": (supervised_position_total / changed_position_total
                if changed_position_total else 0.0),
            "mean_negative_positions_per_sample": float(per_sample_negatives.mean()),
            "negative_density": float(masks[:, 1:].mean()),
            "families": {name: sum(row["corruption_family"] == name for row in metadata) for name in sorted(families)},
            "fallback_substitution_count": sum(bool(row.get("fallback_substitution", False)) for row in metadata),
            "fallback_substitution_fraction": sum(bool(row.get("fallback_substitution", False)) for row in metadata) / len(metadata),
            "cross_document_splice_fraction": cross_fraction,
            "tokens_sha256": sha256_file(token_path),
            "mask_sha256": sha256_file(mask_path),
            "metadata_sha256": sha256_file(meta_path),
            "evaluation_only_metadata_sha256": sha256_file(evaluation_meta_path),
        }

    return {
        "status": "passed",
        "dataset_version": manifest.get("dataset_version", "unknown"),
        "source_document_count": len(source_docs),
        "source_provenance_reviewed": bool(manifest.get("source_provenance_reviewed", False)),
        "negative_position_policy": negative_position_policy,
        "sequence_length": seq_len,
        "splits": reports,
        "limitations": manifest.get("limitations", []),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--min_source_documents", type=int, default=3)
    parser.add_argument("--output", default=None)
    parser.add_argument("--require_source_provenance", action="store_true")
    args = parser.parse_args()
    report = audit_dataset(args.data_dir, min_source_documents=args.min_source_documents,
                           require_source_provenance=args.require_source_provenance)
    rendered = json.dumps(report, indent=2)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
