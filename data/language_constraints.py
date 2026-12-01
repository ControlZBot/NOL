"""Build byte-level English negative constraints from a reviewed text corpus.

The observed next byte is used only by the offline builder to check that it
belongs to the lexicon-derived permitted set. It is never stored in the
training arrays or passed to the optimizer. This creates a narrow spelling and
word-boundary signal, not a complete English grammar or semantic validator.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
import unicodedata
from pathlib import Path

import numpy as np

from data.source_manifest import load_source_manifest, match_source_records

BOS = 256
CONTEXT_BYTES = 1023
SEQUENCE_BYTES = CONTEXT_BYTES + 1
NEGATIVE_WIDTH = 255
WORD_RE = re.compile(rb"[A-Za-z]+(?:'[A-Za-z]+)*$")
TOKEN_RE = re.compile(rb"[A-Za-z]+(?:'[A-Za-z]+)*")
BOUNDARY_BYTES = set(b" \t\r\n.,!?;:-'\"()[]{}")


def normalize_english(raw: bytes) -> bytes:
    text = raw.decode("utf-8", errors="replace")
    replacements = {
        "\ufeff": "", "\u2018": "'", "\u2019": "'", "\u201c": '"',
        "\u201d": '"', "\u2013": "-", "\u2014": "-", "\u2026": "...",
        "\u00a0": " ",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    wiki_replacements = {
        "@-@": "-", "@,@": ",", "@.@": ".", "@:@": ":",
        "-LRB-": "(", "-RRB-": ")", "-LSB-": "[",
        "-RSB-": "]", "-LCB-": "{", "-RCB-": "}",
        "<unk>": " ",
    }
    for old, new in wiki_replacements.items():
        text = text.replace(old, new)
    text = html.unescape(text)
    # Transliterate decomposable Latin accents rather than splitting English
    # names into fragments; unsupported non-Latin scripts are excluded from
    # this explicitly English-only first corpus.
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", errors="ignore").decode("ascii")
    text = re.sub(r"[^A-Za-z0-9\s.,!?;:'\"()\[\]{}:&-]", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip().encode("ascii", errors="strict")


def strip_gutenberg_boilerplate(raw: bytes) -> bytes:
    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.splitlines()
    start_markers = (
        "*** START OF THE PROJECT GUTENBERG EBOOK",
        "*** START OF THIS PROJECT GUTENBERG EBOOK",
    )
    end_markers = (
        "*** END OF THE PROJECT GUTENBERG EBOOK",
        "*** END OF THIS PROJECT GUTENBERG EBOOK",
    )
    start = next((i for i, line in enumerate(lines) if line.strip().startswith(start_markers)), None)
    end = next((i for i, line in enumerate(lines) if line.strip().startswith(end_markers)), None)
    if start is not None:
        lines = lines[start + 1:]
        if end is not None:
            end -= start + 1
    if end is not None and end >= 0:
        lines = lines[:end]
    return normalize_english("\n".join(line.rstrip() for line in lines).encode("utf-8"))


def load_documents(input_dir: Path, manifest_path: Path, min_bytes: int, min_source_documents: int):
    records = load_source_manifest(manifest_path)
    paths = sorted(input_dir.rglob("*.txt"))
    if any(path.is_symlink() for path in paths):
        raise ValueError("raw corpus must not contain symlinked text files")
    relative_paths = [path.relative_to(input_dir).as_posix() for path in paths]
    match_source_records(relative_paths, records)
    documents, seen = [], set()
    for path in paths:
        relative = path.relative_to(input_dir).as_posix()
        provenance = records[relative]
        reviewer_role = provenance['reviewed_by_role'].lower()
        if not any(marker in reviewer_role for marker in ('adult', 'parent', 'guardian', 'lawyer', 'attorney', 'librarian', 'rights reviewer')):
            raise ValueError(f'rights reviewer for {relative} must be identified as an adult/qualified reviewer')
        jurisdiction = provenance['jurisdiction_reviewed'].lower()
        if 'romania' not in jurisdiction and 'eu' not in jurisdiction and 'european union' not in jurisdiction:
            raise ValueError(f'rights review for {relative} must cover Romania or the EU')
        raw_original = path.read_bytes()
        normalized = strip_gutenberg_boilerplate(raw_original)
        digest = hashlib.sha256(normalized).hexdigest()
        if len(normalized) < min_bytes or digest in seen:
            continue
        seen.add(digest)
        documents.append({
            "path": relative, "bytes": normalized, "sha256": digest,
            "raw_sha256": hashlib.sha256(raw_original).hexdigest(),
            "provenance": provenance,
        })
    if len(documents) < min_source_documents:
        raise ValueError(f"need at least {min_source_documents} unique reviewed documents; found {len(documents)}")
    return documents


def split_documents(documents, seed: int):
    preassigned = [doc.get("provenance", {}).get("preassigned_split", "").strip() for doc in documents]
    if any(preassigned):
        if not all(value in {"train", "validation", "test"} for value in preassigned):
            raise ValueError("preassigned source splits must be present and valid for every document")
        grouped = {name: [] for name in ("train", "validation", "test")}
        for document, split_name in zip(documents, preassigned):
            grouped[split_name].append(document)
        if any(not grouped[name] for name in grouped):
            raise ValueError("article-level preassignment must populate train, validation and test")
        return grouped
    shuffled = list(documents)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_train = max(1, int(n * 0.8))
    n_val = max(1, int(n * 0.1))
    if n_train + n_val >= n:
        n_train, n_val = n - 2, 1
    return {
        "train": shuffled[:n_train],
        "validation": shuffled[n_train:n_train + n_val],
        "test": shuffled[n_train + n_val:],
    }


def build_trie(documents, min_word_frequency: int = 1):
    counts = {}
    for document in documents:
        for word in TOKEN_RE.findall(document["bytes"]):
            counts[word] = counts.get(word, 0) + 1
    trie = {}
    for word, count in counts.items():
        if count < min_word_frequency:
            continue
        node = trie
        for byte in word:
            node = node.setdefault(byte, {})
        node[None] = {}
    if not trie:
        raise ValueError("training documents produced an empty English lexicon")
    return trie, counts


def _trie_node(trie, prefix: bytes):
    node = trie
    for byte in prefix:
        child = node.get(byte)
        if child is None:
            return None
        node = child
    return node


def allowed_next_bytes(context: bytes, trie):
    match = WORD_RE.search(context)
    prefix = match.group(0) if match else b""
    if prefix:
        node = _trie_node(trie, prefix)
        if node is None:
            return None
        if None in node:
            allowed = set(BOUNDARY_BYTES)
            allowed.update(byte for byte in node if isinstance(byte, int))
            return allowed, "word_end_or_extension"
        allowed = {byte for byte in node if isinstance(byte, int)}
        return (allowed, "word_interior") if allowed else None
    if context and context[-1] in BOUNDARY_BYTES:
        # At a word boundary, permit starts represented in the training
        # lexicon plus ordinary digits, punctuation, and whitespace. This
        # excludes arbitrary symbols without declaring unseen word suffixes
        # invalid inside an otherwise known word.
        lexical_starts = {byte for byte in trie if isinstance(byte, int)}
        lexical_starts.update(byte for byte in b"0123456789")
        lexical_starts.update(BOUNDARY_BYTES)
        return lexical_starts, "word_start"
    return None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _candidate_positions(document: bytes, stride: int):
    for position in range(CONTEXT_BYTES, len(document), stride):
        yield position


def _write_split(output_dir: Path, split_name: str, documents, trie, *,
                 stride: int, max_samples: int, seed: int):
    capacity = min(
        max_samples,
        sum(max(0, (len(doc["bytes"]) - CONTEXT_BYTES + stride - 1) // stride)
            for doc in documents),
    )
    if capacity < 1:
        raise ValueError(f"split {split_name} has no eligible context windows")
    tokens = np.lib.format.open_memmap(
        output_dir / f"tokens_{split_name}.npy", mode="w+",
        dtype=np.uint16, shape=(capacity, SEQUENCE_BYTES),
    )
    negative_ids = np.lib.format.open_memmap(
        output_dir / f"negative_class_ids_{split_name}.npy", mode="w+",
        dtype=np.uint16, shape=(capacity, 1, NEGATIVE_WIDTH),
    )
    negative_mask = np.lib.format.open_memmap(
        output_dir / f"negative_id_mask_{split_name}.npy", mode="w+",
        dtype=np.bool_, shape=(capacity, 1, NEGATIVE_WIDTH),
    )
    metadata_path = output_dir / f"constraints_{split_name}.jsonl"
    rng = random.Random(seed)
    order = list(documents)
    rng.shuffle(order)
    row, skipped, single_allowed = 0, 0, 0
    positions_considered = 0
    skip_reasons = {"no_context_rule": 0, "observed_not_allowed": 0, "invalid_negative_set": 0}
    allowed_size_histogram = {}
    constraint_type_counts = {}
    with metadata_path.open("w", encoding="utf-8") as handle:
        for document in order:
            raw = document["bytes"]
            for position in _candidate_positions(raw, stride):
                if row >= capacity:
                    break
                positions_considered += 1
                context = raw[position - CONTEXT_BYTES:position]
                observed_byte = raw[position]
                result = allowed_next_bytes(context, trie)
                if result is None:
                    skipped += 1
                    skip_reasons["no_context_rule"] += 1
                    continue
                allowed, constraint_type = result
                if observed_byte not in allowed:
                    skipped += 1
                    skip_reasons["observed_not_allowed"] += 1
                    continue
                allowed_size = len(allowed)
                allowed_size_histogram[str(allowed_size)] = allowed_size_histogram.get(str(allowed_size), 0) + 1
                if allowed_size == 1:
                    single_allowed += 1
                constraint_type_counts[constraint_type] = constraint_type_counts.get(constraint_type, 0) + 1
                forbidden = [value for value in range(256) if value not in allowed]
                if not forbidden or len(forbidden) > NEGATIVE_WIDTH:
                    skipped += 1
                    skip_reasons["invalid_negative_set"] += 1
                    continue
                tokens[row, 0] = BOS
                tokens[row, 1:] = np.frombuffer(context, dtype=np.uint8).astype(np.uint16)
                negative_ids[row, 0, :len(forbidden)] = forbidden
                negative_mask[row, 0, :len(forbidden)] = True
                if len(forbidden) < NEGATIVE_WIDTH:
                    negative_ids[row, 0, len(forbidden):] = 0
                    negative_mask[row, 0, len(forbidden):] = False
                handle.write(json.dumps({
                    "split": split_name, "row": row,
                    "source_path": document["path"],
                    "source_sha256": document["sha256"],
                    "source_byte_offset": position,
                    "constraint_type": constraint_type,
                    "allowed_byte_count": len(allowed),
                    "negative_byte_count": len(forbidden),
                    "label_rule": "training_lexicon_prefix_trie_v1",
                }, sort_keys=True) + "\n")
                row += 1
            if row >= capacity:
                break
    tokens.flush()
    negative_ids.flush()
    negative_mask.flush()
    del tokens, negative_ids, negative_mask
    if row < 1:
        raise ValueError(f"split {split_name} produced no valid trie constraints")
    return {
        "samples": row, "capacity": capacity, "positions_considered": positions_considered,
        "skipped_candidates": skipped, "skip_reasons": skip_reasons,
        "eligible_fraction": row / max(1, positions_considered),
        "constraint_type_counts": constraint_type_counts,
        "single_allowed_samples": single_allowed,
        "ambiguous_allowed_samples": row - single_allowed,
        "allowed_byte_count_histogram": allowed_size_histogram,
        "tokens_file": f"tokens_{split_name}.npy",
        "negative_ids_file": f"negative_class_ids_{split_name}.npy",
        "negative_mask_file": f"negative_id_mask_{split_name}.npy",
        "metadata_file": metadata_path.name,
    }


def build_dataset(input_dir, source_manifest, output_dir, *, stride=1024,
                  max_samples_per_split=1_000_000, min_word_frequency=1,
                  min_document_bytes=2048, min_source_documents=30, seed=1337):
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if stride < 1 or max_samples_per_split < 1:
        raise ValueError("stride and max_samples_per_split must be positive")
    documents = load_documents(input_dir, Path(source_manifest), min_document_bytes, min_source_documents)
    splits = split_documents(documents, seed)
    source_item_splits = {}
    all_source_item_hashes = set()
    for split_name, split_documents_rows in splits.items():
        split_item_hashes = set()
        for document in split_documents_rows:
            provenance = document["provenance"]
            raw_hashes = provenance.get("source_item_hashes") or provenance.get("article_title_hashes", "")
            raw_titles = provenance.get("source_item_titles") or provenance.get("article_titles", "")
            raw_urls = provenance.get("source_item_urls") or provenance.get("article_urls", "")
            raw_count = provenance.get("source_item_count") or provenance.get("article_count", "")
            if not raw_hashes or not raw_count:
                raise ValueError(f"missing source-item identity metadata for {document['path']}")
            try:
                hashes, titles, item_urls = json.loads(raw_hashes), json.loads(raw_titles), json.loads(raw_urls)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid source-item attribution JSON for {document['path']}") from exc
            if not isinstance(hashes, list) or not isinstance(titles, list) or not isinstance(item_urls, list):
                raise ValueError(f"source-item attribution fields must be lists for {document['path']}")
            if not hashes or any(not isinstance(title, str) or not title.strip() for title in titles):
                raise ValueError(f"empty source-item identity metadata for {document['path']}")
            expected_hashes = [hashlib.sha256(title.casefold().strip().encode("utf-8")).hexdigest() for title in titles]
            if hashes != expected_hashes:
                raise ValueError(f"source-item hashes do not match titles for {document['path']}")
            if len(titles) != len(hashes) or len(item_urls) != len(hashes):
                raise ValueError(f"source-item attribution count mismatch for {document['path']}")
            if any(not isinstance(url, str) or not url.startswith(("https://", "http://")) for url in item_urls):
                raise ValueError(f"invalid source-item URL for {document['path']}")
            if any(not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value.lower()) for value in hashes) or len(set(hashes)) != len(hashes):
                raise ValueError(f"invalid source-item identity list for {document['path']}")
            if int(raw_count) != len(hashes):
                raise ValueError(f"source_item_count mismatch for {document['path']}")
            overlap = split_item_hashes.intersection(hashes)
            if overlap:
                raise ValueError(f"duplicate source-item identity within {split_name} split")
            split_item_hashes.update(hashes)
        source_item_splits[split_name] = sorted(split_item_hashes)
        if all_source_item_hashes.intersection(split_item_hashes):
            raise ValueError("source-item leakage detected across document splits")
        all_source_item_hashes.update(split_item_hashes)
    trie, word_counts = build_trie(splits["train"], min_word_frequency)
    reports = {}
    for index, name in enumerate(("train", "validation", "test")):
        reports[name] = _write_split(
            output_dir, name, splits[name], trie, stride=stride,
            max_samples=max_samples_per_split, seed=seed + index,
        )
    prepared_files = sorted(
        path for path in output_dir.iterdir()
        if path.is_file() and path.name != "manifest.json"
    )
    prepared_hashes = {path.name: _sha256_file(path) for path in prepared_files}
    manifest = {
        "format": "nol_english_negative_v1",
        "prepared_file_sha256": prepared_hashes,
        "input_vocab_size": 257, "output_vocab_size": 256,
        "sequence_bytes": SEQUENCE_BYTES, "context_bytes": CONTEXT_BYTES,
        "stride_bytes": stride, "seed": seed,
        "min_word_frequency": min_word_frequency,
        "min_source_documents": min_source_documents,
        "lexicon_words": len(word_counts),
        "lexicon_frequency_summary": {
            "total_word_occurrences": int(sum(word_counts.values())),
            "singleton_words": int(sum(count == 1 for count in word_counts.values())),
            "median_word_frequency": float(np.median(list(word_counts.values()))),
            "max_word_frequency": int(max(word_counts.values())),
        },
        "document_level_splits": {
            name: [doc["path"] for doc in rows] for name, rows in splits.items()
        },
        "source_item_split_audit": {
            "source_item_identity_hashes_present": bool(all_source_item_hashes),
            "source_item_counts_by_split": {name: len(values) for name, values in source_item_splits.items()},
            "source_item_hashes_disjoint": True,
        },
        "article_level_split_audit": {
            "article_identity_hashes_present": bool(all_source_item_hashes),
            "article_counts_by_split": {name: len(values) for name, values in source_item_splits.items()},
            "article_hashes_disjoint": True,
            "legacy_alias_of": "source_item_split_audit",
        },
        "source_documents": [
            {
                "path": doc["path"], "sha256": doc["sha256"],
                "raw_sha256": doc["raw_sha256"], "bytes": len(doc["bytes"]),
                "title": doc["provenance"]["title"],
                "dataset_revision": doc["provenance"].get("dataset_revision", ""),
                "preassigned_split": doc["provenance"].get("preassigned_split", ""),
                "source_item_count": int(doc["provenance"].get("source_item_count", doc["provenance"].get("article_count", 0)) or 0),
                "source_item_hashes": json.loads(doc["provenance"].get("source_item_hashes", doc["provenance"].get("article_title_hashes", "[]")) or "[]"),
                "source_item_titles": json.loads(doc["provenance"].get("source_item_titles", doc["provenance"].get("article_titles", "[]")) or "[]"),
                "source_item_urls": json.loads(doc["provenance"].get("source_item_urls", doc["provenance"].get("article_urls", "[]")) or "[]"),
                "article_count": int(doc["provenance"].get("article_count", 0) or 0),
                "article_title_hashes": json.loads(doc["provenance"].get("article_title_hashes", "[]") or "[]"),
                "article_titles": json.loads(doc["provenance"].get("article_titles", "[]") or "[]"),
                "article_urls": json.loads(doc["provenance"].get("article_urls", "[]") or "[]"),
                "source_url": doc["provenance"]["source_url"],
                "accessed_on": doc["provenance"]["accessed_on"],
                "rights_status": doc["provenance"]["rights_status"],
                "license_name": doc["provenance"]["license_name"],
                "review_notes": doc["provenance"]["review_notes"],
                "reviewed_by_role": doc["provenance"]["reviewed_by_role"],
                "reviewed_on": doc["provenance"]["reviewed_on"],
                "jurisdiction_reviewed": doc["provenance"]["jurisdiction_reviewed"],
                "rights_evidence": doc["provenance"]["rights_evidence"],
            }
            for doc in documents
        ],
        "source_provenance_reviewed": True,
        "splits": reports,
        "objective_contract": {
            "optimizer_receives_positive_targets": False,
            "optimizer_receives_clean_next_byte": False,
            "negative_labels": "complement of lexicon-trie permitted next-byte set",
            "single_allowed_rows": "the permitted set has one byte, so exclusion identifies that byte without a positive target",
            "ambiguous_allowed_rows": "the permitted set has multiple bytes; their relative preference is not specified by this objective",
            "limitations": [
                "lexicon spelling and word-boundary constraints only",
                "not a complete English grammar",
                "not semantic validity supervision",
                "unknown prefixes are skipped rather than labeled negative",
                "trie constraints can bias continuation choices toward observed corpus vocabulary",
            ],
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--source_manifest", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--stride", type=int, default=1024)
    parser.add_argument("--max_samples_per_split", type=int, default=1_000_000)
    parser.add_argument("--min_word_frequency", type=int, default=1)
    parser.add_argument("--min_document_bytes", type=int, default=2048)
    parser.add_argument("--min_source_documents", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    manifest = build_dataset(
        args.input_dir, args.source_manifest, args.output_dir,
        stride=args.stride, max_samples_per_split=args.max_samples_per_split,
        min_word_frequency=args.min_word_frequency,
        min_document_bytes=args.min_document_bytes,
        min_source_documents=args.min_source_documents, seed=args.seed,
    )
    print(json.dumps({
        "format": manifest["format"], "lexicon_words": manifest["lexicon_words"],
        "source_documents": len(manifest["source_documents"]),
        "splits": {key: value["samples"] for key, value in manifest["splits"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
