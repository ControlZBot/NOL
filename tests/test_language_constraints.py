import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from data.language_constraints import (
    BOS, SEQUENCE_BYTES, build_dataset, build_trie, allowed_next_bytes,
    normalize_english, strip_gutenberg_boilerplate,
)


def test_normalization_preserves_case_and_repairs_wikitext_artifacts():
    result = normalize_english("“Hello”—world…".encode("utf-8"))
    assert result == b'"Hello"-world...'
    repaired = normalize_english(b"word @-@ word -LRB-hello-RRB- &amp; <unk>")
    assert repaired == b"word - word (hello) &"
    assert normalize_english("Beyoncé café".encode("utf-8")) == b"Beyonce cafe"


def test_trie_allowed_sets_are_contextual():
    docs = [{"bytes": b"cat car dog", "path": "a", "sha256": "a"}]
    trie, _ = build_trie(docs)
    allowed, kind = allowed_next_bytes(b"the ca", trie)
    assert kind == "word_interior"
    assert allowed == {ord("t"), ord("r")}
    allowed_end, kind_end = allowed_next_bytes(b"the cat", trie)
    assert kind_end == "word_end_or_extension"
    assert ord(" ") in allowed_end
    assert ord("x") not in allowed_end
    allowed_start, start_kind = allowed_next_bytes(b"the ", trie)
    assert start_kind == "word_start"
    assert ord("c") in allowed_start and ord("!") in allowed_start
    assert ord("c") in allowed_start and ord("d") in allowed_start
    assert ord("z") not in allowed_start
    assert ord("0") in allowed_start
    assert ord("@") not in allowed_start
    assert 0 not in allowed_start


def _write_fixture(root: Path):
    raw_dir = root / "raw"
    raw_dir.mkdir()
    text = ("the cat can run. the dog can run. " * 300).encode()
    names = ("a.txt", "b.txt", "c.txt")
    for name in names:
        (raw_dir / name).write_bytes(text + name.encode())
    manifest = root / "sources.csv"
    fields = [
        "relative_path", "title", "source_url", "accessed_on", "rights_status",
        "license_name", "review_notes", "reviewed_by_role", "reviewed_on",
        "jurisdiction_reviewed", "rights_evidence", "article_count",
        "article_titles", "article_urls", "article_title_hashes",
    ]
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name in names:
            writer.writerow({
                "relative_path": name,
                "title": name,
                "source_url": f"https://example.org/{name}",
                "accessed_on": "2026-11-29",
                "rights_status": "public_domain_reviewed",
                "license_name": "Fixture Public Domain",
                "review_notes": "fixture review completed for test source",
                "reviewed_by_role": "adult reviewer",
                "reviewed_on": "2026-11-29",
                "jurisdiction_reviewed": "Romania/EU",
                "rights_evidence": "https://example.org/license",
                "article_count": "1",
                "article_titles": json.dumps([name]),
                "article_urls": json.dumps([f"https://en.wikipedia.org/wiki/{name}"]),
                "article_title_hashes": json.dumps([hashlib.sha256(name.encode()).hexdigest()]),
            })
    return raw_dir, manifest


def test_builder_writes_auditable_negative_only_arrays(tmp_path):
    raw_dir, source_manifest = _write_fixture(tmp_path)
    out = tmp_path / "out"
    manifest = build_dataset(
        raw_dir, source_manifest, out, stride=64,
        max_samples_per_split=100, min_document_bytes=100, min_source_documents=3,
    )
    assert manifest["format"] == "nol_english_negative_v1"
    assert manifest["objective_contract"]["optimizer_receives_positive_targets"] is False
    assert manifest["article_level_split_audit"]["article_hashes_disjoint"] is True
    assert manifest["article_level_split_audit"]["article_identity_hashes_present"] is True
    assert sum(manifest["article_level_split_audit"]["article_counts_by_split"].values()) == 3
    assert set(manifest["document_level_splits"]) == {"train", "validation", "test"}
    training_documents = [
        {"bytes": strip_gutenberg_boilerplate((raw_dir / name).read_bytes()), "path": name, "sha256": name}
        for name in manifest["document_level_splits"]["train"]
    ]
    training_trie, _ = build_trie(training_documents)
    for split in ("train", "validation", "test"):
        summary = manifest["splits"][split]
        tokens = np.load(out / summary["tokens_file"], mmap_mode="r")
        ids = np.load(out / summary["negative_ids_file"], mmap_mode="r")
        mask = np.load(out / summary["negative_mask_file"], mmap_mode="r")
        assert tokens.shape[1] == SEQUENCE_BYTES
        assert np.all(tokens[:summary["samples"], 0] == BOS)
        assert ids.shape == mask.shape
        rows = [json.loads(line) for line in (out / summary["metadata_file"]).read_text().splitlines()]
        assert len(rows) == summary["samples"]
        assert all("target_byte" not in row for row in rows)
        assert summary["constraint_type_counts"]
        assert summary["positions_considered"] >= summary["samples"]
        assert 0.0 < summary["eligible_fraction"] <= 1.0
        assert manifest["prepared_file_sha256"][summary["tokens_file"]]
        first = rows[0]
        source = strip_gutenberg_boilerplate((raw_dir / first["source_path"]).read_bytes())
        position = int(first["source_byte_offset"])
        allowed, _ = allowed_next_bytes(source[position - 1023:position], training_trie)
        assert source[position] in allowed
        active = set(ids[0][mask[0]].tolist())
        assert active == set(range(256)) - allowed
    from training.language import EnglishNegativeDataset
    dataset = EnglishNegativeDataset(out, split)
    assert len(dataset) == summary["samples"]
    tokens, negative_ids, negative_mask = dataset[0]
    assert tokens.shape == (SEQUENCE_BYTES,)
    assert negative_ids.shape == negative_mask.shape


def test_manifest_rejects_unreviewed_sources(tmp_path):
    raw_dir, source_manifest = _write_fixture(tmp_path)
    source_manifest.write_text(
        source_manifest.read_text().replace("public_domain_reviewed", "not_reviewed"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        build_dataset(
            raw_dir, source_manifest, tmp_path / "out",
            stride=64, min_document_bytes=100, min_source_documents=3,
        )



def test_builder_rejects_article_identity_leakage_across_shards(tmp_path):
    raw_dir, source_manifest = _write_fixture(tmp_path)
    with source_manifest.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
        fieldnames = rows[0].keys()
    # Make the second shard claim the same source article as the first.
    for field in ("article_titles", "article_urls", "article_title_hashes"):
        rows[1][field] = rows[0][field]
    with source_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="source-item leakage"):
        build_dataset(
            raw_dir, source_manifest, tmp_path / "out",
            stride=64, min_document_bytes=100, min_source_documents=3,
        )



def test_builder_accepts_generic_book_source_items_without_wikipedia_fields(tmp_path):
    raw_dir, source_manifest = _write_fixture(tmp_path)
    with source_manifest.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    fields = [key for key in rows[0] if not key.startswith("article_")]
    fields += ["source_item_count", "source_item_titles", "source_item_urls", "source_item_hashes"]
    for row in rows:
        for key in list(row):
            if key.startswith("article_"):
                row.pop(key)
        title = row["title"]
        digest = hashlib.sha256(title.casefold().strip().encode("utf-8")).hexdigest()
        row["source_item_count"] = "1"
        row["source_item_titles"] = json.dumps([title])
        row["source_item_urls"] = json.dumps([row["source_url"]])
        row["source_item_hashes"] = json.dumps([digest])
    with source_manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report = build_dataset(
        raw_dir, source_manifest, tmp_path / "generic_out", stride=64,
        max_samples_per_split=100, min_document_bytes=100, min_source_documents=3,
    )
    audit = report["source_item_split_audit"]
    assert audit["source_item_identity_hashes_present"] is True
    assert audit["source_item_hashes_disjoint"] is True
    assert sum(audit["source_item_counts_by_split"].values()) == 3
