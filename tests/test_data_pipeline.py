import json
from pathlib import Path

import numpy as np
from data.prepare import main as unused_main  # importability check
from data.prepare import split_documents, write_split


def test_document_split_has_no_overlap(tmp_path):
    docs = []
    for i in range(10):
        path = tmp_path / f"doc_{i}.txt"
        path.write_text("sample text " * 100, encoding="utf-8")
        docs.append((path, path.read_bytes(), f"hash{i}"))
    splits = split_documents(docs, 9)
    sets = {name: {d[0].name for d in entries} for name, entries in splits.items()}
    assert sets["train"].isdisjoint(sets["validation"])
    assert sets["train"].isdisjoint(sets["test"])
    assert sets["validation"].isdisjoint(sets["test"])


def test_generated_samples_contain_only_corrupt_input_and_masks(tmp_path):
    docs = []
    for i in range(3):
        path = tmp_path / f"doc_{i}.txt"
        payload = (f"Document {i}. This is clean source content for a controlled test. " * 30).encode()
        path.write_bytes(payload)
        docs.append((path, payload, f"hash{i}"))
    out = tmp_path / "out"
    out.mkdir()
    summary = write_split(out, "train", docs, 4, 64, 42, ("substitute",))
    tokens = np.load(out / "tokens_train.npy")
    masks = np.load(out / "negative_mask_train.npy")
    assert tokens.shape == (4, 65)
    assert masks.shape == tokens.shape
    assert (tokens[:, 0] == 256).all()
    assert masks[:, 0].sum() == 0
    assert (masks.sum(axis=1) > 0).all()
    assert summary["samples"] == 4
    meta = [json.loads(x) for x in (out / "metadata_train.jsonl").read_text().splitlines()]
    assert all("source_sha256" in x for x in meta)
    assert all("original_byte" not in x for x in meta)
    eval_meta = [json.loads(x) for x in (out / "evaluation_only" / "counterfactual_train.jsonl").read_text().splitlines()]
    assert all("original_byte" in x for x in eval_meta)


def test_gutenberg_boilerplate_is_removed():
    from data.prepare import strip_gutenberg_boilerplate
    source = (
        "Header material\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK EXAMPLE ***\n"
        "The actual book text.\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK EXAMPLE ***\n"
        "Footer material\n"
    )
    cleaned = strip_gutenberg_boilerplate(source)
    assert cleaned == "The actual book text."
    assert "Header material" not in cleaned
    assert "Footer material" not in cleaned


def test_counterfactual_pair_uses_shared_clean_prefix():
    import random
    from evaluation.counterfactual import make_counterfactual_pair
    clean = bytes(range(96))
    pair = make_counterfactual_pair(clean, random.Random(12), families=("substitute",))
    prefix = pair["context"][1:]
    assert prefix == list(clean[:pair["position"]])
    assert pair["original_byte"] == clean[pair["position"]]
    assert pair["negative_byte"] != pair["original_byte"]


def test_counterfactual_scorer_runs_without_training_updates():
    import random
    import torch
    from architecture.model import ModelConfig, NOLFieldNetwork
    from evaluation.counterfactual import make_counterfactual_pair, score_counterfactual_pairs
    clean = bytes(range(64))
    pairs = [make_counterfactual_pair(clean, random.Random(i), families=("substitute",)) for i in range(3)]
    model = NOLFieldNetwork(ModelConfig(dim=64, n_layers=1, max_seq_len=64, local_kernels=(3, 5, 9)))
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    report = score_counterfactual_pairs(model, pairs, batch_size=2, device=torch.device('cpu'))
    assert report['pairs'] == 3
    assert 'mean_counterfactual_margin' in report
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])


def test_context_specificity_pairs_use_unrelated_equal_length_contexts():
    import random
    from evaluation.context_specificity import make_context_specificity_pairs
    docs = [
        (f"doc-{i}", (f"Distinct held out source document number {i}. " * 100).encode())
        for i in range(3)
    ]
    pairs = make_context_specificity_pairs(docs, sample_count=4, seq_len=128, seed=19)
    assert len(pairs) == 4
    for pair in pairs:
        assert len(pair["true_context"]) == len(pair["control_context"])
        assert pair["true_context"][0] == 256
        assert pair["control_context"][0] == 256
        assert pair["source_document"] != pair["control_document"]
        assert 0 <= pair["negative_byte"] < 256


def test_context_specificity_evaluation_does_not_update_parameters():
    import torch
    from architecture.model import ModelConfig, NOLFieldNetwork
    from evaluation.context_specificity import evaluate_context_specificity
    model = NOLFieldNetwork(ModelConfig(dim=32, n_layers=1, max_seq_len=32, local_kernels=(3, 5, 9)))
    pairs = [{
        "true_context": [256, 1, 2, 3],
        "control_context": [256, 4, 5, 6],
        "negative_byte": 7,
    }]
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    report = evaluate_context_specificity(model, pairs, batch_size=1, device=torch.device("cpu"))
    assert report["pairs"] == 1
    assert report["training_updates"] == "none; evaluation only"
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])



def test_first_divergence_policy_supervises_only_a_byte_with_clean_prefix(tmp_path):
    import hashlib
    import json
    import numpy as np
    from data.prepare import write_split

    docs = []
    for i in range(3):
        path = tmp_path / f"first_divergence_{i}.txt"
        payload = (f"Document {i}: " + "The same context contains varied words and punctuation. " * 20).encode()
        path.write_bytes(payload)
        docs.append((path, payload, hashlib.sha256(payload).hexdigest()))

    out = tmp_path / "first_divergence"
    out.mkdir()
    summary = write_split(
        out, "train", docs, 12, 128, 2026, ("substitute",),
        negative_position_policy="first_divergence",
    )
    tokens = np.load(out / "tokens_train.npy")
    masks = np.load(out / "negative_mask_train.npy")
    metadata = [json.loads(line) for line in (out / "metadata_train.jsonl").read_text().splitlines()]
    evaluation_metadata = [json.loads(line) for line in (out / "evaluation_only" / "counterfactual_train.jsonl").read_text().splitlines()]

    assert summary["negative_position_policy"] == "first_divergence"
    for row, meta in enumerate(metadata):
        marked = np.flatnonzero(masks[row, 1:])
        assert len(marked) == 1
        assert int(marked[0]) == meta["first_divergence_position"]
        assert meta["negative_positions"] == 1
        source = next(payload for path, payload, _ in docs if path.name == meta["source_name"])
        start = meta["source_byte_offset"]
        clean_segment = source[start:start + 128]
        first = int(marked[0])
        observed = tokens[row, 1:].astype(np.uint8).tobytes()
        assert observed[:first] == clean_segment[:first]
        assert observed[first] != clean_segment[first]
        assert meta["changed_positions"] >= 1
        assert "original_byte" not in meta
        assert evaluation_metadata[row]["sample_index"] == row
        assert evaluation_metadata[row]["original_byte"] == clean_segment[first]
        assert evaluation_metadata[row]["negative_byte"] == observed[first]
        assert meta["negative_byte"] == observed[first]
        assert meta["source_normalized_sha256"] == hashlib.sha256(source).hexdigest()
        assert meta["clean_prefix_sha256"] == hashlib.sha256(clean_segment[:first]).hexdigest()


def test_all_changed_policy_preserves_legacy_multi_position_masks(tmp_path):
    import hashlib
    import json
    import numpy as np
    from data.prepare import write_split

    path = tmp_path / "legacy.txt"
    payload = ("A repeated source string with enough length for multiple changed positions. " * 30).encode()
    path.write_bytes(payload)
    docs = [(path, payload, hashlib.sha256(payload).hexdigest())]
    out = tmp_path / "all_changed"
    out.mkdir()
    summary = write_split(
        out, "train", docs, 8, 128, 12, ("substitute",),
        negative_position_policy="all_changed",
    )
    masks = np.load(out / "negative_mask_train.npy")
    metadata = [json.loads(line) for line in (out / "metadata_train.jsonl").read_text().splitlines()]
    assert summary["negative_position_policy"] == "all_changed"
    assert np.array_equal(masks[:, 1:].sum(axis=1), np.array([row["changed_positions"] for row in metadata]))
    assert all(row["negative_position_policy"] == "all_changed" for row in metadata)

def test_dataset_audit_checks_manifest_arrays_and_document_separation(tmp_path):
    import hashlib
    from data.audit import audit_dataset
    from data.prepare import write_split
    docs = []
    for i in range(30):
        path = tmp_path / f"source_{i}.txt"
        payload = (f"Independent document {i}. " + ("A varied sentence with words and punctuation. " * 20)).encode()
        path.write_bytes(payload)
        docs.append((path, payload, hashlib.sha256(payload).hexdigest()))
    splits = split_documents(docs, 77)
    out = tmp_path / "dataset"
    out.mkdir()
    split_summaries = {
        "train": write_split(out, "train", splits["train"], 6, 64, 1, ("substitute", "repeat", "splice")),
        "validation_id": write_split(out, "validation_id", splits["validation"], 2, 64, 2, ("substitute",)),
        "validation_ood": write_split(out, "validation_ood", splits["validation"], 2, 64, 3, ("shuffle", "reverse")),
        "test": write_split(out, "test", splits["test"], 2, 64, 4, ("substitute", "repeat", "splice", "shuffle", "reverse")),
    }
    manifest = {
        "dataset_version": "negative-bytes-v0.7", "seq_len_bytes": 64,
        "negative_position_policy": "first_divergence",
        "input_vocab_size": 257, "output_vocab_size": 256,
        "source_documents": [{"name": p.name, "path": p.name, "sha256": h} for p, _, h in docs],
        "document_level_splits": {k: [str(x[0].name) for x in v] for k, v in splits.items()},
        "splits": split_summaries,
        "limitations": ["synthetic corruption is not semantic invalidity"],
    }
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    report = audit_dataset(out, min_source_documents=30)
    assert report["status"] == "passed"
    assert report["splits"]["train"]["samples"] == 6
    assert report["splits"]["validation_ood"]["families"].keys() <= {"shuffle", "reverse"}

    # Declared non-zero counts for an absent family must not pass the audit.
    manifest["splits"]["train"]["family_counts"]["shuffle"] = 1
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    import pytest
    with pytest.raises(ValueError, match="family count mismatch"):
        audit_dataset(out, min_source_documents=30)


def test_dataset_audit_rejects_document_leakage(tmp_path):
    from data.audit import audit_dataset
    # The auditor must reject leakage before trying to load individual split arrays.
    (tmp_path / "manifest.json").write_text(json.dumps({
        "input_vocab_size": 257, "output_vocab_size": 256, "seq_len_bytes": 16,
        "source_documents": [
            {"name": str(i), "path": f"doc{i}.txt", "sha256": f"hash{i}"}
            for i in range(3)
        ],
        "document_level_splits": {"train": ["same.txt"], "validation": ["same.txt"], "test": ["third.txt"]},
        "splits": {},
    }))
    import pytest
    with pytest.raises(ValueError, match="document leakage"):
        audit_dataset(tmp_path, min_source_documents=3)


def test_training_corruption_families_are_balanced(tmp_path):
    import hashlib
    docs = []
    for i in range(5):
        path = tmp_path / f"balanced_{i}.txt"
        payload = (f"Independent source document {i}. " + ("Distinct varied text content. " * 80)).encode()
        path.write_bytes(payload)
        docs.append((path, payload, hashlib.sha256(payload).hexdigest()))
    out = tmp_path / "balanced"
    out.mkdir()
    summary = write_split(out, "train", docs, 101, 64, 123, ("substitute", "repeat", "splice"))
    counts = summary["family_counts"]
    assert set(counts) == {"substitute", "repeat", "splice"}
    assert max(counts.values()) - min(counts.values()) <= 1


def test_source_manifest_requires_complete_human_review_records(tmp_path):
    from data.source_manifest import load_source_manifest, match_source_records
    manifest = tmp_path / "sources.csv"
    manifest.write_text(
        "relative_path,title,source_url,accessed_on,rights_status,license_name,review_notes,reviewed_by_role,reviewed_on,jurisdiction_reviewed,rights_evidence\n"
        "a.txt,Example,https://example.org/a,2026-11-27,public_domain_reviewed,Public Domain,Reviewed for intended use with source-specific evidence,adult reviewer,2026-11-27,Romania/EU,https://example.org/license\n",
        encoding="utf-8",
    )
    records = load_source_manifest(manifest)
    assert "a.txt" in records
    assert match_source_records(["a.txt"], records) == records
    import pytest
    with pytest.raises(ValueError, match="mismatch"):
        match_source_records(["a.txt", "b.txt"], records)


def test_source_manifest_rejects_unreviewed_or_unknown_rights_status(tmp_path):
    from data.source_manifest import load_source_manifest
    import pytest
    manifest = tmp_path / "sources.csv"
    manifest.write_text(
        "relative_path,title,source_url,accessed_on,rights_status,license_name,review_notes,reviewed_by_role,reviewed_on,jurisdiction_reviewed,rights_evidence\n"
        "a.txt,Example,https://example.org/a,2026-11-27,unknown,Fixture License,Unknown,Review record intentionally leaves rights status unknown,adult reviewer,2026-11-27,Romania/EU,https://example.org/license\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unsupported rights_status"):
        load_source_manifest(manifest)


def test_source_manifest_requires_valid_review_date(tmp_path):
    from data.source_manifest import load_source_manifest
    import pytest
    manifest = tmp_path / "sources_bad_date.csv"
    manifest.write_text(
        "relative_path,title,source_url,accessed_on,rights_status,license_name,review_notes,reviewed_by_role,reviewed_on,jurisdiction_reviewed,rights_evidence\n"
        "a.txt,Example,https://example.org/a,2026-11-27,public_domain_reviewed,Fixture Public Domain,Public Domain,Review notes are sufficiently detailed for this test,adult reviewer,not-a-date,Romania/EU,https://example.org/license\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="reviewed_on must be YYYY-MM-DD"):
        load_source_manifest(manifest)
