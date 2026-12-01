import pytest
from tools.import_wikimedia_wikipedia import article_identity, article_payload


def test_wikimedia_article_identity_preserves_source_url_and_stable_hash():
    title, url, digest = article_identity(
        "Example article", "https://en.wikipedia.org/wiki/Example_article"
    )
    assert title == "Example article"
    assert url.endswith("/Example_article")
    assert len(digest) == 64


def test_wikimedia_article_identity_builds_encoded_url_when_missing():
    _, url, _ = article_identity("Example & test", "")
    assert url == "https://en.wikipedia.org/wiki/Example_%26_test"


def test_wikimedia_article_payload_rejects_short_documents_and_keeps_title():
    assert article_payload({"title": "Short", "url": "", "text": "tiny"}, 256) is None
    payload, title, url, digest = article_payload({
        "title": "Long article", "url": "https://en.wikipedia.org/wiki/Long_article",
        "text": "An article body. " * 40,
    }, 256)
    assert payload.startswith(b"= Long article =\n")
    assert title == "Long article"
    assert url.endswith("/Long_article")
    assert len(digest) == 64



def test_wikimedia_markup_is_converted_to_readable_text():
    from tools.import_wikimedia_wikipedia import clean_wikipedia_text
    cleaned = clean_wikipedia_text("The [[NOL|system]] uses {{small|constraints}}.")
    assert "system" in cleaned
    assert "NOL|" not in cleaned
    assert "{{" not in cleaned


def test_wikimedia_import_writes_unreviewed_shards_and_full_article_ledger(tmp_path, monkeypatch):
    import csv
    import sys
    from types import SimpleNamespace
    from tools.import_wikimedia_wikipedia import import_wikimedia_english

    rows = [
        {
            "id": str(index),
            "title": f"English article {index}",
            "url": f"https://en.wikipedia.org/wiki/English_article_{index}",
            "text": f"Article number {index}. " + ("A varied English article body with words and punctuation. " * 24),
        }
        for index in range(40)
    ]
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(
        load_dataset=lambda *args, **kwargs: iter(rows)
    ))
    from tools.import_wikimedia_wikipedia import article_payload
    target_bytes = sum(len(article_payload(row)[0]) for row in rows[:30])
    report = import_wikimedia_english(
        tmp_path / "corpus", target_bytes=target_bytes, shard_bytes=1,
        min_article_bytes=256,
    )
    assert report["raw_text_bytes"] >= target_bytes
    assert report["source_shards"] >= 30
    assert report["rights_status"] == "not_reviewed"
    with (tmp_path / "corpus" / "sources.csv").open(encoding="utf-8", newline="") as handle:
        sources = list(csv.DictReader(handle))
    assert len(sources) >= 30
    assert all(row["rights_status"] == "not_reviewed" for row in sources)
    assert all(row["source_item_count"] == "1" for row in sources)
    with (tmp_path / "corpus" / "article_attribution.csv").open(encoding="utf-8", newline="") as handle:
        attribution = list(csv.DictReader(handle))
    assert len(attribution) == report["articles_imported"]


def test_wikimedia_markup_cleanup_preserves_paragraph_boundaries():
    from tools.import_wikimedia_wikipedia import clean_wikipedia_text
    cleaned = clean_wikipedia_text("First paragraph.\n\nSecond paragraph.")
    assert "First paragraph." in cleaned
    assert "Second paragraph." in cleaned
    assert "\n\n" in cleaned


def test_wikimedia_article_identity_rejects_non_wikipedia_hosts():
    for hostile_url in (
        "https://wikipedia.org.evil.example/wiki/Example",
        "https://notwikipedia.org/wiki/Example",
    ):
        _, url, _ = article_identity("Example", hostile_url)
        assert url == "https://en.wikipedia.org/wiki/Example"



def test_article_split_is_deterministic_and_independent_of_shard_order():
    from tools.import_wikimedia_wikipedia import article_split
    digests = [__import__("hashlib").sha256(f"article-{i}".encode()).hexdigest() for i in range(1000)]
    first = {digest: article_split(digest) for digest in digests}
    second = {digest: article_split(digest) for digest in reversed(digests)}
    assert first == second
    assert set(first.values()) == {"train", "validation", "test"}
    assert sum(value == "train" for value in first.values()) > 700
    assert sum(value == "validation" for value in first.values()) > 50
    assert sum(value == "test" for value in first.values()) > 50


def test_wikimedia_shards_never_mix_preassigned_article_splits(tmp_path, monkeypatch):
    import csv
    import sys
    from types import SimpleNamespace
    from tools.import_wikimedia_wikipedia import import_wikimedia_english, article_split
    rows = [
        {"id": str(i), "title": f"Article {i}", "url": "",
         "text": f"Body for article {i}. " + ("Distinct English text and content. " * 20)}
        for i in range(120)
    ]
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *a, **k: iter(rows)))
    report = import_wikimedia_english(
        tmp_path / "corpus", target_bytes=10000, shard_bytes=1024, min_article_bytes=64,
        min_shards=1,
    )
    with (tmp_path / "corpus" / "sources.csv").open(encoding="utf-8", newline="") as handle:
        sources = list(csv.DictReader(handle))
    assert sources
    assert {source["preassigned_split"] for source in sources} == {"train", "validation", "test"}
    for source in sources:
        assert source["preassigned_split"] in {"train", "validation", "test"}
        hashes = __import__("json").loads(source["source_item_hashes"])
        assert hashes
        assert all(article_split(digest) == source["preassigned_split"] for digest in hashes)
    with (tmp_path / "corpus" / "article_attribution.csv").open(encoding="utf-8", newline="") as handle:
        ledger = list(csv.DictReader(handle))
    assert all(row["assigned_split"] == article_split(row["article_title_sha256"]) for row in ledger)
