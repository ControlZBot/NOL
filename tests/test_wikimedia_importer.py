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
