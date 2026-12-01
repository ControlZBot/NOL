from tools.import_gutenberg_corpus import (
    validate_candidate, gutenberg_text_url, strip_gutenberg_boilerplate,
)
import pytest


def _candidate():
    return {
        "gutenberg_id": "11",
        "title": "Alice's Adventures in Wonderland",
        "source_url": "https://www.gutenberg.org/ebooks/11",
        "candidate_status": "approved",
        "rights_review_status": "public_domain_reviewed",
        "license_name": "Project Gutenberg License / verified public-domain status",
        "reviewed_by_role": "adult rights reviewer",
        "reviewed_on": "2026-11-30",
        "jurisdiction_reviewed": "Romania/EU",
        "rights_evidence": "https://www.gutenberg.org/policy/license.html",
        "review_notes": "Adult reviewer checked author death term and exact ebook header.",
    }


def test_gutenberg_import_requires_explicit_rights_approval():
    row = _candidate()
    validate_candidate(row)
    row["candidate_status"] = "candidate"
    with pytest.raises(ValueError, match="not explicitly approved"):
        validate_candidate(row)


def test_gutenberg_import_rejects_missing_adult_review():
    row = _candidate()
    row["reviewed_by_role"] = "student"
    with pytest.raises(ValueError, match="adult/qualified"):
        validate_candidate(row)


def test_gutenberg_download_url_is_numeric_and_stable():
    assert gutenberg_text_url("11") == "https://www.gutenberg.org/cache/epub/11/pg11.txt"
    with pytest.raises(ValueError, match="numeric ID"):
        gutenberg_text_url("../11")
