"""Structural screen for candidate corpus records; never a legal determination."""
import argparse
import csv
import json
from pathlib import Path

REQUIRED = {
    "gutenberg_id", "title", "author", "author_death_year",
    "first_publication_year", "language", "original_language", "source_url",
    "candidate_status", "rights_review_status", "review_notes",
}


def inspect_candidates(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"candidate registry missing fields: {sorted(missing)}")
        rows = list(reader)
    ids = [row["gutenberg_id"].strip() for row in rows]
    duplicates = sorted({item for item in ids if ids.count(item) > 1})
    invalid = []
    for row in rows:
        try:
            death = int(row["author_death_year"])
            publication = int(row["first_publication_year"])
            ebook_id = int(row["gutenberg_id"])
        except (TypeError, ValueError):
            invalid.append(row.get("title", "<unknown>"))
            continue
        if death >= 1956 or publication > 1955 or ebook_id <= 0:
            invalid.append(row["title"])
        if row["language"].lower() != "english" or row["original_language"].lower() != "english":
            invalid.append(row["title"])
        if row["source_url"].rstrip("/") != f"https://www.gutenberg.org/ebooks/{ebook_id}":
            invalid.append(row["title"])
    return {
        "candidate_count": len(rows),
        "unique_ebook_ids": len(set(ids)),
        "duplicate_ebook_ids": duplicates,
        "structural_screen_passed": len(rows) >= 30 and not duplicates and not invalid,
        "invalid_candidates": sorted(set(invalid)),
        "rights_reviewed_count": sum(row["rights_review_status"] in {
            "public_domain_reviewed", "open_license_reviewed", "permission_granted"
        } for row in rows),
        "research_ready": False,
        "reason": (
            "All entries are candidates only. Each exact ebook header, edition, "
            "contributor/illustrator rights, and Romanian/EU copyright status must be reviewed."
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/corpus_candidates.csv")
    parser.add_argument("--output", default="data/corpus_candidate_audit.json")
    args = parser.parse_args()
    report = inspect_candidates(args.input)
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["structural_screen_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
