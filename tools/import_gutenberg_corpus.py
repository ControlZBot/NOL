"""Import individually rights-reviewed Project Gutenberg works into NOL corpus format.

This tool intentionally refuses catalog-only candidates. Every work must have
an explicit adult-reviewed rights record for the intended Romania/EU use.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from datetime import date
from pathlib import Path
from urllib.request import Request, urlopen

from data.language_constraints import strip_gutenberg_boilerplate

RIGHTS = {"public_domain_reviewed", "open_license_reviewed", "permission_granted"}


def validate_candidate(row: dict) -> None:
    required = (
        "gutenberg_id", "title", "source_url", "candidate_status",
        "rights_review_status", "license_name", "reviewed_by_role",
        "reviewed_on", "jurisdiction_reviewed", "rights_evidence",
        "review_notes",
    )
    missing = [key for key in required if not str(row.get(key, "")).strip()]
    if missing:
        raise ValueError(f"candidate {row.get('gutenberg_id', '?')} missing review fields: {missing}")
    if row["candidate_status"].strip() != "approved":
        raise ValueError(f"candidate {row['gutenberg_id']} is not explicitly approved")
    if row["rights_review_status"].strip() not in RIGHTS:
        raise ValueError(f"candidate {row['gutenberg_id']} has not passed the rights review")
    role = row["reviewed_by_role"].lower()
    if not any(term in role for term in ("adult", "parent", "guardian", "lawyer", "attorney", "librarian", "rights reviewer")):
        raise ValueError("Project Gutenberg rights review must identify an adult/qualified reviewer")
    jurisdiction = row["jurisdiction_reviewed"].lower()
    if not any(term in jurisdiction for term in ("romania", "eu", "european union")):
        raise ValueError("rights review must cover Romania or the EU")
    if len(row["review_notes"].strip()) < 20:
        raise ValueError("review_notes must document the specific work and edition")
    evidence = row["rights_evidence"].strip()
    if not evidence.startswith(("https://", "http://")):
        raise ValueError("rights_evidence must link to the reviewed terms or evidence")
    date.fromisoformat(row["reviewed_on"].strip())


def gutenberg_text_url(book_id: str) -> str:
    if not book_id.isdigit():
        raise ValueError(f"invalid Project Gutenberg numeric ID: {book_id!r}")
    return f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"


def download_text(url: str, timeout: int = 60) -> bytes:
    request = Request(url, headers={"User-Agent": "NOLResearchCorpusImporter/1.0"})
    with urlopen(request, timeout=timeout) as response:
        payload = response.read()
    if len(payload) < 2048:
        raise ValueError(f"downloaded work is unexpectedly small: {url}")
    return payload


def import_reviewed_gutenberg(candidate_csv: str | Path, output_dir: str | Path,
                              *, max_books: int | None = None, delay_seconds: float = 1.0):
    candidate_csv, output_dir = Path(candidate_csv), Path(output_dir)
    with candidate_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        candidates = list(csv.DictReader(handle))
    approved = []
    for row in candidates:
        if row.get("candidate_status", "").strip() == "approved":
            validate_candidate(row)
            approved.append(row)
    if max_books is not None:
        approved = approved[:max_books]
    if not approved:
        raise ValueError("no individually rights-reviewed Project Gutenberg works were approved")
    raw_dir = output_dir / "raw_text"
    raw_dir.mkdir(parents=True, exist_ok=True)
    source_rows, item_rows, total_bytes = [], [], 0
    seen_titles = set()
    for index, row in enumerate(approved):
        book_id = row["gutenberg_id"].strip()
        title = row["title"].strip()
        title_hash = hashlib.sha256(title.casefold().strip().encode("utf-8")).hexdigest()
        if title_hash in seen_titles:
            raise ValueError(f"duplicate work title in candidate manifest: {title}")
        seen_titles.add(title_hash)
        download_url = gutenberg_text_url(book_id)
        payload = strip_gutenberg_boilerplate(download_text(download_url))
        if len(payload) < 2048:
            raise ValueError(f"work {book_id} has too little usable text after boilerplate removal")
        filename = f"gutenberg_{book_id}.txt"
        (raw_dir / filename).write_bytes(payload)
        total_bytes += len(payload)
        source_rows.append({
            "relative_path": filename,
            "title": title,
            "source_url": row["source_url"].strip(),
            "accessed_on": date.today().isoformat(),
            "rights_status": row["rights_review_status"].strip(),
            "license_name": row["license_name"].strip(),
            "review_notes": row["review_notes"].strip(),
            "reviewed_by_role": row["reviewed_by_role"].strip(),
            "reviewed_on": row["reviewed_on"].strip(),
            "jurisdiction_reviewed": row["jurisdiction_reviewed"].strip(),
            "rights_evidence": row["rights_evidence"].strip(),
            "source_item_count": 1,
            "source_item_titles": json.dumps([title], ensure_ascii=False),
            "source_item_urls": json.dumps([row["source_url"].strip()]),
            "source_item_hashes": json.dumps([title_hash]),
        })
        item_rows.append({"title": title, "url": row["source_url"].strip(), "gutenberg_id": book_id})
        if index + 1 < len(approved):
            time.sleep(max(0.0, delay_seconds))
    fields = list(source_rows[0])
    with (output_dir / "sources.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(source_rows)
    with (output_dir / "source_attribution.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("title", "url", "gutenberg_id"))
        writer.writeheader()
        writer.writerows(item_rows)
    report = {
        "dataset": "individually_reviewed_project_gutenberg_works",
        "books_imported": len(source_rows),
        "raw_text_bytes": total_bytes,
        "raw_text_gib": total_bytes / (1024 ** 3),
        "rights_status": "individually_reviewed",
        "training_ready": False,
        "reason_not_training_ready": "combine with other reviewed sources and pass the full corpus/data audits",
        "source_manifest": "sources.csv",
        "attribution_file": "source_attribution.csv",
    }
    (output_dir / "import_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate_csv", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_books", type=int)
    parser.add_argument("--delay_seconds", type=float, default=1.0)
    args = parser.parse_args()
    print(json.dumps(import_reviewed_gutenberg(
        args.candidate_csv, args.output_dir, max_books=args.max_books,
        delay_seconds=args.delay_seconds,
    ), indent=2))


if __name__ == "__main__":
    main()
