"""Validate human-reviewed source provenance supplied alongside raw documents.

This records a researcher's rights review; it is not legal advice or an
independent determination of copyright status.
"""
import csv
from pathlib import Path
from datetime import date
from urllib.parse import urlparse

REQUIRED_FIELDS = {
    "relative_path", "title", "source_url", "accessed_on",
    "rights_status", "license_name", "review_notes", "reviewed_by_role",
    "reviewed_on", "jurisdiction_reviewed", "rights_evidence",
}
ALLOWED_RIGHTS_STATUSES = {
    "public_domain_reviewed", "open_license_reviewed", "permission_granted",
}


def load_source_manifest(path):
    path = Path(path)
    if path.suffix.lower() == ".json":
        import json
        rows = json.loads(path.read_text(encoding="utf-8"))
    else:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    if not isinstance(rows, list) or not rows:
        raise ValueError("source manifest must contain a non-empty list of records")
    indexed = {}
    for index, row in enumerate(rows, start=2):
        if not isinstance(row, dict):
            raise ValueError(f"source manifest row {index} must be an object")
        missing = REQUIRED_FIELDS - set(row)
        if missing:
            raise ValueError(f"source manifest row {index} missing fields: {sorted(missing)}")
        if row.get("relative_path") is None:
            raise ValueError(f"empty relative_path in source manifest row {index}")
        relative_path = str(row["relative_path"]).strip().replace("\\", "/")
        if not relative_path or relative_path.startswith("/") or ".." in Path(relative_path).parts:
            raise ValueError(f"invalid relative_path in source manifest row {index}")
        if relative_path in indexed:
            raise ValueError(f"duplicate source manifest path: {relative_path}")
        for field in REQUIRED_FIELDS - {"relative_path"}:
            if row[field] is None or not str(row[field]).strip():
                raise ValueError(f"empty {field} in source manifest row {index}")
        parsed_url = urlparse(str(row["source_url"]).strip())
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError(f"source_url must be an absolute HTTP(S) URL in row {index}")
        for date_field in ("accessed_on", "reviewed_on"):
            try:
                date.fromisoformat(str(row[date_field]).strip())
            except ValueError as exc:
                raise ValueError(f"{date_field} must be YYYY-MM-DD in row {index}") from exc
        license_name = str(row["license_name"]).strip()
        if not license_name:
            raise ValueError(f"license_name must identify the exact license in row {index}")
        review_notes = str(row["review_notes"]).strip()
        if len(review_notes) < 20:
            raise ValueError(f"review_notes must document the actual review in row {index}")
        evidence = str(row["rights_evidence"]).strip()
        if not any(token in evidence.lower() for token in ("http://", "https://")):
            raise ValueError(f"rights_evidence must link to the reviewed license/source terms in row {index}")
        status = str(row["rights_status"]).strip()
        if status not in ALLOWED_RIGHTS_STATUSES:
            raise ValueError(
                f"unsupported rights_status {status!r}; expected one of {sorted(ALLOWED_RIGHTS_STATUSES)}"
            )
        indexed[relative_path] = {key: str(value).strip() for key, value in row.items()}
        indexed[relative_path]["relative_path"] = relative_path
    return indexed


def match_source_records(source_paths, records):
    expected = {str(path).replace("\\", "/") for path in source_paths}
    actual = set(records)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing records for {missing[:5]}")
        if extra:
            details.append(f"records do not match usable documents: {extra[:5]}")
        raise ValueError("source manifest/document mismatch: " + "; ".join(details))
    return records
