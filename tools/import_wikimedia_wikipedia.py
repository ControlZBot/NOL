"""Stream a pinned English Wikipedia snapshot into NOL's generic corpus format.

The importer preserves per-article attribution and deliberately marks every
source shard as not reviewed. A qualified adult must review the dataset card,
license obligations and resulting source manifest before training.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from datetime import date
from pathlib import Path
from urllib.parse import quote, urlparse

DATASET = "wikimedia/wikipedia"
CONFIG = "20231101.en"
REVISION = "ad5752b5e625abfcdeefe5ae0ad2c3721c4b2619"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET}/tree/{REVISION}/{CONFIG}"
LICENSE_NAME = "Creative Commons Attribution-ShareAlike 3.0; GNU Free Documentation License"


def article_split(identity_hash: str) -> str:
    """Assign an article to a stable 80/10/10 split before shard packing."""
    if len(identity_hash) != 64 or any(ch not in "0123456789abcdef" for ch in identity_hash.lower()):
        raise ValueError("article identity must be a SHA-256 hex digest")
    bucket = int(identity_hash[:8], 16) % 10
    return "train" if bucket < 8 else ("validation" if bucket == 8 else "test")


def article_identity(title: str, url: str) -> tuple[str, str, str]:
    title = str(title).strip()
    if not title:
        raise ValueError("Wikipedia article title is empty")
    url = str(url).strip()
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname or not (parsed.hostname == "wikipedia.org" or parsed.hostname.endswith(".wikipedia.org")) or not parsed.path.startswith("/wiki/"):
        url = "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe="()_")
    digest = hashlib.sha256(title.casefold().encode("utf-8")).hexdigest()
    return title, url, digest


def clean_wikipedia_text(raw_text: str) -> str:
    try:
        import mwparserfromhell
    except ImportError as exc:
        raise RuntimeError("Install mwparserfromhell==0.7.2 to remove Wikipedia markup safely") from exc
    parsed = mwparserfromhell.parse(str(raw_text))
    body = parsed.strip_code(normalize=True, collapse=False)
    body = body.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in body.splitlines()]
    body = "\n".join(lines)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    return body

def article_payload(row: dict, min_article_bytes: int = 256) -> tuple[bytes, str, str, str] | None:
    title, url, digest = article_identity(row.get("title", ""), row.get("url", ""))
    body = clean_wikipedia_text(row.get("text", ""))
    if len(body.encode("utf-8")) < min_article_bytes:
        return None
    payload = f"= {title} =\n{body}\n\n".encode("utf-8")
    return payload, title, url, digest


def import_wikimedia_english(output_dir: str | Path, *, target_bytes: int = 1_073_741_824,
                              shard_bytes: int = 32 * 1024 * 1024,
                              min_article_bytes: int = 256,
                              max_articles: int | None = None,
                              min_shards: int = 30):
    if target_bytes < 1 or shard_bytes < 1 or min_article_bytes < 1 or min_shards < 1:
        raise ValueError("target_bytes, shard_bytes, min_article_bytes and min_shards must be positive")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install datasets first: python -m pip install datasets==3.3.2") from exc
    dataset = load_dataset(
        DATASET, CONFIG, split="train", revision=REVISION, streaming=True,
    )
    output_dir = Path(output_dir)
    raw_dir = output_dir / "raw_text"
    raw_dir.mkdir(parents=True, exist_ok=True)
    source_rows, attribution_rows = [], []
    seen_titles, seen_content = set(), set()
    shard_state = {
        name: {"payloads": [], "titles": [], "urls": [], "hashes": [], "bytes": 0, "index": 0}
        for name in ("train", "validation", "test")
    }
    total_bytes = 0
    articles_seen = 0

    def flush_shard(split_name: str):
        state = shard_state[split_name]
        if not state["payloads"]:
            return
        index = state["index"]
        filename = f"wikipedia_{split_name}_{index:04d}.txt"
        (raw_dir / filename).write_bytes(b"".join(state["payloads"]))
        source_rows.append({
            "relative_path": filename,
            "dataset_revision": REVISION,
            "preassigned_split": split_name,
            "source_item_count": len(state["titles"]),
            "source_item_titles": json.dumps(state["titles"], ensure_ascii=False, separators=(",", ":")),
            "source_item_urls": json.dumps(state["urls"], separators=(",", ":")),
            "source_item_hashes": json.dumps(state["hashes"], separators=(",", ":")),
            "title": f"Wikimedia Wikipedia {split_name} shard {index:04d}",
            "source_url": DATASET_URL,
            "accessed_on": date.today().isoformat(),
            "rights_status": "not_reviewed",
            "license_name": LICENSE_NAME,
            "review_notes": "",
            "reviewed_by_role": "",
            "reviewed_on": "",
            "jurisdiction_reviewed": "",
            "rights_evidence": "",
        })
        state["payloads"], state["titles"], state["urls"], state["hashes"] = [], [], [], []
        state["bytes"] = 0
        state["index"] += 1

    for row in dataset:
        articles_seen += 1
        if max_articles is not None and articles_seen > max_articles:
            break
        item = article_payload(row, min_article_bytes=min_article_bytes)
        if item is None:
            continue
        payload, title, url, digest = item
        body_bytes = payload.split(b"\n", 1)[1].strip()
        content_digest = hashlib.sha256(body_bytes).hexdigest()
        if digest in seen_titles or content_digest in seen_content:
            continue
        seen_titles.add(digest)
        seen_content.add(content_digest)
        split_name = article_split(digest)
        state = shard_state[split_name]
        state["payloads"].append(payload)
        state["titles"].append(title)
        state["urls"].append(url)
        state["hashes"].append(digest)
        state["bytes"] += len(payload)
        total_bytes += len(payload)
        attribution_rows.append({
            "article_title": title, "article_url": url,
            "article_title_sha256": digest, "dataset_revision": REVISION,
            "assigned_split": split_name,
        })
        if state["bytes"] >= shard_bytes:
            flush_shard(split_name)
        if total_bytes >= target_bytes:
            break
    for split_name in ("train", "validation", "test"):
        flush_shard(split_name)
    if total_bytes < target_bytes:
        raise RuntimeError(
            f"stream ended at {total_bytes:,} bytes, below requested {target_bytes:,}-byte target"
        )
    if len(source_rows) < min_shards:
        raise RuntimeError(
            f"only {len(source_rows)} source shards produced; at least {min_shards} are required"
        )
    fields = list(source_rows[0])
    with (output_dir / "sources.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(source_rows)
    with (output_dir / "article_attribution.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=(
            "article_title", "article_url", "article_title_sha256", "dataset_revision", "assigned_split",
        ))
        writer.writeheader()
        writer.writerows(attribution_rows)
    (output_dir / "ATTRIBUTION.txt").write_text(
        f"Dataset: {DATASET} / {CONFIG}\n"
        f"Dataset revision: {REVISION}\n"
        f"Dataset page: {DATASET_URL}\n"
        "Underlying text: English Wikipedia articles; each article title and URL is recorded in article_attribution.csv.\n"
        f"Dataset-card licenses: {LICENSE_NAME}.\n"
        "This is attribution metadata, not a rights clearance. All source rows remain not_reviewed.\n",
        encoding="utf-8",
    )
    report = {
        "dataset": DATASET, "config": CONFIG, "dataset_revision": REVISION,
        "articles_seen": articles_seen, "articles_imported": len(attribution_rows),
        "source_shards": len(source_rows), "raw_text_bytes": total_bytes,
        "raw_text_gib": total_bytes / (1024 ** 3),
        "rights_status": "not_reviewed", "training_ready": False,
        "required_next_step": "qualified adult review of CC BY-SA 3.0/GFDL obligations for Romania/EU; complete sources.csv",
        "source_manifest": "sources.csv", "article_attribution_file": "article_attribution.csv",
    }
    (output_dir / "import_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--target_bytes", type=int, default=1_073_741_824)
    parser.add_argument("--shard_bytes", type=int, default=32 * 1024 * 1024)
    parser.add_argument("--min_article_bytes", type=int, default=256)
    parser.add_argument("--max_articles", type=int)
    args = parser.parse_args()
    print(json.dumps(import_wikimedia_english(
        args.output_dir, target_bytes=args.target_bytes, shard_bytes=args.shard_bytes,
        min_article_bytes=args.min_article_bytes, max_articles=args.max_articles,
    ), indent=2))


if __name__ == "__main__":
    main()
