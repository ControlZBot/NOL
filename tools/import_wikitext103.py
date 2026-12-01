"""Import WikiText-103 raw training text into review-gated text shards."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import random
import re
from datetime import date
from pathlib import Path
from urllib.parse import quote

ARTICLE_TITLE = re.compile(r"^=\s*([^=].*?)\s*=$")
DATASET_REVISION = "00aa25585682d4957f9e86edc73f59be7419af99"


def import_wikitext103(output_dir: str | Path, *, shard_count: int = 80,
                       min_article_bytes: int = 512, seed: int = 1337):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install the optional datasets package first: python -m pip install datasets") from exc
    if shard_count < 30:
        raise ValueError("shard_count must be at least 30 for document-level splitting")
    output_dir = Path(output_dir)
    raw_dir = output_dir / "raw_text"
    raw_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(
        "Salesforce/wikitext", "wikitext-103-raw-v1",
        revision=DATASET_REVISION,
    )
    if "train" not in dataset:
        raise RuntimeError("WikiText-103 raw dataset did not provide its train split")

    articles = []
    current_title, current_lines = None, []

    def flush():
        nonlocal current_title, current_lines
        if current_title is None:
            current_lines = []
            return
        text = "\n".join(current_lines).strip()
        if len(text.encode("utf-8")) >= min_article_bytes:
            articles.append((current_title, text))
        current_title, current_lines = None, []

    for row in dataset["train"]:
        line = str(row.get("text", "")).rstrip()
        match = ARTICLE_TITLE.match(line.strip())
        if match:
            flush()
            current_title = match.group(1).strip()
        elif current_title is not None:
            current_lines.append(line)
    flush()
    if len(articles) < shard_count:
        raise RuntimeError(f"only {len(articles)} articles found; cannot create {shard_count} shards")

    random.Random(seed).shuffle(articles)
    shards = [[] for _ in range(shard_count)]
    for index, article in enumerate(articles):
        shards[index % shard_count].append(article)

    accessed = date.today().isoformat()
    source_url = f"https://huggingface.co/datasets/Salesforce/wikitext/tree/{DATASET_REVISION}/wikitext-103-raw-v1"
    source_rows, total_bytes = [], 0
    for index, shard in enumerate(shards):
        relative = f"wikitext_{index:03d}.txt"
        path = raw_dir / relative
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for title, text in shard:
                handle.write(f"= {title} =\n{text}\n\n")
        total_bytes += path.stat().st_size
        article_titles = [title for title, _ in shard]
        article_urls = [
            "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe="()_")
            for title in article_titles
        ]
        article_title_hashes = [
            hashlib.sha256(title.casefold().strip().encode("utf-8")).hexdigest()
            for title in article_titles
        ]
        source_rows.append({
            "relative_path": relative,
            "dataset_revision": DATASET_REVISION,
            "article_count": len(shard),
            "article_titles": json.dumps(article_titles, ensure_ascii=False, separators=(",", ":")),
            "article_urls": json.dumps(article_urls, separators=(",", ":")),
            "article_title_hashes": json.dumps(article_title_hashes, separators=(",", ":")),
            "source_item_count": len(shard),
            "source_item_titles": json.dumps(article_titles, ensure_ascii=False, separators=(",", ":")),
            "source_item_urls": json.dumps(article_urls, separators=(",", ":")),
            "source_item_hashes": json.dumps(article_title_hashes, separators=(",", ":")),
            "title": f"WikiText-103 training shard {index:03d} ({len(shard)} articles)",
            "source_url": source_url,
            "accessed_on": accessed,
            "rights_status": "not_reviewed",
            "license_name": "",
            "review_notes": "",
            "reviewed_by_role": "",
            "reviewed_on": "",
            "jurisdiction_reviewed": "",
            "rights_evidence": "",
        })

    fields = [
        "relative_path", "dataset_revision", "article_count", "article_titles",
        "article_urls", "article_title_hashes",
        "source_item_count", "source_item_titles", "source_item_urls", "source_item_hashes",
        "title", "source_url", "accessed_on", "rights_status",
        "license_name", "review_notes", "reviewed_by_role", "reviewed_on",
        "jurisdiction_reviewed", "rights_evidence",
    ]
    with (output_dir / "sources.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(source_rows)

    with (output_dir / "article_attribution.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("article_title", "article_url", "dataset_revision"))
        writer.writeheader()
        for title, _ in articles:
            writer.writerow({
                "article_title": title,
                "article_url": "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe="()_"),
                "dataset_revision": DATASET_REVISION,
            })

    attribution = (
        "Dataset: WikiText-103 raw v1\n"
        "Dataset page: https://huggingface.co/datasets/Salesforce/wikitext\n"
        "Original work: Pointer Sentinel Mixture Models (Merity, Xiong, Bradbury, Socher, 2016)\n"
        "Underlying text: English Wikipedia articles written by Wikipedia contributors\n"
        "Per-article titles and source URLs are listed in article_attribution.csv and sources.csv.\n"
        "The dataset card identifies Creative Commons Attribution-ShareAlike licensing; source metadata "
        "also references CC BY-SA 3.0 and the GNU Free Documentation License. Review the exact dataset "
        "card and license obligations before use or redistribution.\n"
        "This file is attribution metadata, not a rights clearance."
    )
    (output_dir / "ATTRIBUTION.txt").write_text(attribution, encoding="utf-8")
    report = {
        "dataset": "Salesforce/wikitext",
        "dataset_revision": DATASET_REVISION,
        "config": "wikitext-103-raw-v1",
        "source_split_used": "train",
        "articles_imported": len(articles),
        "unique_article_title_hashes": len({
            hashlib.sha256(title.casefold().strip().encode("utf-8")).hexdigest()
            for title, _ in articles
        }),
        "shards_written": shard_count,
        "raw_text_bytes": total_bytes,
        "raw_text_gb_decimal": total_bytes / 1_000_000_000,
        "rights_status": "not_reviewed",
        "training_ready": False,
        "required_next_step": "adult rights review for Romania/EU; complete every row in sources.csv",
        "attribution_file": "ATTRIBUTION.txt",
        "article_attribution_file": "article_attribution.csv",
    }
    (output_dir / "import_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--shard_count", type=int, default=80)
    parser.add_argument("--min_article_bytes", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    print(json.dumps(import_wikitext103(
        args.output_dir, shard_count=args.shard_count,
        min_article_bytes=args.min_article_bytes, seed=args.seed,
    ), indent=2))


if __name__ == "__main__":
    main()
