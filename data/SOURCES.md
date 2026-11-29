# Data acquisition and provenance

## Preferred initial source

Use plain-text works from [Project Gutenberg](https://www.gutenberg.org/). Select works whose public-domain status has been checked for the intended jurisdiction and use. Gutenberg's own distribution notes and individual book headers should be reviewed; do not assume every hosted item is unrestricted worldwide.

## Suggested acquisition procedure

1. Select a diverse set of public-domain books across fiction, essays, science, and historical writing.
2. Download the plain-text UTF-8 version for each work.
3. Preserve the Gutenberg identifier, title, source page URL, date accessed, and license/public-domain notes in a separate `sources.csv` or `sources.json`.
4. Place the `.txt` files under `raw_text/`.
5. Run `python -m data.prepare` to create the corrupted-only arrays.
6. Keep the provenance manifest alongside the generated dataset.

Do not use a scraped web corpus until its dataset license and underlying source-content terms have been checked. The project does not automatically download or redistribute source books.

## Minimum source diversity

The builder defaults to at least 30 sufficiently long unique documents for research runs. Three is only a software minimum and must be requested explicitly with `--min_source_documents 3` for pipeline smoke tests. For useful research, use substantially more than 30 independent documents and check that document-level split sizes are balanced.

## What leaves the preparation stage

The `.npy` training artifacts contain corrupted bytes, a BOS input token, and negative-position masks. The original clean text is not copied into the training arrays. The builder writes source hashes and document names to metadata for provenance and auditability.
