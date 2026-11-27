# NOL-100 data acquisition guide

## Recommended first corpus

See `CORPUS_REVIEW.md` and `data/corpus_candidates.csv` for the current 31-title candidate shortlist. None is approved until the exact ebook edition and Romania/EU rights are reviewed. The source manifest now records reviewer role, review date, jurisdiction, and evidence. Project Gutenberg requires minors to be accompanied by an adult and warns non-US users to check local law; complete this source review with an adult.

Use independent plain-text documents from Project Gutenberg as a controlled first source. The repository includes a short seed list in `data/suggested_public_domain_sources.txt`, but that list is not intended to be the complete corpus.

For a meaningful document-level split and the context-specificity evaluator, aim for **at least 30 independent documents**. The builder assigns approximately 80% of source documents to training, 10% to validation, and 10% to test. With only three documents, the software can run but the test split contains only one document, which is not enough for cross-document context controls.

Choose a range of writing styles and topics (fiction, essays, science, history, travel, and so on). Avoid collecting many editions or parts of the same book and treating them as fully independent sources.

## Download procedure

1. Open the Project Gutenberg catalogue and choose the plain-text UTF-8 download for each selected work.
2. Check the book header and distribution conditions. Do not assume that every hosted work is unrestricted in every country; review the relevant public-domain or license status for your intended use.
3. Preserve a small provenance file (`sources.csv` or `sources.json`) with the title, Gutenberg identifier, source page, date accessed, and license/public-domain review notes.
4. Place the `.txt` files in one directory, for example `raw_text/`.
5. Copy `data/source_manifest_template.csv` to `sources.csv` and add exactly one reviewed record for every usable text file. Required fields include the relative path, title, source URL, access date, rights-review category, review notes, reviewer role, review date, jurisdiction, and rights evidence. This is a human review record, not an automated legal determination.
6. Run the dataset builder:

```bash
python -m data.prepare \
  --input_dir raw_text \
  --source_manifest sources.csv \
  --output_dir datasets/nol_negative_v08 \
  --seq_len 1024 \
  --samples 100000 \
  --seed 1337 \
  --min_source_documents 30
```

The builder removes standard Gutenberg boilerplate when present, deduplicates exact document contents, splits documents before generating samples, and writes corrupted byte sequences plus negative masks. It does not write clean source passages into the training arrays.

## Training-data interpretation

The corruption generator uses the clean source only as an offline reference to create explicit negative alternatives and identify changed byte positions. The training loop receives corrupted input sequences and the negative-position mask. It receives no clean next-byte target, no positive token loss, and no reward for the original byte.

The synthetic corruption families are intentionally simple at first: substitutions, repeated spans, and splices for training; shuffles and reversals for out-of-distribution validation. These are controlled byte-level perturbations, not a complete theory of semantic invalidity. A changed byte can still be valid in some other context. If a transform would be an identity operation, the generator records that it used a fallback substitution; the dataset audit reports the fallback rate so held-out-family contamination remains visible.

## Audit before training

Run `python -m data.audit --data_dir datasets/nol_negative_v08 --min_source_documents 30 --require_source_provenance` before training. The 100M research config requires complete source-provenance records and repeats this audit automatically. The dataset format records per-sample source and donor hashes, corruption family, changed-position count, and whether a fallback substitution was required.

## Kaggle

For Kaggle, upload the raw-text directory as a Kaggle Dataset input, or prepare the NOL arrays locally and upload the prepared dataset separately. The notebook supports either path. If both raw source text and prepared arrays are attached, it can also run the offline held-out counterfactual and context-specificity probes after a target run.

### Cross-document splice negatives

When a split contains multiple independent documents, the `splice` corruption family now draws its donor byte segment from a different document within the same split. The donor document is never taken from another split. If a split contains only one document, the generator falls back to a within-document donor and records `splice_is_cross_document: false`. Metadata records the donor identity/hash and offset for provenance; the training arrays still contain only corrupted bytes and negative masks.


## Negative-position policy

The research configuration uses `--negative_position_policy first_divergence`. For each corrupted sequence, only the earliest changed byte is marked. All bytes before that position are unchanged, so the model scores the marked candidate under the original source prefix. `all_changed` is retained as a comparison option; it marks every changed byte, including positions whose preceding context may already contain corruption. Neither policy proves that a replacement byte is semantically invalid.
