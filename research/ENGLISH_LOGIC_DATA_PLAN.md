# First English + logic corpus

## Chosen starter corpus

The primary 1 GiB English corpus source is the pinned Wikimedia English Wikipedia snapshot `wikimedia/wikipedia`, configuration `20231101.en`, revision `ad5752b5e625abfcdeefe5ae0ad2c3721c4b2619`. The dataset files are listed as 11.6 GB on the dataset repository; that is the upstream dataset-file size, not the size of the cleaned text output. The importer streams article records and stops after writing at least 1,073,741,824 bytes of cleaned UTF-8 article text.

The importer is `tools/import_wikimedia_wikipedia.py`. It:
- streams the pinned English configuration rather than downloading the entire source snapshot first;
- removes MediaWiki markup using `mwparserfromhell`;
- writes approximately 32 MiB raw-text shards, requiring at least 30 shards;
- preserves article titles, source URLs and stable title hashes in generic source-item metadata;
- writes `article_attribution.csv`, `sources.csv`, `ATTRIBUTION.txt` and `import_report.json`;
- deduplicates repeated article titles and identical article payloads before writing.

The Kaggle CPU notebook is `notebooks/prepare_wikimedia_english_corpus.ipynb`, launched through the `prepare_corpus` workflow mode. It creates a corpus ZIP; it does not train NOL or use TPU resources. The archive has not yet been generated in Kaggle.

The generated Wikimedia manifest deliberately remains `not_reviewed`. The dataset card lists CC BY-SA 3.0 and the GNU Free Documentation License. A qualified adult must review the exact dataset card, attribution and share-alike obligations for Romania/EU, then complete every shard row in `sources.csv`. The strict source-manifest validator rejects unreviewed status and incomplete review records. Do not mark the source approved without a real review.

WikiText-103 raw v1 remains available as a smaller alternate source through `tools/import_wikitext103.py`, but its approximately 546.5 MB training split cannot meet the 1 GiB minimum by itself. A separate Project Gutenberg importer exists for individually reviewed works; it refuses catalog-only candidates and requires explicit adult/qualified review.

The chosen Wikimedia corpus is encyclopedic, not conversational. The 1 GiB target is a data-volume gate, not evidence of legal clearance, language coverage or model quality. Later corpus versions should add genuinely different reviewed sources rather than duplicate Wikipedia text to increase bytes.

## English negative constraints

data/language_constraints.py builds a byte-level lexicon trie from the training documents only. For each sampled 1023-byte context, it derives a set of permitted next bytes from the current word prefix and labels the complement as forbidden. The observed next byte is checked offline to ensure it belongs to the permitted set; it is not stored in the optimizer dataset or passed as a positive target.

This signal is intentionally limited:
- it teaches spelling continuations for words in the training lexicon and word-boundary behavior;
- at a new word start, permitted bytes are drawn from first-byte values present in the training lexicon plus digits, punctuation, and whitespace; this closes word starts to observed vocabulary but is not a semantic or grammar validator;
- unknown word prefixes are skipped rather than treating unobserved bytes as invalid;
- it does not teach word frequency, full syntax, meaning, factual correctness, or discourse;
- a lexicon-derived allowed set is not a semantic oracle.

The data builder uses one sampled context per approximately 512 source bytes, capped at one million candidates per split. It reports coverage, skip reasons, constraint-type counts, allowed-set histograms, singleton versus ambiguous permitted sets, lexicon-frequency summaries, and SHA-256 hashes for every prepared array and metadata file. Only singleton permitted sets identify an exact next byte by exclusion. The Kaggle notebook verifies those hashes before training.

## Logic constraints

The logic portion reuses the verified finite-state next-transition benchmark, padded into the same 1024-byte input profile. It is mixed at 5% of training examples by default (19 English examples per logic example). This is an initial experimental balance, not a validated optimum. This is local rule-conditioned transition legality, not multi-step theorem proving or general reasoning.

## Training setup

- NCFN architecture remains unchanged, with the 1024-byte language profile.
- Eight-replica PyTorch/XLA data-parallel training on TPU v5e-8.
- BF16 autocast, finite-loss/gradient checks, cross-replica gradient reduction before adaptive clipping.
- One-million-step hard ceiling and 7.5-hour training wall-clock budget.
- Resumable latest checkpoint bound to the full config and exact dataset hashes; cumulative wall-clock budget across resume; separate best-validation and final checkpoint evaluation.
- Separate English and logic validation/test metrics, plus held-out logic-rule evaluation.
- Raw corpus and prepared datasets stay outside Git; manifests and SHA-256 hashes are preserved with run artifacts.

The 1,000,000-step value is only a ceiling. Actual steps depend on measured TPU throughput and the 7.5-hour stop budget. Do not assume the full ceiling will be reached.

## Corpus preparation

In Kaggle, install the optional datasets package and run tools/import_wikitext103.py. Review the generated sources.csv with a parent/guardian or another qualified adult before using the corpus. Upload the reviewed folder as a Kaggle Dataset with raw_text/ and sources.csv at its root. The language-training notebook refuses to proceed without that reviewed manifest.
