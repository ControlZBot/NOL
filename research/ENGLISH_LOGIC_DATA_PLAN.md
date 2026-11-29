# First English + logic corpus

## Chosen starter corpus

The initial English source is WikiText-103 raw v1 pinned to upstream dataset revision `00aa25585682d4957f9e86edc73f59be7419af99`, a character-preserving dataset derived from verified Good and Featured English Wikipedia articles. The dataset card reports roughly 100 million tokens and about 549 MB of generated text, with roughly 546.5 MB in the training split. It retains case, punctuation, and numbers, making it more suitable for byte-level experiments than a word-tokenized dataset.

The corpus importer is tools/import_wikitext103.py. It groups article text into 80 shards and writes per-shard article-title hashes so the builder can verify that no source article crosses train/validation/test splits. The Kaggle preparation notebook emits the same manifest schema. It also repairs common WikiText tokenization artifacts such as @-@ and -LRB-. It writes:
- raw_text/*.txt — source text shards;
- sources.csv — one provenance row per shard, intentionally marked not_reviewed;
- ATTRIBUTION.txt — dataset and source attribution;
- import_report.json — counts and byte size.

This output is not training-ready. An adult reviewer must review the exact dataset card and licensing terms for Romania/EU, then complete every row in sources.csv with the exact license name, substantive review notes, and a link to the reviewed license/source terms, in addition to the reviewer role, date, and Romania/EU jurisdiction. The runtime loader rejects missing article identity hashes, incomplete prepared-file hashes, or incomplete rights evidence. The strict source-manifest validator rejects not_reviewed and blank review fields. Do not edit the status to approved without a real review.

The source is derived from Wikipedia and includes encyclopedic content, not just conversational prose. That is a deliberate starter corpus trade-off: it provides substantial, varied English text, but does not represent every style of everyday English. The first run should not be described as broad English mastery.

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
