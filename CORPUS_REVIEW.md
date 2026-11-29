# NOL-100 initial corpus review register

## Current state

`data/corpus_candidates.csv` contains 31 candidate English-language Project Gutenberg works. The structural checker confirms 31 unique ebook IDs and a preliminary author/publication-date screen. **Zero entries have completed rights review, and no candidate is approved for the research corpus.**

The candidate registry is a research shortlist, not a prepared dataset or a legal conclusion. The current smoke-test `sources.csv` contains synthetic fixtures only and must never be reused for model research.

## Romania / EU rights screen

Romanian Law No. 8/1996, Article 28, states that economic rights generally last for the author's lifetime and 70 years after death. EU Directive 2006/116/EC, Article 1, states the same general term and calculates joint-authorship terms from the last surviving co-author. Romanian law also provides a separate 25-year term for a person who lawfully first publishes a previously unpublished work after the original protection has expired.

A preliminary screen can therefore flag author deaths before 1956 for closer review as of 2026, but this is not enough to approve an ebook. Each exact edition still needs review for co-authors, translators, editors, illustrations, introductions, annotations, and any newly published material. Do not infer Romanian availability solely from Project Gutenberg's US public-domain label.

Project Gutenberg's own terms tell non-US users to check their local law and say the site does not warrant copyright status outside the US. Its terms also say minors should be accompanied by an adult. Any source selection and rights review should therefore be completed with an adult reviewer.

## Required per-file review record

The research `sources.csv` must contain one record per exact text file and all fields in `data/source_manifest_template.csv`:

- `relative_path`, `title`, `source_url`, `accessed_on`
- `rights_status`: one of `public_domain_reviewed`, `open_license_reviewed`, or `permission_granted`
- `review_notes`, `reviewed_by_role`, `reviewed_on`, `jurisdiction_reviewed`, `rights_evidence`

The evidence field should identify the exact ebook header and the reasoning for the intended use. A blank or `not_reviewed` candidate is not eligible for `sources.csv` and cannot pass the research dataset audit.

## Next corpus steps

1. Adult reviewer checks the exact candidate ebook page and text header.
2. Exclude any ebook with a rights restriction, unclear contributor status, or a translation/editorial layer that cannot be cleared.
3. Obtain the plain-text file only after review; use the provider's recommended download method and respect its access rules.
4. Store the original source file unchanged in `raw_text/`; record access date and SHA-256.
5. Create the completed `sources.csv` with the expanded template.
6. Run the corpus candidate checker, prepare the NOL dataset, then run the strict dataset audit.
7. Inspect split counts, document independence, source diversity, corruption-family balance, and the fallback-substitution rate before GPU/TPU preflight.

## Candidate shortlist

See `data/corpus_candidates.csv` for the 31 candidate records and `data/corpus_candidate_audit.json` for the structural audit. Candidate inclusion is not rights approval.
