# Changelog

This changelog summarizes notable research snapshots. Historical notes are retained in the corresponding `RELEASE_NOTES_v0.x.md` files. The repository has not yet made a formal semantic-versioned software release.

## Current research snapshot — 0.16 unified NOL ecosystem

- Integrates the unified low-rank constraint field into NCFN.
- Includes negative-only objective variants, procedural finite-state training, contextual inference experiments, representation probes, and experiment tooling.
- Includes external SQLite-WAL episodic storage and a bounded NAPS latent activation-pathway prototype.
- Adds Run #35's 32-state procedural configuration and extended-alphabet loader support.
- Run #35 completed 6,000 optimizer updates on a Kaggle Tesla T4. Its held-out-rule top-1 legal accuracy was 14.58%; see [the result analysis](docs/RUN_34_35_RESULTS.md).
- Software CI run #521 passed the complete test, smoke, compilation, architecture, configuration, and notebook checks on the source snapshot.

## Research interpretation

The current release candidate is a research prototype, not a working language model. No natural-language training run or coherent generation result is claimed. The 31-item source candidate register has zero completed rights reviews. TPU distributed training is not validated.

## Historical snapshots

- `RELEASE_NOTES_v0.14.md`: unified constraint-field architecture and training-system extensions.
- `RELEASE_NOTES_v0.12.md`: first-divergence negative-position policy.
- `RELEASE_NOTES_v0.11.md`: GPU-first readiness corrections.
- `RELEASE_NOTES_v0.10.md`: corpus and accelerator preflight expansion.
- `RELEASE_NOTES_v0.9.md`: research preflight hardening.
- `RELEASE_NOTES_v0.8.md`: end-to-end software smoke readiness.

Older release notes are historical records and should not be read as statements of current model capability or readiness.

## Licensing

The repository now includes the MIT License with the copyright notice for ControlZBot. Redistributed copies and substantial portions must retain the required copyright and permission notice.
