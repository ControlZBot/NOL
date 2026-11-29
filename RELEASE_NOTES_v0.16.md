# NOL v0.16 — Unified NOL ecosystem research snapshot

This is a development snapshot, not a formal semantic-versioned release and not a claim of language-model capability.

## Included systems

- A 103,659,376-parameter NOL Constraint-Field Network (NCFN) with causal local fields, prefix associative memory, subtractive inhibition, gated field updates, and a unified low-rank constraint field.
- Strict negative-only objective implementations and matched objective/architecture experiment configurations.
- Data preparation, provenance manifests, dataset audits, first-divergence negative-position policy, and finite-state procedural constraint generation.
- Contextual inference training, a bounded NAPS latent activation-pathway prototype, representation probes, and external SQLite-WAL experience storage.
- Kaggle experiment runner, CPU smoke checks, target-architecture checks, and automated tests.

## Newest bounded evidence

Run #34 and Run #35 completed 6,000 optimizer updates on Kaggle Tesla T4 hardware using synthetic finite-state tasks. Run #35 completed its full workflow and reported 57.68% in-distribution top-1 legal accuracy but only 14.58% on held-out rule combinations. See [docs/RUN_34_35_RESULTS.md](docs/RUN_34_35_RESULTS.md).

The latest software CI run #521 passed the full test suite, CPU smoke paths, compilation, architecture validation, experiment matrix validation, and Kaggle notebook validation.

## Not included or not claimed

- No completed natural-language training run or demonstrated coherent text generation.
- No approved natural-language corpus; the 31-item candidate list has zero rights-reviewed entries.
- No validated multi-GPU distributed trainer.
- No validated eight-core TPU training or TPU checkpoint/resume.
- No multi-seed confirmation of the procedural results.
- The MIT License is included with the ControlZBot copyright notice.

The current evidence is limited to software validation and synthetic constraint experiments. All capability claims must remain within that scope.
