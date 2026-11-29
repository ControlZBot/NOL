# NOL documentation

This directory contains the curated entry points for the repository. Older experiment notes and version snapshots remain at the repository root or under `research/`; use the current-status pages below when you need the latest project state.

## Start here

- [Project status](PROJECT_STATUS.md) — what exists, what has been tested, and what is not ready.
- [Run #34 and Run #35 results](RUN_34_35_RESULTS.md) — synthetic experiment outcomes and interpretation.
- [Expected results and success criteria](EXPECTED_RESULTS.md) — what would count as progress, and what those results would not prove.
- [Reproducing experiments](REPRODUCING.md) — local tests, CPU smoke checks, and Kaggle workflow instructions.

## Technical references

- [Source map](SOURCE_MAP.md) — where the main model, training, data, evaluation, experiment, and test components live.

- [Architecture specification](../ARCHITECTURE.md)
- [NAPS prototype](../research/NAPS_PROTOTYPE.md) — bounded latent activation-pathway exploration, current implementation boundary, tests, and integration criteria.
- [Unified constraint systems design](../CONSTRAINT_SYSTEMS_DESIGN.md)
- [Negative objective diagnostics](../research/NEGATIVE_OBJECTIVE_DIAGNOSTIC.md)
- [Procedural experiment matrix](../research/PROCEDURAL_EXPERIMENT_MATRIX.md)
- [Run #35 experiment plan](../research/RUN35_STATE32_SCALE_PLAN.md)
- [Training readiness](../TRAINING_READINESS.md)
- [GPU readiness](../GPU_READINESS.md)
- [TPU readiness](../TPU_READINESS.md)
- [Data acquisition](../DATA_ACQUISITION.md)
- [Corpus rights review](../CORPUS_REVIEW.md)

## Code map

- `architecture/`: neural model and NCFN components.
- `objectives/`: negative-only objectives.
- `data/`: synthetic and corpus data pipelines, provenance, and validation.
- `training/`: optimization, sampling, checkpointing, and task-specific trainers.
- `evaluation/`: diagnostics and evaluation.
- `tools/`: command-line tools and experiment helpers.
- `configs/`: experiment configurations.
- `tests/`: automated tests.
- `research/`: detailed design documents and experiment records.

The root-level `RELEASE_NOTES_v0.x.md` files and older validation notes are historical snapshots, not current readiness statements. The current snapshot is described in [Project status](PROJECT_STATUS.md).
