# NOL source map

This page maps the research implementation to its main source directories. It is a navigation guide, not a guarantee that every helper or internal function has a separate API reference. For exact behavior, the source code and tests are authoritative.

## Core model and architecture

| Path | Purpose |
|---|---|
| `architecture/model.py` | NCFN configuration, model assembly, forward path, activation traces, NAPS construction, and feature-intervention diagnostics |
| `architecture/constraint_field.py` | Constraint-field layer and the local, memory, inhibitory, and unified-field mechanisms |
| `architecture/naps.py` | Bounded latent activation-pathway exploration prototype |
| `architecture/README.md` | Short architecture orientation |
| `ARCHITECTURE.md` | Mathematical and conceptual architecture specification |
| `CONSTRAINT_SYSTEMS_DESIGN.md` | Broader constraint-system design rationale |

## Objectives and training

| Path | Purpose |
|---|---|
| `objectives/` | Negative-only loss variants, including margin, negative-set, and per-class objectives |
| `training/train.py` | Main model training entry point |
| `training/procedural.py` | Procedural finite-state task training |
| `training/contextual.py` | Demonstration-based contextual-inference experiment path |
| `training/checkpoint.py` | Checkpoint serialization and compatibility |
| `training/sampler.py` | Checkpointable curriculum / sampling mechanisms |
| `training/gradient_clipping.py`, `training/gradient_geometry.py` | Gradient control and diagnostic measurements |
| `training/amp.py` | Mixed-precision support |
| `training/experience_memory.py` | External episodic experience-memory implementation |

## Data and evaluation

| Path | Purpose |
|---|---|
| `data/procedural_constraints.py` | Synthetic finite-state task generation |
| `data/contextual_inference.py` | Contextual demonstration-task generation |
| `data/corruption.py` | Negative-label corruption transforms |
| `data/prepare.py`, `data/audit.py` | Data preparation and auditing |
| `data/source_manifest.py`, `data/SOURCES.md` | Source tracking and provenance metadata |
| `evaluation/` | Legal/forbidden metrics, calibration, counterfactual and intervention diagnostics |
| `nol/relations.py` | Explicit symbolic relation-closure utility, separate from the neural optimizer |

## Experiments, configurations, and tests

| Path | Purpose |
|---|---|
| `configs/` | Model profiles, smoke tests, ablations, and named experiment configurations |
| `experiments/` | Objective-geometry analysis and related research utilities |
| `research/` | Research proposals, experiment plans, postmortems, and status notes |
| `research/NAPS_PROTOTYPE.md` | NAPS implementation boundary, tests, and integration gate |
| `tools/` | CLI entry points for generation, training, evaluation, profiling, validation, and probes |
| `tests/` | Unit, integration, regression, and software-contract tests |
| `notebooks/` | Kaggle experiment runner notebook |
| `.github/workflows/` | Automated software checks and experiment workflows |

## Recommended reading order

1. [README](../README.md) for project scope and current evidence.
2. [Architecture specification](../ARCHITECTURE.md) for the NCFN design.
3. [NAPS prototype note](../research/NAPS_PROTOTYPE.md) for the separate pathway explorer.
4. [Project status](PROJECT_STATUS.md) and [Run #34 / #35 results](RUN_34_35_RESULTS.md) for readiness and measured outcomes.
5. The relevant implementation and test files before changing a component.

## Documentation boundary

The repository includes the complete source snapshot proposed in the publication pull request and technical notes for the major subsystems. It is not a generated, exhaustive API manual: small helpers, internal arguments, and all code paths are not individually described here. When documentation and implementation diverge, report the discrepancy and verify the behavior against tests and source before relying on it.
