# Repository Development Workflow

## Repository status

The NOL repository is private. The source code, research notes, architecture specifications, and experiment records are maintained for internal development. No open-source licence has been granted.

## Branch model

The repository uses a small number of long-lived branches for integration and isolated workstreams.

| Branch | Purpose |
|---|---|
| `main` | Stable, reviewed project state. Changes are merged only after validation. |
| `develop` | Integration branch for completed work from the active development areas. |
| `architecture/ncfn` | Architecture implementation, equations, parameter accounting, and ablations. |
| `training/framework` | Training loop, optimization, sampling, checkpointing, and resume behavior. |
| `data/corpus-pipeline` | Data acquisition, source manifests, corruption generation, and dataset audits. |
| `accelerators/gpu-tpu` | CUDA profiling, Kaggle execution, TPU v5e-8 compatibility, and distributed execution. |
| `research/objectives-evaluation` | Objective comparisons, evaluation methods, diagnostics, and experiment reports. |

A branch is a separate line of project history, not a storage directory. Each workstream branch begins from the same project baseline and contains the complete repository tree. Changes should be made in the branch that owns the relevant component and then reviewed before integration.

## Change flow

1. Create or update a workstream branch from `develop`.
2. Make one coherent change at a time.
3. Run the relevant tests and record the exact commands and results.
4. Open a pull request from the workstream branch into `develop`.
5. Review the diff for correctness, reproducibility, documentation accuracy, and accidental data or credential inclusion.
6. Merge completed work into `develop`.
7. Promote a validated, integrated state from `develop` to `main` through a reviewed pull request.

Do not merge an unprofiled accelerator configuration into a state described as full-scale ready. Do not describe a CPU smoke test as a GPU or TPU result.

## Commit message format

Use concise, descriptive messages with a consistent type prefix:

```text
architecture: document NCFN field equations
training: verify checkpoint recovery after accumulation
data: add source-manifest validation
accelerators: require CUDA for target profiling
research: add paired objective comparison protocol
docs: update v0.11 readiness assessment
```

Avoid vague messages such as `update`, `misc`, `fix stuff`, or `new version`. A commit should describe the specific change it records. Version changes should be accompanied by release notes and validation results.

## Versioned snapshots and large files

Keep executable source, configuration, documentation, tests, and small deterministic experiment outputs in Git. Do not commit raw corpora, prepared training arrays, model checkpoints, caches, or run directories. These are excluded by `.gitignore` and should be stored as separately managed research artifacts with recorded checksums and provenance.

A release snapshot should identify the exact version, source commit, configuration, test result, and known limitations. Do not treat an archive upload as a substitute for review of the extracted source tree.

## Validation expectations

Before a change is merged, run the tests relevant to the affected component. Changes to the target architecture or training path also require parameter-count checks, numerical checks, and checkpoint-resume checks as appropriate. Changes to the data pipeline require provenance and split-integrity tests. Accelerator changes require actual hardware profiles before they can be described as hardware-verified.

All research reports must distinguish software verification, synthetic experiments, hardware measurements, and model-training results. Negative-loss reduction alone is not evidence of useful sequence behavior.
