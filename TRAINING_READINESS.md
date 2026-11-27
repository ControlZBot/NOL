# NOL-100 training readiness

## Current state

The pre-v0.14 NOL software path passed its earlier CPU validation. The unified-architecture v0.14 branch adds new components and must complete its own CI and smoke validation before it can be considered validated:

- 71 automated tests pass in the v0.13 source bundle.
- Python compilation passed for the earlier source bundle. The updated architecture parameter count must be verified by CI.
- A 20-step CPU smoke run completed with a reduced model and synthetic fixture documents. It exercised data preparation, auditing, optimizer updates, validation, checkpoint creation, and final test reporting.

This establishes that the software can execute a small training run. It is not a research result. No full-size model has been trained, no rights-reviewed corpus has been prepared, and no physical accelerator profile has been completed.

## First baseline

The current research target is configs/nol100.yaml with the log_probability_margin objective, unified constraint field, adaptive negative pressure, constraint curriculum, and gradient-geometry diagnostics. The target config requires the first_divergence dataset policy.

Under this policy, only the earliest changed byte in each corrupted sequence is marked. All bytes before that position are unchanged, so the model scores the marked candidate under the original source prefix. The legacy all_changed policy remains available for comparison. Its later marked bytes can be conditioned on prefixes that already contain corruption.

This change improves context alignment but does not establish semantic invalidity. A replacement byte may still be a valid continuation in its context.

## What is still required

1. **Target GPU profile (corpus-independent).** Run the exact target configuration in Kaggle profile mode. The profiler performs two warmup steps followed by at least five measured optimizer steps. Record actual device, memory headroom, throughput, finite losses, and nonzero gradients. This can be completed before source data is prepared.
2. **Rights-reviewed source corpus.** At least 30 independent documents are required by the target config. The current 31-title candidate register has zero completed rights reviews. Each exact edition and its contributors must be reviewed for the intended jurisdiction; a catalog or US public-domain label is not sufficient.
3. **Completed source manifest.** Every selected text needs its source URL, access date, rights status, reviewer role, review date, jurisdiction, and evidence in sources.csv.
4. **Research dataset.** Prepare the 1,024-byte dataset with --negative_position_policy first_divergence, then pass the strict data.audit gate. The audit must report reviewed provenance and document-level split integrity.
5. **Real-corpus smoke and recovery.** Run a short job using the prepared corpus, verify validation and diagnostics, save a checkpoint, resume it, and confirm the run contract matches.
6. **Full-run estimate.** Use measured optimizer-step time for a compute-only lower bound, then separately measure or budget validation, checkpoint serialization, data loading, startup, and accelerator-session interruptions before deciding whether the 10,000-step run can complete.

## Baseline target configuration

- Parameters: 103,659,376
- Sequence length: 1,024 bytes
- Microbatch: 1
- Gradient accumulation: 8
- Optimizer steps: 10,000
- Optimizer: AdamW
- Learning rate: 1e-4
- Warmup: 100 steps
- Checkpoints and negative-only in-distribution / OOD validation enabled

The trainer is single-GPU. Multi-GPU DDP is not implemented. TPU support remains a separate profile-only path and is not required to complete the CUDA baseline.

## Objective extensions

The current training data supplies one negative byte ID per marked context. The indexed set-mass adapter therefore represents singleton sets and is mathematically equivalent to the corresponding single-class probability-margin hinge at the same threshold.

A genuinely different multi-negative experiment still requires a representation containing several independently justified negative byte IDs for the same context. That extension is not required to run the first singleton-negative baseline, but it is required before claiming that multi-negative set supervision has been implemented or evaluated.

## Go / no-go sequence

- [ ] Run the corpus-independent 2-warmup + 5-measured-step CUDA target profile and confirm memory headroom.
- [ ] Complete source rights review with an adult reviewer and create the reviewed manifest.
- [ ] Prepare the research dataset with --negative_position_policy first_divergence.
- [ ] Pass data.audit with strict provenance enabled.
- [ ] Upload the project archive and reviewed dataset to the training environment.
- [ ] Run a short real-corpus training and checkpoint-resume test.
- [ ] Pass tools/research_preflight.py.
- [ ] Start the 10,000-step baseline and preserve checkpoints, metrics, and test reports.

A passing software test or falling negative loss does not demonstrate useful sequence behavior. Report collapse, null results, and negative outcomes without treating them as success.


## Unified architecture validation gate

The v0.14 extension is not yet a training result. Before any full training:
- pass the updated software suite and compile checks;
- verify the instantiated parameter count (expected 103,659,376);
- test causal invariance, checkpoint/resume with the curriculum sampler, finite gradients, and the relational closure utility;
- profile the updated architecture on Kaggle CUDA, including curriculum and diagnostic overhead;
- run a reduced real-data smoke only after the rights-reviewed corpus and manifest gates are satisfied.

The relational closure engine is a controlled symbolic reference utility. It must not be mistaken for learned relational reasoning by the neural model.
