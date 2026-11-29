# NOL v0.16 — Training Readiness

> **Current experiment update (2026-11-29):** Run #34 and Run #35 have now completed their 6,000-step synthetic procedural training budgets. Run #35's held-out-rule top-1 legal accuracy was 14.58% with 86.32% forbidden probability mass. These results do not meet the research gates and do not authorize natural-language training. See [the Run #34 / Run #35 report](docs/RUN_34_35_RESULTS.md) and [current project status](docs/PROJECT_STATUS.md).

## Current state

NOL is being developed as one unified research system. The first-model learning boundary is strict negative-only: no positive next-byte targets, positive cross-entropy, preference rewards, positive training phase, or hybrid objective.

The current draft increment adds:
- the unified NCFN constraint field;
- a bounded NAPS latent-path prototype;
- external SQLite-WAL experience storage;
- procedural finite-state constraint generation with multiple forbidden byte IDs per context;
- a procedural sparse negative-only trainer routed through `training.train`.

This is software integration work, not evidence that the model has learned language or general reasoning. The PR remains a draft and must not be merged without explicit authorization.

## Known research limits

- A byte corruption in natural text is not necessarily a semantically invalid continuation. The text corpus still needs legally reviewed sources and careful negative-label validation.
- The procedural benchmark has exact transition rules, so its forbidden labels can be checked against those rules. However, the current loss only suppresses forbidden state symbols. It does not reward a legal transition, require the output to remain inside the task alphabet, or teach a path to the goal. Probability assigned to unrelated byte values can therefore evade the measured forbidden mass. Low forbidden mass alone is not task-solving success.
- The procedural evaluator keeps solution paths separate from optimizer-side records. Evaluation must remain independent of optimizer inputs and checkpoint selection.
- NAPS currently emits bounded latent trajectories. It does not yet rank, prune, merge, decode, independently verify, or train pathways end-to-end.
- Experience memory is external episodic storage. There is no complete worker coordinator, automatic embedding generator, or neural-memory integration.
- Negative-only constraints underdetermine a unique answer. A model can suppress known negatives while remaining uninformative or collapsing.

## Software and architecture gates

Before any accelerator experiment:
1. Complete the repository-wide correctness, edge-case, numerical-stability, and data-leakage audit.
2. Pass the full automated test suite on the exact latest branch head.
3. Pass Python compilation and notebook JSON validation.
4. Verify the instantiated target parameter count and all configured ablation counts.
5. Exercise procedural generation, strict rule-label validation, sparse multi-negative loss, training, validation, final test reporting, and checkpoint resume.
6. Verify checkpoint continuation reproduces the same next sample order and optimizer trajectory as an uninterrupted run.
7. Confirm evaluator-only answers and solution paths never enter optimizer-side arrays, metadata, or training batches.
8. Keep NAPS isolated until causal behavior, gradient ownership, and matched-compute comparisons are tested.

A CI run on an earlier commit is not evidence that the current head passes. A skipped compile or architecture check is not a pass.

## Accelerator readiness

Kaggle CUDA GPU is the primary target. The expected target is 103,659,376 trainable parameters, width 768, 14 layers, sequence length 1,024, microbatch 1, gradient accumulation 8, and 10,000 optimizer steps.

The target-GPU profile must:
- run on the actual Kaggle CUDA device;
- use the exact current target configuration;
- perform at least two warmup steps and five measured optimizer steps;
- report finite losses and finite, nonzero gradients;
- report peak allocated/reserved memory and remaining headroom;
- record the exact config fingerprint and actual device name.

The reported optimizer-compute estimate is a lower bound. Validation, checkpoint serialization, data loading, startup, interruptions, and accelerator-session limits must be measured or budgeted separately.

TPU v5e-8 remains optional and profile-only. Eight-core TPU training, distributed optimization, XLA-specific checkpoint/restart, and measured TPU memory/throughput are not implemented or validated. A proposed 100,000-step TPU run is therefore not yet launch-ready; it requires a dedicated implementation and profile before committing the full corpus/training budget. TPU work must not block the CUDA baseline.

## Natural-language corpus gate

The current candidate register is not a reviewed corpus. Before a real-text experiment:
- obtain at least 30 independent documents;
- review the exact edition and rights status for the intended jurisdiction with an appropriate adult reviewer;
- complete the source manifest, including URLs, access dates, reviewer role, review date, jurisdiction, and evidence;
- split documents before corruption generation;
- prepare the first-divergence dataset and pass the strict provenance audit;
- confirm no clean source text is passed to the optimizer as a target.

A US public-domain label alone does not establish that a text is public domain in Romania or throughout the EU.

## Go / no-go sequence

- [ ] Finish repository hardening and resolve all findings.
- [ ] Pass the full CI suite on the final audited commit.
- [ ] Complete procedural smoke, evaluator-isolation, and exact checkpoint-resume tests.
- [ ] Verify target architecture parameter counts and configuration matrix.
- [ ] Complete the actual Kaggle CUDA target profile.
- [ ] Complete rights review and source-manifest validation.
- [ ] Prepare and strictly audit the natural-language dataset.
- [ ] Run a short real-data smoke and checkpoint-resume test.
- [ ] Re-run the strict preflight using the measured target profile.
- [ ] Obtain explicit authorization before any full 10,000-step training run.

No Kaggle profile, Kaggle smoke, full target training, or PR merge is authorized by this document.
