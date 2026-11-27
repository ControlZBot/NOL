# NOL v0.16 — Parallel Experience and Model Runtime

## Scope

This document describes runtime and research infrastructure for the unified NOL ecosystem. It supplements the architecture and research decisions in `research/NOL_UNIFIED_ECOSYSTEM_PLAN.md`.

NOL has one shared neural core, training framework, data pipeline, checkpoint system, and inference runtime. Experiment profiles may enable or disable subsystems and objective terms, but they are configurations of one framework—not separate NOL-C/NOL-H model families.

Three systems must remain distinct:

1. **Parallel optimization:** multiple devices compute gradients for the same parameter set.
2. **Parallel exploration:** independent workers investigate different tasks, hypotheses, puzzle branches, or constraint subsets.
3. **Persistent experience memory:** workers publish provenance-bearing records that later workers can retrieve.

## 1. Parallel exploration architecture

A coordinator dispatches independent work units to isolated workers. A work unit contains a task identifier and scope, current state and constraints, a bounded resource budget, a unique worker/run identifier, and a required output schema.

Workers may explore different decompositions, search branches, or hypotheses concurrently. They do not directly overwrite shared model parameters.

Workers publish records to an append-only experience store. The coordinator deduplicates records, checks provenance and scope, preserves verification status, and decides which records may be retrieved by later workers. Corrections create new linked records rather than silently rewriting history.

## 2. Experience memory

An experience record may store:
- task key and scope;
- compact description of the situation;
- discovered relation, method, or partial result;
- status and verification evidence;
- provenance and originating run;
- optional representation embedding;
- tags and deterministic record ID.

Retrieval is advisory. The receiving worker must check whether assumptions and domain match the current problem. Distinguish an exact remembered answer from a reusable method and from a newly derived consequence.

The initial SQLite-WAL implementation in `training/experience_memory.py` is external episodic storage, not learned neural memory and not yet a complete runtime integration.

Memory retrieval is runtime context only in the current first-model plan. It must not enter the optimizer as a positive target, reward, or hidden supervision signal. The current learning boundary is strict negative-only.

## 3. NAPS integration

Neural Activation Pathway Search (NAPS) is a first-class research subsystem specified in `research/NOL_UNIFIED_ECOSYSTEM_PLAN.md`.

At runtime, NAPS is intended to:
- obtain an initial latent state from the neural core;
- iteratively update it through a shared recurrent transition;
- optionally maintain multiple candidate activation trajectories;
- compare trajectories using declared signals and available task constraints;
- reuse, merge, or prune states under explicit rules;
- decode a candidate answer and independently verify it where possible.

NAPS does not literally inspect source code or read weights as text. It explores the model's activation states. Recurrent stability is not proof of correctness, and multiple paths are not automatically better than one path at equal compute. The initial isolated prototype is in `architecture/naps.py`; it emits bounded trajectories but does not yet rank, prune, merge, decode, verify, or train pathways.

There is no adaptive-thinking/difficulty-gated mode in the design. NOL's intended reasoning capabilities are available by default; resource budgets are engineering limits, not capability tiers.

## 4. Parallel optimization

DistributedDataParallel (DDP) can synchronize gradients from different data shards. This accelerates optimization but does not mean the model is independently solving multiple tasks or accumulating experiences.

Recommended sequence:
1. establish single-device correctness and profile;
2. implement DDP with deterministic shard/sampler state;
3. compare distributed gradients against a single-device reference;
4. only then combine DDP with parallel exploration workers.

Do not use asynchronous parameter updates as the first implementation: stale gradients can make runs difficult to reproduce and diagnose.

## 5. Model-level runtime capabilities

These capabilities belong to the shared runtime and its interfaces, not necessarily to new NCFN layers:
- NAPS recurrent activation exploration;
- structured problem state and constraint context;
- parallel exploration and task orchestration;
- persistent episodic experience retrieval;
- reusable method/skill records with verification;
- optional external tool adapters for calculation, code, search, and symbolic verification;
- provenance-aware evidence handling and uncertainty reporting.

The model remains a language model. These mechanisms change how it processes and works through tasks; they do not replace language input/output or establish human-like cognition.

## 6. Relationship to learning objectives

Pure negative constraints generally underdetermine a unique answer: many outputs may avoid all known forbidden outcomes. Search, memory, and inference can reduce uncertainty without adding positive training targets, but they do not remove this limitation.

The first-model training framework remains strictly negative-only. The unified framework may compare multiple explicitly declared negative-only objective families, including local forbidden-continuation penalties, unlikelihood, multi-negative set constraints, sequence-level forbidden-pattern constraints, relational constraint penalties, and NAPS trajectory-exclusion experiments. Each signal must be traceable to an explicitly forbidden outcome or violated constraint. Positive next-byte targets, positive cross-entropy, reward-based success signals, and hybrid objectives are outside the current NOL plan.

## 7. Required experiments

1. Memory retrieval precision: relevant vs misleading retrieved episodes.
2. Duplicate-work reduction: repeated task families with and without memory.
3. Transfer: changed symbols, changed surface wording, same underlying structure.
4. Branch exploration: parallel vs serial search at equal total compute.
5. Contradiction handling: conflicting worker reports and assumption mismatch.
6. Memory poisoning resistance: inject plausible but false candidate records and verify they are not promoted.
7. Reproducibility: same seed, worker schedule, and memory snapshot.
8. Ablation: no memory, exact-match memory, embedding retrieval, and verified-only retrieval.
9. DDP equivalence: distributed gradients vs single-device reference.
10. Strict-negative audit: confirm memory retrieval does not silently enter the optimizer as positive supervision.
11. NAPS matched-compute tests: feed-forward baseline, recurrent single path, and multiple paths.

## 8. Known v0.14 gaps to close before training

- The neural conflict score is a learned activation interaction, not a formal contradiction detector.
- Neural propagation currently connects adjacent latent positions, not arbitrary graph edges.
- The long-timescale field is a learned transform, not persistent cross-session memory.
- Feature competition encourages specialization but does not prove semantic disentanglement.
- The symbolic closure utility is a reference implementation, not a learned capability.
- The held-out neural relational generalization benchmark still needs implementation.
- Gradient geometry is a coarse diagnostic sketch and its history currently resets on resume.
- The curriculum's rarity score is a sampling proxy, not semantic difficulty.
- The current auxiliary field needs targeted tests for causal behavior, finite values, gradient flow, ablation behavior, and parameter-count accounting.

No training should begin until these gaps are fixed or explicitly accepted as limitations, the complete software suite passes, and the final data/provenance audit is complete.
