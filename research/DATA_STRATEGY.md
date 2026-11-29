# NOL data strategy

NOL needs two distinct data tracks. Do not confuse language-corpus preparation with controlled reasoning experiments.

## Track A — first-model negative-only language experiment

The existing byte-level trainer expects independent source documents and derives corrupted contexts plus explicitly marked negative byte continuations. For a meaningful first research run:

- use at least 30 independent documents, preferably substantially more;
- record exact edition, source URL, access date, license/public-domain evidence, reviewer role, review date, and jurisdiction;
- have an adult help review rights for Romania/EU before using any candidate text;
- split by document before generating corruptions;
- retain source/donor hashes and corruption provenance;
- never pass clean next-byte targets, positive cross-entropy, or answer rewards to the optimizer.

The current candidate list is only a shortlist. It is not a cleared corpus. A US public-domain label is not sufficient proof of public-domain status in Romania/EU. No candidate should be treated as approved until the exact edition is reviewed.

### Why ordinary corruption is not enough

Replacing a byte, shuffling a span, or splicing text does not prove that the resulting continuation is invalid. The same byte may be valid in another context. The existing first-divergence pipeline improves causal attribution and provenance, but it does not establish semantic invalidity.

Therefore, the first real-data experiment must report the negative-label validity limitation. Do not interpret a falling negative loss as evidence that the model learned correct language.

## Track B — NAPS and negative-constraint mechanism experiments

Build a separate procedural benchmark in code rather than collecting more books. Use small finite-state systems, rule-constrained sequences, graph paths, and symbol-renaming tasks generated from explicit rules.

Each generated example should carry:
- a compact rule system and current state;
- a set of candidate transitions;
- negative labels only for candidates that the generator's exact rules prove illegal;
- a separate evaluator-only solution or verifier;
- a generator seed and full rule provenance;
- a split identifier based on rule structure, not merely a random row split.

Hold out combinations of rules and symbol mappings so evaluation tests structural transfer. The evaluator may know the valid solution to score correctness, but the strict-negative optimizer must not receive that solution as a positive target or reward.

Start with deterministic verifiers. A candidate is rejected only when the rule engine can prove it violates a rule. Unknown or merely unobserved candidates remain unlabeled, not negative.

### Scope of the current procedural generator

The current implementation is narrower than a pathfinding or general puzzle-solving benchmark. It tests **local next-transition legality**: given the encoded rule signature and source state, suppress every state that the explicit transition rule forbids. The context also contains a goal symbol, and the generator computes an evaluator-only valid path, but neither the goal nor the path determines the optimizer's negative labels. The evaluator reports local forbidden/legal probability mass; it does not yet score whether NOL finds or constructs the path to the goal.

Likewise, the current NAPS smoke check verifies shared-transition wiring, finite latent trajectories, and tensor shapes. It does not feed a symbolic verifier's constraint feedback into NAPS, rank candidate paths, or demonstrate solution search. Those capabilities remain unimplemented and must not be inferred from a passing smoke test.

Treat the current dataset as a controlled **rule-conditioned exclusion experiment**, not evidence of path planning, puzzle solving, or general reasoning. A later pathfinding benchmark would need its own explicit objective-independent verifier and evaluation protocol, while keeping all optimizer signals strictly negative-only.

## Smoke-test layers

1. **Software smoke:** CPU tests with tiny synthetic fixtures. This checks tensor shapes, objective math, gradients, checkpoint/resume, and data plumbing. It is not a training result.
2. **Accelerator profile:** a disposable synthetic-input run on the target Kaggle GPU. It measures throughput and memory, not learning and not corpus readiness.
3. **Synthetic constraint smoke:** generate with `python -m data.procedural_constraints --output_dir /tmp/nol-procedural`, then use the unified entry point: `python -m training.train --config configs/procedural_negative_smoke.yaml --data_dir /tmp/nol-procedural`. This exercises sparse multi-negative constraints, optimizer gradients, validation, checkpointing, and final test reporting without third-party text rights. The smaller `tools/smoke_procedural_constraints.py` remains a mechanism-level check that also exercises shared-transition NAPS.
4. **Reviewed-data smoke:** a short run on a small, fully audited real corpus after rights and negative-label review.
5. **Research training:** the separately authorized 10,000-step run, only after all gates pass.

The existing Kaggle notebook's `profile` mode corresponds to layer 2. Its current `smoke` mode requires a prepared/reviewed dataset and is not the synthetic constraint smoke in layer 3. Do not conflate these modes. The current workflow must be checked before invoking either mode; a submitted Kaggle job is not proof of successful completion.

## Current state

- Language corpus: 31 candidate titles are listed, but no rights reviews are recorded as complete.
- Procedural benchmark: `data/procedural_constraints.py` generates finite-state tasks, independently verifiable legal/forbidden transitions, held-out rule signatures, optimizer-only JSONL and sparse arrays, and separate evaluator answer files. `training/procedural.py` is now selected through the unified `training.train` entry point using `data.format: procedural_sparse`; it supports negative-only optimization, validation, checkpoint/resume, and held-out test reporting. This is a mechanism experiment, not a language-model training result.
- CPU software smoke: previously exercised a reduced synthetic fixture, but it is not a substitute for the new procedural benchmark.
- Kaggle profile: an earlier profile submission was observed in progress, but its final status and output artifact were not verified. No successful target-hardware profile is established.
- Reviewed-data Kaggle smoke: not run. No reviewed dataset is ready.
