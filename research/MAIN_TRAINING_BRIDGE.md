# Main-training bridge and negative-objective identifiability study

**Status:** proposed experiment plan; no new training run has been launched.
**Purpose:** move toward a natural-language pilot without treating the synthetic 70% target as a prerequisite, while directly testing whether the strict-negative objective supplies enough learning signal.

## Decision

The 70% held-out legality target in `docs/EXPECTED_RESULTS.md` is a success criterion for the existing 32-state procedural benchmark. It is not a scientifically justified gate for beginning a separate natural-language pilot. Failure on that benchmark remains important evidence about compositional generalization, but it should not indefinitely block data preparation or a carefully bounded language pilot.

Do not start a large-scale language run yet: the repository currently records zero rights-reviewed source documents, and the negative-label validity problem is unresolved.

Work proceeds on two tracks in parallel:

1. **Language-data and pipeline preparation** now.
2. **Objective identifiability and behavioral diagnostics** on small controlled tasks.

## Why identifiability needs testing

The current procedural objective receives logits and explicitly marked forbidden class IDs. It does not receive a correct class or a positive reward. For a context with forbidden set (N), the negative-set mass objective constrains (p(N\mid x)); the log-odds variant constrains the odds associated with that forbidden mass.

Even if the forbidden-mass constraint is satisfied, the objective does not uniquely specify how probability should be distributed among the unmarked classes. Many distinct distributions can satisfy the same negative constraint. Parameter sharing and inductive bias may still produce useful generalization, but the objective itself does not directly select one preferred unmarked class.

This is a structural property, not evidence by itself that learning is impossible. The experiment must determine whether the architecture and data structure provide enough useful inductive bias.

## Experiment A — controlled negative-information sweep

Build a small, fully enumerable task where the evaluator knows the valid and invalid outcomes, but the optimizer receives only negative IDs.

For identical contexts and rule families, vary the amount and structure of negative information:

- **Sparse negatives:** only a small, verified subset of invalid outcomes is marked.
- **Broad negatives:** most invalid outcomes are marked.
- **Complete invalid-set negatives:** every invalid outcome is marked, as in the current procedural task.
- **Ambiguous allowed set:** multiple outcomes remain valid, so no single positive target is implied.

Keep model size, optimizer, training steps, data split, and seed fixed within each comparison. Use at least three seeds for any condition that appears promising.

Report:
- forbidden probability mass;
- total probability mass on the evaluator's valid set;
- top-1 validity (not exact-match accuracy where multiple answers are valid);
- entropy within the valid set;
- output diversity and dominant-class fraction;
- calibration and per-rule held-out results;
- training-vs-held-out gaps.

Do not use the evaluator's valid-set information in the optimizer. It is evaluation-only.

## Experiment B — objective and gradient audit

For each objective already implemented, verify on hand-constructed logits that:
- gradients are nonzero only through explicitly marked forbidden classes and their softmax coupling;
- no unmarked class is supplied as a target;
- satisfying the forbidden-mass budget does not create an artificial positive reward for one particular unmarked class;
- loss and gradient behavior are finite across sparse-set sizes and extreme logits.

Compare the current negative-set log-odds objective with negative-set mass, log-probability margin, unlikelihood, and per-class negative hinge under matched data and compute. Do not combine objective changes with clipping or data-scale changes in the same comparison.

## Experiment C — actual behavior

Every diagnostic training run must preserve:
- best-validation model weights;
- final model weights;
- optimizer and RNG state for resume;
- exact model/objective/optimizer configuration;
- dataset and split manifest hashes;
- evaluation metrics and per-rule results.

Run `tools/generate.py` against the saved checkpoint. Record raw byte outputs for fixed prompts and seeds, alongside an untrained-model baseline. Treat generation as behavioral inspection, not proof of language competence.

## Natural-language pilot readiness

The synthetic 70% benchmark target is not a prerequisite. A bounded language pilot may begin once all of these pilot-specific requirements are met:

1. At least 30 independent source documents have documented rights review for the intended use and jurisdiction, with adult review where required.
2. At least 100,000 prepared training examples exist, with document-level 80/10/10 splits and zero document overlap.
3. Every training negative has source/context provenance and a recorded, context-specific reason it is considered invalid. A random byte substitution alone is not sufficient.
4. A human-reviewed audit sample of at least 500 negative labels has zero confirmed false-negative labels; any failure triggers correction and a new audit. This is a proposed pilot QA threshold, not a universal statistical guarantee.
5. The strict-negative data audit passes, and no positive next-byte target, clean-target cross-entropy, teacher-forcing loss, or positive reward reaches the optimizer.
6. A representative 1,024-byte CUDA preflight completes with finite loss/gradients and checkpoint save/load/resume.
7. A held-out-document evaluation protocol and fixed generation prompts are registered before training.

A first pilot can use one seed and a deliberately bounded step budget. Do not scale it into a long main run until its data audit, checkpoint recovery, behavior, and held-out diagnostics are reviewed. Use at least three seeds before making a robustness claim.

## What this plan does not require

- Passing the current 32-state 70% target before preparing language data.
- Validating TPU support before a single-GPU pilot.
- Claiming coherent generation or competitive language performance.
- Increasing steps, model size, or data volume without a specific hypothesis.

## Stop conditions

Pause scaling if:
- the negative labels cannot be justified independently of the original next-byte target;
- the data audit finds leakage or source-rights uncertainty;
- training collapses to low-diversity or highly miscalibrated outputs;
- held-out results do not improve over an untrained baseline after controlled trials;
- checkpoint recovery or representative hardware preflight fails.

A negative result is an acceptable research outcome. The goal is to find out whether strict-negative learning works, not to manufacture a success metric.
