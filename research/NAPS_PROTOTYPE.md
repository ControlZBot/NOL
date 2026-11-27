# NAPS prototype: first implementation boundary

## What exists

`architecture/naps.py` implements a bounded recurrent latent-state explorer:

- Input: causal NCFN feature tensor `[batch, time, dim]`.
- Branch initialization: one learned branch code per candidate pathway.
- Integrated transition: the wrapper can bind to the exact selected `ConstraintFieldLayer` object owned by the NCFN. Its existing parameters are reused across branches and recurrent steps; the wrapper does not own a duplicate copy.
- Output: complete trajectory tensor `[steps + 1, batch, branches, time, dim]`.
- Bounded work: both recurrent steps and branch count are fixed in configuration.
- Causality: the module does not mix information across time positions. It relies on its input features already being causal.

## Deliberately not implemented

This is not yet a complete search algorithm. It does not rank pathways, prune or merge branches, detect convergence, decode answers, or verify solutions. `NOLFieldNetwork.forward_activation_trace()` exposes the embedding plus each real NCFN layer activation. `inspect_feature_intervention()` performs a controlled channel ablation and measures downstream feature/logit changes; this is a causal diagnostic, not proof that a channel has a human-readable meaning. It does not inspect model weights or claim that activation magnitude means correctness. Those additions require a defensible evaluation signal and controlled tests.

Activation tracing, exact shared-layer binding, and channel-intervention diagnostics are integrated with `NOLFieldNetwork`. The procedural trainer currently trains the NCFN with sparse multi-negative constraints; NAPS remains an inference-time research mechanism and is not yet trained end-to-end or allowed to alter the loss. Integration into the optimization objective remains gated on matched-compute evidence.

## Initial tests

The test suite checks tensor shape, finite values, gradient flow, deterministic state-dict restoration, input validation, causal position isolation, exact NCFN-layer object reuse, and activation-intervention plumbing. A separate procedural training test exercises the sparse negative-only trainer. These are software invariants, not evidence that NAPS solves puzzles.

## Next experimental data

Use procedurally generated finite-state tasks with:
1. explicit transition rules;
2. held-out rule combinations and symbol renamings;
3. a verifier that checks candidate solutions independently;
4. negative labels only for transitions proven illegal by the generator's rules;
5. separate evaluator-only answer keys that are never passed to the optimizer.

The known solution may be used by the evaluator to measure correctness, but it must not become a positive training target in the strict-negative experiment. Compare ordinary NCFN features, one recurrent pathway, and multiple pathways at equal total compute.

## Integration gate

Do not connect NAPS to the 100M model or training loop until:
- tests pass on CPU and CUDA;
- matched-compute experiments demonstrate a repeatable improvement on held-out task structures;
- false convergence and confident incorrect pathways are measured;
- the compute and memory costs are recorded;
- strict-negative training contains no positive target or reward leakage.
