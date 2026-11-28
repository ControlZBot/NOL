# Run #33: contextual inference and curriculum comparison

Status: design track. Run #32 remains the symbolic-descriptor baseline. The curriculum config added alongside this document is a separate Run #32 sampler ablation; it does not change the default config.

## Why a new dataset is needed

Run #32's input directly encodes state count, transition steps, source, and goal. It tests compositional generalization with explicit rule metadata. It cannot establish that NOL inferred a hidden rule from examples.

Run #33 removes the symbolic rule header. Each input contains several demonstrations followed by a query:

- Each demonstration provides a source state, a goal state, and an explicit forbidden-next-state set.
- Demonstrations never provide a legal successor, positive action, next state, route, or solution path.
- The query provides its source and goal, but no rule descriptor.
- The optimizer receives only the query's explicitly verified forbidden-byte set. Evaluator-only legal states and shortest paths remain outside the training loader.

A rule family is sampled once per context, and demonstrations/query are generated under that same hidden family. Context families, not just individual rows, must be split to prevent near-duplicate leakage.

## Dataset tracks

1. **Contextual transfer, seen families:** train and evaluate on disjoint demonstration/query contexts from the same rule signatures.
2. **Compositional transfer:** hold out combinations of primitive transition steps while keeping each primitive visible in training.
3. **Rule-family transfer:** reserve a rule family or operator combination entirely for evaluation where the finite-state support permits it.
4. **Context ablations:** remove demonstrations, shuffle demonstration order, move the relevant demonstration farther away, and replace demonstrations with unrelated contexts. These are evaluation-only interventions.

Keep 64-, 128-, and 256-byte profiles separate. Length must come from adding semantically meaningful demonstrations, never padding. Each serialized record must have explicit delimiters and a versioned schema.

## Label and provenance contract

- Generate forbidden labels from the formal transition graph and query goal.
- Verify every marked negative before writing the dataset.
- Never infer that an unobserved action is forbidden.
- Hash each record, store the generator seed and split assignment, and maintain disjoint context-family manifests.
- Keep solution paths, legal successors, and full transition rules in evaluator-only files.
- Ensure no evaluator-only fields are imported by the training Dataset.
- Assert that only the query position carries optimizer labels.
- Include a byte-level audit that confirms no symbolic rule descriptor appears in the serialized input.

## Curriculum experiment

The separate procedural_gpu_curriculum.yaml is an ablation on the existing Run #32 dataset, not the Run #33 curriculum. It uses a balanced per-rule curriculum based on negative-set cardinality as a transparent sampling proxy: rows with fewer forbidden classes are introduced first, then the eligible fraction expands linearly from 25% to 100% over training.

This proxy is not a ground-truth difficulty score. It may correlate with constraint density and rule structure. The curriculum must be compared against the unchanged uniform sampler on identical data, seed, model, objective, steps, and evaluation. Report per-rule metrics and sample exposure. Do not select curriculum as default from a single seed.

## Run gate

Do not start a GPU run until the new generator, dataset loader, leakage tests, negative-label audits, CPU smoke test, and serialization audit pass. Then compare uniform and curriculum sampling across at least three independent seeds. The contextual-inference experiment is a finite formal-task test, not evidence of natural-language learning or general reasoning.

## Implementation status (2026-11-28)

The first executable Run #33 path is now present:

- `data/contextual_inference.py` generates four demonstrations plus one query.
- Each demonstration contains source, goal, and a 16-bit forbidden-state mask.
- The query contains only source and goal; its forbidden labels are optimizer-visible only as a sparse negative set at the final position.
- Optimizer JSONL deliberately excludes rules, query answers, legal states, and solution paths.
- Evaluator JSONL keeps rule definitions, demonstration provenance, legal successors, and verified solution paths separate.
- Seen-rule train/validation/test query pairs are allocated from disjoint pools. Demonstrations are sampled only from the same split's pool, preventing a training demonstration from reappearing as an evaluation query.
- Held-out evaluation uses the 12 unseen recombinations from the Run #32 split.
- `training/contextual.py` is a separate negative-only trainer. It never passes legal masks to the objective; legal masks are loaded only by evaluation datasets.
- `configs/run33_contextual_cpu_smoke.yaml` is a tiny CPU smoke profile.
- `configs/run33_contextual_gpu.yaml` is a prepared 3,000-step GPU profile. It is not approved for launch until CI and the CPU smoke profile pass.

The task tests transfer of a hidden transition constraint from demonstrations. It does not establish language learning, broad reasoning, or general intelligence. It is also important that the demo bit masks are themselves explicit constraint observations; the experiment asks whether NOL can compose them into query constraints, not discover the transition system from raw trajectories.


### Context-length profiles

The generator now supports 2, 4, or 8 demonstrations per context. The fixed
serialization lengths (including BOS) are 55, 103, and 199 tokens respectively,
so each profile fits within the 64-, 128-, and 256-token model windows without
padding. Demonstrations are sampled only from their own split's disjoint
source/goal pool. The GPU profiles are separate configurations; comparisons
must keep seed, rule split, objective, optimizer, and steps matched.


### Evaluation audit additions

The evaluator-only loader now recomputes every demonstration's forbidden-state
mask from the hidden formal transition rules, checks that the serialized
demonstration fields match evaluator metadata, recomputes the query's legal
successors, verifies the solution path, and checks that evaluator rows align
with optimizer records by task ID and context hash. These checks are evaluation
side only; the optimizer dataset loader does not load rule definitions.

The trainer reports aggregate forbidden mass, legal mass, and top-1 legal
accuracy, plus the same metrics per rule signature. This makes held-out
compositional failures visible instead of hiding them inside one aggregate.


## Kaggle execution path

The Kaggle runner now exposes a dedicated manual `contextual` mode and a
separate config selector for the 2-, 4-, and 8-demonstration profiles. It
generates the Run #33 dataset inside `/kaggle/working`, runs the dedicated
contextual trainer, and collects its validation/test report. No research
corpus dataset or corpus-rights approval is required for this formal task.

The trainer now selects the checkpoint using validation negative-set loss
only. It retains both the final-step checkpoint and the best-validation
checkpoint; test and held-out rule metrics are computed using the selected
best-validation state. Test splits are never used for checkpoint selection.

Run #33 has not been launched on a GPU. First require the latest CI to pass,
then manually dispatch the Kaggle workflow with mode `contextual`, choosing
the 4-demonstration profile as the initial baseline. The 2- and 8-demo
profiles should follow as matched context-length comparisons.


### Matched-compute profile budgets

The 2-, 4-, and 8-demonstration GPU configs use 6,000, 3,000, and 1,500
optimizer steps respectively, all at batch size four. With sequence lengths
55, 103, and 199 (including BOS), this keeps nominal input-token presentations
within roughly 11% across profiles. These are token-budget matched, not
optimizer-step matched; reports include steps, dataset passes, and nominal
token presentations so results can be interpreted correctly.


The GPU profiles also use the Run #32 learning-rate policy: 100-step linear
warmup followed by cosine decay to 15% of peak LR. The contextual trainer logs
the learning rate per step and reports the final scheduled value.


The evaluator also decomposes forbidden probability mass into out-of-alphabet
mass (bytes outside A-P) and illegal-in-alphabet mass (A-P states that violate
the query constraint). Their sum should equal total forbidden mass. This
prevents an apparently good aggregate from hiding a model that only learns the
state alphabet while failing to infer the actual rule.


### Independent-seed reproducibility

`tools/run_contextual_seed_sweep.py` runs the same selected profile over
independent model initializations and generated datasets (default seeds
1337, 2027, and 31415). It preserves each run's full report/checkpoints and
writes `seed_sweep_summary.json` with per-seed results plus mean, population
standard deviation, minimum, and maximum for held-out legal accuracy, legal
mass, forbidden mass, and the forbidden-mass decomposition.

Example (run only after choosing the GPU profile and confirming available
runtime/storage):

```bash
python tools/run_contextual_seed_sweep.py \
  --config configs/run33_contextual_gpu.yaml \
  --output_dir runs/run33_seed_sweep
```

The CI test exercises the orchestration with two tiny CPU seeds; it does not
replace the three-seed GPU experiment. No GPU seed sweep has been launched.


### Progressive demonstration curriculum

A separate `configs/run33_contextual_curriculum_gpu.yaml` profile trains on
the 8-demonstration dataset while exposing progressively longer prefixes:
2 demonstrations for the first 25% of steps, 4 for the next 35%, and all 8
for the final 40%. Query negatives remain unchanged; only the amount of
demonstration context changes. Validation and test always use the full
8-demonstration context.

The curriculum profile uses 2,308 steps at batch size four. Its phase lengths
(577, 808, 923 steps) are chosen to keep total nominal token presentations
within about 0.1% of the fixed 8-demonstration 1,500-step profile. The trainer
records the actual demonstration count and token presentations per run.
This is a separate ablation, not the default training recipe.
