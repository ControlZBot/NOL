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