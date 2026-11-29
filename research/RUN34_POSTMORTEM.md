# Run #34 postmortem — AGC procedural diagnostic

**Source:** commit `7fb870917ac394cc1fb893f5ea0c5b3e5decbe9f`  
**Workflow:** [GitHub Actions run #46203131028](https://github.com/ControlZBot/NOL/actions/runs/46203131028)  
**Artifact:** [nol-kaggle-46203131028.zip](https://github.com/ControlZBot/NOL/actions/runs/46203131028/artifacts/15288289779)

## Execution outcome

- The Kaggle kernel reached all **6,000 optimizer updates**; the report records 6,000 applied updates and zero zero-gradient steps.
- Evaluation reports and the kernel log were downloaded and uploaded as a GitHub Actions artifact.
- Kaggle then reported `KernelWorkerStatus.ERROR` because the optional representation-probe subprocess failed at import time: `ModuleNotFoundError: No module named 'architecture'`.
- The probe was launched as `python tools/probe_procedural_representations.py`. In that execution mode Python puts `tools/`, not the repository root, at the front of `sys.path`; imports such as `architecture.model` therefore failed.
- This was a post-training diagnostic failure, not a training-step failure. The old notebook used `check=True`, which promoted an optional diagnostic failure into a failed Kaggle kernel.

## Final-step metrics (step 5,999)

| Split | Top-1 legal | Forbidden mass | Legal-state mass | Confidence/correctness error |
|---|---:|---:|---:|---:|
| Train | 63.28% | 42.36% | 57.64% | 29.18 pp |
| Validation | 27.47% | 74.32% | 25.68% | 52.95 pp |
| In-distribution test | 29.04% | 73.35% | 26.65% | 51.96 pp |
| Held-out rules | 24.48% | 76.38% | 23.62% | 55.73 pp |

Additional observations:

- Train-to-held-out top-1 gap: **38.80 percentage points**.
- Held-out output uses all 16 classes as top-1 predictions; maximum class share is 12.5%. This is not a single-class collapse.
- Mean out-of-alphabet mass is approximately 0.23% on held-out rules.
- The run uses 1,152 training examples across 24 seen rule signatures (48 per signature), 768 validation examples, 768 in-distribution test examples, and 384 held-out examples across 12 signatures.
- The 103.66M-parameter model saw approximately 41.7 passes over the 1,152-example training set.

## Checkpoint-selection caveat

The checkpoint was selected by minimum `validation.mean_negative_set_loss`, at step **2,599** (loss 6.4703). The report's `metrics` section is an evaluation of the final step-5,999 model, not the selected checkpoint. At step 2,599, validation top-1 legal accuracy was 15.63% and forbidden mass was 84.70%; at step 5,999 these were 27.47% and 74.32%. The loss-based selection metric and the downstream task metrics did not rank these two points the same way. Future reports must evaluate and report the selected checkpoint separately from the final-step checkpoint; this is added in the follow-up code.

## Gradient clipping interpretation

The run reports 6,000/6,000 steps with at least one AGC-clipped parameter tensor. That does **not** mean every parameter was clipped. Across the 6,000 metric rows:

- Mean fraction of eligible parameter tensors clipped per step: **27.94%**.
- Mean AGC scale across eligible tensors: **0.832**.
- Mean minimum per-tensor scale (the old `gradient_clip_scale_estimate` field): **0.00746**.
- Mean pre-clip global gradient norm: **35.01**.

The old field name was misleading: it stored the *minimum individual tensor scale*, not one global gradient multiplier. New reports expose the minimum per-tensor scale, mean per-tensor scale, and clipped-parameter fraction separately. The clipping pattern still deserves study, especially as gradient norms and clipped-parameter fractions rose late in training, but it is not evidence that AGC shrank every parameter by 0.00746.

## Interpretation and next research steps

1. Do not increase the step count or start the 100k-step run based on this result. Held-out legal accuracy is 24.48%, forbidden mass is 76.38%, and confidence error is 55.73 pp.
2. Compare best-validation and final-step checkpoints on the same validation, ID-test, and held-out splits. The follow-up trainer now writes `best_checkpoint_metrics` separately.
3. Run a small controlled diagnostic to isolate data scale/coverage from optimizer effects: keep architecture/objective fixed, increase examples per seen rule signature and diversify source states, while preserving the held-out signature split. Do not change data, optimizer, and clipping simultaneously.
4. Analyze per-rule outcomes and seed sensitivity before treating any apparent improvement as robust.
5. The import-path regression test and non-fatal optional-probe handling prevent a read-only diagnostic from invalidating an otherwise completed training run.

Run #34 is an informative negative result, not a readiness pass. It does not validate language learning or general intelligence.
