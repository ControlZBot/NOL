# Expected results and success criteria

This page defines what would count as progress in the current synthetic 32-state procedural benchmark. It is **not a prediction** that the model will meet these targets, and it is not a target for natural-language generation.

## 1. Synthetic benchmark: engineering gates

A future run would be considered promising only if it meets the following criteria on the held-out rule-combination split, while also retaining stable validation and in-distribution behavior.

| Measurement | Engineering target | Why it matters |
|---|---:|---|
| Held-out top-1 legal accuracy | ≥70% | The most likely output should usually be legal under unseen rule combinations |
| Held-out forbidden probability mass | ≤10% | The model should place little total probability on explicitly forbidden outputs |
| Held-out legal-state probability mass | ≥90% | Probability should remain inside the task's legal state set |
| Out-of-alphabet probability mass | ≤1% | The model should not evade the task by predicting unrelated byte IDs |
| Confidence/correctness gap | ≤10 percentage points | High-confidence predictions should be more trustworthy |
| Train-to-held-out top-1 gap | ≤15 percentage points | The system should not only memorize seen rule combinations |
| Predicted state diversity | At least 24 of 32 states | A narrow output distribution should not masquerade as success |
| Largest top-1 class fraction | ≤20% | No single predicted class should dominate the evaluation |
| Validation and in-distribution top-1 legality | ≥75% | Basic task performance should be stable on seen rule signatures |

These values are internal go/no-go thresholds for this research task. They are not universal standards and should be reported together, not cherry-picked. A run that passes one metric but fails the others is not a complete success.

## 2. Replication requirement

A single seed is a diagnostic. Before describing a result as robust, repeat the frozen experiment with at least three independent seeds. Report each seed, the mean, the spread, and per-rule results. Keep model, objective, data splits, optimizer budget, and evaluation protocol matched.

Checkpoint selection must use validation data only. Held-out-rule and final test metrics must remain evaluation-only.

## 3. What a successful synthetic result would establish

If a future experiment passes the gates and replicates, the defensible conclusion would be narrow:

> Under this finite-state benchmark and its explicit negative-label protocol, the tested NOL configuration learned to assign less probability to forbidden next-state symbols and transfer that behavior to held-out rule combinations.

It would not show that NOL understands language, reasons generally, plans reliably, or can serve as a chatbot.

## 4. Natural-language research has separate gates

No natural-language training run has been completed. Before attempting one, the project still needs:

- At least 30 independent documents whose exact editions and rights status have been reviewed for the intended jurisdiction.
- A provenance manifest and a passed dataset audit.
- Evidence that negative labels are contextually valid. A substituted byte is not automatically an invalid continuation.
- Document-level train/validation/test separation before corruption generation.
- Verified first-divergence negative-label policy and no clean-target leakage into the optimizer.
- A real-data smoke test, checkpoint-resume verification, and a strict target-GPU preflight.
- Multiple-seed evaluation with held-out documents and corruption families.

The current candidate list has 31 entries and zero completed rights reviews. It is not a research corpus.

## 5. What not to promise

Even after the synthetic gates pass, do not promise a particular perplexity, benchmark score, chat quality, or coherent text-generation capability. Negative-only constraints do not uniquely identify a desired output distribution. The model may still learn unhelpful, repetitive, or poorly calibrated behaviors.

A language-capability claim would require its own preregistered dataset, evaluation design, baselines, repeated runs, and evidence. No numerical language-performance forecast is currently justified.
