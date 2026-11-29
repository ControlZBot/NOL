# NOL project status

**Snapshot date:** 29 November 2026  
**Source snapshot:** `research/negative-objective-diagnostics` at `34933277d05ffa53c8ae9759036c72b2d54340e1`  
**Project stage:** experimental research preview; not production-ready

## At a glance

| Area | Status |
|---|---|
| Main NCFN architecture | Implemented; 103,659,376 parameters in the reference configuration |
| Negative-only objective implementations | Implemented with automated tests |
| Procedural 16-state / 32-state data generation | Implemented and validated by software tests |
| Run #34 and Run #35 synthetic GPU experiments | Completed |
| Run #35 full software workflow | Successful |
| Natural-language corpus | Not prepared; candidate list is not approved data |
| Full natural-language training | Not started |
| CUDA target profile | A disposable 103.66M-parameter T4 profile exists; it is not a language-training result |
| TPU | Profile/detection only; no validated 8-core distributed training |
| Multi-seed confirmation | Not completed |
| Open-source license | MIT License added; copyright notice identifies ControlZBot |

## What has been verified

- CI run #521 passed all workflow steps on the source snapshot, including the complete Python test suite, procedural and contextual CPU smoke tests, Python compilation, architecture verification, experiment-matrix validation, and Kaggle notebook validation.
- Run #35 (Kaggle workflow #37) completed 6,000 optimizer updates on a Tesla T4 and successfully collected its evaluation report and representation probe.
- Run #35 used the 32-state configuration and 6,144 unique training contexts. Its held-out-rule top-1 legal accuracy was 14.58%; see [the full results analysis](RUN_34_35_RESULTS.md).
- Run #34 completed 6,000 optimizer updates and generated evaluation reports. Its workflow later failed in a separate representation-probe import step, so the training report is usable while the overall workflow conclusion was failure.

## What has not been demonstrated

NOL has not demonstrated coherent natural-language generation, language understanding, general reasoning, or performance competitive with existing language models. The completed GPU runs are synthetic finite-state diagnostics. They test whether the model can suppress explicitly forbidden outputs under controlled rules.

The model starts from random initialization. It is not fine-tuned from a pretrained language model. Strict negative-only runs use no positive next-token targets, positive rewards, or conventional next-token cross-entropy.

## Data readiness

The repository contains a structural shortlist of 31 candidate documents, but the audit records **zero rights-reviewed sources** and marks the corpus as not research-ready. No source text or prepared natural-language training dataset is included. Exact edition, contributor, and Romania/EU rights review remains a human task; see [CORPUS_REVIEW.md](../CORPUS_REVIEW.md).

A byte changed by a corruption transform is not automatically an invalid continuation. Label validity and context dependence remain central research risks.

## Accelerator readiness

A disposable profile of the 103,659,376-parameter reference architecture has run on a Kaggle Tesla T4. That profile used synthetic inputs and measured memory and optimizer-step behavior; it did not validate full natural-language data loading or end-to-end language training.

The completed Run #34 and Run #35 synthetic-task runs also used a Tesla T4. The current trainer is single-GPU. TPU v5e-8 is profile-only; eight-device data parallelism, replica-consistent initialization, and TPU checkpoint/resume are not validated.

## Publication notes

The complete source snapshot is being proposed for the default branch through a release pull request. The earlier default branch contained only a starter README, a development note, and the Kaggle runner; the full source tree was maintained on development branches. Until the publication pull request is merged, inspect the release-preview branch or pull request to access the complete source snapshot.

The repository is distributed under the MIT License. Copies and substantial portions must retain the copyright and permission notice identifying ControlZBot. See [LICENSE](../LICENSE).
