# Recent completed procedural experiments

## 2026-11-29 — Run #35: 32-state context-scale diagnostic

**Workflow:** [GitHub Actions run #37](https://github.com/ControlZBot/NOL/actions/runs/46286393690)  
**Source:** `34933277d05ffa53c8ae9759036c72b2d54340e1`  
**Configuration:** `configs/run35_state32_data_scale_gpu.yaml`  
**Hardware:** single Kaggle Tesla T4; FP32  
**Model:** 103,659,376 parameters; width 768; 14 layers  
**Objective:** negative-set log-odds; mass budget 0.01  
**Training:** 6,000 optimizer updates; effective batch 8; seed 1337  
**Data:** 32 states; 6,144 train / 2,304 validation / 2,304 in-distribution test / 1,152 held-out-rule examples

| Split | Top-1 legal accuracy | Forbidden mass | Legal-state mass | Out-of-alphabet mass |
|---|---:|---:|---:|---:|
| Train | 60.74% | 43.42% | 56.58% | 0.13% |
| Validation | 57.38% | 46.09% | 53.91% | 0.13% |
| In-distribution test | 57.68% | 45.94% | 54.06% | 0.13% |
| Held-out rules | 14.58% | 86.32% | 13.68% | 0.12% |

Best validation checkpoint: step 5,999. No zero-gradient optimizer steps; at least one eligible parameter tensor was clipped on every step. The mean fraction of eligible parameter tensors clipped was 34.94%. The held-out confidence/correctness gap was 69.11 percentage points. The post-training representation probe completed but is evaluation-only and is not evidence of rule inference from demonstrations because descriptors are explicit in this benchmark.

**Interpretation:** validation and in-distribution performance improved relative to Run #34, but held-out-rule accuracy fell from 24.48% to 14.58%. The scale-up did not solve compositional generalization. See [docs/RUN_34_35_RESULTS.md](docs/RUN_34_35_RESULTS.md).

## 2026-11-29 — Run #34: 16-state baseline

**Workflow:** [GitHub Actions run](https://github.com/ControlZBot/NOL/actions/runs/46203131028)  
**Configuration:** `configs/run34_procedural_agc_gpu.yaml`  
**Hardware:** single Kaggle Tesla T4; FP32  
**Training:** 6,000 optimizer updates; 1,152 unique training contexts; seed 1337

| Split | Top-1 legal accuracy | Forbidden mass | Legal-state mass | Out-of-alphabet mass |
|---|---:|---:|---:|---:|
| Train | 63.28% | 42.36% | 57.64% | 0.16% |
| Validation | 27.47% | 74.32% | 25.68% | 0.25% |
| In-distribution test | 29.04% | 73.35% | 26.65% | 0.27% |
| Held-out rules | 24.48% | 76.38% | 23.62% | 0.23% |

Best validation checkpoint: step 2,599. Training and evaluation reports were collected, but the workflow subsequently failed in the representation-probe subprocess due to an import-path error. The training run completed; the post-training workflow did not.

These runs are synthetic finite-state diagnostics, not language-model training. They are not evidence of general reasoning or natural-language capability.

---

# NOL-100 experiment log

## 2026-11-27 — local software integration run

**Purpose:** verify the data path, custom NCFN training loop, negative-only objective, validation path, and checkpoint continuation before using accelerator time.

### Setup

- Architecture: NOL Constraint-Field Network, not a Transformer.
- Model size: 250,176 trainable parameters (software smoke configuration only).
- Context: 1,024 byte positions.
- Dataset: 40 synthetic samples generated from five independent fixture documents.
- Split: document-level; 36 train, 2 in-distribution validation, 1 OOD validation, 1 test.
- Training: 20 optimizer steps, CPU, primary log-probability margin objective, no positive target loss.
- Resume: checkpoint at step 10, resumed at step 11.

### Observations

At validation step 10:

| Metric | In-distribution | Held-out corruption family |
|---|---:|---:|
| Mean marked-negative probability | 0.003398 | 0.006032 |
| Maximum marked-negative probability | 0.004129 | 0.022497 |
| Mean output entropy (nats) | 5.509234 | 5.509218 |

For reference, a uniform distribution over 256 bytes has per-byte probability 0.00390625 and entropy `ln(256) ≈ 5.54518` nats. The in-distribution negative probability was slightly below uniform, while the held-out corruption-family probability was above uniform. This tiny run therefore does **not** show convincing transfer to unseen corruption families.

The 20-step run completed, and resuming from the step-10 checkpoint reproduced the remaining run with exactly 20 unique metric rows (steps 0–19). The checkpoint preserved the sampler permutation and cursor; `num_workers=0` is used to prevent prefetch from advancing the saved cursor beyond consumed batches.

### Interpretation

This is only a software integration check. The dataset is tiny, the model is much smaller than the 99.76M target, and 20 steps are not a meaningful research training budget. The mixed validation result is a warning against claiming that a falling training objective means useful negative generalization.

No conventional LLM benchmark was used as a development gate. The result is recorded in NOL's own negative-constraint diagnostics.


## 2026-11-27 — v0.5 inhibitory intervention probe

Added a per-layer inference-time intervention: disable exactly one layer's
inhibitory subtraction, keep all weights fixed, and compare the resulting
features and output distribution with the unmodified forward pass. Metrics are
feature-delta RMS, logit-delta RMS, mean absolute logit delta, and mean
KL(baseline || intervention). A dedicated CLI writes a JSON report.

A random-initialization probe (96-wide, 2 layers, 48 positions, batch 2) gave:

| Layer | Feature delta RMS | Logit delta RMS | Mean output KL |
|---:|---:|---:|---:|
| 0 | 0.191594 | 0.037219 | 0.000686 |
| 1 | 0.183378 | 0.035775 | 0.000636 |

Scaling inhibition to 1.0 exactly reproduced the ordinary layer output (max
absolute difference 0). These observations establish that the initialized
inhibitory path participates in computation and can causally perturb outputs.
They do **not** establish learned function: this probe used random weights,
not a trained checkpoint. The next meaningful test is to repeat this report
on checkpoints across multiple seeds and compare against matched retrained
ablations, without turning the result into a model-quality proxy.


## 2026-11-27 — v0.6 pre-training integrity pass

- Added strict dataset auditing for split leakage, source/donor provenance, metadata/mask count agreement, OOD family isolation, and array integrity.
- Raised the default source-document minimum to 30; smoke configs opt into three explicitly.
- Added checkpoint run-contract fingerprints to block resume against changed data, model, objective, optimizer, or seed.
- Added non-finite loss/gradient aborts before optimizer updates.
- Added full-scale unlikelihood objective ablation and matched component-ablation config validator.
- Validation: 31 tests passed; target parameter count remains 99,761,664; matched config matrix passed; 30-document/40-sample fixture dataset audited; 2-step CPU training and matching resume passed.
- No GPU training or useful-learning claim.
- Dataset corruption metadata now flags fallback substitutions for identity transforms; audit reports their count/fraction so OOD corruption results cannot hide this contamination.


## v0.7 research integration (2026-11-27)

- Added `objectives/set_mass.py` with an aggregate negative-set probability-mass hinge and an adapter for the existing indexed-negative dataset.
- Added selectable `negative_set_mass` objective to the training loop plus smoke and research-scale configs. Existing objectives and default configs are unchanged.
- Added tests for set gradients, singleton equivalence, empty masks, invalid marked IDs, and mask validation.
- Critical limitation: current data supplies one negative byte ID per marked context position. The adapter therefore constructs singleton sets. This integration verifies code-path compatibility only; it is not evidence that multi-negative set learning has been tested. A future data schema must support multiple negative IDs per context before claiming that.
- A 4-step CPU software smoke run on a tiny synthetic fixture corpus completed through the integrated training loop, periodic validation, final checkpoint, and test report. This is not a research run or capability result. No GPU profiling or full 100M training was performed.

- Integrated the per-class negative-hinge reference implementation and deterministic objective-geometry probe under `objectives/` and `experiments/`; the probe output is checked in. Geometry results are synthetic-logit analysis, not training.
- Matched component/objective config matrix validator still passes with the new configs present.


## v0.8 training-readiness pass (2026-11-27)

- Re-ran the complete data-preparation, dataset-audit, model-init, training, validation, checkpoint, and final-test path using a 30-document synthetic fixture at 1,024-byte context. Four optimizer steps completed. This is software verification only; the fixture is not research data.
- Repeated the end-to-end path for the set-mass objective on a 128-byte smoke context. Four optimizer steps and both validation paths completed.
- Tested checkpoint continuation by resuming from the step-2 checkpoint and comparing the resulting final model tensors with the uninterrupted four-step run: exact equality across all 32 parameter tensors.
- Found and corrected an objective-configuration issue: a 1% singleton set-mass budget can be inactive near uniform initialization because a single class receives about 0.3906% probability. Singleton configs now use 0.001953125 (`0.5 / 256`), matching the existing per-class margin threshold. The indexed adapter's default and training/profile fallbacks use the same vocabulary-scaled threshold.
- Added a regression test that singleton set-mass and per-class log-probability margin produce matching losses and gradients at the same threshold.
- Updated `tools/profile_train.py` to simulate the configured gradient-accumulation schedule and report optimizer-step time/throughput rather than a single-microbatch time. It also reports active fractions and whether every optimizer step had a nonzero gradient.
- The profile now successfully exercises the set-mass objective with active gradients on its disposable synthetic workload.
- Added `TRAINING_READINESS.md` with the full go/no-go checklist and commands. Updated the Kaggle notebook to the v0.8 archive name and a five-step target profile.
- No real research corpus, Kaggle GPU profile, 99.76M training, or capability result is claimed.


## v0.9 research-preflight hardening (2026-11-27)

- Added CSV/JSON source-manifest validation with exact raw-document coverage, source URL, ISO access date, rights-review category, and notes. This records human review and is not an automated legal determination.
- Full-scale target and ablation configs now require reviewed source provenance; smoke configs remain exempt.
- Dataset audit now rejects duplicate source paths or content hashes, missing split assignments, unknown split entries, and cross-split document overlap.
- Target profile records the exact YAML SHA-256, device type, and total CUDA memory.
- Added a GO/NO-GO preflight that checks target parameter count from a meta-device architecture instantiation, sequence length, gradient accumulation, exact config match, CUDA execution, at least five profile steps, finite/nonzero gradients, source count, provenance, and 10% GPU memory headroom.
- Kaggle notebook now runs the profile and strict preflight before any full target or ablation training. Raw-text preparation requires `sources.csv`.
- Validation: 57 tests passed; Python compilation passed; full 99,761,664 parameter count reverified; matched ablation matrix passed; 4-step 1,024-byte CPU end-to-end smoke passed; 30-document source-provenance fixture passed strict audit.
- A CPU-only five-step profile passed the exact config fingerprint and strict dataset checks but correctly received NO_GO because no CUDA device was present.
- No real research corpus, Kaggle GPU profile, 100M training, or learned-capability result is claimed.
