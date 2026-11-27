# NOL-100 v0.10 — training-readiness assessment

## Current status

The v0.10 CPU validation passed with 65 tests, strict-provenance dataset preparation/audit, a four-step end-to-end smoke training run, checkpoint/test-report generation, target parameter verification, and matched ablation config validation. A CPU profile is correctly rejected by the GPU gate. No actual CUDA, legacy XLA, or TorchTPU hardware profile has yet been performed.

The 100M research configurations require a complete human-reviewed source manifest with reviewer role, review date, jurisdiction, and rights evidence. The 31-entry candidate register is only a shortlist: zero candidates have completed rights review. The target GPU profile records an exact config fingerprint, and `tools/research_preflight.py` provides a strict GO/NO-GO gate before full training.

The project is now executable end to end on CPU at smoke scale. The full pipeline has been exercised with a generated 30-document fixture:

1. source ingestion and document-level split;
2. corrupted-byte and negative-mask generation;
3. dataset integrity/provenance audit;
4. model initialization;
5. negative-only optimizer updates;
6. in-distribution and held-out-corruption validation;
7. checkpoint writing and final test-only reporting.

A second smoke run exercised the aggregate set-mass objective. A checkpoint-resume comparison from the same smoke run reproduced the uninterrupted final model weights exactly.

These are software and reproducibility checks. The fixture documents are synthetic and are **not** a research corpus. No 99.76M-parameter training run, Kaggle GPU profile, TPU profile, or capability result has been produced.

## Objective decision for the first research run

Use `configs/nol100.yaml` with `log_probability_margin` as the first full-scale baseline.

The v0.7 set-mass adapter currently receives one negative class per marked position. For a singleton set, aggregate set-mass loss is mathematically the same probability-threshold hinge as the per-class log-probability margin when both use the same threshold. The configured singleton-compatible threshold is `0.5 / 256 = 0.001953125`.

The former `0.01` set-mass budget could leave singleton constraints inactive near uniform initialization: a uniform 256-way distribution assigns about `0.00390625` to one class, which is already below a 1% budget. The set-mass smoke configuration now uses `0.001953125`, and its synthetic profile confirms active gradients. This is a stability/configuration correction, not evidence that aggregate set-mass is superior.

A genuinely different multi-negative-set experiment still requires a data representation that supplies multiple independently justified negative byte IDs for the same model context. Until that exists, do not claim the group objective has been experimentally tested.

## Full-scale target

The target configuration requires CUDA at training startup; it will refuse to silently fall back to CPU. The current trainer is single-GPU, not distributed multi-GPU.

The target configuration is currently:

- 99,761,664 trainable parameters;
- byte sequence length 1,024;
- microbatch size 1;
- gradient accumulation 8;
- 10,000 optimizer steps;
- AdamW, learning rate 1e-4, warmup 100 steps;
- periodic checkpoints and negative-only ID/OOD validation.

The profile tool now mirrors the configured gradient-accumulation schedule, including one optimizer update per group of microbatches. It fingerprints the exact YAML configuration, so a stale profile cannot authorize a different training config. It reports optimizer-step time, effective sequences per step, throughput, peak CUDA allocation/reservation, active fraction where available, and gradient finiteness. It uses disposable synthetic inputs and does not create a research checkpoint.

## Go/no-go checklist before the first full run

- [ ] Review at least 30 genuinely independent source documents with an adult reviewer; the current 31-title candidate list is not approved data.
- [ ] Record exact-edition provenance, Romania/EU rights review, reviewer role, date, jurisdiction, and evidence in `sources.csv`; the 100M config refuses to train without complete reviewed records.
- [ ] Generate the 1,024-byte dataset at the chosen sample count and pass `data.audit`.
- [ ] Upload this project archive and the prepared dataset to Kaggle.
- [ ] Run the 99.76M target profile on the actual assigned Kaggle GPU for at least 5 optimizer steps, or complete the relevant TPU profile and distributed checks if TPU is selected.
- [ ] Confirm the profile completes without OOM, non-finite loss, non-finite gradients, or zero-gradient behavior.
- [ ] Estimate session duration from measured optimizer-step time and Kaggle session limits.
- [ ] Run a small real-corpus smoke training job before setting `RUN_MODE = 'target'`.
- [ ] Start the target run only after the above checks pass; preserve downloaded checkpoints and metrics between sessions.

## TPU decision gate

There are two distinct TPU routes. Current TorchTPU (`torch_tpu`, device `tpu`) is the preferred route on supported Cloud TPU generations; its current validated list is v5e, v5p, v6e, and v7. Kaggle's TPU v3-8 route has historically used PyTorch/XLA, which upstream has deprecated in favor of TorchTPU. The current TorchTPU feature matrix does not list v3. Do not assume these backends are interchangeable. See [`TPU_READINESS.md`](TPU_READINESS.md).

No TPU route is approved for full training yet. Both current profiles are single-device bring-up tools; TorchTPU also requires an XProf peak-HBM review. Distributed training and checkpoint recovery remain unverified.

## Reproduction commands

```bash
# Prepare a real corpus (30+ independent, reviewed documents)
python -m data.prepare \
  --input_dir raw_text \
  --source_manifest sources.csv \
  --output_dir datasets/nol_negative_v08 \
  --seq_len 1024 \
  --samples 100000 \
  --seed 1337 \
  --min_source_documents 30

# Audit before any training
python -m data.audit --data_dir datasets/nol_negative_v08 --min_source_documents 30 --require_source_provenance

# Run the small end-to-end software smoke test with a 1,024-byte dataset
python -m training.train --config configs/smoke_1k.yaml --data_dir datasets/nol_negative_v08

# On Kaggle, after enabling the GPU, profile the actual 99.76M target
python tools/profile_train.py --config configs/nol100.yaml --steps 5 --output profile_report.json

# Enforce the actual target-GPU, dataset, and config-matching go/no-go gate
python tools/research_preflight.py --config configs/nol100.yaml --data_dir datasets/nol_negative_v08 --profile_report profile_report.json

# Only after the profile and real-corpus smoke pass
python -m training.train --config configs/nol100.yaml --data_dir datasets/nol_negative_v08
```

## Interpretation constraints

A declining negative loss means only that the model is suppressing marked corruptions under the chosen objective. It does not demonstrate useful sequence modeling. Preserve the negative-only contract, report OOD transfer and field diagnostics, and report collapse or null results without relabeling them as success.
