> **Historical report:** This v0.12 validation snapshot is retained for development history. Its test counts and parameter count predate the current 0.16 architecture. See [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) for current validation status and [docs/RUN_34_35_RESULTS.md](docs/RUN_34_35_RESULTS.md) for current experiment evidence.

# NOL-100 v0.12 validation report

## Automated validation

- 69 automated tests passed.
- Python compilation passed.
- The configured target instantiated with 99,761,664 trainable parameters and zero self-attention modules.
- The data audit verifies the selected negative-position policy and per-sample mask alignment.

## End-to-end smoke run

A 20-step CPU smoke run completed using the reduced 250,176-parameter, 256-byte configuration and six synthetic fixture documents. Dataset preparation, data audit, optimizer updates, in-distribution and held-out-corruption validation, checkpoint writing, and final test reporting all completed.

This run verifies software execution only. The documents were synthetic fixtures, the model was the reduced smoke architecture, and the resulting metrics are not evidence of language capability.

## Not performed

No rights-reviewed research corpus, full-scale 99,761,664-parameter training run, actual Kaggle GPU profile, TPU profile, or capability result has been produced. The 31-entry candidate register still has zero completed rights reviews.

## Interpretation

The first-divergence policy ensures every supervised byte is scored under the original prefix preceding that byte. It does not prove that the substituted byte is semantically invalid. That label-validity question remains open.
