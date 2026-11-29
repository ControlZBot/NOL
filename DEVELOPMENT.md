# Development workflow

NOL is a publicly visible experimental research repository. The current source snapshot is being prepared for the default branch through a reviewed release pull request. The repository is distributed under the MIT License. Redistributed copies and substantial portions must retain the copyright and permission notice identifying ControlZBot; see [LICENSE](LICENSE).

## Branching

- `main` is intended to hold the reviewed public project snapshot.
- Research branches isolate experiments and changes under investigation.
- Start new work from the latest reviewed `main` once the publication snapshot is merged.
- Keep one coherent change per pull request. Do not merge a research branch merely because its software tests pass.

## Change flow

1. Open an issue for a substantial design or experiment change.
2. Create a focused branch from the latest reviewed `main`.
3. Make the smallest change that tests the hypothesis.
4. Add or update tests and documentation.
5. Run the relevant local checks; record exact commands and outputs.
6. Open a pull request and explain the evidence, assumptions, and limitations.
7. Merge only after reviewing the diff, CI, data boundaries, and research claims.

## Validation expectations

Run at least:

~~~bash
python -m pytest -q
python -m compileall -q architecture objectives data training evaluation tools nol tests
python tools/check_params.py --config configs/nol100.yaml
python tools/validate_experiment_matrix.py
~~~

Changes to data generation require split-leakage, provenance, and negative-label validation. Changes to training require objective-gradient and checkpoint-resume tests. Accelerator claims require actual hardware profiles. A CPU smoke test is not a GPU/TPU profile.

## Research integrity

Strict negative-only runs must not add positive token targets, teacher-forced clean continuations, cross-entropy, preference rewards, or positive training phases. Keep evaluator-only information out of optimizer inputs and checkpoint selection. Report held-out results, failures, calibration, and collapse diagnostics; never present a lower training loss alone as successful learning.

## Data and artifacts

Do not commit raw corpora, prepared arrays, checkpoints, run directories, Kaggle outputs, or credentials. Keep provenance metadata and exact source/config fingerprints with experiment reports. See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidance.

## Versioning

Versioned snapshots should identify the source commit, configuration, data contract, seed, hardware, CI result, and known limitations. A formal release requires a reviewed changelog entry and a deliberately selected repository license.
