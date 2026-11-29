# Contributing to NOL

Thank you for taking an interest in Negative-Only Learning. NOL is an experimental research repository; careful criticism, reproducibility reports, and small well-tested improvements are more valuable than unsupported capability claims.

## Ways to contribute

- Open an issue describing a reproducible bug, a documentation correction, or a research question.
- Reproduce an existing experiment and report the exact source commit, configuration, seed, hardware, and artifact.
- Propose a controlled experiment with a clear hypothesis and a single main intervention.
- Submit a focused pull request after discussing larger changes in an issue.

## Development setup

Use Python 3.11 and install the dependencies:

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
~~~

For the complete software-check sequence, see [docs/REPRODUCING.md](docs/REPRODUCING.md).

## Research integrity

Changes to training or objectives must preserve the declared experiment protocol.

- Strict negative-only runs must not add positive next-token targets, positive rewards, preference labels, teacher-forced clean continuations, or ordinary next-token cross-entropy.
- Do not route evaluator-only answers, solution paths, or held-out labels into optimizer inputs, checkpoint selection, or training batches.
- Keep training, validation, in-distribution test, and held-out test splits separate.
- A reduction in training loss or forbidden probability alone is not evidence of useful behavior.
- Report failure, collapse, calibration problems, and negative results. Do not cherry-pick only favorable metrics.
- One-seed results are diagnostic until independently replicated.
- Distinguish software tests, CPU smoke tests, hardware profiles, synthetic task results, and natural-language capability.

## Data and artifacts

Do not commit raw text corpora, prepared datasets, model checkpoints, Kaggle outputs, local caches, or credentials. Do not add a source document unless its provenance and rights status have been reviewed for the intended jurisdiction. The current candidate register is not an approved corpus; see [CORPUS_REVIEW.md](CORPUS_REVIEW.md).

Never commit API keys, Kaggle tokens, `.env` files, or personal credentials. Use repository Actions secrets for CI integrations.

## Pull request expectations

A pull request should:

1. Explain the problem and the intended change.
2. Identify the affected architecture, objective, data path, or experiment.
3. Include or update tests for behavior changes.
4. Update the relevant documentation and configuration notes.
5. Record validation commands and their actual results.
6. Avoid unrelated formatting churn or unreviewed dataset/model artifacts.

Keep changes focused. Do not change several experimental variables in a single run unless the purpose is explicitly a combined intervention.

## License status

The repository currently has no `LICENSE` file. Do not assume the code is available under MIT, Apache-2.0, or another open-source license. The project owner must choose and add a license before the repository can be presented as open source or external code reuse can be invited. Until then, issues and discussion are welcome, but please do not assume broad reuse or redistribution rights.
