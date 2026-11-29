# Negative-Only Learning (NOL)

**NOL is an experimental research project studying sequence learning from negative constraints.** It investigates whether a randomly initialized model can learn to suppress explicitly forbidden continuations without receiving a positive next-token target, positive reward, or conventional next-token cross-entropy objective.

NOL is **not currently a usable language model**. The repository contains a custom model architecture, objective implementations, data and evaluation pipelines, synthetic experiments, and automated software checks. Its experiments have not demonstrated coherent language generation or general reasoning.

> **Research status — 29 November 2026:** the latest 32-state synthetic experiment completed 6,000 optimizer updates. In-distribution top-1 legality reached 57.68%, while held-out-rule legality was 14.58%. This exposes a major compositional-generalization problem, not a successful task-solving result. No full natural-language training run has been completed.

[![NOL software checks](https://github.com/ControlZBot/NOL/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/ControlZBot/NOL/actions/workflows/tests.yml)

## What NOL is testing

A conventional next-token objective tells a model which token is preferred. NOL instead supplies explicit negative labels and penalizes probability assigned to those forbidden events. Unmarked alternatives are **not** positive targets: the optimizer is not told which of them is correct.

The central research question is whether architecture and optimization can turn incomplete negative constraints into useful, context-dependent behavior. This is difficult and underdetermined: many different output distributions can avoid a finite set of negatives, including uninformative or degenerate ones.

## Current implementation

### NOL Constraint-Field Network (NCFN)

The current reference architecture is a causal, byte-level network with **103,659,376 trainable parameters**:

- 257 input IDs: 256 byte values plus a beginning-of-sequence symbol.
- 256 output IDs: byte values only.
- Width 768, 14 field layers, and a 2× gated channel expansion.
- Multi-scale causal depthwise filters with kernels 3, 9, and 27.
- Gated prefix associative memory implemented with causal cumulative operations.
- An explicitly subtractive inhibitory pathway.
- A low-rank unified constraint field with causal multi-timescale activity and interaction mechanisms.
- Tied input embeddings and output readout.

NCFN does not use Transformer blocks or self-attention. The 1,024-byte context belongs to the language-oriented reference configuration. The Run #35 synthetic task used a 27-byte context; these are different experiment profiles.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the architecture specification.

### Negative-only objectives

The repository includes several experimental objectives, including per-class log-probability margin, aggregate negative-set probability mass, negative-set log-odds, unlikelihood, and per-class hinge variants. They are alternatives for controlled comparison, not a blended objective.

Run #34 and Run #35 used the negative-set log-odds objective with a forbidden-mass budget of 0.01. No positive next-state targets or evaluator solution paths were passed to the optimizer.

### Other research components

- **Procedural constraints:** finite-state tasks with explicit transition rules and validated forbidden labels.
- **Contextual inference:** a separate synthetic experiment family that hides rule descriptors and provides demonstrations.
- **NAPS:** a bounded latent activation-pathway prototype; it is not a completed search, decoding, or planning system. See the [NAPS prototype note](research/NAPS_PROTOTYPE.md) for its interfaces, limitations, tests, and integration gate.
- **Experience memory:** external SQLite-WAL episodic storage, not a learned neural memory subsystem.
- **Evaluation tools:** calibration, output diversity, forbidden/legal probability mass, per-rule metrics, counterfactual probes, and representation diagnostics.

## Latest experiment: Run #35

Run #35 used a 32-state finite-state task, 6,144 unique training contexts, 2,304 validation examples, 2,304 in-distribution test examples, and 1,152 held-out-rule examples. The 103.66M-parameter model completed all 6,000 optimizer updates on a single Kaggle Tesla T4.

| Split | Top-1 legal accuracy | Forbidden probability mass |
|---|---:|---:|
| Training | 60.74% | 43.42% |
| Validation | 57.38% | 46.09% |
| In-distribution test | 57.68% | 45.94% |
| Held-out rules | **14.58%** | **86.32%** |

The model represented 31 of 32 state symbols in its held-out top-1 predictions and kept out-of-alphabet probability mass at 0.12%, but it remained highly confident in incorrect held-out predictions. Expanding the dataset improved in-distribution performance compared with Run #34, but reduced held-out accuracy from 24.48% to 14.58%.

- [Run #37 — successful Kaggle workflow](https://github.com/ControlZBot/NOL/actions/runs/46286393690)
- [Run #35 experiment plan and configuration](research/RUN35_STATE32_SCALE_PLAN.md)
- [Run #34 / Run #35 results analysis](docs/RUN_34_35_RESULTS.md)

These are synthetic finite-state results. They are not language-model benchmarks and do not demonstrate language understanding, reasoning, or useful text generation.

## What would count as progress?

The current engineering gates for the 32-state benchmark include held-out top-1 legality of at least 70%, held-out forbidden mass at most 10%, legal-state mass at least 90%, out-of-alphabet mass at most 1%, and a confidence/correctness gap at most 10 percentage points. The wider evaluation also checks train/held-out gaps, output diversity, validation and in-distribution performance, and replication across at least three seeds.

These are **predefined research targets, not promised outcomes or predictions**. Passing them would support a claim about this controlled synthetic task only. It would not establish language capability. See [docs/EXPECTED_RESULTS.md](docs/EXPECTED_RESULTS.md).

## Quick start

Python 3.11 is used by the CI workflow.

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python -m pytest -q
python -m compileall -q architecture objectives data training evaluation tools nol tests
python tools/check_params.py --config configs/nol100.yaml
python tools/validate_experiment_matrix.py
~~~

A short CPU smoke test for the procedural path:

~~~bash
python -m data.procedural_constraints --output_dir /tmp/nol-procedural-smoke --per_rule 2
python tools/smoke_procedural_constraints.py --data_dir /tmp/nol-procedural-smoke --steps 2 --device cpu
~~~

A passing CPU smoke test validates software execution only. It does not validate CUDA/TPU readiness or model capability.

For experiment reproduction, see [docs/REPRODUCING.md](docs/REPRODUCING.md).

## Repository layout

| Path | Contents |
|---|---|
| `architecture/` | NCFN and auxiliary field modules |
| `objectives/` | Negative-only loss functions |
| `data/` | Dataset generation, provenance, manifests, and audits |
| `training/` | Training loops, checkpointing, samplers, and experiment trainers |
| `evaluation/` | Diagnostics and evaluation utilities |
| `configs/` | Reproducible YAML experiment profiles |
| `tools/` | CLI tools, validators, profilers, and probes |
| `tests/` | Unit, regression, and smoke tests |
| `research/` | Experiment designs, plans, and technical notes |
| `notebooks/` | Kaggle training notebook |
| `docs/` | Curated project status, results, expected outcomes, and reproduction guides |

## Current limitations

- No completed natural-language training run or demonstrated coherent language generation.
- No rights-reviewed natural-language corpus is included. The 31 entries in the candidate register have zero completed rights reviews.
- Byte-level corruption is not automatically semantic invalidity; negative-label quality remains an open research problem.
- Negative-only constraints do not identify a unique preferred output and can permit confident, repetitive, random, or otherwise degenerate behavior.
- The TPU path is profile-only. Eight-core distributed TPU training and TPU checkpoint/resume have not been implemented and validated.
- The current experiments use one random seed each; independent multi-seed replication is still required.
- The code has been tested by CI and bounded synthetic runs, but it is not production software.

## Data, privacy, and licensing

Do not commit raw source documents, prepared datasets, model checkpoints, Kaggle credentials, or API tokens. See [DATA_ACQUISITION.md](DATA_ACQUISITION.md) and [CORPUS_REVIEW.md](CORPUS_REVIEW.md) before preparing research text.

**License: MIT.** You may use, copy, modify, merge, publish, distribute, sublicense, and sell copies of NOL, provided the copyright and permission notice in [LICENSE](LICENSE) is included in all copies or substantial portions. The required notice identifies **ControlZBot** as the copyright holder. This is a permissive license; it does not require you to publish your modifications or make derivative projects open source.

## Contributing

Questions, reproducibility reports, and carefully documented bug reports are welcome through [GitHub Issues](https://github.com/ControlZBot/NOL/issues). Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request. Please keep claims proportional to the evidence: software checks, synthetic task results, hardware profiles, and language capability are distinct things.
