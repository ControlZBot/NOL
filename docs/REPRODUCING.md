# Reproducing NOL checks and experiments

## Requirements

- Python 3.11 (the current GitHub Actions software workflow uses Python 3.11).
- PyTorch, NumPy, PyYAML, tqdm, and pytest as listed in `requirements.txt`.
- For GPU experiments: a compatible CUDA environment and a Kaggle account/accelerator. The current procedural runner submits experiments to Kaggle through GitHub Actions.

## Local installation

~~~bash
git clone https://github.com/ControlZBot/NOL.git
cd NOL

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
~~~

## Software validation

Run the same principal checks used by CI:

~~~bash
python -m pytest -q
python -m data.procedural_constraints --output_dir /tmp/nol-procedural-smoke --per_rule 2
python tools/smoke_procedural_constraints.py --data_dir /tmp/nol-procedural-smoke --steps 2 --device cpu
python tools/generate_contextual_dataset.py --output_dir /tmp/nol-run33-contextual-smoke --per_rule 5 --train_per_rule 5 --demonstrations 4
python tools/train_contextual.py --config configs/run33_contextual_cpu_smoke.yaml --data_dir /tmp/nol-run33-contextual-smoke
python -m compileall -q architecture objectives data training evaluation tools nol tests
python tools/check_params.py --config configs/nol100.yaml
python tools/validate_experiment_matrix.py
python -c "import json; json.load(open('notebooks/kaggle_train.ipynb', encoding='utf-8')); print('Notebook JSON is valid')"
~~~

These checks validate code paths and configuration contracts. CPU smoke tests do not establish accelerator compatibility or learning capability.

## Reproducing Run #35

Run #35 is a bounded synthetic experiment, not full language training.

1. Add `KAGGLE_USERNAME` and `KAGGLE_API_TOKEN` as repository Actions secrets. Never paste these credentials into an issue, pull request, or notebook.
2. Open **Actions → NOL Kaggle experiment runner → Run workflow**.
3. Select `mode=procedural`.
4. Select `source_branch` as the branch containing the code snapshot being reproduced.
5. Set `procedural_config` to `configs/run35_state32_data_scale_gpu.yaml`.
6. Leave `research_dataset_id` empty and `confirm_full_training` false.
7. Do not select `train`; Run #35 is the bounded `procedural` diagnostic.
8. Save the workflow URL and collected artifact, then compare the reported data contract, source commit, seed, configuration, optimizer updates, and split metrics with [the Run #35 record](RUN_34_35_RESULTS.md).

The recorded Run #35 used seed 1337, a single Kaggle Tesla T4, FP32, effective batch size 8, and 6,000 optimizer updates. Hardware availability, Kaggle queue time, and exact numerical reproducibility can vary.

## Reproduction discipline

- Keep validation, in-distribution test, and held-out-rule test splits distinct.
- Never use held-out or final test metrics for checkpoint selection or tuning.
- Do not silently change the objective, seed, dataset generation, clipping, model, or optimizer while claiming to reproduce a prior run.
- Keep generated datasets, raw text, checkpoints, and run directories out of Git.
- Record the exact source SHA, configuration file, data manifest hashes, seed, accelerator, and artifact link with every result.
- A successful workflow means the software and experiment completed; capability must be judged from the evaluation report.

## Full natural-language training

Do not use the Run #35 config as a proxy for language training. The natural-language path has separate corpus rights, provenance, dataset validity, checkpoint-resume, and target-GPU preflight requirements. See [TRAINING_READINESS.md](../TRAINING_READINESS.md), [DATA_ACQUISITION.md](../DATA_ACQUISITION.md), and [CORPUS_REVIEW.md](../CORPUS_REVIEW.md).
