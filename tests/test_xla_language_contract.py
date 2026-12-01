import ast
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_language_trainer_and_data_modules_compile_without_eager_xla_import():
    for relative in (
        "training/xla_language.py",
        "training/language.py",
        "data/language_constraints.py",
        "data/arithmetic_constraints.py",
        "tools/import_wikitext103.py",
        "tools/import_gutenberg_corpus.py",
        "tools/import_wikimedia_wikipedia.py",
    ):
        source = (ROOT / relative).read_text(encoding="utf-8")
        compile(source, relative, "exec")
    tree = ast.parse((ROOT / "training/xla_language.py").read_text(encoding="utf-8"))
    eager_imports = {
        alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "torch_xla" not in eager_imports


def test_language_tpu_profile_uses_1024_byte_context_and_eight_core_budget():
    config = yaml.safe_load(
        (ROOT / "configs/run37_english_logic_tpu_v5e8.yaml").read_text(encoding="utf-8")
    )
    assert config["model"]["max_seq_len"] == 1024
    assert config["model"]["output_vocab_size"] == 256
    assert config["data"]["format"] == "english_lexicon_plus_transition_and_arithmetic_logic"
    assert config["data"]["target_raw_corpus_bytes"] == 1_073_741_824
    assert config["data"]["source_profile"] == "wikimedia_wikipedia_20231101_en"
    assert config["data"]["source_revision"] == "ad5752b5e625abfcdeefe5ae0ad2c3721c4b2619"
    assert config["data"]["minimum_raw_corpus_bytes"] == config["data"]["target_raw_corpus_bytes"]
    assert config["data"]["min_source_documents"] >= 30
    assert config["data"]["english_per_logic"] == 19
    assert config["training"]["max_steps"] == 1_000_000
    assert config["training"]["wallclock_seconds"] == 27_000
    assert config["training"]["precision"] == "bf16"
    assert config["training"]["eval_batch_size"] > config["training"]["batch_size"]
    trainer = (ROOT / "training/xla_language.py").read_text(encoding="utf-8")
    assert "nol-language-tpu-preflight-complete" in trainer
    spawn_body = trainer[trainer.index("def train_tpu_language"):trainer.index("def main():", trainer.index("def train_tpu_language"))]
    assert "xr.device_type()" not in spawn_body
    assert "xmp.spawn(" in spawn_body
    worker_body = trainer[trainer.index("def _worker"):trainer.index("def train_tpu_language")]
    assert 'xr.device_type()' in worker_body
    assert '"optimizer_step_called": False' in trainer
    loop_start = trainer.index("while step < max_steps")
    assert trainer.index("xm.reduce_gradients(optimizer)", loop_start) < trainer.index("_clip_gradients_xla_(", loop_start)
    assert "optimizer.step()" in trainer and "xm.mark_step()" in trainer
    assert "loss_values_finite" in trainer
    assert "if not torch.isfinite(loss.detach()).all()" not in trainer
    objectives = (ROOT / "objectives/set_mass.py").read_text(encoding="utf-8")
    assert "class_counts.scatter_add_" in objectives
    assert "if bool(mask.any())" not in objectives
    assert '"best_validation_score": float(best_validation_score)' in trainer
    assert '"elapsed_seconds": float(elapsed_seconds)' in trainer
    assert 'while step < max_steps and elapsed_total() < wallclock_seconds:' in trainer
    assert '"final_checkpoint": final_metrics' in trainer
    assert '"best_validation_checkpoint": best_checkpoint_metrics' in trainer
    assert "def bounded_eval_subset(dataset):" in trainer
    assert "count = min(len(dataset), eval_sample_limit)" in trainer


def test_language_and_corpus_preparation_notebooks_compile():
    for relative in (
        "notebooks/kaggle_english_logic_tpu_v5e8.ipynb",
        "notebooks/prepare_wikitext103_corpus.ipynb",
        "notebooks/prepare_wikimedia_english_corpus.ipynb",
    ):
        notebook = json.loads((ROOT / relative).read_text(encoding="utf-8"))
        assert notebook["nbformat"] == 4
        for index, cell in enumerate(notebook["cells"]):
            if cell.get("cell_type") == "code":
                compile("".join(cell.get("source", [])), f"{relative}:cell-{index}", "exec")


def test_language_training_mode_is_explicitly_gated_and_detached():
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/kaggle-runner.yml").read_text(encoding="utf-8")
    )
    events = workflow.get("on", workflow.get(True))
    options = events["workflow_dispatch"]["inputs"]["mode"]["options"]
    assert "language_train" in options
    assert "prepare_corpus" in options
    source = (ROOT / ".github/workflows/kaggle-runner.yml").read_text(encoding="utf-8")
    assert "language_train requires research_dataset_id" in source
    assert 'CONFIRM_FULL_TRAINING" == "true"' in source
    assert 'if mode != "prepare_corpus" and not found_source_sha:' in source
    assert "kaggle_english_logic_tpu_v5e8.ipynb" in source
    assert "checkpoint_final[.]pt" in source
    trainer = (ROOT / "training/xla_language.py").read_text(encoding="utf-8")
    assert "logic_prepared_file_sha256" in trainer
    assert "arithmetic_prepared_file_sha256" in trainer
    assert "PaddedArithmeticDataset" in trainer
    assert "BalancedLogicDataset" in trainer
    assert '"arithmetic_held_out"' in trainer
    assert "--arithmetic_dir" in trainer
    assert "preflight[.]json" in source
    assert "prepare_wikimedia_english_corpus.ipynb" in source
    prep_wikimedia = json.loads((ROOT / "notebooks/prepare_wikimedia_english_corpus.ipynb").read_text(encoding="utf-8"))
    prep_wikimedia_source = "".join(prep_wikimedia["cells"][1]["source"])
    assert "Corpus is below the required 1 GiB target" in prep_wikimedia_source or "target_bytes=1_073_741_824" in prep_wikimedia_source
    assert "proceeding at the configured minimum" not in source
    prep = json.loads((ROOT / "notebooks/prepare_wikitext103_corpus.ipynb").read_text(encoding="utf-8"))
    prep_source = "".join(prep["cells"][1]["source"])
    assert "article_title_hashes" in prep_source
    assert "source_item_hashes" in prep_source
    assert "source_item_count" in prep_source
    assert "article_attribution.csv" in prep_source
    assert '"license_name": ""' in prep_source
    assert 'elif mode != "prepare_corpus":' in source
    assert 'metadata["machine_shape"] = "NvidiaTeslaT4"' in source



def test_xla_resident_adaptive_clipping_matches_parameter_relative_limit():
    import torch
    from training.xla_language import _clip_gradients_xla_

    parameter = torch.nn.Parameter(torch.tensor([[3.0, 4.0]]))
    parameter.grad = torch.tensor([[3.0, 4.0]])
    bias = torch.nn.Parameter(torch.tensor([2.0]))
    bias.grad = torch.tensor([10.0])
    metrics = _clip_gradients_xla_(
        [parameter, bias], mode="adaptive", max_norm=0.1,
        agc_clip_factor=0.1, eps=1e-3, skip_1d=True,
    )
    assert torch.allclose(parameter.grad.norm(), torch.tensor(0.5), atol=1e-5)
    assert torch.equal(bias.grad, torch.tensor([10.0]))
    assert metrics["clipped_parameter_count"].item() == 1
    assert metrics["eligible_parameter_count"].item() == 1
