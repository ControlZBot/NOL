"""Datasets and evaluator for mixed English/logic negative-only training."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from data.arithmetic_constraints import solve as solve_arithmetic
from objectives.procedural import compute_procedural_objective
from training.procedural import ProceduralNegativeDataset


class EnglishNegativeDataset(Dataset):
    """Memory-mapped English byte contexts and sparse forbidden-byte sets."""

    def __init__(self, data_dir: str | Path, split: str, *, validate_metadata: bool = True):
        root = Path(data_dir)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format") != "nol_english_negative_v1":
            raise ValueError("unsupported English dataset format")
        if manifest.get("source_provenance_reviewed") is not True:
            raise ValueError("English dataset has not passed source-provenance review")

        source_rows = manifest.get("source_documents", [])
        if len(source_rows) < int(manifest.get("min_source_documents", 30)):
            raise ValueError("English corpus has too few reviewed source documents")
        article_audit = manifest.get("article_level_split_audit", {})
        if article_audit.get("article_identity_hashes_present") is not True:
            raise ValueError("English corpus is missing per-article identity hashes")
        if article_audit.get("article_hashes_disjoint") is not True:
            raise ValueError("English corpus has not passed article-level split leakage checks")
        prepared_hashes = manifest.get("prepared_file_sha256", {})
        if not isinstance(prepared_hashes, dict) or not prepared_hashes:
            raise ValueError("English corpus is missing prepared-file integrity hashes")
        allowed_statuses = {"public_domain_reviewed", "open_license_reviewed", "permission_granted"}
        for row in source_rows:
            if row.get("rights_status") not in allowed_statuses:
                raise ValueError("English corpus contains an unreviewed source")
            if not str(row.get("license_name", "")).strip():
                raise ValueError("English corpus source lacks an exact license name")
            if len(row.get("article_titles", [])) != int(row.get("article_count", 0)):
                raise ValueError("English corpus source lacks per-article titles")
            if len(row.get("article_urls", [])) != int(row.get("article_count", 0)):
                raise ValueError("English corpus source lacks per-article attribution URLs")
            if len(str(row.get("review_notes", "")).strip()) < 20:
                raise ValueError("English corpus source lacks substantive rights-review notes")
            if not any(token in str(row.get("rights_evidence", "")).lower() for token in ("http://", "https://")):
                raise ValueError("English corpus source lacks linked rights evidence")
            reviewer = str(row.get("reviewed_by_role", "")).lower()
            if not any(marker in reviewer for marker in (
                "adult", "parent", "guardian", "lawyer", "attorney",
                "librarian", "rights reviewer",
            )):
                raise ValueError("English corpus source lacks adult/qualified reviewer provenance")
            jurisdiction = str(row.get("jurisdiction_reviewed", "")).lower()
            if not any(marker in jurisdiction for marker in ("romania", "eu", "european union")):
                raise ValueError("English corpus source lacks Romania/EU rights review")

        source_paths = {row["path"] for row in source_rows}
        split_map = manifest.get("document_level_splits", {})
        split_sets = {name: set(paths) for name, paths in split_map.items()}
        if set(split_sets) != {"train", "validation", "test"}:
            raise ValueError("English corpus must have train/validation/test document splits")
        if split_sets["train"] & split_sets["validation"] or split_sets["train"] & split_sets["test"] or split_sets["validation"] & split_sets["test"]:
            raise ValueError("English corpus has document-level split leakage")
        if set().union(*split_sets.values()) != source_paths:
            raise ValueError("English corpus document split coverage mismatch")
        if split not in split_sets:
            raise ValueError(f"unknown English split: {split}")

        summary = manifest["splits"][split]
        count = int(summary["samples"])
        self.tokens = np.load(root / summary["tokens_file"], mmap_mode="r")[:count]
        self.ids = np.load(root / summary["negative_ids_file"], mmap_mode="r")[:count]
        self.mask = np.load(root / summary["negative_mask_file"], mmap_mode="r")[:count]
        required_hash_files = {
            summary["tokens_file"], summary["negative_ids_file"],
            summary["negative_mask_file"], summary["metadata_file"],
        }
        if not required_hash_files.issubset(prepared_hashes):
            raise ValueError(f"English integrity manifest is incomplete for {split}")
        if self.tokens.shape != (count, int(manifest["sequence_bytes"])):
            raise ValueError(f"English token shape mismatch in {split}")
        if self.ids.ndim != 3 or self.ids.shape[:2] != (count, 1):
            raise ValueError(f"English sparse-negative shape mismatch in {split}")
        if self.mask.shape != self.ids.shape:
            raise ValueError(f"English negative mask mismatch in {split}")
        if self.tokens.dtype != np.uint16 or self.ids.dtype != np.uint16 or self.mask.dtype != np.bool_:
            raise TypeError(f"English array dtype mismatch in {split}")
        # Validate large memory-mapped arrays in bounded chunks. Avoid advanced
        # indexing the entire sparse-negative tensor, which would allocate a
        # several-hundred-MB temporary in every TPU worker process.
        for start in range(0, count, 8192):
            end = min(count, start + 8192)
            token_chunk = self.tokens[start:end]
            ids_chunk = self.ids[start:end]
            mask_chunk = self.mask[start:end]
            if not np.all(token_chunk[:, 0] == 256) or np.any(token_chunk[:, 1:] > 255):
                raise ValueError(f"invalid byte/BOS encoding in English split {split}")
            if not np.all(mask_chunk.any(axis=-1)):
                raise ValueError(f"English rows without negative labels in {split}")
            selected = ids_chunk[mask_chunk]
            if selected.size and (selected.min() < 0 or selected.max() > 255):
                raise ValueError(f"English negative byte outside output vocabulary in {split}")

        if validate_metadata:
            metadata_path = root / summary["metadata_file"]
            source_by_path = {row["path"]: row["sha256"] for row in source_rows}
            allowed_sources = split_sets[split]
            metadata_count = 0
            with metadata_path.open("r", encoding="utf-8") as handle:
                for index, line in enumerate(handle):
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    metadata_count += 1
                    if record.get("split") != split or record.get("row") != index:
                        raise ValueError(f"English metadata row identity mismatch in {split}")
                    source_path = record.get("source_path")
                    if source_path not in allowed_sources:
                        raise ValueError(f"English sample uses a document outside {split}")
                    if record.get("source_sha256") != source_by_path.get(source_path):
                        raise ValueError(f"English sample source hash mismatch in {split}")
                    if "target_byte" in record or "observed_byte" in record:
                        raise ValueError("English metadata must not contain positive next-byte targets")
                    if int(record.get("negative_byte_count", -1)) != int(self.mask[index].sum()):
                        raise ValueError(f"English negative-label count mismatch in {split} row {index}")
                    if int(record.get("allowed_byte_count", -1)) + int(self.mask[index].sum()) != 256:
                        raise ValueError(f"English allowed/forbidden byte partition mismatch in {split} row {index}")
                    active_ids = self.ids[index][self.mask[index]]
                    if len(np.unique(active_ids)) != len(active_ids):
                        raise ValueError(f"duplicate forbidden byte IDs in {split} row {index}")
            if metadata_count != count:
                raise ValueError(f"English metadata row count mismatch in {split}")
        self.split = split

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, index):
        return (
            torch.from_numpy(np.array(self.tokens[index], dtype=np.int64)),
            torch.from_numpy(np.array(self.ids[index], dtype=np.int64)),
            torch.from_numpy(np.array(self.mask[index], dtype=np.bool_)),
        )

class PaddedProceduralDataset(Dataset):
    """Adapt short rule contexts to the shared 1024-byte NOL language profile."""

    def __init__(self, data_dir: str | Path, split: str, sequence_bytes: int = 1024):
        self.base = ProceduralNegativeDataset(data_dir, split)
        self.sequence_bytes = int(sequence_bytes)
        if self.sequence_bytes < self.base.tokens.shape[1]:
            raise ValueError("language sequence length is shorter than procedural contexts")

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        tokens, ids, mask = self.base[index]
        context = tokens[1:]
        padded = torch.full((self.sequence_bytes,), ord(" "), dtype=torch.long)
        padded[0] = 256
        padded[-context.numel():] = context
        source_ids, source_mask = ids[-1:], mask[-1:]
        if source_ids.shape[-1] > 255:
            raise ValueError("procedural negative set exceeds byte-vocabulary capacity")
        padded_ids = torch.zeros((1, 255), dtype=torch.long)
        padded_mask = torch.zeros((1, 255), dtype=torch.bool)
        padded_ids[:, :source_ids.shape[-1]] = source_ids
        padded_mask[:, :source_mask.shape[-1]] = source_mask
        return padded, padded_ids, padded_mask


class EnglishLogicMixture(Dataset):
    """Deterministic configurable English/logic mixture with distributed-sampler support."""

    def __init__(self, english: Dataset, logic: Dataset, english_per_logic: int = 19):
        if len(english) < english_per_logic or len(logic) < 1:
            raise ValueError("mixture requires enough English rows and at least one logic row")
        self.english = english
        self.logic = logic
        self.english_per_logic = int(english_per_logic)
        self.group_size = self.english_per_logic + 1
        minimum_groups = max(
            (len(english) + self.english_per_logic - 1) // self.english_per_logic,
            len(logic),
        )
        # 100-example groups are divisible by 8 only when group count is even.
        # This avoids DistributedSampler dropping rows and perturbing the mix.
        self.groups = ((minimum_groups + 1) // 2) * 2

    def __len__(self):
        return self.groups * self.group_size

    def __getitem__(self, index):
        group, slot = divmod(index, self.group_size)
        if slot == self.english_per_logic:
            return self.logic[group % len(self.logic)]
        english_index = (group * self.english_per_logic + slot) % len(self.english)
        return self.english[english_index]


@torch.no_grad()
def evaluate_language_dataset(model, dataset, batch_size: int, device, objective_config: dict):
    """Evaluate only forbidden-mass and allowed-set behavior; no target labels."""
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    was_training = model.training
    model.eval()
    losses, forbidden_masses, legal_masses, legal_top1 = [], [], [], []
    top_classes = []
    legal_entropies = []
    try:
        for tokens, negative_ids, negative_mask in loader:
            tokens = tokens.to(device)
            negative_ids = negative_ids.to(device)
            negative_mask = negative_mask.to(device)
            logits = model(tokens)[:, -1:, :].float()
            stats = compute_procedural_objective(
                logits, negative_ids, negative_mask, objective_config
            )
            dense = torch.zeros_like(logits, dtype=torch.bool)
            ids = negative_ids.long()
            rows = torch.arange(ids.shape[0], device=device)[:, None, None].expand_as(ids)
            times = torch.zeros_like(ids)
            dense[rows[negative_mask], times[negative_mask], ids[negative_mask]] = True
            probabilities = logits.softmax(dim=-1)
            forbidden = (probabilities * dense).sum(dim=-1).squeeze(1)
            legal_mask = ~dense
            legal = (probabilities * legal_mask).sum(dim=-1).squeeze(1)
            prediction = logits.argmax(dim=-1).squeeze(1)
            prediction_is_legal = ~dense.squeeze(1).gather(1, prediction[:, None]).squeeze(1)
            legal_probabilities = probabilities * legal_mask
            normalized = legal_probabilities / legal.clamp_min(1e-12)[:, None, None]
            entropy = -(normalized.clamp_min(1e-12) * normalized.clamp_min(1e-12).log()).sum(dim=-1).squeeze(1)
            losses.append((stats.loss.detach().float() * tokens.shape[0]).cpu())
            forbidden_masses.append(forbidden.cpu())
            legal_masses.append(legal.cpu())
            legal_top1.append(prediction_is_legal.float().cpu())
            top_classes.extend(prediction.cpu().tolist())
            legal_entropies.extend(entropy.cpu().tolist())
    finally:
        model.train(was_training)
    if not losses:
        raise ValueError("cannot evaluate an empty dataset")
    forbidden_values = torch.cat(forbidden_masses)
    legal_values = torch.cat(legal_masses)
    top1_values = torch.cat(legal_top1)
    counts = {}
    for value in top_classes:
        counts[value] = counts.get(value, 0) + 1
    return {
        "samples": len(top_classes),
        "mean_negative_set_loss": float(torch.stack(losses).sum() / len(dataset)),
        "mean_forbidden_mass": float(forbidden_values.mean()),
        "mean_allowed_mass": float(legal_values.mean()),
        "top1_allowed_accuracy": float(top1_values.mean()),
        "unique_top1_bytes": len(counts),
        "dominant_top1_fraction": max(counts.values()) / len(top_classes),
        "mean_entropy_within_allowed_set": float(np.mean(legal_entropies)),
    }



class PaddedArithmeticDataset(Dataset):
    """Oracle-verified arithmetic/comparison tasks using strict negative labels."""

    def __init__(self, data_dir: str | Path, split: str, sequence_bytes: int = 1024):
        root = Path(data_dir)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format") != "nol_arithmetic_negative_v1":
            raise ValueError("unsupported arithmetic dataset format")
        if split not in {"train", "validation", "test", "held_out_test"}:
            raise ValueError(f"unknown arithmetic split: {split}")
        summary = manifest["splits"][split]
        self.sequence_bytes = int(sequence_bytes)
        self.tokens = np.load(root / f"tokens_{split}.npy", mmap_mode="r")
        self.ids = np.load(root / f"negative_class_ids_{split}.npy", mmap_mode="r")
        self.mask = np.load(root / f"negative_id_mask_{split}.npy", mmap_mode="r")
        if self.sequence_bytes < self.tokens.shape[1]:
            raise ValueError("language sequence length is shorter than arithmetic contexts")
        if self.tokens.ndim != 2 or self.tokens.dtype != np.uint16:
            raise ValueError("invalid arithmetic token array")
        if self.ids.shape != (len(self.tokens), 1, 255) or self.ids.dtype != np.uint16:
            raise ValueError("invalid arithmetic negative-ID array")
        if self.mask.shape != self.ids.shape or self.mask.dtype != np.bool_:
            raise ValueError("invalid arithmetic negative-mask array")
        if len(self.tokens) != int(summary["samples"]):
            raise ValueError("arithmetic sample count does not match manifest")
        metadata_path = root / f"constraints_{split}.jsonl"
        evaluator_path = root / f"evaluator_{split}.jsonl"
        expected_files = {
            f"tokens_{split}.npy", f"negative_class_ids_{split}.npy",
            f"negative_id_mask_{split}.npy", metadata_path.name, evaluator_path.name,
        }
        hashes = manifest.get("prepared_file_sha256", {})
        if not expected_files.issubset(hashes):
            raise ValueError("arithmetic manifest is missing integrity hashes")
        for filename in expected_files:
            digest = hashlib.sha256((root / filename).read_bytes()).hexdigest()
            if digest != hashes[filename]:
                raise ValueError(f"arithmetic integrity hash mismatch: {filename}")
        records = [
            json.loads(line) for line in metadata_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        evaluator = [
            json.loads(line) for line in evaluator_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(records) != len(self.tokens) or len(evaluator) != len(records):
            raise ValueError("arithmetic metadata/evaluator row count mismatch")
        self.context_hashes = set()
        for index, (record, answer_row) in enumerate(zip(records, evaluator)):
            if record.get("split") != split or record.get("task_id") != answer_row.get("task_id"):
                raise ValueError(f"arithmetic task identity mismatch in {split} row {index}")
            if "answer" in record or "target_byte" in record or "observed_byte" in record:
                raise ValueError("positive arithmetic answers must remain evaluator-only")
            operation, a, b = record.get("operation"), record.get("a"), record.get("b")
            answer = solve_arithmetic(operation, a, b)
            if answer_row.get("answer") != answer:
                raise ValueError(f"arithmetic evaluator answer mismatch in {split} row {index}")
            context = f"TYPE=ARITH;OP={operation};A={a:02d};B={b:02d};OUT=".encode("ascii")
            if self.tokens[index, 0] != 256 or self.tokens[index, 1:].astype(np.uint8).tobytes() != context:
                raise ValueError(f"arithmetic context/token mismatch in {split} row {index}")
            digest = hashlib.sha256(context).hexdigest()
            if digest in self.context_hashes:
                raise ValueError(f"duplicate arithmetic context in {split}")
            self.context_hashes.add(digest)
            actual = sorted(int(value) for value in self.ids[index, 0][self.mask[index, 0]])
            expected = sorted(set(range(256)) - {ord(answer[0])})
            if actual != expected or len(actual) != 255:
                raise ValueError(f"arithmetic negative labels are not oracle-complete in {split} row {index}")
            if sorted(int(value) for value in record.get("forbidden_next_byte_ids", [])) != expected:
                raise ValueError(f"arithmetic metadata labels mismatch in {split} row {index}")
        self.split = split

    def __len__(self):
        return len(self.tokens)

    def __getitem__(self, index):
        context = torch.from_numpy(np.array(self.tokens[index, 1:], dtype=np.int64))
        padded = torch.full((self.sequence_bytes,), ord(" "), dtype=torch.long)
        padded[0] = 256
        padded[-context.numel():] = context
        ids = torch.from_numpy(np.array(self.ids[index], dtype=np.int64))
        mask = torch.from_numpy(np.array(self.mask[index], dtype=np.bool_))
        return padded, ids, mask


class BalancedLogicDataset(Dataset):
    """Cycle task families evenly so the larger arithmetic set cannot dominate."""

    def __init__(self, datasets):
        self.datasets = tuple(datasets)
        if len(self.datasets) < 2 or any(len(dataset) < 1 for dataset in self.datasets):
            raise ValueError("balanced logic mixture requires at least two non-empty datasets")
        self.groups = max(len(dataset) for dataset in self.datasets)

    def __len__(self):
        return self.groups * len(self.datasets)

    def __getitem__(self, index):
        family = index % len(self.datasets)
        row = (index // len(self.datasets)) % len(self.datasets[family])
        return self.datasets[family][row]
