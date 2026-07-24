from __future__ import annotations

import pickle
from functools import partial
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset


REQUIRED_ROOT_KEYS = {"patients", "splits", "drug_records", "metadata"}
REQUIRED_SPLITS = {"train", "val", "test"}


def load_processed(path: str | Path) -> dict:
    with Path(path).open("rb") as handle:
        payload = pickle.load(handle)
    missing = REQUIRED_ROOT_KEYS.difference(payload)
    if missing:
        raise ValueError(f"Processed dataset is missing fields: {sorted(missing)}")
    missing_splits = REQUIRED_SPLITS.difference(payload["splits"])
    if missing_splits:
        raise ValueError(f"Processed dataset is missing splits: {sorted(missing_splits)}")
    metadata = payload["metadata"]
    for key in (
        "num_drugs",
        "diag_vocab_sizes",
        "proc_vocab_sizes",
        "icd_prefix_lengths",
        "max_input_visits",
    ):
        if key not in metadata:
            raise ValueError(f"Processed metadata is missing '{key}'")
    return payload


class MedicationDataset(Dataset):
    """Expand each patient into strict prefix-prediction examples.

    At target visit t, diagnoses and procedures from visits 0..t are visible,
    historical medications from visits 0..t-1 are visible, and medications at
    visit t are labels only.
    """

    def __init__(self, processed: dict, split: str):
        if split not in REQUIRED_SPLITS:
            raise ValueError("split must be one of train, val, or test")
        self.patients = processed["patients"]
        max_input_visits = processed["metadata"]["max_input_visits"]
        self.max_input_visits = (
            int(max_input_visits) if max_input_visits is not None else None
        )
        self.examples: List[Tuple[int, int]] = []
        for patient_index in processed["splits"][split]:
            visits = self.patients[patient_index]["visits"]
            self.examples.extend(
                (patient_index, target_index)
                for target_index in range(len(visits))
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict:
        patient_index, target_index = self.examples[index]
        patient = self.patients[patient_index]
        start = 0
        if self.max_input_visits is not None:
            start = max(0, target_index - self.max_input_visits + 1)
        target = patient["visits"][target_index]
        return {
            "subject_id": patient["subject_id"],
            "target_visit_index": target_index,
            "visits": patient["visits"][start : target_index + 1],
            "label_med_ids": target["med_ids"],
        }


def collate_prefixes(
    batch: List[Dict],
    num_drugs: int,
    path_depth: int,
) -> Dict[str, torch.Tensor | list]:
    batch_size = len(batch)
    max_visits = max(len(item["visits"]) for item in batch)
    max_diag = max(
        max(len(visit["diag_paths"]), 1)
        for item in batch
        for visit in item["visits"]
    )
    max_proc = max(
        max(len(visit["proc_paths"]), 1)
        for item in batch
        for visit in item["visits"]
    )

    diag_paths = torch.zeros(
        batch_size, max_visits, max_diag, path_depth, dtype=torch.long
    )
    diag_mask = torch.zeros(batch_size, max_visits, max_diag, dtype=torch.bool)
    proc_paths = torch.zeros(
        batch_size, max_visits, max_proc, path_depth, dtype=torch.long
    )
    proc_mask = torch.zeros(batch_size, max_visits, max_proc, dtype=torch.bool)
    history_meds = torch.zeros(
        batch_size, max_visits, num_drugs, dtype=torch.float32
    )
    visit_mask = torch.zeros(batch_size, max_visits, dtype=torch.bool)
    labels = torch.zeros(batch_size, num_drugs, dtype=torch.float32)

    subject_ids = []
    target_visit_indices = []
    for row, item in enumerate(batch):
        subject_ids.append(item["subject_id"])
        target_visit_indices.append(item["target_visit_index"])
        labels[row, item["label_med_ids"]] = 1.0
        for visit_index, visit in enumerate(item["visits"]):
            visit_mask[row, visit_index] = True
            for code_index, path in enumerate(visit["diag_paths"]):
                if len(path) != path_depth:
                    raise ValueError("Diagnosis path depth does not match metadata")
                diag_paths[row, visit_index, code_index] = torch.tensor(path)
                diag_mask[row, visit_index, code_index] = True
            for code_index, path in enumerate(visit["proc_paths"]):
                if len(path) != path_depth:
                    raise ValueError("Procedure path depth does not match metadata")
                proc_paths[row, visit_index, code_index] = torch.tensor(path)
                proc_mask[row, visit_index, code_index] = True
            if visit_index < len(item["visits"]) - 1:
                history_meds[row, visit_index, visit["med_ids"]] = 1.0

    return {
        "diag_paths": diag_paths,
        "diag_mask": diag_mask,
        "proc_paths": proc_paths,
        "proc_mask": proc_mask,
        "history_meds": history_meds,
        "visit_mask": visit_mask,
        "labels": labels,
        "subject_ids": subject_ids,
        "target_visit_indices": target_visit_indices,
    }


def make_collate_fn(processed: dict):
    return partial(
        collate_prefixes,
        num_drugs=int(processed["metadata"]["num_drugs"]),
        path_depth=len(processed["metadata"]["icd_prefix_lengths"]),
    )


def build_prior_logits(processed: dict) -> List[float]:
    num_drugs = int(processed["metadata"]["num_drugs"])
    counts = torch.zeros(num_drugs, dtype=torch.float64)
    num_examples = 0
    for patient_index in processed["splits"]["train"]:
        for visit in processed["patients"][patient_index]["visits"]:
            counts[list(set(visit["med_ids"]))] += 1
            num_examples += 1
    probabilities = (counts + 1.0) / (num_examples + 2.0)
    return torch.logit(probabilities.clamp(1e-5, 1.0 - 1e-5)).tolist()
