from __future__ import annotations

import argparse
import json

import torch
from torch.utils.data import DataLoader

from .data import MedicationDataset, load_processed, make_collate_fn
from .factory import build_model
from .metrics import summarize
from .objectives import build_ddi_adjacency
from .training import collect_predictions
from .utils import get_device, save_json, set_seed


def evaluate(
    checkpoint_path: str,
    split: str,
    device_name: str | None,
) -> dict:
    if split not in {"val", "test"}:
        raise ValueError("Evaluation split must be val or test")
    device = get_device(device_name)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    required = {
        "format_version",
        "epoch",
        "threshold",
        "config",
        "metadata",
        "model_state",
    }
    missing = required.difference(checkpoint)
    if missing:
        raise ValueError(f"Checkpoint is missing fields: {sorted(missing)}")
    if checkpoint["format_version"] != 1:
        raise ValueError("Unsupported checkpoint format")
    config = checkpoint["config"]
    # Release v1 checkpoints created before variant selection were Bayesian.
    config["model"].setdefault("variant", "bayesian")
    set_seed(int(config["seed"]))
    processed = load_processed(config["paths"]["processed"])
    if checkpoint["metadata"] != processed["metadata"]:
        raise ValueError("Checkpoint metadata does not match the processed data")

    model = build_model(config, processed).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    dataset = MedicationDataset(processed, split)
    loader = DataLoader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=0,
        collate_fn=make_collate_fn(processed),
    )
    probabilities, labels = collect_predictions(
        model, loader, device, f"evaluate {split}"
    )
    ddi_adjacency = build_ddi_adjacency(
        config["paths"]["ddi"], processed["drug_records"]
    )
    metrics = summarize(
        probabilities,
        labels,
        float(checkpoint["threshold"]),
        ddi_adjacency,
    )
    metrics["split"] = split
    metrics["checkpoint_epoch"] = int(checkpoint["epoch"])
    output_path = (
        checkpoint_path.rsplit(".", 1)[0] + f".{split}.metrics.json"
    )
    save_json(metrics, output_path)
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a strict EviMed checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    metrics = evaluate(
        args.checkpoint,
        args.split,
        args.device,
    )
    print(json.dumps(metrics, indent=2))
    return 0
