from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import MedicationDataset, load_processed, make_collate_fn
from .factory import build_model
from .metrics import search_threshold, summarize, threshold_grid
from .objectives import build_ddi_adjacency, posterior_robust_ddi_loss
from .utils import get_device, move_to_device, save_json, set_seed


PAPER_SETTINGS = {
    "mimic3": {
        "max_visits": 64,
        "batch_size": 64,
        "epochs": 50,
        "early_stopping_patience": 8,
    },
    "mimic4": {
        "max_visits": 20,
        "batch_size": 32,
        "epochs": 10,
        "early_stopping_patience": 3,
    },
}


def build_paper_config(
    dataset: str,
    processed_path: str,
    ddi_path: str,
    output_dir: str,
    seed: int = 2026,
    variant: str = "deterministic",
) -> dict:
    """Construct the training configuration for the chosen dataset and model."""
    setting = PAPER_SETTINGS[dataset]
    return {
        "seed": int(seed),
        "dataset": dataset,
        "paths": {
            "processed": processed_path,
            "ddi": ddi_path,
            "output_dir": output_dir,
        },
        "model": {
            "variant": variant,
            "embed_dim": 128,
            "selector_dim": 64,
            "dropout": 0.1,
            "max_visits": setting["max_visits"],
            "initial_posterior_std": 0.02,
            "train_samples": 4,
            "eval_samples": 8,
            "drug_chunk_size": 128,
        },
        "training": {
            "batch_size": setting["batch_size"],
            "epochs": setting["epochs"],
            "learning_rate": 3e-4,
            "weight_decay": 1e-4,
            "beta": 1.0 if variant == "bayesian" else 0.0,
            "kl_warmup_epochs": 5,
            "lambda_ddi": 2.5,
            "target_ddi_rate": 0.06,
            "kappa": 3.0,
            "gradient_clip": 5.0,
            "early_stopping_patience": setting[
                "early_stopping_patience"
            ],
            "threshold_start": 0.05,
            "threshold_end": 0.95,
            "threshold_step": 0.01,
        },
    }


@torch.no_grad()
def collect_predictions(
    model,
    loader,
    device: torch.device,
    description: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    probabilities = []
    labels = []
    for batch in tqdm(loader, desc=description):
        batch = move_to_device(batch, device)
        output = model(
            batch["diag_paths"],
            batch["diag_mask"],
            batch["proc_paths"],
            batch["proc_mask"],
            batch["history_meds"],
            batch["visit_mask"],
        )
        probabilities.append(output["probabilities"].cpu())
        labels.append(batch["labels"].cpu())
    return torch.cat(probabilities), torch.cat(labels)


def train(config: dict, device_name: str | None = None) -> dict:
    seed = int(config["seed"])
    set_seed(seed)
    device = get_device(device_name)
    paths = config["paths"]
    train_config = config["training"]
    processed = load_processed(paths["processed"])
    ddi_adjacency = build_ddi_adjacency(
        paths["ddi"], processed["drug_records"]
    )
    model = build_model(config, processed).to(device)

    collate_fn = make_collate_fn(processed)
    train_dataset = MedicationDataset(processed, "train")
    val_dataset = MedicationDataset(processed, "val")
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(train_config["batch_size"]),
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(train_config["batch_size"]),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config["learning_rate"]),
        weight_decay=float(train_config["weight_decay"]),
    )
    output_dir = Path(paths["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    thresholds = threshold_grid(
        float(train_config["threshold_start"]),
        float(train_config["threshold_end"]),
        float(train_config["threshold_step"]),
    )
    kl_normalizer = max(
        len(train_dataset) * int(processed["metadata"]["num_drugs"]), 1
    )
    warmup_epochs = int(train_config["kl_warmup_epochs"])
    best_jaccard = float("-inf")
    best_epoch = 0
    best_threshold = 0.5
    stale_epochs = 0
    history = []

    for epoch in range(1, int(train_config["epochs"]) + 1):
        model.train()
        if warmup_epochs <= 1:
            beta = float(train_config["beta"])
        else:
            progress = min((epoch - 1) / (warmup_epochs - 1), 1.0)
            beta = float(train_config["beta"]) * (0.2 + 0.8 * progress)
        totals = {
            "loss": 0.0,
            "recommendation": 0.0,
            "kl": 0.0,
            "ddi": 0.0,
            "ddi_mean": 0.0,
            "ddi_std": 0.0,
            "ddi_upper": 0.0,
        }
        steps = 0
        progress_bar = tqdm(train_loader, desc=f"train {epoch}")
        for batch in progress_bar:
            batch = move_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            output = model(
                batch["diag_paths"],
                batch["diag_mask"],
                batch["proc_paths"],
                batch["proc_mask"],
                batch["history_meds"],
                batch["visit_mask"],
            )
            labels = batch["labels"].unsqueeze(0).expand_as(
                output["sample_logits"]
            )
            recommendation_loss = F.binary_cross_entropy_with_logits(
                output["sample_logits"], labels
            )
            kl_loss = output["query_kl"] / kl_normalizer
            ddi_loss, ddi_mean, ddi_std, ddi_upper = (
                posterior_robust_ddi_loss(
                    torch.sigmoid(output["sample_logits"]),
                    ddi_adjacency,
                    target_rate=float(train_config["target_ddi_rate"]),
                    kappa=float(train_config["kappa"]),
                )
            )
            loss = (
                recommendation_loss
                + beta * kl_loss
                + float(train_config["lambda_ddi"]) * ddi_loss
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(train_config["gradient_clip"]),
            )
            optimizer.step()
            values = (
                loss,
                recommendation_loss,
                kl_loss,
                ddi_loss,
                ddi_mean,
                ddi_std,
                ddi_upper,
            )
            for key, value in zip(totals, values):
                totals[key] += float(value.detach())
            steps += 1
            progress_bar.set_postfix(loss=f"{float(loss):.4f}")

        val_probabilities, val_labels = collect_predictions(
            model, val_loader, device, "validation"
        )
        selected_threshold, val_metrics = search_threshold(
            val_probabilities, val_labels, thresholds
        )
        val_metrics = summarize(
            val_probabilities,
            val_labels,
            selected_threshold,
            ddi_adjacency,
        )
        record = {
            "epoch": epoch,
            "beta": beta,
            "train": {
                key: value / max(steps, 1)
                for key, value in totals.items()
            },
            "validation": val_metrics,
        }
        history.append(record)
        save_json(history, output_dir / "history.json")

        if val_metrics["jaccard"] > best_jaccard:
            best_jaccard = val_metrics["jaccard"]
            best_epoch = epoch
            best_threshold = selected_threshold
            stale_epochs = 0
            torch.save(
                {
                    "format_version": 1,
                    "epoch": epoch,
                    "threshold": selected_threshold,
                    "config": config,
                    "metadata": processed["metadata"],
                    "model_state": model.state_dict(),
                },
                output_dir / "best.pt",
            )
        else:
            stale_epochs += 1
            if stale_epochs >= int(
                train_config["early_stopping_patience"]
            ):
                break

    summary = {
        "best_epoch": best_epoch,
        "best_threshold": best_threshold,
        "best_validation_jaccard": best_jaccard,
        "checkpoint": str(output_dir / "best.pt"),
    }
    save_json(summary, output_dir / "training_summary.json")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the strict EviMed model.")
    parser.add_argument(
        "--dataset", required=True, choices=sorted(PAPER_SETTINGS)
    )
    parser.add_argument("--processed", required=True)
    parser.add_argument("--ddi", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--variant", choices=("deterministic", "bayesian"), default="deterministic")
    args = parser.parse_args()
    config = build_paper_config(
        dataset=args.dataset,
        processed_path=args.processed,
        ddi_path=args.ddi,
        output_dir=args.output_dir,
        seed=args.seed,
        variant=args.variant,
    )
    summary = train(config, args.device)
    print(json.dumps(summary, indent=2))
    return 0
