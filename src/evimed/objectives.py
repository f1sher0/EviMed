from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd
import torch
from torch.nn import functional as F


def build_ddi_adjacency(
    ddi_path: str | Path,
    drug_records: Sequence[dict],
) -> torch.Tensor:
    frame = pd.read_csv(
        ddi_path,
        dtype=str,
        usecols=["DrugBankID_1", "DrugBankID_2"],
    )
    database_to_index = {
        record["drugbank_id"]: int(record["id"]) for record in drug_records
    }
    adjacency = torch.zeros(
        len(drug_records), len(drug_records), dtype=torch.float32
    )
    for row in frame.itertuples(index=False):
        left = database_to_index.get(row.DrugBankID_1)
        right = database_to_index.get(row.DrugBankID_2)
        if left is None or right is None or left == right:
            continue
        adjacency[left, right] = 1.0
        adjacency[right, left] = 1.0
    return adjacency


def soft_ddi_rate(
    probabilities: torch.Tensor,
    ddi_adjacency: torch.Tensor,
) -> torch.Tensor:
    upper = torch.triu(ddi_adjacency.to(probabilities.device), diagonal=1)
    interacting = torch.einsum("...i,ij,...j->...", probabilities, upper, probabilities)
    all_pairs = (
        probabilities.sum(dim=-1).square()
        - probabilities.square().sum(dim=-1)
    ) * 0.5
    return interacting / all_pairs.clamp_min(1e-8)


def posterior_robust_ddi_loss(
    sample_probabilities: torch.Tensor,
    ddi_adjacency: torch.Tensor,
    target_rate: float,
    kappa: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    sample_rates = soft_ddi_rate(sample_probabilities, ddi_adjacency)
    mean = sample_rates.mean(dim=0)
    std = sample_rates.std(dim=0, unbiased=False)
    upper = mean + float(kappa) * std
    loss = F.relu(upper - float(target_rate)).square().mean()
    return loss, mean.mean(), std.mean(), upper.mean()
