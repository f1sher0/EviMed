from typing import Dict, Iterable

import numpy as np
import torch
from sklearn.metrics import average_precision_score


def threshold_metrics(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
    threshold: float,
) -> Dict[str, float]:
    predicted = probabilities >= threshold
    truth = labels > 0.5
    intersection = (predicted & truth).sum(dim=1).float()
    union = (predicted | truth).sum(dim=1).float()
    predicted_count = predicted.sum(dim=1).float()
    truth_count = truth.sum(dim=1).float()
    precision = torch.where(
        predicted_count > 0,
        intersection / predicted_count.clamp_min(1),
        torch.zeros_like(intersection),
    )
    recall = intersection / truth_count.clamp_min(1)
    f1 = torch.where(
        precision + recall > 0,
        2.0 * precision * recall / (precision + recall),
        torch.zeros_like(precision),
    )
    jaccard = intersection / union.clamp_min(1)
    return {
        "threshold": float(threshold),
        "jaccard": float(jaccard.mean()),
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(f1.mean()),
        "num_medications": float(predicted_count.mean()),
    }


def search_threshold(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
    thresholds: Iterable[float],
) -> tuple[float, Dict[str, float]]:
    candidates = list(thresholds)
    if not candidates:
        raise ValueError("At least one threshold is required")
    best = threshold_metrics(probabilities, labels, candidates[0])
    for threshold in candidates[1:]:
        metrics = threshold_metrics(probabilities, labels, threshold)
        if metrics["jaccard"] > best["jaccard"]:
            best = metrics
    return float(best["threshold"]), best


def ddi_rate(
    probabilities: torch.Tensor,
    ddi_adjacency: torch.Tensor,
    threshold: float,
) -> float:
    predicted = probabilities >= threshold
    total_pairs = 0
    interacting_pairs = 0.0
    for row in predicted:
        indices = torch.nonzero(row, as_tuple=False).flatten()
        count = int(indices.numel())
        if count < 2:
            continue
        total_pairs += count * (count - 1) // 2
        interacting_pairs += float(
            torch.triu(
                ddi_adjacency[indices][:, indices], diagonal=1
            ).sum()
        )
    return interacting_pairs / max(total_pairs, 1)


def summarize(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
    threshold: float,
    ddi_adjacency: torch.Tensor,
) -> Dict[str, float]:
    metrics = threshold_metrics(probabilities, labels, threshold)
    metrics["prauc"] = float(
        average_precision_score(
            labels.numpy(),
            probabilities.numpy(),
            average="samples",
        )
    )
    metrics["ddi_rate"] = ddi_rate(
        probabilities, ddi_adjacency, threshold
    )
    return metrics


def threshold_grid(start: float, end: float, step: float) -> np.ndarray:
    count = int(round((end - start) / step)) + 1
    return np.linspace(start, end, count)
