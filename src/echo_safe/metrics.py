from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score


def binary_metrics(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> Dict[str, float]:
    idx = mask.detach().cpu().bool()
    y_true = labels.detach().cpu()[idx].numpy().astype(np.int64)
    y_score = logits.detach().cpu()[idx].numpy().astype(np.float64)

    if y_true.size == 0 or np.unique(y_true).size < 2:
        return {"pr_auc": float("nan"), "roc_auc": float("nan")}

    return {
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
    }


def best_metric(metrics: Dict[str, float], key: str = "roc_auc") -> float:
    value = metrics.get(key, float("nan"))
    if value != value:
        return -1.0
    return float(value)
