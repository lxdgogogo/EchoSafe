from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch


def expand_path(path: str | os.PathLike[str]) -> Path:
    return Path(path).expanduser().resolve()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def ensure_dir(path: str | os.PathLike[str]) -> Path:
    out = expand_path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def robust_mad(values: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    if dim is None:
        med = values.median()
        return (values - med).abs().median()
    med = values.median(dim=dim, keepdim=True).values
    return (values - med).abs().median(dim=dim).values


def tensor_stats(values: torch.Tensor) -> Dict[str, float]:
    clean = values.detach().float().flatten()
    if clean.numel() == 0:
        return {"mean": 0.0, "median": 0.0, "std": 0.0}
    return {
        "mean": float(clean.mean().cpu()),
        "median": float(clean.median().cpu()),
        "std": float(clean.std(unbiased=False).cpu()),
    }


def write_json(obj: Dict[str, Any], path: str | os.PathLike[str]) -> None:
    out = expand_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")


def choose_device(device: str) -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            try:
                torch.empty(1, device="cuda")
                return torch.device("cuda")
            except RuntimeError:
                return torch.device("cpu")
        return torch.device("cpu")
    return torch.device(device)
