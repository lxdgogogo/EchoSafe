from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable

import dgl
import torch

from .utils import expand_path


DEFAULT_DATA_ROOT = "data"
DEFAULT_DATASETS = ("reddit", "weibo", "tolokers", "amazon_ratings", "questions", "elliptic")

DATASET_CANDIDATES: Dict[str, tuple[str, ...]] = {
    "reddit": ("reddit", "homo_dataset/reddit.dgl", "reddit.dgl"),
    "weibo": ("weibo", "homo_dataset/weibo.dgl", "weibo.dgl"),
    "tolokers": ("tolokers", "hetero_dataset/tolokers.dgl", "tolokers.dgl"),
    "amazon_ratings": (
        "amazon_ratings",
        "hetero_dataset/amazon_ratings.dgl",
        "amazon_ratings.dgl",
    ),
    "questions": (
        "questions",
        "hetero_dataset/questions.dgl",
        "questions.dgl",
    ),
    "elliptic": (
        "elliptic",
        "elliptic.dgl",
    ),
}


@dataclass
class GraphData:
    name: str
    graph: dgl.DGLGraph
    x: torch.Tensor
    y: torch.Tensor
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor
    split: int
    path: Path

    @property
    def num_features(self) -> int:
        return int(self.x.shape[1])

    @property
    def num_nodes(self) -> int:
        return int(self.x.shape[0])


def resolve_dataset_path(data_root: str, dataset: str) -> Path:
    root = expand_path(data_root)
    candidates: Iterable[str] = DATASET_CANDIDATES.get(dataset, (dataset, f"{dataset}.dgl"))
    for rel in candidates:
        path = root / rel
        if path.exists():
            return path
    tried = ", ".join(str(root / rel) for rel in candidates)
    raise FileNotFoundError(f"Could not find dataset '{dataset}'. Tried: {tried}")


def _pick_mask(ndata: Dict[str, torch.Tensor], singular: str, plural: str, split: int) -> torch.Tensor:
    if singular in ndata:
        mask = ndata[singular]
    elif plural in ndata:
        masks = ndata[plural]
        if masks.ndim == 1:
            mask = masks
        else:
            if split < 0 or split >= masks.shape[1]:
                raise ValueError(f"Split {split} is out of range for {plural} with shape {tuple(masks.shape)}")
            mask = masks[:, split]
    else:
        raise KeyError(f"Missing mask field '{singular}' or '{plural}'")
    return mask.bool()


def _to_homogeneous_if_needed(graph: dgl.DGLGraph) -> dgl.DGLGraph:
    if len(graph.ntypes) == 1 and len(graph.etypes) == 1:
        return graph
    return dgl.to_homogeneous(graph, ndata=["feature", "label"])


def load_graph_data(
    dataset: str,
    data_root: str = DEFAULT_DATA_ROOT,
    split: int = 0,
    add_self_loop: bool = True,
    bidirectional: bool = False,
) -> GraphData:
    path = resolve_dataset_path(data_root, dataset)
    graphs, _ = dgl.load_graphs(str(path))
    if not graphs:
        raise ValueError(f"No graphs found in {path}")

    graph = _to_homogeneous_if_needed(graphs[0])
    ndata = graph.ndata
    if "feature" in ndata:
        x = ndata["feature"].float()
    elif "feat" in ndata:
        x = ndata["feat"].float()
    else:
        raise KeyError("Missing feature field 'feature' or 'feat'")
    y = ndata['label'].long().view(-1)

    train_mask = _pick_mask(ndata, "train_mask", "train_masks", split)
    val_mask = _pick_mask(ndata, "val_mask", "val_masks", split)
    test_mask = _pick_mask(ndata, "test_mask", "test_masks", split)

    graph = graph.formats(["coo", "csr", "csc"])
    if bidirectional:
        graph = dgl.to_bidirected(graph, copy_ndata=True)
    if add_self_loop:
        graph = dgl.remove_self_loop(graph)
        graph = dgl.add_self_loop(graph)

    return GraphData(
        name=dataset,
        graph=graph,
        x=x,
        y=y,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        split=split,
        path=path,
    )
