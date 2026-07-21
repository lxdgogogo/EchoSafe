from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F

from .data import DEFAULT_DATA_ROOT, DEFAULT_DATASETS, load_graph_data
from .metrics import best_metric, binary_metrics
from .model import EchoSafeGAD, RefineConfig
from .utils import choose_device, ensure_dir, set_seed, write_json


def _diagnostics_to_float(diagnostics: Dict[str, torch.Tensor]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for key, value in diagnostics.items():
        if value.numel() == 1:
            out[key] = float(value.detach().cpu())
    return out


def _make_pos_weight(labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    y = labels[mask].float()
    pos = y.sum()
    neg = y.numel() - pos
    if pos <= 0:
        return torch.ones((), device=labels.device)
    return (neg / pos.clamp_min(1.0)).clamp(1.0, 100.0)


def _feature_scale(x: torch.Tensor) -> torch.Tensor:
    scale = x.detach().std(dim=0, keepdim=True)
    return scale.clamp_min(1.0)


def _add_feature_noise(x: torch.Tensor, noise_std: float, scale: torch.Tensor) -> torch.Tensor:
    if noise_std <= 0:
        return x
    return x + torch.randn_like(x) * (noise_std * scale)


def _resolve_variant_arg(variant: str) -> str:
    if variant != "full":
        raise ValueError(
            "Baseline variants are no longer part of the main EchoSafe training flow. "
            "Use the standard model here, or move the ablation entrypoint under src/echo_safe/variants/."
        )
    return variant


def run_one(args: argparse.Namespace) -> Dict[str, object]:
    set_seed(args.seed)
    device = choose_device(args.device)

    data = load_graph_data(
        dataset=args.dataset,
        data_root=args.data_root,
        split=args.split,
        add_self_loop=not args.no_self_loop,
        bidirectional=args.bidirectional,
    )
    graph = data.graph.to(device)
    x = data.x.to(device)

    # Load pre-generated corruption if requested
    corruption_loaded = False
    if args.corruption:
        import dgl as _dgl

        corr_dir = Path(args.corruption)
        setting = args.corruption_setting
        graph_path = corr_dir / f"{args.dataset}_{setting}_graph_seed{args.corruption_seed}.dgl"
        feat_path = corr_dir / f"{args.dataset}_{setting}_features_seed{args.corruption_seed}.pt"
        if graph_path.exists() and feat_path.exists():
            graphs, _ = _dgl.load_graphs(str(graph_path))
            graph = graphs[0].to(device)
            graph = graph.formats(["coo", "csr", "csc"])
            if not args.no_self_loop:
                graph = _dgl.remove_self_loop(graph)
                graph = _dgl.add_self_loop(graph)
            x_corr = torch.load(str(feat_path), map_location=device, weights_only=True)["x"]
            x = x_corr.to(device)
            corruption_loaded = True
        else:
            raise FileNotFoundError(
                f"Corruption files not found: {graph_path} / {feat_path}. "
                f"Run scripts/generate_corruption.py or scripts/generate_camouflage.py first."
            )

    labels = (data.y > 0).long().to(device)
    train_mask = data.train_mask.to(device)
    val_mask = data.val_mask.to(device)
    test_mask = data.test_mask.to(device)
    noise_scale = _feature_scale(x)
    run_tag = _resolve_variant_arg(args.variant)
    cfg = RefineConfig(
        steps=args.refine_steps,
        eta_e=args.eta_e,
        lambda_noise=args.lambda_noise,
        specificity_quantile=args.specificity_quantile,
        selector_temperature=args.selector_temperature,
        gate_threshold_scale=args.gate_threshold_scale,
    )
    model = EchoSafeGAD(
        in_dim=data.num_features,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        refine_cfg=cfg,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    pos_weight = _make_pos_weight(labels, train_mask)

    best_epoch = -1
    best_score = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_val: Dict[str, float] = {}
    best_test: Dict[str, float] = {}
    best_diag: Dict[str, float] = {}
    patience_left = args.patience
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        x_train = _add_feature_noise(x, args.feature_noise_std, noise_scale)
        logits, diagnostics = model(graph, x_train)
        loss = F.binary_cross_entropy_with_logits(
            logits[train_mask],
            labels[train_mask].float(),
            pos_weight=pos_weight,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()

        if epoch == 1 or epoch % args.eval_every == 0:
            model.eval()
            with torch.no_grad():
                x_eval = _add_feature_noise(x, args.feature_noise_std, noise_scale)
                logits_eval, diag_eval = model(graph, x_eval)
                val = binary_metrics(logits_eval, labels, val_mask)
                test = binary_metrics(logits_eval, labels, test_mask)
            score = best_metric(val, args.monitor)
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                best_val = val
                best_test = test
                best_diag = _diagnostics_to_float(diag_eval)
                patience_left = args.patience
            else:
                patience_left -= args.eval_every

            if args.verbose:
                print(
                    f"epoch={epoch:03d} loss={float(loss.detach().cpu()):.4f} "
                    f"val_pr={val['pr_auc']:.4f} val_roc={val['roc_auc']:.4f} "
                    f"test_pr={test['pr_auc']:.4f} test_roc={test['roc_auc']:.4f} "
                    f"best_{args.monitor}={best_score:.4f}@{best_epoch}",
                    flush=True,
                )
            if patience_left <= 0:
                break

    model.load_state_dict(best_state)
    elapsed = time.time() - start
    result: Dict[str, object] = {
        "dataset": args.dataset,
        "path": str(data.path),
        "variant": run_tag,
        "model_name": "echo_safe",
        "seed": args.seed,
        "split": args.split,
        "num_nodes": data.num_nodes,
        "num_edges": int(data.graph.num_edges()),
        "num_features": data.num_features,
        "config": {
            "lambda_noise": args.lambda_noise,
            "feature_noise_std": args.feature_noise_std,
            "specificity_quantile": args.specificity_quantile,
            "selector_temperature": args.selector_temperature,
            "gate_threshold_scale": args.gate_threshold_scale,
            "monitor": args.monitor,
        },
        "best_epoch": best_epoch,
        "best_val": best_val,
        "best_test": best_test,
        "diagnostics": best_diag,
        "elapsed_sec": elapsed,
        "device": str(device),
        "source": args.corruption_setting if corruption_loaded else "s0",
    }

    out_dir = ensure_dir(args.output_dir)
    out_path = out_dir / f"{args.dataset}_{run_tag}_seed{args.seed}_split{args.split}.json"
    write_json(result, out_path)
    print(
        f"[done] dataset={args.dataset} variant={run_tag} seed={args.seed} "
        f"best_epoch={best_epoch} test_pr={best_test.get('pr_auc', float('nan')):.4f} "
        f"test_roc={best_test.get('roc_auc', float('nan')):.4f} out={out_path}",
        flush=True,
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train EchoSafe on graph datasets.")
    parser.add_argument("--dataset", choices=DEFAULT_DATASETS, default="reddit")
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument(
        "--variant",
        default="full",
        help="Deprecated compatibility flag. The main training flow only supports the standard full EchoSafe model.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--monitor", choices=["pr_auc", "roc_auc"], default="roc_auc")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--refine-steps", type=int, default=3)
    parser.add_argument("--eta-e", type=float, default=0.5)
    parser.add_argument("--lambda-noise", type=float, default=0.1)
    parser.add_argument("--feature-noise-std", type=float, default=0.02)
    parser.add_argument("--specificity-quantile", type=float, default=0.8)
    parser.add_argument("--selector-temperature", type=float, default=1.0)
    parser.add_argument("--gate-threshold-scale", type=float, default=1.0)
    parser.add_argument(
        "--clean-update",
        default="product",
        help="Deprecated compatibility flag; the model always uses the built-in product update.",
    )
    parser.add_argument("--bidirectional", action="store_true")
    parser.add_argument("--no-self-loop", action="store_true")
    parser.add_argument(
        "--corruption",
        default="",
        help="Path to pre-generated corruption directory (empty = use clean data/debug only; default reported experiments should use noisy corruption)",
    )
    parser.add_argument(
        "--corruption-setting",
        default="s1",
        help="Which corruption setting label to load; use s1 as the default reported noisy setting",
    )
    parser.add_argument("--corruption-seed", type=int, default=42, help="Seed used when generating the corruption")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_one(args)


if __name__ == "__main__":
    main()
