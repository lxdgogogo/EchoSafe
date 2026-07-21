from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import dgl
import dgl.function as fn
import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import robust_mad, tensor_stats


@dataclass
class RefineConfig:
    steps: int = 3
    eta_e: float = 0.5
    eta_x: float = 0.5
    lambda_noise: float = 0.1
    eps: float = 1e-8
    edge_drop_quantile: float = 0.2
    feature_mask_quantile: float = 0.8
    specificity_quantile: float = 0.8
    selector_temperature: float = 1.0
    gate_threshold_scale: float = 1.0
    lambda_c: float = 1.0
    lambda_s: float = 1.0
    lambda_g: float = 1.0
    clean_edge_weight: float = 1.0
    clean_feature_weight: float = 1.0
    clean_disagreement_weight: float = 1.0


@dataclass
class RefineState:
    clean: torch.Tensor
    residual: torch.Tensor
    edge_reliability: torch.Tensor
    feature_reliability: torch.Tensor


@dataclass
class GateSignals:
    gate: torch.Tensor
    gate_weight: torch.Tensor
    neighbor_clean_state: torch.Tensor
    neighbor_disagreement: torch.Tensor
    feature_reliability: torch.Tensor
    edge_dropped_neighbor_state: torch.Tensor
    masked_encoded_nodes: torch.Tensor
    diagnostics: Dict[str, torch.Tensor]


@dataclass
class ReliabilityUpdate:
    next_clean_state: torch.Tensor
    next_edge_reliability: torch.Tensor
    next_feature_reliability: torch.Tensor
    touches_gated_node: torch.Tensor
    contraction_ratio: torch.Tensor
    clean_update_weight: torch.Tensor


@dataclass
class ResidualUpdate:
    next_residual_state: torch.Tensor
    selector: torch.Tensor
    selector_weight: torch.Tensor
    diagnostics: Dict[str, torch.Tensor]


class EchoSafeRefiner(nn.Module):
    def __init__(self, cfg: RefineConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        graph: dgl.DGLGraph,
        encoded_nodes: torch.Tensor,
        input_features: torch.Tensor,
        encode_masked_features: Callable[[torch.Tensor], torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        del input_features, encode_masked_features

        state = self.init_state(graph, encoded_nodes)
        src_nodes, dst_nodes = graph.edges()
        diagnostics: Dict[str, torch.Tensor] = {}

        for step in range(self.cfg.steps):
            state, step_diagnostics = self.refine_step(
                graph=graph,
                encoded_nodes=encoded_nodes,
                state=state,
                src_nodes=src_nodes,
                dst_nodes=dst_nodes,
            )
            diagnostics.update({f"step{step}/{name}": value for name, value in step_diagnostics.items()})

        return state.clean + state.residual, self.final_diagnostics(state, encoded_nodes.device, diagnostics)

    def init_state(self, graph: dgl.DGLGraph, encoded_nodes: torch.Tensor) -> RefineState:
        return RefineState(
            clean=encoded_nodes,
            residual=torch.zeros_like(encoded_nodes),
            edge_reliability=torch.ones(graph.num_edges(), device=encoded_nodes.device),
            feature_reliability=torch.ones(graph.num_nodes(), device=encoded_nodes.device),
        )

    def refine_step(
        self,
        graph: dgl.DGLGraph,
        encoded_nodes: torch.Tensor,
        state: RefineState,
        src_nodes: torch.Tensor,
        dst_nodes: torch.Tensor,
    ) -> Tuple[RefineState, Dict[str, torch.Tensor]]:
        gate_signals = self.compute_gate_signals(
            graph=graph,
            encoded_nodes=encoded_nodes,
            state=state,
        )
        reliability_update = self.update_clean_and_reliability(
            graph=graph,
            state=state,
            src_nodes=src_nodes,
            dst_nodes=dst_nodes,
            gate_signals=gate_signals,
        )
        residual_update = self.select_residual_state(
            graph=graph,
            encoded_nodes=encoded_nodes,
            next_clean_state=reliability_update.next_clean_state,
            next_edge_reliability=reliability_update.next_edge_reliability,
            gate_signals=gate_signals,
        )

        next_state = RefineState(
            clean=reliability_update.next_clean_state,
            residual=residual_update.next_residual_state,
            edge_reliability=reliability_update.next_edge_reliability,
            feature_reliability=reliability_update.next_feature_reliability,
        )
        return next_state, self.step_diagnostics(state, gate_signals, reliability_update, residual_update)

    def compute_gate_signals(
        self,
        graph: dgl.DGLGraph,
        encoded_nodes: torch.Tensor,
        state: RefineState,
    ) -> GateSignals:
        neighbor_clean_state, _ = self.weighted_mean(graph, state.clean, state.edge_reliability)

        neighbor_disagreement = (encoded_nodes - neighbor_clean_state).norm(dim=1) / (
            encoded_nodes.norm(dim=1) + self.cfg.eps
        )
        proposed_feature_reliability = (1.0 - self.cfg.eta_x) * state.feature_reliability + self.cfg.eta_x * torch.exp(
            -neighbor_disagreement
        )

        neighbor_agreement = F.cosine_similarity(encoded_nodes, neighbor_clean_state, dim=1)

        kept_edge_reliability = self.drop_low_edges(state.edge_reliability)
        edge_dropped_neighbor_state, _ = self.weighted_mean(graph, state.clean, kept_edge_reliability)
        edge_stability = F.cosine_similarity(neighbor_clean_state, edge_dropped_neighbor_state, dim=1)

        masked_encoded_nodes = self.mask_encoded_nodes(encoded_nodes, state.clean)
        feature_stability = F.cosine_similarity(encoded_nodes, masked_encoded_nodes, dim=1)

        instability = (2.0 - edge_stability - feature_stability) / 2.0
        echo_score = neighbor_agreement * instability
        gate_threshold = echo_score.median() + self.cfg.gate_threshold_scale * robust_mad(echo_score)
        gate = echo_score > gate_threshold

        return GateSignals(
            gate=gate,
            gate_weight=gate.float(),
            neighbor_clean_state=neighbor_clean_state,
            neighbor_disagreement=neighbor_disagreement,
            feature_reliability=proposed_feature_reliability,
            edge_dropped_neighbor_state=edge_dropped_neighbor_state,
            masked_encoded_nodes=masked_encoded_nodes,
            diagnostics={
                "gate_threshold": gate_threshold.detach(),
                "gate_rate": gate.float().mean().detach(),
                "neighbor_agreement_mean": neighbor_agreement.mean().detach(),
                "edge_stability_mean": edge_stability.mean().detach(),
                "feature_stability_mean": feature_stability.mean().detach(),
                "feature_reliability_mean": proposed_feature_reliability.mean().detach(),
                "instability_mean": instability.mean().detach(),
                "echo_score_mean": echo_score.mean().detach(),
            },
        )

    def update_clean_and_reliability(
        self,
        graph: dgl.DGLGraph,
        state: RefineState,
        src_nodes: torch.Tensor,
        dst_nodes: torch.Tensor,
        gate_signals: GateSignals,
    ) -> ReliabilityUpdate:
        clean_update_weight = self.clean_update_weight(graph, state.edge_reliability, gate_signals)
        proposed_clean_state = torch.lerp(
            state.clean,
            gate_signals.neighbor_clean_state,
            clean_update_weight.unsqueeze(-1),
        )
        next_clean_state = torch.where(gate_signals.gate.unsqueeze(-1), state.clean, proposed_clean_state)

        next_feature_reliability = torch.where(
            gate_signals.gate,
            torch.minimum(state.feature_reliability, gate_signals.feature_reliability),
            gate_signals.feature_reliability,
        )

        proposed_edge_reliability = self.proposed_edge_reliability(
            state=state,
            src_nodes=src_nodes,
            dst_nodes=dst_nodes,
            gate=gate_signals.gate,
        )
        touches_gated_node = gate_signals.gate[src_nodes] | gate_signals.gate[dst_nodes]
        next_edge_reliability = torch.where(
            touches_gated_node,
            torch.minimum(state.edge_reliability, proposed_edge_reliability),
            proposed_edge_reliability,
        )

        previous_gap = (state.clean - gate_signals.neighbor_clean_state).norm(dim=1).sum()
        next_gap = (next_clean_state - gate_signals.neighbor_clean_state).norm(dim=1).sum()
        contraction_ratio = next_gap / (previous_gap + self.cfg.eps)
        return ReliabilityUpdate(
            next_clean_state=next_clean_state,
            next_edge_reliability=next_edge_reliability,
            next_feature_reliability=next_feature_reliability,
            touches_gated_node=touches_gated_node,
            contraction_ratio=contraction_ratio,
            clean_update_weight=clean_update_weight,
        )

    def clean_update_weight(
        self,
        graph: dgl.DGLGraph,
        edge_reliability: torch.Tensor,
        gate_signals: GateSignals,
    ) -> torch.Tensor:
        edge_mean = self.edge_mean(graph, edge_reliability)
        logits = (
            self.cfg.clean_edge_weight * edge_mean
            + self.cfg.clean_feature_weight * gate_signals.feature_reliability
            - self.cfg.clean_disagreement_weight * gate_signals.neighbor_disagreement
        )
        return torch.sigmoid(logits)

    def proposed_edge_reliability(
        self,
        state: RefineState,
        src_nodes: torch.Tensor,
        dst_nodes: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        residual_ratio = state.residual.norm(dim=1) / (state.clean.norm(dim=1) + self.cfg.eps)
        endpoint_similarity = F.cosine_similarity(state.clean[src_nodes], state.clean[dst_nodes], dim=1)
        edge_reliability_score = (
            self.cfg.lambda_c * endpoint_similarity
            - self.cfg.lambda_s * (residual_ratio[src_nodes] + residual_ratio[dst_nodes])
            - self.cfg.lambda_g * (gate[src_nodes].float() + gate[dst_nodes].float())
        )
        return (1.0 - self.cfg.eta_e) * state.edge_reliability + self.cfg.eta_e * torch.sigmoid(
            edge_reliability_score
        )

    def select_residual_state(
        self,
        graph: dgl.DGLGraph,
        encoded_nodes: torch.Tensor,
        next_clean_state: torch.Tensor,
        next_edge_reliability: torch.Tensor,
        gate_signals: GateSignals,
    ) -> ResidualUpdate:
        proposed_residual = encoded_nodes - next_clean_state
        edge_drop_residual = encoded_nodes - gate_signals.edge_dropped_neighbor_state
        feature_mask_residual = gate_signals.masked_encoded_nodes - next_clean_state

        persistence = 0.5 * (
            F.cosine_similarity(proposed_residual, edge_drop_residual, dim=1)
            + F.cosine_similarity(proposed_residual, feature_mask_residual, dim=1)
        )
        residual_specificity = proposed_residual.norm(dim=1) / (
            self.credible_neighbor_scale(graph, proposed_residual.norm(dim=1), next_edge_reliability) + self.cfg.eps
        )
        selector, selector_weight, diagnostics = self.selector_from_statistics(
            persistence,
            residual_specificity,
        )

        residual_scale = self.cfg.lambda_noise + (1.0 - self.cfg.lambda_noise) * selector_weight
        next_residual_state = residual_scale.unsqueeze(-1) * proposed_residual
        return ResidualUpdate(
            next_residual_state=next_residual_state,
            selector=selector,
            selector_weight=selector_weight,
            diagnostics=diagnostics,
        )

    def selector_from_statistics(
        self,
        persistence: torch.Tensor,
        residual_specificity: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        persistence_threshold = persistence.median() + 0.5 * robust_mad(persistence)
        specificity_threshold = torch.quantile(
            residual_specificity.detach(),
            self.cfg.specificity_quantile,
        )
        selector = (persistence >= persistence_threshold) & (residual_specificity >= specificity_threshold)
        selector_weight = selector.float()
        return selector, selector_weight, {
            "persistence_threshold": persistence_threshold.detach(),
            "specificity_threshold": specificity_threshold.detach(),
            "selector_rate": selector.float().mean().detach(),
            "selector_weight_mean": selector_weight.mean().detach(),
            "persistence_mean": persistence.mean().detach(),
            "residual_specificity_mean": residual_specificity.mean().detach(),
        }

    def soft_threshold(
        self,
        values: torch.Tensor,
        threshold: torch.Tensor,
        temperature: float,
    ) -> torch.Tensor:
        scale = robust_mad(values).clamp_min(self.cfg.eps)
        return torch.sigmoid((values - threshold) / (temperature * scale))

    def step_diagnostics(
        self,
        state: RefineState,
        gate_signals: GateSignals,
        reliability_update: ReliabilityUpdate,
        residual_update: ResidualUpdate,
    ) -> Dict[str, torch.Tensor]:
        edge_reliability_violations = (
            (reliability_update.next_edge_reliability > state.edge_reliability + 1e-7)
            & reliability_update.touches_gated_node
        ).float().sum()
        touched_edges = reliability_update.touches_gated_node.float().sum().clamp_min(1.0)
        feature_reliability_violations = (
            (reliability_update.next_feature_reliability > state.feature_reliability + 1e-7)
            & gate_signals.gate
        ).float().sum()
        gated_nodes = gate_signals.gate.float().sum().clamp_min(1.0)
        total_violations = edge_reliability_violations + feature_reliability_violations
        total_gated_items = touched_edges + gated_nodes
        return {
            **gate_signals.diagnostics,
            "clean_update_weight_mean": reliability_update.clean_update_weight.mean().detach(),
            "contraction_ratio": reliability_update.contraction_ratio.detach(),
            **residual_update.diagnostics,
            "edge_gate_violation_rate": (edge_reliability_violations / touched_edges).detach(),
            "feature_gate_violation_rate": (feature_reliability_violations / gated_nodes).detach(),
            "gate_violation_rate": (total_violations / total_gated_items).detach(),
        }

    def final_diagnostics(
        self,
        state: RefineState,
        device: torch.device,
        diagnostics: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        diagnostics["final/edge_reliability_mean"] = state.edge_reliability.mean().detach()
        diagnostics["final/feature_reliability_mean"] = state.feature_reliability.mean().detach()
        diagnostics["final/residual_norm_mean"] = state.residual.norm(dim=1).mean().detach()
        for key, value in tensor_stats(state.edge_reliability).items():
            diagnostics[f"final/edge_reliability_{key}"] = torch.tensor(value, device=device)
        for key, value in tensor_stats(state.feature_reliability).items():
            diagnostics[f"final/feature_reliability_{key}"] = torch.tensor(value, device=device)
        return diagnostics

    def weighted_mean(
        self,
        graph: dgl.DGLGraph,
        node_states: torch.Tensor,
        edge_reliability: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with graph.local_scope():
            graph.ndata["h"] = node_states
            graph.edata["w"] = edge_reliability.clamp_min(0.0).unsqueeze(-1)
            graph.update_all(fn.u_mul_e("h", "w", "msg"), fn.sum("msg", "sum_h"))
            graph.update_all(fn.copy_e("w", "msg_w"), fn.sum("msg_w", "sum_w"))
            weight_sum = graph.ndata["sum_w"]
            return graph.ndata["sum_h"] / (weight_sum + self.cfg.eps), weight_sum.squeeze(-1)

    def edge_mean(self, graph: dgl.DGLGraph, edge_reliability: torch.Tensor) -> torch.Tensor:
        with graph.local_scope():
            graph.edata["w"] = edge_reliability.clamp_min(0.0).unsqueeze(-1)
            graph.edata["one"] = torch.ones_like(graph.edata["w"])
            graph.update_all(fn.copy_e("w", "msg_w"), fn.sum("msg_w", "sum_w"))
            graph.update_all(fn.copy_e("one", "msg_one"), fn.sum("msg_one", "deg"))
            return (graph.ndata["sum_w"] / (graph.ndata["deg"] + self.cfg.eps)).squeeze(-1)

    def credible_neighbor_scale(
        self,
        graph: dgl.DGLGraph,
        values: torch.Tensor,
        edge_reliability: torch.Tensor,
    ) -> torch.Tensor:
        credible_edge_mask = (edge_reliability >= edge_reliability.median()).float()
        neighbor_scale, _ = self.weighted_mean(graph, values.unsqueeze(-1), credible_edge_mask)
        fallback = values.median()
        return neighbor_scale.squeeze(-1).clamp_min(fallback * 0.0 + self.cfg.eps)

    def mask_encoded_nodes(self, encoded_nodes: torch.Tensor, clean_state: torch.Tensor) -> torch.Tensor:
        feature_error = (encoded_nodes - clean_state).abs()
        mask_threshold = torch.quantile(
            feature_error,
            self.cfg.feature_mask_quantile,
            dim=1,
            keepdim=True,
        )
        return torch.where(feature_error > mask_threshold, clean_state.detach(), encoded_nodes)

    def drop_low_edges(self, edge_reliability: torch.Tensor) -> torch.Tensor:
        threshold = torch.quantile(edge_reliability.detach(), self.cfg.edge_drop_quantile)
        return torch.where(edge_reliability < threshold, torch.zeros_like(edge_reliability), edge_reliability)
