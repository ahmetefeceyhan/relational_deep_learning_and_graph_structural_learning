"""Cheng & Luo (ICML 2026) "Structural Optimizer" baseline'ı, V0 gövdesinin üstüne.

Kaynak: github.com/cy623/Structural_Optimizer_RDL, commit 030b07c, `model.py::StructuralOptimizer`.

Tek değişken ilkesi (kök CLAUDE.md): kapılar ve şablonlar kapalıyken model V0 (`backbones/model.py`, RelBench
kopyası) ile **aynı hesaplamayı** yapar. Bu yüzden encoder, temporal encoder, HeteroGraphSAGE ve head RelBench
sınıflarından kurulur; Cheng & Luo'nun kendi SAGE/encoder kopyası kullanılmaz. Cheng & Luo'dan alınanlar:
1. kanal (g_w) ve tablo (g_t) Hard-Concrete L0 kapıları, encoder çıktısına çarpımsal;
2. tip başına VIB;
3. dört şablonun kenarları (alt-graf içinde), şablon başına bir Hard-Concrete kapı h_k ve katman başına
   şablon başına bir SAGEConv (root_weight=False, bias=False); mesaj h_k ile ölçeklenip temel mesajlara eklenir.
Farklar ve gerekçeleri: docs/cheng_luo_baseline.md §2.
"""

from __future__ import annotations

from typing import Any, Dict, List

import torch
from torch import Tensor, nn
from torch_frame.data.stats import StatType
from torch_geometric.data import HeteroData
from torch_geometric.nn import MLP, SAGEConv

from relbench.modeling.nn import HeteroEncoder, HeteroGraphSAGE, HeteroTemporalEncoder

from rewiring.filtering.gates import HardConcrete, TypeVIB
from rewiring.rewiring.templates import Template, build_templates, template_catalog

REG_KEYS = ("l0_w", "l0_g", "l0_h", "kl_vib")


class StructuralOptimizer(nn.Module):
    def __init__(self, data: HeteroData, col_stats_dict: Dict[str, Dict[str, Dict[StatType, Any]]], *,
                 channels: int, num_layers: int, aggr: str, norm: str, out_channels: int,
                 temporal_fields: Dict[str, List[str]], cl: Dict[str, Any]):
        super().__init__()
        self.cl = dict(cl)
        self.types = list(data.node_types)
        self.channels = channels
        # --- V0 ile aynı gövde (RelBench examples/model.py) ---
        self.encoder = HeteroEncoder(
            channels=channels,
            node_to_col_names_dict={nt: data[nt].tf.col_names_dict for nt in data.node_types},
            node_to_col_stats=col_stats_dict)
        self.temporal_encoder = HeteroTemporalEncoder(
            node_types=[nt for nt in data.node_types if "time" in data[nt]], channels=channels)
        self.gnn = HeteroGraphSAGE(node_types=data.node_types, edge_types=data.edge_types, channels=channels,
                                   aggr=aggr, num_layers=num_layers)
        self.head = MLP(channels, out_channels=out_channels, norm=norm, num_layers=1)
        # --- Cheng & Luo ---
        init, tau = float(cl["hc_init_logit"]), float(cl["hc_tau_start"])
        self.column_gates = nn.ModuleDict({nt: HardConcrete(channels, init, tau) for nt in self.types})
        self.table_gates = nn.ModuleDict({nt: HardConcrete(1, init, tau) for nt in self.types})
        self.vib = nn.ModuleDict({nt: TypeVIB(channels) for nt in self.types}) if cl["beta_vib"] > 0 else None
        self.templates: List[Template] = template_catalog(self.types, list(data.edge_types), temporal_fields,
                                                          cl["strategies"])
        self.structure_gate = HardConcrete(len(self.templates), init, tau)
        self.template_convs = nn.ModuleList([
            nn.ModuleList([SAGEConv((channels, channels), channels, aggr=aggr, root_weight=False, bias=False)
                           for _ in self.templates]) for _ in range(num_layers)])
        self.gate_threshold = float(cl["gate_thresholds"][0])
        self.last_edge_counts: Dict[int, int] = {}
        self.reset_parameters()

    def reset_parameters(self):
        # V0 ile aynı sıra (Model.reset_parameters); kapılar/VIB/şablon conv'ları kendi başlatmalarını korur.
        self.encoder.reset_parameters()
        self.temporal_encoder.reset_parameters()
        self.gnn.reset_parameters()
        self.head.reset_parameters()

    def hard_concretes(self) -> List[HardConcrete]:
        return [m for m in self.modules() if isinstance(m, HardConcrete)]

    def set_tau(self, tau: float) -> None:
        for m in self.hard_concretes():
            m.set_tau(tau)

    def _gate(self, module: HardConcrete, enabled: bool, ref: Tensor, n: int) -> Tensor:
        return module(self.gate_threshold) if enabled else ref.new_ones(n)

    def forward(self, batch: HeteroData, entity_table: str):
        cl = self.cl
        seed_time = batch[entity_table].seed_time
        initial = self.encoder(batch.tf_dict)
        rel_time = self.temporal_encoder(seed_time, batch.time_dict, batch.batch_dict)
        for nt, rt in rel_time.items():
            initial[nt] = initial[nt] + rt

        ref = seed_time.new_zeros((), dtype=torch.float)
        reg = {k: ref.clone() for k in REG_KEYS}
        x: Dict[str, Tensor] = {}
        for nt, h0 in initial.items():
            column = self._gate(self.column_gates[nt], cl["lambda_w"] > 0, h0, self.channels)
            table = self._gate(self.table_gates[nt], cl["lambda_g"] > 0, h0, 1)
            filtered = h0 * column * table
            reg["l0_w"] = reg["l0_w"] + self.column_gates[nt].l0()
            reg["l0_g"] = reg["l0_g"] + self.table_gates[nt].l0()
            if self.vib is not None:
                mask = batch[nt].available
                z, kl = self.vib[nt](filtered[mask])
                out = torch.zeros_like(filtered)
                out[mask] = z
                x[nt] = out
                reg["kl_vib"] = reg["kl_vib"] + kl
            else:
                x[nt] = filtered

        if self.templates:
            h = self.structure_gate(self.gate_threshold)
            reg["l0_h"] = self.structure_gate.l0()
            active = None if self.training else h.detach().bool().cpu().tolist()
            edges = build_templates(batch, initial, self.templates, knn_k=int(cl["knn_k"]),
                                    sim_threshold=float(cl["sim_threshold"]), recent_k=int(cl["recent_k"]),
                                    active=active)
        else:
            h, edges = None, {}
        self.last_edge_counts = {i: int(e.size(1)) for i, e in edges.items()}

        for layer, (conv, norm_dict) in enumerate(zip(self.gnn.convs, self.gnn.norms)):
            out = conv(x, batch.edge_index_dict)
            for idx, ei in edges.items():
                t = self.templates[idx]
                msg = h[idx] * self.template_convs[layer][idx]((x[t.src], x[t.dst]), ei)
                out[t.dst] = out[t.dst] + msg if t.dst in out else msg
            x = {nt: norm_dict[nt](v) for nt, v in out.items()}
            x = {nt: v.relu() for nt, v in x.items()}

        return self.head(x[entity_table][: seed_time.size(0)]), reg

    def regularization(self, reg: Dict[str, Tensor]) -> Tensor:
        c = self.cl
        return (c["lambda_w"] * reg["l0_w"] + c["lambda_g"] * reg["l0_g"] + c["lambda_h"] * reg["l0_h"]
                + c["beta_vib"] * reg["kl_vib"])

    @torch.no_grad()
    def gate_signature(self, threshold: float) -> bytes:
        return b"".join(m.open_mask(threshold).cpu().numpy().tobytes() for m in self.hard_concretes())

    @torch.no_grad()
    def gate_report(self, threshold: float) -> dict:
        """Eval kuralıyla açık kapılar: tip başına açık kanal oranı, açık tablolar, açık şablonlar."""
        return {
            "threshold": threshold,
            "column_open_frac": {nt: float(g.open_mask(threshold).float().mean()) for nt, g in self.column_gates.items()},
            "table_open": {nt: bool(g.open_mask(threshold)[0]) for nt, g in self.table_gates.items()},
            "templates_open": [t.name() for t, o in zip(self.templates, self.structure_gate.open_mask(threshold).tolist())
                               if o],
            "n_templates": len(self.templates),
        }
