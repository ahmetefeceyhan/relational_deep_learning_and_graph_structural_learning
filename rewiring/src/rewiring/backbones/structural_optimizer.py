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

Ek (2026-12-23, docs/structure_protocol.md): isteğe bağlı atomic route mesajları (`rewiring/atomic_routes.py`).
`cl["atomic"]`: "off" · "plain" (kapısız) · "gated" (rota başına Hard-Concrete kapı, şablon kapılarıyla aynı L0 cezası).

Bellek: `trim_layers` ve `checkpoint_encoder` hesabı değiştirmez, yalnızca belleği düşürür (gerekçe:
`backbones/memory_efficient.py`). Kırpılmamış yol referanstır; eşdeğerlik `tests/test_structure.py`'de.
"""

from __future__ import annotations

from typing import Any, Dict, List

import torch
from torch import Tensor, nn
from torch_frame.data.stats import StatType
from torch_geometric.data import HeteroData
from torch_geometric.nn import MLP, SAGEConv
from torch_geometric.nn.conv.hetero_conv import group

from relbench.modeling.nn import HeteroEncoder, HeteroGraphSAGE, HeteroTemporalEncoder

from rewiring.backbones.memory_efficient import _encode, _local
from rewiring.filtering.gates import HardConcrete, TypeVIB
from rewiring.rewiring.atomic_routes import Route, RouteConv, route_catalog
from rewiring.rewiring.templates import Template, build_templates, template_catalog

REG_KEYS = ("l0_w", "l0_g", "l0_h", "kl_vib")
ATOMIC_MODES = ("off", "plain", "gated")


def _member(index: Tensor, rows: Tensor, size: int) -> Tensor:
    """`torch.isin(index, rows)` ile aynı; milyonlarca şablon kenarında sıralama yerine maske kullanır."""
    m = torch.zeros(size, dtype=torch.bool, device=index.device)
    m[rows] = True
    return m[index]


class StructuralOptimizer(nn.Module):
    def __init__(self, data: HeteroData, col_stats_dict: Dict[str, Dict[str, Dict[StatType, Any]]], *,
                 channels: int, num_layers: int, aggr: str, norm: str, out_channels: int,
                 temporal_fields: Dict[str, List[str]], cl: Dict[str, Any],
                 trim_layers: bool = False, checkpoint_encoder: bool = False):
        super().__init__()
        self.cl = dict(cl)
        self.trim_layers, self.checkpoint_encoder = trim_layers, checkpoint_encoder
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
        # --- Atomic route'lar ---
        mode = cl.get("atomic", "off")
        if mode not in ATOMIC_MODES:
            raise ValueError(f"atomic={mode!r}; geçerli: {ATOMIC_MODES}")
        self.routes: List[Route] = route_catalog(data.edge_types) if mode != "off" else []
        self.route_gate = HardConcrete(len(self.routes), init, tau) if mode == "gated" else None
        self.route_convs = nn.ModuleList([
            nn.ModuleList([RouteConv(channels, aggr) for _ in self.routes]) for _ in range(num_layers)])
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
        initial = _encode(self, batch.tf_dict, self.checkpoint_encoder, seed_time.device)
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

        if self.route_gate is not None:
            rg = self.route_gate(self.gate_threshold)
            reg["l0_h"] = reg["l0_h"] + self.route_gate.l0()
        else:
            rg = ref.new_ones(len(self.routes))
        routes = [i for i in range(len(self.routes)) if self.training or bool(rg[i] > 0)]

        layers = self._layers_trimmed if self.trim_layers else self._layers
        out = layers(x, batch.edge_index_dict, edges, h, routes, rg, entity_table, seed_time.size(0))
        return self.head(out), reg

    def _layers(self, x, base, edges, h, routes, rg, entity: str, num_seeds: int) -> Tensor:
        """Referans yol: her katman bütün satırlar için."""
        for layer, (conv, norm_dict) in enumerate(zip(self.gnn.convs, self.gnn.norms)):
            out = conv(x, base)
            for idx, ei in edges.items():
                t = self.templates[idx]
                msg = h[idx] * self.template_convs[layer][idx]((x[t.src], x[t.dst]), ei)
                out[t.dst] = out[t.dst] + msg if t.dst in out else msg
            for i in routes:
                r = self.routes[i]
                msg = rg[i] * self.route_convs[layer][i](x[r.src], x[r.mid], x[r.dst], base[r.inflow], base[r.outflow])
                out[r.dst] = out[r.dst] + msg if r.dst in out else msg
            x = {nt: norm_dict[nt](v) for nt, v in out.items()}
            x = {nt: v.relu() for nt, v in x.items()}
        return x[entity][:num_seeds]

    def _needed(self, base, edges, routes, entity: str, num_seeds: int, n: Dict[str, int]) -> List[Dict[str, Tensor]]:
        """`need[l][nt]`: l. katmanın çıktısı gereken satırlar (artan sıralı); FK, şablon ve rota kenarları üzerinden."""
        dev = next(iter(base.values())).device
        need: List[Dict[str, Tensor]] = [dict() for _ in self.gnn.convs]
        need[-1] = {entity: torch.arange(num_seeds, device=dev)}
        links = [(et[0], et[2], ei) for et, ei in base.items()]
        links += [(self.templates[i].src, self.templates[i].dst, ei) for i, ei in edges.items()]
        for l in range(len(need) - 1, 0, -1):
            cur = {nt: [rows] for nt, rows in need[l].items()}
            for src, dst, ei in links:
                if dst in need[l]:   # kenarı olmayan tip de boş satırla kalır: conv'unun kök terimi hesaba girer
                    cur.setdefault(src, []).append(ei[0, _member(ei[1], need[l][dst], n[dst])].unique())
            for i in routes:
                r = self.routes[i]
                if r.dst in need[l]:
                    mid = base[r.outflow][0, _member(base[r.outflow][1], need[l][r.dst], n[r.dst])].unique()
                    ei = base[r.inflow]
                    cur.setdefault(r.mid, []).append(mid)
                    cur.setdefault(r.src, []).append(ei[0, _member(ei[1], mid, n[r.mid])].unique())
            need[l - 1] = {nt: torch.unique(torch.cat(v)) for nt, v in cur.items()}
        return need

    def _layers_trimmed(self, x, base, edges, h, routes, rg, entity: str, num_seeds: int) -> Tensor:
        """`_layers` ile aynı çıktı; her katman yalnızca sonraki katmanın okuduğu satırlar için hesaplanır."""
        n = {nt: v.size(0) for nt, v in x.items()}                                  # batch'teki toplam satır
        need = self._needed(base, edges, routes, entity, num_seeds, n)
        pos = {nt: torch.arange(v.size(0), device=v.device) for nt, v in x.items()}  # x satırı → batch satırı

        for layer, (conv, norm_dict) in enumerate(zip(self.gnn.convs, self.gnn.norms)):
            rows = need[layer]
            x_dst = {nt: x[nt][_local(r, pos[nt], n[nt])] for nt, r in rows.items()}

            def restrict(ei, src, dst):
                ei = ei[:, _member(ei[1], rows[dst], n[dst])]
                return torch.stack([_local(ei[0], pos[src], n[src]), _local(ei[1], rows[dst], n[dst])])

            grouped: Dict[str, List[Tensor]] = {}
            for et, c in conv.convs.items():
                src, _, dst = et
                if et in base and dst in rows and src in x:
                    grouped.setdefault(dst, []).append(c((x[src], x_dst[dst]), restrict(base[et], src, dst)))
            out = {nt: group(v, conv.aggr) for nt, v in grouped.items()}
            for idx, ei in edges.items():
                t = self.templates[idx]
                if t.dst in rows:
                    msg = h[idx] * self.template_convs[layer][idx]((x[t.src], x_dst[t.dst]), restrict(ei, t.src, t.dst))
                    out[t.dst] = out[t.dst] + msg if t.dst in out else msg
            for i in routes:
                r = self.routes[i]
                if r.dst not in rows:
                    continue
                eo = base[r.outflow]
                eo = eo[:, _member(eo[1], rows[r.dst], n[r.dst])]
                mid = eo[0].unique()
                ein = base[r.inflow]
                ein = ein[:, _member(ein[1], mid, n[r.mid])]
                msg = rg[i] * self.route_convs[layer][i](
                    x[r.src], x[r.mid][_local(mid, pos[r.mid], n[r.mid])], x_dst[r.dst],
                    torch.stack([_local(ein[0], pos[r.src], n[r.src]), _local(ein[1], mid, n[r.mid])]),
                    torch.stack([_local(eo[0], mid, n[r.mid]), _local(eo[1], rows[r.dst], n[r.dst])]))
                out[r.dst] = out[r.dst] + msg if r.dst in out else msg
            x = {nt: norm_dict[nt](v).relu() for nt, v in out.items()}
            pos = {nt: rows[nt] for nt in x}
        return x[entity]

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
            "routes_open": [r.name() for i, r in enumerate(self.routes)
                            if self.route_gate is None or bool(self.route_gate.open_mask(threshold)[i])],
            "n_routes": len(self.routes),
        }
