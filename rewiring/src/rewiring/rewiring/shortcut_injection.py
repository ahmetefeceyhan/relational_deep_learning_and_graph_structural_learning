"""Task 3.1: Shortcut enjeksiyon mekanizması.

Verilen bir `(k, filtre, m)` üçlüsü için grafa shortcut kenarları ekleyen tek bir
fonksiyon (`inject_shortcuts`). Tüm Faz 3 varyantları (V1-V5) bu fonksiyonun
parametreleriyle üretilir.

k-hop aday üretimi — Cheng & Luo (2026, "What Makes a Desired Graph for
Relational Deep Learning?", arXiv:2606.08491) Eq.7'nin genellemesi:
    E_2hop = {(u_a,u_p) | ∃u_b: (u_a,u_b)∈E_r1 ∧ (u_b,u_p)∈E_r2}
(ilişki tipinden bağımsız, filtresiz — `k=2, filtre=none` TAM OLARAK bu formülü
üretir, bu yüzden rakibin adil temsili olarak kullanılıyor.)

Filtreler:
  - none:          tüm k-hop adayları (yukarıdaki formülün k=2/3 genellemesi)
  - er_topm:       Task 2.2'nin ΔR_tot skoruna göre top-m
  - semantic_topm: kosinüs + eğitim-penceresi korelasyonu (Karar D7) → top-m
  - hybrid_topm:   semantik + ER skorlarının eşit ağırlıklı birleşimi → top-m

Karar D7 (semantik skor, feasibility sürümü — kullanıcıyla netleştirildi, 2026-08-31):
  - Kosinüs: adayların (u,v) HeteroEncoder ile üretilmiş (untrained, tüm node
    type'lar için ortak `channels`-boyutlu, karşılaştırılabilir) "başlangıç
    öznitelik vektörleri" arasındaki kosinüs benzerliği, [0,1]'e ((cos+1)/2)
    normalize edilir.
  - Korelasyon: aday hedef düğüm v'nin TİPİ için, TRAIN penceresindeki her
    sürücü-etiket çiftini o sürücünün k-hop uzağındaki AYNI TİPTEKİ düğümün en
    yüksek |r|'ye sahip sayısal özniteliğiyle eşleştirip Pearson korelasyonu
    hesaplanır (bir kez, tip başına); v'nin kendi z-skorlu değeri bu korelasyonla
    çarpılıp [0,1]'e normalize edilir.
  - `semantic = 0.5·cos_norm + 0.5·corr_norm` (D7: ağırlık ayarı sonraya bırakıldı).
  - `hybrid = 0.5·semantic_norm + 0.5·er_norm` (ΔR_tot da [0,1]'e normalize edilerek).

🚨 SIZINTI KORUMASI: Korelasyon YALNIZCA `task.get_table("train")`'den hesaplanır
— val/test tablolarına hiç dokunulmaz. Bkz. `tests/test_shortcut_injection.py` (sızıntı testi).

"Yol çokluğu + ilişki-tipi kompozisyonu" (kullanıcı notu, 2026-08-31: "ablasyon
olarak en son test ederiz"): her eklenen kenar için METADATA olarak kaydedilir
(kaç farklı ara-düğüm yolu var, hangi ilişki-tipi dizileri) ve `edges` listesinde
döndürülür — GNN'e (model.py) ŞU AN BESLENMİYOR, yalnızca loglanıyor/raporlanıyor
(Karar D1 korunur, resmi model değişmedi). İleride edge-feature olarak denenmek
istenirse (ablasyon) bu metadata doğrudan kullanılabilir.

Taşıma (Hafta 2, 2026-11-23): algoritma legacy ile AYNIDIR (eşdeğerlik: `tests/test_shortcut_injection.py`).
Değişenler yalnızca arayüz: env değişkenleri ve legacy `run_baseline` importu kaldırıldı — `task`, `data`,
`col_stats_dict` parametre olarak gelir; `inject_shortcuts` anchor'dan bağımsız hazırlık
(`prepare_context`) ve anchor'a bağlı skorlama (`score_candidates`) olarak ikiye bölündü; profilleme için
isteğe bağlı `prof` (aşama süresi/bellek, `training/profiling.py`) eklendi. Bilinen verimsizlikler
(ör. korelasyon döngüsünde kenar başına sütun ortalaması) Hafta 2 profili ölçsün diye BİLEREK korunuyor.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np

from rewiring.data.fkeys import valid_fkey_pairs
from rewiring.solvers.effective_resistance import (
    EffectiveResistanceSolver,
    HomogeneousGraph,
    build_homogeneous_graph,
    build_laplacian,
    largest_connected_component,
)

FilterName = Literal["none", "er_topm", "semantic_topm", "hybrid_topm"]
ER_FILTERS = ("er_topm", "hybrid_topm")
SEMANTIC_FILTERS = ("semantic_topm", "hybrid_topm")
PROGRESS_EVERY = 4096  # kenar döngülerinde ilerleme bildirimi aralığı


class _NullProfiler:
    """`prof` verilmezse: aşama/ilerleme çağrıları hiçbir şey yapmaz."""

    @contextmanager
    def stage(self, name: str, **info):
        yield

    def progress(self, done: int, total: int, what: str = "") -> None:
        pass


def _noop_progress(done: int, total: int, what: str = "") -> None:
    pass


@dataclass
class ShortcutEdge:
    u: int  # global düğüm id (build_homogeneous_graph uzayında)
    v: int
    k: int
    n_paths: int  # yol çokluğu — kaç farklı ara-düğüm dizisi bu (u,v)'yi üretti
    relation_paths: list[tuple[str, ...]]  # ilişki-tipi kompozisyonu (her yol için)
    score: Optional[float] = None
    score_breakdown: dict = field(default_factory=dict)


def build_typed_adjacency(db, table_order: list[str], offsets: dict) -> dict[int, list[tuple[int, str]]]:
    """`node_id -> [(komşu_id, ilişki_tipi), ...]`. `build_homogeneous_graph` ile
    AYNI offset şemasını kullanır (aynı global id uzayı) — yalnızca ilişki tipi
    etiketi ekler."""
    adj: dict[int, list[tuple[int, str]]] = {}
    for t in table_order:
        table = db.table_dict[t]
        child_offset = offsets[t]
        for fkey_col, parent_table in table.fkey_col_to_pkey_table.items():
            parent_offset = offsets[parent_table]
            # NULL FK → kenar yok, satır düğüm olarak kalır (RelBench ile aynı; data/fkeys.py).
            child_pos, parent_idx = valid_fkey_pairs(
                table.df[fkey_col], len(db.table_dict[parent_table].df)
            )
            rel_fwd = f"{t}.{fkey_col}->{parent_table}"
            rel_rev = f"{parent_table}<-{t}.{fkey_col}"
            for i, pv in zip(child_pos.tolist(), parent_idx.tolist()):
                child_id = child_offset + i
                parent_id = parent_offset + pv
                adj.setdefault(child_id, []).append((parent_id, rel_fwd))
                adj.setdefault(parent_id, []).append((child_id, rel_rev))
    return adj


def find_k_hop_candidates(
    typed_adj: dict[int, list[tuple[int, str]]],
    anchors: list[int],
    k: int,
    progress=_noop_progress,
) -> dict[tuple[int, int], list[tuple[str, ...]]]:
    """`(u,v) -> [ilişki-tipi dizisi, ...]` — her liste elemanı ayrı bir yol (walk).

    Cheng & Luo Eq.7'nin doğrudan genellemesi: `∃` niceleyicisi kullanılır (var
    olan HERHANGİ bir k-uzunluklu yol yeterli, en kısa yol koşulu yok), düğüm
    tekrarına izin verilir (yalnızca çıktı `v==u` öz-döngüsü hariç tutulur) —
    orijinal formülle bire bir eşleşme için gerekli.
    """
    result: dict[tuple[int, int], list[tuple[str, ...]]] = {}
    n = len(anchors)
    if k == 2:
        for i, u in enumerate(anchors):
            for ub, et1 in typed_adj.get(u, ()):
                for v, et2 in typed_adj.get(ub, ()):
                    if v == u:
                        continue
                    result.setdefault((u, v), []).append((et1, et2))
            progress(i + 1, n, "khop_anchors")
    elif k == 3:
        for i, u in enumerate(anchors):
            for ub, et1 in typed_adj.get(u, ()):
                for uc, et2 in typed_adj.get(ub, ()):
                    if uc == u:
                        continue
                    for v, et3 in typed_adj.get(uc, ()):
                        if v == u:
                            continue
                        result.setdefault((u, v), []).append((et1, et2, et3))
            progress(i + 1, n, "khop_anchors")
    else:
        raise ValueError(f"k={k} desteklenmiyor (yalnızca 2 ve 3)")
    return result


def cheng_luo_2hop_reference(typed_adj: dict[int, list[tuple[int, str]]], all_nodes: list[int]) -> set[tuple[int, int]]:
    """Eq.7'nin DOĞRUDAN (kütüphanesiz, saf) uygulanışı — birim test referansı.
    `find_k_hop_candidates(typed_adj, all_nodes, k=2)` ile aynı KENAR KÜMESİNİ
    üretmesi beklenir (yol sayımı/ilişki-tipi listesi olmadan, yalnızca (u,v) kümesi)."""
    edges: set[tuple[int, int]] = set()
    for u_a in all_nodes:
        for u_b, _ in typed_adj.get(u_a, ()):
            for u_p, _ in typed_adj.get(u_b, ()):
                if u_p != u_a:
                    edges.add((u_a, u_p))
    return edges


def compute_initial_embeddings(
    data,
    col_stats_dict,
    table_order: list[str],
    offsets: dict,
    n: int,
    *,
    batch_rows: int,
    channels: int = 32,
    seed: int = 0,
    progress=_noop_progress,
) -> np.ndarray:
    """HeteroEncoder'ın (UNTRAINED, rastgele başlatılmış) çıktısı — tüm node
    type'lar için ORTAK `channels`-boyutlu, karşılaştırılabilir "başlangıç
    öznitelik vektörleri" (D7, kosinüs bileşeni). Eğitim gerektirmez.

    `data`/`col_stats_dict`: çağıranın zaten materyalize ettiği temiz (shortcut'suz) graf
    (legacy'de `run_baseline` modülünden okunuyordu; ikinci materyalizasyon yapılmaz).

    Bellek: encoder her tabloda `batch_rows` satırlık sabit parçalarla, veri seti boyutundan bağımsız
    olarak koşar (legacy tüm `tf_dict`'i tek çağrıda encode ediyordu; rel-hm `transactions` için tek bir
    ≈23 GB `[N, kolon, channels]` ara tensörü istiyordu). Encoder `eval()`'de satır-bağımsız olduğundan
    çıktı tek çağrıyla aynıdır (`tests/test_shortcut_injection.py`). Dönen dizi float32'dir (encoder'ın
    kendi çıktı tipi; legacy aynı değerleri float64 tamponda tutuyordu — kosinüs float64'e yükseltilerek
    hesaplanır, sonuç bit düzeyinde aynı).
    """
    import gc as _gc

    import torch
    from relbench.modeling.nn import HeteroEncoder

    if int(batch_rows) < 1:
        raise ValueError(f"batch_rows pozitif olmalı: {batch_rows}")
    batch_rows = int(batch_rows)

    torch.manual_seed(seed)
    encoder = HeteroEncoder(
        channels=channels,
        node_to_col_names_dict={nt: data[nt].tf.col_names_dict for nt in data.node_types},
        node_to_col_stats=col_stats_dict,
    )
    encoder.eval()

    emb = np.zeros((n, channels), dtype=np.float32)
    done = 0
    with torch.no_grad():
        for t in table_order:
            tf = data[t].tf
            table_encoder = encoder.encoders[t]
            start, rows = offsets[t], tf.num_rows
            for lo in range(0, rows, batch_rows):
                hi = min(lo + batch_rows, rows)
                emb[start + lo : start + hi] = table_encoder(tf[lo:hi]).numpy()
                done += hi - lo
                progress(done, n, "embed_rows")

    del encoder
    _gc.collect()
    return emb


def compute_type_correlations(
    db,
    task,
    typed_adj: dict[int, list[tuple[int, str]]],
    table_order: list[str],
    offsets: dict,
    k: int,
    anchors: Optional[list[int]] = None,
    progress=_noop_progress,
) -> dict[str, tuple[Optional[str], float]]:
    """Her node type için: (en_iyi_sayısal_sütun, Pearson r). YALNIZCA
    `task.get_table("train")`'den hesaplanır (sızıntı koruması, bkz. modül
    docstring'i ve `tests/test_shortcut_injection.py::test_no_leakage_correlation_uses_train_only`).

    `anchors` verilirse yalnızca anchor'lar (çağıranın bütçesi) kullanılır; aksi halde train'deki
    tüm entity'ler (legacy Faz 6 düzeltmesi: büyük veri setlerinde k=3 patlamasını önler).
    Uygulama (Hafta 2 profilinden sonra vektörleştirildi; sonuç legacy döngüsüyle bit düzeyinde aynı,
    `tests/test_shortcut_injection.py`): k-hop taraması tablo başına yeniden yapılmaz, bir kez yapılır; satır
    başına `df.iloc` yerine sütun dizileri indekslenir.
    """
    train_df = task.get_table("train").df
    # entity_id -> ortalama train etiketi (aynı entity birden çok kez görünebilir)
    driver_label = train_df.groupby(task.entity_col)[task.target_col].mean()

    driver_offset = offsets[task.entity_table]
    if anchors is not None:
        anchor_driver_ids = {a - driver_offset for a in anchors}
        driver_label = driver_label[driver_label.index.isin(anchor_driver_ids)]
    out: dict[str, tuple[Optional[str], float]] = {}

    tables = [t for t in table_order if t != task.entity_table]
    numeric_by_table = {
        t: [c for c in db.table_dict[t].df.columns
            if db.table_dict[t].df[c].dtype.kind in "fi" and c != db.table_dict[t].pkey_col]
        for t in tables
    }
    if any(numeric_by_table.values()):
        candidates = find_k_hop_candidates(
            typed_adj, anchors=[driver_offset + int(d) for d in driver_label.index], k=k, progress=progress
        )
        uv = np.fromiter((x for pair in candidates for x in pair), dtype=np.int64, count=2 * len(candidates))
        cu, cv = uv[0::2], uv[1::2]  # sözlük sırası korunur (legacy'deki ekleme sırası)
        driver_ids = cu - driver_offset
        in_label = np.isin(driver_ids, driver_label.index.to_numpy())

    for ti, t in enumerate(tables):
        numeric_cols = numeric_by_table[t]
        if not numeric_cols:
            out[t] = (None, 0.0)
            progress(ti + 1, len(tables), "type_corr_tables")
            continue

        df = db.table_dict[t].df
        t_offset = offsets[t]
        t_end = t_offset + len(df)
        sel = (cv >= t_offset) & (cv < t_end) & in_label
        local_v = cv[sel] - t_offset
        ys_all = driver_label.reindex(driver_ids[sel]).to_numpy(dtype=float)

        best_col, best_r = None, 0.0
        for c in numeric_cols:
            vals = df[c].to_numpy(dtype=float, na_value=np.nan)[local_v]
            ok = ~np.isnan(vals)
            if int(ok.sum()) < 5:
                continue
            xs, ys = vals[ok], ys_all[ok]
            if xs.std() == 0 or ys.std() == 0:
                continue
            r = float(np.corrcoef(xs, ys)[0, 1])
            if abs(r) > abs(best_r):
                best_col, best_r = c, r
        out[t] = (best_col, best_r)
        progress(ti + 1, len(tables), "type_corr_tables")

    return out


def _minmax_norm(x: np.ndarray) -> np.ndarray:
    lo, hi = x.min(), x.max()
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


@dataclass
class ScoringContext:
    """Anchor'dan bağımsız hazırlık: bir kez kurulur, farklı anchor kümeleriyle tekrar kullanılır."""

    full_graph: HomogeneousGraph
    typed_adj: dict
    global_to_local: Optional[np.ndarray] = None  # ER: global id -> LCC içi id (-1: LCC dışı)
    solver: Optional[EffectiveResistanceSolver] = None
    emb: Optional[np.ndarray] = None


def prepare_context(
    db,
    filter_name: FilterName,
    data=None,
    col_stats_dict=None,
    full_graph: Optional[HomogeneousGraph] = None,
    prof=None,
    embed_batch_rows: Optional[int] = None,
) -> ScoringContext:
    """`embed_batch_rows`: semantik/hybrid filtrelerde zorunlu (config'ten gelir; bkz.
    `compute_initial_embeddings`)."""
    prof = prof or _NullProfiler()
    if full_graph is None:
        with prof.stage("homogeneous_graph"):
            full_graph = build_homogeneous_graph(db)
    with prof.stage("typed_adjacency"):
        typed_adj = build_typed_adjacency(db, full_graph.table_order, full_graph.offsets)
    ctx = ScoringContext(full_graph=full_graph, typed_adj=typed_adj)

    if filter_name in ER_FILTERS:
        with prof.stage("er_lcc"):
            comp_graph, comp_node_ids, _ = largest_connected_component(full_graph)
            ctx.global_to_local = -np.ones(full_graph.n, dtype=np.int64)
            ctx.global_to_local[comp_node_ids] = np.arange(len(comp_node_ids))
        with prof.stage("er_laplacian", n_lcc=int(comp_graph.n)):
            L = build_laplacian(comp_graph)
        with prof.stage("er_factorize", nnz=int(L.nnz)):
            ctx.solver = EffectiveResistanceSolver(L)
        del L
    if filter_name in SEMANTIC_FILTERS:
        if data is None or col_stats_dict is None:
            raise ValueError(f"{filter_name} materyalize edilmiş `data` ve `col_stats_dict` ister")
        if embed_batch_rows is None:
            raise ValueError(f"{filter_name} `embed_batch_rows` ister (config'ten)")
        with prof.stage("embeddings", batch_rows=int(embed_batch_rows)):
            ctx.emb = compute_initial_embeddings(
                data, col_stats_dict, full_graph.table_order, full_graph.offsets, full_graph.n,
                batch_rows=embed_batch_rows, progress=prof.progress,
            )
    return ctx


def score_candidates(
    ctx: ScoringContext,
    db,
    task,
    k: int,
    filter_name: FilterName,
    m: Optional[int],
    anchors: list[int],
    prof=None,
) -> tuple[list[ShortcutEdge], dict]:
    prof = prof or _NullProfiler()
    full_graph = ctx.full_graph

    with prof.stage("khop_candidates"):
        raw = find_k_hop_candidates(ctx.typed_adj, anchors, k, progress=prof.progress)
    with prof.stage("edge_objects", n_candidates=len(raw)):
        edges = [
            ShortcutEdge(u=u, v=v, k=k, n_paths=len(paths), relation_paths=paths)
            for (u, v), paths in raw.items()
        ]

    if filter_name in ER_FILTERS:
        with prof.stage("er_score", n_candidates=len(edges)):
            er_scores = []
            for i, e in enumerate(edges):
                if i % PROGRESS_EVERY == 0:
                    prof.progress(i, len(edges), "er_pairs")
                lu, lv = ctx.global_to_local[e.u], ctx.global_to_local[e.v]
                if lu < 0 or lv < 0:
                    er_scores.append(0.0)  # izole bileşende — skorlanamaz
                    continue
                er_scores.append(ctx.solver.shortcut_score(int(lu), int(lv)))
            er_scores = np.array(er_scores)
            er_norm = _minmax_norm(er_scores)
            for e, s, sn in zip(edges, er_scores, er_norm):
                e.score_breakdown["er_raw"] = float(s)
                e.score_breakdown["er_norm"] = float(sn)

            if filter_name == "er_topm":
                for e, sn in zip(edges, er_norm):
                    e.score = float(sn)
    if filter_name in SEMANTIC_FILTERS:
        emb = ctx.emb
        with prof.stage("type_correlations"):
            type_corr = compute_type_correlations(
                db, task, ctx.typed_adj, full_graph.table_order, full_graph.offsets, k=k, anchors=anchors,
                progress=prof.progress,
            )

        with prof.stage("cosine", n_candidates=len(edges)):
            cos_list = []
            for i, e in enumerate(edges):
                if i % PROGRESS_EVERY == 0:
                    prof.progress(i, len(edges), "cosine_pairs")
                eu, ev = emb[e.u].astype(np.float64), emb[e.v].astype(np.float64)
                cos_list.append(float(np.dot(eu, ev) / (np.linalg.norm(eu) * np.linalg.norm(ev) + 1e-12)))
            cos_raw = np.array(cos_list)
            cos_norm = (cos_raw + 1.0) / 2.0

        with prof.stage("corr_score", n_candidates=len(edges)):
            # vektörleştirildi: sütun ortalaması/std'si (tablo, sütun) başına bir kez (legacy kenar başına
            # tüm sütunu yeniden tarıyordu; rel-hm'de 438 bin aday için ~29 sa). Sonuç bit düzeyinde aynı.
            corr_raw = np.zeros(len(edges))
            v_arr = np.fromiter((e.v for e in edges), dtype=np.int64, count=len(edges))
            v_tables = full_graph.table_of[v_arr] if len(edges) else np.array([], dtype=object)
            uniq = list(dict.fromkeys(v_tables.tolist()))
            for ti, v_table in enumerate(uniq):
                col, r = type_corr.get(v_table, (None, 0.0))
                if col is not None:
                    col_series = db.table_dict[v_table].df[col].astype(float)
                    mu, sigma = col_series.mean(), col_series.std()
                    if sigma != 0:
                        idx = np.nonzero(v_tables == v_table)[0]
                        vals = col_series.to_numpy()[v_arr[idx] - full_graph.offsets[v_table]]
                        ok = ~np.isnan(vals)
                        corr_raw[idx[ok]] = r * ((vals[ok] - mu) / sigma)
                prof.progress(ti + 1, len(uniq), "corr_tables")
            corr_norm = _minmax_norm(np.abs(corr_raw))

        semantic = 0.5 * cos_norm + 0.5 * corr_norm
        for e, cn, crn, sm in zip(edges, cos_norm, corr_norm, semantic):
            e.score_breakdown["cos_norm"] = float(cn)
            e.score_breakdown["corr_norm"] = float(crn)
            e.score_breakdown["semantic"] = float(sm)

        if filter_name == "semantic_topm":
            for e, sm in zip(edges, semantic):
                e.score = float(sm)
        elif filter_name == "hybrid_topm":
            hybrid = 0.5 * semantic + 0.5 * er_norm
            for e, h in zip(edges, hybrid):
                e.score = float(h)

    if filter_name != "none":
        with prof.stage("topm"):
            edges.sort(key=lambda e: -(e.score or 0.0))
            if m is not None:
                edges = edges[:m]

    log = {
        "k": k,
        "filter": filter_name,
        "m": m,
        "n_anchors": len(anchors),
        "n_candidates_before_filter": len(raw),
        "n_edges_added": len(edges),
    }
    return edges, log


def inject_shortcuts(
    db,
    task,
    k: int,
    filter_name: FilterName,
    m: Optional[int] = None,
    anchors: Optional[list[int]] = None,
    data=None,
    col_stats_dict=None,
    prof=None,
    embed_batch_rows: Optional[int] = None,
) -> tuple[list[ShortcutEdge], dict]:
    """Ana enjeksiyon fonksiyonu. `anchors=None` ise TÜM graf düğümleri anchor
    (Cheng & Luo Eq.7 ile tam eşleşme testi için); pratik deneyde `anchors`
    normalde entity tablosunun düğümleri olur (D4: şema-seviyesi değil,
    ilgili varlık etrafında örnek-seviyesi tarama).

    `data`/`col_stats_dict` yalnızca semantic/hybrid filtrelerde gerekir.
    Döner: `(edges, log)` — `log` içinde eklenen kenar sayısı ve filtre bilgisi.
    """
    ctx = prepare_context(db, filter_name, data=data, col_stats_dict=col_stats_dict, prof=prof,
                          embed_batch_rows=embed_batch_rows)
    if anchors is None:
        anchors = list(range(ctx.full_graph.n))
    return score_candidates(ctx, db, task, k, filter_name, m, anchors, prof=prof)
