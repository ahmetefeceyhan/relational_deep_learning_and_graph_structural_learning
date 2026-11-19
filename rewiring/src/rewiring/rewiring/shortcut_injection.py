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
— val/test tablolarına hiç dokunulmaz. Bkz. `tests/test_injection.py::test_no_leakage`.

"Yol çokluğu + ilişki-tipi kompozisyonu" (kullanıcı notu, 2026-08-31: "ablasyon
olarak en son test ederiz"): her eklenen kenar için METADATA olarak kaydedilir
(kaç farklı ara-düğüm yolu var, hangi ilişki-tipi dizileri) ve `edges` listesinde
döndürülür — GNN'e (model.py) ŞU AN BESLENMİYOR, yalnızca loglanıyor/raporlanıyor
(Karar D1 korunur, resmi model değişmedi). İleride edge-feature olarak denenmek
istenirse (ablasyon) bu metadata doğrudan kullanılabilir.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

import numpy as np

from rewiring.data.fkeys import valid_fkey_pairs
from rewiring.solvers.effective_resistance import (
    DATASET_SPEC,
    EffectiveResistanceSolver,
    build_homogeneous_graph,
    build_laplacian,
    largest_connected_component,
)
from relbench import load_dataset

FilterName = Literal["none", "er_topm", "semantic_topm", "hybrid_topm"]

# RDL_DATASET/RDL_TASK ile parametrize (Faz 6, 2026-09-02) -- set edilmezse
# rel-f1/driver-top3'e düşer (geriye dönük uyumlu).
TASK_NAME = os.environ.get("RDL_TASK", "driver-top3")
_text_dim_env = os.environ.get("RDL_TEXT_DIM")
TEXT_DIM = int(_text_dim_env) if _text_dim_env else None

REPO_ROOT = Path(__file__).resolve().parent.parent
_cache_suffix = f"_txt{TEXT_DIM}" if TEXT_DIM else ""
CACHE_DIR = REPO_ROOT / ".cache" / "relbench_examples" / f"{os.environ.get('RDL_DATASET', 'rel-f1')}{_cache_suffix}" / "materialized"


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
) -> dict[tuple[int, int], list[tuple[str, ...]]]:
    """`(u,v) -> [ilişki-tipi dizisi, ...]` — her liste elemanı ayrı bir yol (walk).

    Cheng & Luo Eq.7'nin doğrudan genellemesi: `∃` niceleyicisi kullanılır (var
    olan HERHANGİ bir k-uzunluklu yol yeterli, en kısa yol koşulu yok), düğüm
    tekrarına izin verilir (yalnızca çıktı `v==u` öz-döngüsü hariç tutulur) —
    orijinal formülle bire bir eşleşme için gerekli.
    """
    result: dict[tuple[int, int], list[tuple[str, ...]]] = {}
    if k == 2:
        for u in anchors:
            for ub, et1 in typed_adj.get(u, ()):
                for v, et2 in typed_adj.get(ub, ()):
                    if v == u:
                        continue
                    result.setdefault((u, v), []).append((et1, et2))
    elif k == 3:
        for u in anchors:
            for ub, et1 in typed_adj.get(u, ()):
                for uc, et2 in typed_adj.get(ub, ()):
                    if uc == u:
                        continue
                    for v, et3 in typed_adj.get(uc, ()):
                        if v == u:
                            continue
                        result.setdefault((u, v), []).append((et1, et2, et3))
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


def _check_ram_or_raise(stage: str) -> None:
    """`run_baseline.check_ram_or_raise` ile aynı sözleşme, döngüsel import'tan
    kaçınmak için burada YEREL bir kopya (Faz 6, 2026-09-03): `warm_score_cache.py`
    üzerinden çağrılan `compute_initial_embeddings` -- kendi AYRI
    `make_pkey_fkey_graph` çağrısı (`rb.data`'dan BAĞIMSIZ, TAM İKİNCİ bir
    materyalizasyon) -- RAM'i 0.01-0.6 GB bandına düşürüp guard'ın hiç
    yakalayamadığı sıçramalara neden oluyordu (`warm_score_cache.py`'de hiç
    RAM kontrolü yoktu)."""
    import os as _os

    import psutil

    min_gb_env = _os.environ.get("RDL_MIN_FREE_RAM_GB")
    if not min_gb_env:
        return
    min_gb = float(min_gb_env)
    # Faz 6 (2026-09-03): run_baseline.check_ram_or_raise ile aynı düzeltme --
    # sabit pagefile sonrasi fiziksel+swap toplamına bakıyoruz.
    avail_gb = (psutil.virtual_memory().available + psutil.swap_memory().free) / 1e9
    if avail_gb < min_gb:
        raise MemoryError(
            f"[ram-guard] {stage}: boş RAM+swap {avail_gb:.2f} GB < {min_gb} GB -- "
            "güvenli devam edilemiyor, süreç kendini durduruyor (OS donmasın diye)."
        )


def compute_initial_embeddings(db, table_order: list[str], offsets: dict, n: int, channels: int = 32, seed: int = 0) -> np.ndarray:
    """HeteroEncoder'ın (UNTRAİNED, rastgele başlatılmış) çıktısı — tüm node
    type'lar için ORTAK `channels`-boyutlu, karşılaştırılabilir "başlangıç
    öznitelik vektörleri" (D7, kosinüs bileşeni). Eğitim gerektirmez.

    Faz 6 (2026-09-03) düzeltmesi: bu fonksiyon eskiden `rb.data`'dan
    TAMAMEN BAĞIMSIZ, İKİNCİ bir `make_pkey_fkey_graph` çağrısı yapıyordu --
    grafın TÜM tensor temsilini bellekte bir kez daha materyalize ediyordu.
    Bu, RAM guard'ının (yalnızca işlemler ARASINDA kontrol edebilir, bir
    işlemin KENDİ İÇİNDEKİ geçici zirveyi yakalayamaz) atlattığı büyük bir
    RAM tüketicisiydi. Artık `run_baseline.rb.data`/`rb.col_stats_dict`
    (zaten materyalize edilmiş, temiz/shortcut'suz graf -- `warm_score_
    cache.py` bunu hiç ezmiyor) YENİDEN KULLANILIYOR, ikinci materyalizasyon
    tamamen ORTADAN KALKTI.
    """
    import gc as _gc

    import torch
    from relbench.modeling.nn import HeteroEncoder

    import run_baseline as rb

    _check_ram_or_raise("compute_initial_embeddings baslamadan once")
    data, col_stats_dict = rb.data, rb.col_stats_dict

    torch.manual_seed(seed)
    encoder = HeteroEncoder(
        channels=channels,
        node_to_col_names_dict={nt: data[nt].tf.col_names_dict for nt in data.node_types},
        node_to_col_stats=col_stats_dict,
    )
    encoder.eval()
    with torch.no_grad():
        x_dict = encoder(data.tf_dict)
    _check_ram_or_raise("compute_initial_embeddings: encoder calistirildiktan sonra")

    emb = np.zeros((n, channels), dtype=np.float64)
    for t in table_order:
        start = offsets[t]
        vec = x_dict[t].numpy()
        emb[start : start + len(vec)] = vec

    del encoder, x_dict
    _gc.collect()
    return emb


def compute_type_correlations(
    db,
    typed_adj: dict[int, list[tuple[int, str]]],
    table_order: list[str],
    offsets: dict,
    k: int,
    train_only: bool = True,
    anchors: Optional[list[int]] = None,
) -> dict[str, tuple[Optional[str], float]]:
    """Her node type için: (en_iyi_sayısal_sütun, Pearson r). YALNIZCA
    `task.get_table("train")`'den hesaplanır (sızıntı koruması, bkz. modül
    docstring'i ve `tests/test_injection.py::test_no_leakage`).

    Faz 6 (2026-09-03) düzeltmesi: bu fonksiyon eskiden `find_k_hop_candidates`'ı
    train tablosundaki TÜM sürücülerle (`driver_label.index`, `anchors`
    parametresinden BAĞIMSIZ) çağırıyordu -- büyük veri setlerinde (ör.
    rel-trial: yüz binlerce sürücü) bu, `inject_shortcuts`'ın kendi anchor
    bütçesini (MAX_ANCHORS) tamamen atlayıp k=3 için kombinatorik patlamaya
    ve gerçek bir `MemoryError`'a yol açıyordu. Artık çağıranın ZATEN
    sınırlandırdığı `anchors` listesi buraya da aktarılıp kesişim alınıyor.
    """
    ds = load_dataset(DATASET_SPEC)
    task = ds.load_task(TASK_NAME)
    train_df = task.get_table("train").df if train_only else task.get_table("train").df
    # entity_id -> ortalama train etiketi (aynı entity birden çok kez görünebilir)
    driver_label = train_df.groupby(task.entity_col)[task.target_col].mean()

    driver_offset = offsets[task.entity_table]
    if anchors is not None:
        anchor_driver_ids = {a - driver_offset for a in anchors}
        driver_label = driver_label[driver_label.index.isin(anchor_driver_ids)]
    out: dict[str, tuple[Optional[str], float]] = {}

    for t in table_order:
        if t == task.entity_table:
            continue
        numeric_cols = [
            c
            for c in db.table_dict[t].df.columns
            if db.table_dict[t].df[c].dtype.kind in "fi" and c != db.table_dict[t].pkey_col
        ]
        if not numeric_cols:
            out[t] = (None, 0.0)
            continue

        candidates = find_k_hop_candidates(
            typed_adj, anchors=[driver_offset + int(d) for d in driver_label.index], k=k
        )
        t_offset = offsets[t]
        t_end = t_offset + len(db.table_dict[t].df)

        pairs_by_col: dict[str, list[tuple[float, float]]] = {c: [] for c in numeric_cols}
        for (u, v), _paths in candidates.items():
            if not (t_offset <= v < t_end):
                continue
            driver_id = u - driver_offset
            if driver_id not in driver_label.index:
                continue
            y = float(driver_label.loc[driver_id])
            local_v = v - t_offset
            row = db.table_dict[t].df.iloc[local_v]
            for c in numeric_cols:
                val = row[c]
                if val is not None and val == val:  # NaN kontrolü
                    pairs_by_col[c].append((float(val), y))

        best_col, best_r = None, 0.0
        for c, pairs in pairs_by_col.items():
            if len(pairs) < 5:
                continue
            xs = np.array([p[0] for p in pairs])
            ys = np.array([p[1] for p in pairs])
            if xs.std() == 0 or ys.std() == 0:
                continue
            r = float(np.corrcoef(xs, ys)[0, 1])
            if abs(r) > abs(best_r):
                best_col, best_r = c, r
        out[t] = (best_col, best_r)

    return out


def _minmax_norm(x: np.ndarray) -> np.ndarray:
    lo, hi = x.min(), x.max()
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def inject_shortcuts(
    db,
    k: int,
    filter_name: FilterName,
    m: Optional[int] = None,
    anchors: Optional[list[int]] = None,
    seed: int = 0,
) -> tuple[list[ShortcutEdge], dict]:
    """Ana enjeksiyon fonksiyonu. `anchors=None` ise TÜM graf düğümleri anchor
    (Cheng & Luo Eq.7 ile tam eşleşme testi için); pratik deneyde `anchors`
    normalde `drivers` tablosunun düğümleri olur (D4: şema-seviyesi değil,
    ilgili varlık etrafında örnek-seviyesi tarama).

    Döner: `(edges, log)` — `log` içinde eklenen kenar sayısı ve filtre bilgisi.
    """
    full_graph = build_homogeneous_graph(db)
    typed_adj = build_typed_adjacency(db, full_graph.table_order, full_graph.offsets)

    if anchors is None:
        anchors = list(range(full_graph.n))

    raw = find_k_hop_candidates(typed_adj, anchors, k)
    edges = [
        ShortcutEdge(u=u, v=v, k=k, n_paths=len(paths), relation_paths=paths)
        for (u, v), paths in raw.items()
    ]

    if filter_name == "none":
        pass
    elif filter_name in ("er_topm", "hybrid_topm"):
        comp_graph, comp_node_ids, _ = largest_connected_component(full_graph)
        global_to_local = -np.ones(full_graph.n, dtype=np.int64)
        global_to_local[comp_node_ids] = np.arange(len(comp_node_ids))
        L = build_laplacian(comp_graph)
        solver = EffectiveResistanceSolver(L)

        er_scores = []
        for e in edges:
            lu, lv = global_to_local[e.u], global_to_local[e.v]
            if lu < 0 or lv < 0:
                er_scores.append(0.0)  # izole bileşende — skorlanamaz
                continue
            er_scores.append(solver.shortcut_score(int(lu), int(lv)))
        er_scores = np.array(er_scores)
        er_norm = _minmax_norm(er_scores)
        for e, s, sn in zip(edges, er_scores, er_norm):
            e.score_breakdown["er_raw"] = float(s)
            e.score_breakdown["er_norm"] = float(sn)

        if filter_name == "er_topm":
            for e, sn in zip(edges, er_norm):
                e.score = float(sn)
    if filter_name in ("semantic_topm", "hybrid_topm"):
        emb = compute_initial_embeddings(db, full_graph.table_order, full_graph.offsets, full_graph.n)
        type_corr = compute_type_correlations(
            db, typed_adj, full_graph.table_order, full_graph.offsets, k=k, anchors=anchors
        )

        cos_raw = np.array(
            [
                float(np.dot(emb[e.u], emb[e.v]) / (np.linalg.norm(emb[e.u]) * np.linalg.norm(emb[e.v]) + 1e-12))
                for e in edges
            ]
        )
        cos_norm = (cos_raw + 1.0) / 2.0

        corr_raw = np.zeros(len(edges))
        for i, e in enumerate(edges):
            v_table = full_graph.table_of[e.v]
            col, r = type_corr.get(v_table, (None, 0.0))
            if col is None:
                continue
            local_v = e.v - full_graph.offsets[v_table]
            val = db.table_dict[v_table].df.iloc[local_v][col]
            col_series = db.table_dict[v_table].df[col].astype(float)
            mu, sigma = col_series.mean(), col_series.std()
            if sigma == 0 or val != val:
                continue
            z = (float(val) - mu) / sigma
            corr_raw[i] = r * z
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
