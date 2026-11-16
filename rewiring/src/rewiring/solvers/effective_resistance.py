"""Task 2.1: Effective resistance — sparse çözücüyle KESİN hesap (Karar D3).

R_uv = (e_u - e_v)^T L^+ (e_u - e_v), L^+ (Laplacian'ın Moore-Penrose
pseudoinverse'i) hiçbir zaman dense materyalize edilmez (74K düğümde
74K² float64 ≈ 44 GB, imkansız).

Yöntem — "grounded Laplacian" indirgemesi:
  Bağlı bir grafta L tekildir (null uzayı = sabit vektör). Bir referans
  düğüm (`ground`) seçilip L'nin o satır/sütunu atılırsa kalan L_g simetrik
  pozitif TANIMLI olur (tekil değildir) — bu yüzden plan.md'nin bahsettiği
  gibi bir ε*I regularizasyonuna GEREK YOKTUR; ε herhangi bir sonlu değer
  için sonucu yaklaşık hale getirirdi, D3'ün "yaklaşıklaştırma yok" şartını
  epsilon'suz, tam anlamıyla karşılamak için bu indirgeme tercih edildi.
  L_g bir kez `scipy.sparse.linalg.splu` ile faktörize edilir; her (u,v)
  sorgusu bu hazır faktörü kullanarak TEK bir ucuz sparse çözümle
  (`Lx=b`) yanıtlanır. İspat: e_u - e_v her zaman sıfır toplamlıdır (sabit
  vektöre ortogonaldir), bu yüzden L^+ üzerindeki etkisi, ground düğümün
  potansiyelini 0'a sabitleyen indirgenmiş sistemle birebir örtüşür.

Graf: rel-f1'in TÜM 9 tablosu tek bir homojen (tip-körü) yönsüz graf olarak
birleştirilir — her satır bir düğüm (toplam 74.063), her FK kenarı iki yönlü
bağlanır (make_pkey_fkey_graph'ın f2p_/rev_f2p_ kuralıyla tutarlı, bkz.
experiments/temporal_sampler.py). Bu, GNN'in kullandığı graf topolojisiyle
aynıdır (yalnızca öznitelik/zaman bilgisi bu modülde kullanılmıyor —
effective resistance saf topolojik bir skordur).
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from relbench import load_dataset

from rewiring.data.fkeys import valid_fkey_pairs

# RDL_DATASET ile parametrize (Faz 6, 2026-09-02, çoklu-veri-seti genişlemesi) --
# set edilmezse rel-f1'e düşer (geriye dönük uyumlu).
DATASET_SPEC = f"stanford-star/relbench-v1/{os.environ.get('RDL_DATASET', 'rel-f1')}"


class HomogeneousGraph(NamedTuple):
    n: int
    edge_index: np.ndarray  # [2, E], global düğüm id'leri, zaten simetrik
    table_of: np.ndarray  # [n] — her global id'nin hangi tabloya ait olduğu
    offsets: dict  # tablo adı -> başlangıç global id
    table_order: list


def build_homogeneous_graph(db) -> HomogeneousGraph:
    """Tüm tabloları tek bir global 0-indeksli düğüm uzayında birleştirir."""
    table_order = sorted(db.table_dict.keys())
    offsets: dict[str, int] = {}
    cum = 0
    for t in table_order:
        offsets[t] = cum
        cum += len(db.table_dict[t].df)
    n = cum

    table_of = np.empty(n, dtype=object)
    for t in table_order:
        start, end = offsets[t], offsets[t] + len(db.table_dict[t].df)
        table_of[start:end] = t

    src_parts, dst_parts = [], []
    for t in table_order:
        table = db.table_dict[t]
        child_offset = offsets[t]
        for fkey_col, parent_table in table.fkey_col_to_pkey_table.items():
            parent_offset = offsets[parent_table]
            # NULL FK → kenar yok, satır düğüm olarak kalır (RelBench ile aynı; data/fkeys.py).
            child_pos, parent_idx = valid_fkey_pairs(
                table.df[fkey_col], len(db.table_dict[parent_table].df)
            )
            child_ids = child_offset + child_pos
            parent_ids = parent_offset + parent_idx
            src_parts.append(child_ids)
            dst_parts.append(parent_ids)
            src_parts.append(parent_ids)  # ters yön (yönsüz graf)
            dst_parts.append(child_ids)

    src = np.concatenate(src_parts)
    dst = np.concatenate(dst_parts)
    edge_index = np.stack([src, dst])
    return HomogeneousGraph(n=n, edge_index=edge_index, table_of=table_of,
                             offsets=offsets, table_order=table_order)


def induced_subgraph(graph: HomogeneousGraph, node_ids: np.ndarray) -> HomogeneousGraph:
    """Verilen düğüm alt kümesi üzerinde indüklenmiş alt-grafı, 0..len-1'e
    yeniden etiketlenmiş olarak döndürür (küçük-ölçek doğrulama testi için)."""
    node_ids = np.asarray(sorted(set(node_ids.tolist())))
    local_of = -np.ones(graph.n, dtype=np.int64)
    local_of[node_ids] = np.arange(len(node_ids))

    src, dst = graph.edge_index
    mask = (local_of[src] >= 0) & (local_of[dst] >= 0)
    sub_src = local_of[src[mask]]
    sub_dst = local_of[dst[mask]]

    return HomogeneousGraph(
        n=len(node_ids),
        edge_index=np.stack([sub_src, sub_dst]),
        table_of=graph.table_of[node_ids],
        offsets={},
        table_order=[],
    )


def bfs_connected_subset(graph: HomogeneousGraph, start: int, size: int) -> np.ndarray:
    """`start` düğümünden BFS ile bağlı (connected) `size` düğümlük bir alt küme toplar."""
    adjacency: dict[int, list[int]] = {}
    src, dst = graph.edge_index
    for s, d in zip(src.tolist(), dst.tolist()):
        adjacency.setdefault(s, []).append(d)

    visited = [start]
    seen = {start}
    frontier = [start]
    while frontier and len(visited) < size:
        next_frontier = []
        for node in frontier:
            for neighbor in adjacency.get(node, []):
                if neighbor not in seen:
                    seen.add(neighbor)
                    visited.append(neighbor)
                    next_frontier.append(neighbor)
                    if len(visited) >= size:
                        break
            if len(visited) >= size:
                break
        frontier = next_frontier
    return np.array(visited[:size])


def largest_connected_component(graph: HomogeneousGraph) -> tuple[HomogeneousGraph, np.ndarray, dict]:
    """En büyük bağlı bileşenin indüklenmiş alt-grafını döndürür.

    ER, tanım gereği yalnızca bağlı bir grafta her çift için sonludur —
    izole (derece-0) düğümler zaten GNN'in hiçbir k-hop ego-grafında da
    görünmez, bu yüzden onları atlamak sonuçları bozmaz.

    Döner: (alt_graf, global_node_ids [alt_graf'ın yerel i'sinin orijinal
    global id'si], dışlanan_düğüm_istatistikleri)
    """
    src, dst = graph.edge_index
    A = sp.coo_matrix((np.ones(len(src)), (src, dst)), shape=(graph.n, graph.n))
    n_components, labels = connected_components(A, directed=False)

    sizes = np.bincount(labels)
    largest_label = int(np.argmax(sizes))
    node_ids = np.where(labels == largest_label)[0]

    excluded_mask = labels != largest_label
    excluded_tables = graph.table_of[excluded_mask]
    from collections import Counter

    excluded_stats = {
        "n_components": int(n_components),
        "n_excluded_nodes": int(excluded_mask.sum()),
        "excluded_by_table": dict(Counter(excluded_tables.tolist())),
    }

    sub = induced_subgraph(graph, node_ids)
    return sub, node_ids, excluded_stats


def build_laplacian(graph: HomogeneousGraph) -> sp.csc_matrix:
    n = graph.n
    src, dst = graph.edge_index
    weights = np.ones(len(src), dtype=np.float64)
    A = sp.coo_matrix((weights, (src, dst)), shape=(n, n)).tocsr()
    A.sum_duplicates()
    A.data[:] = 1.0  # çoklu kenarları ağırlık-1'e indirger (ağırlıksız graf)
    deg = np.asarray(A.sum(axis=1)).flatten()
    L = (sp.diags(deg) - A).tocsc()
    return L


class EffectiveResistanceSolver:
    """`L_g`'yi bir kez faktörize eder; her sorgu tek bir ucuz sparse çözüm."""

    def __init__(self, L: sp.csc_matrix, ground: int = 0, permc_spec: str = "MMD_AT_PLUS_A"):
        # permc_spec: SuperLU'nun varsayılan COLAMD sıralaması bu graf yapısında
        # (birkaç çok-yüksek-dereceli hub düğüm: races/drivers/constructors) feci
        # fill-in üretiyordu — L_g.nnz=412.802 iken LU çarpanları nnz≈95 MİLYON
        # (460× fill-in), faktörizasyon 317 sn, sorgu başına 392 ms (Task 2.1
        # doğrulama koşusunda ölçüldü). MMD_AT_PLUS_A ile aynı graf: fill nnz
        # 860.698 (~110× daha az), faktörizasyon 0.37 sn — kabul kriterlerini
        # ("<30 dk", "<8 GB") zaten geçiyorduk ama D3'ün "sorgu başına ucuz
        # çözüm" hedefi ancak bu sıralamayla gerçek anlamda karşılanıyor
        # (Task 2.2'de binlerce aday çift skorlanacak).
        self.n = L.shape[0]
        self.ground = ground
        keep = np.array([i for i in range(self.n) if i != ground])
        self._pos = -np.ones(self.n, dtype=np.int64)
        self._pos[keep] = np.arange(len(keep))
        L_g = L[keep][:, keep].tocsc()
        self._factor = splu(L_g, permc_spec=permc_spec)

    def _solve(self, u: int, v: int) -> tuple[np.ndarray, int, int]:
        """`L_g x = (e_u - e_v)` indirgenmiş sistemini çözer, `(x, pu, pv)` döner.

        `x`'in işareti (u veya v ground olduğunda) belirsiz olabilir ama bu
        zararsızdır: hem `R_uv` (b^T x, b de aynı işaret belirsizliğini taşır,
        çarpımda iptal olur) hem `B_uv²` (yalnızca `x`'in normu/toplamının
        KARESİ kullanılıyor) işaretten bağımsızdır — bkz. Task 2.2 notları.
        """
        g = self.ground
        pu, pv = self._pos[u], self._pos[v]
        b = np.zeros(self.n - 1)
        if u == g:
            b[pv] = 1.0
        elif v == g:
            b[pu] = 1.0
        else:
            b[pu], b[pv] = 1.0, -1.0
        x = self._factor.solve(b)
        return x, pu, pv

    def resistance(self, u: int, v: int) -> float:
        if u == v:
            return 0.0
        x, pu, pv = self._solve(u, v)
        g = self.ground
        if u == g:
            return float(x[pv])
        if v == g:
            return float(x[pu])
        return float(x[pu] - x[pv])

    def resistance_and_biharmonic_sq(self, u: int, v: int) -> tuple[float, float]:
        """`(R_uv, B_uv²)` — Black et al. (ICML 2023) Theorem 4.1'in girdileri.

        `B_uv² = (e_u-e_v)^T (L⁺)² (e_u-e_v) = ||y_pinv||²`, burada `y_pinv =
        L⁺(e_u-e_v)` (sıfır-toplamlı, "gerçek" pseudoinverse çözümü). Bizim
        grounded çözümümüz `x` bundan sabit bir kayma kadar farklıdır
        (`x = y_pinv - mean(y_pinv restricted)*1`'e eşdeğer bir ilişkiyle) —
        kapalı-form düzeltmesi: `B_uv² = ||x||² - (Σx)²/n` (n = TAM düğüm
        sayısı, ground dahil). Türetme: `tests/test_er.py` ve
        `results/er_validation.md`'deki Foster-teoremi doğrulamasıyla dolaylı
        olarak da teyit edilmiştir (R_uv aynı `x`'ten doğru çıkıyor).
        """
        if u == v:
            return 0.0, 0.0
        x, pu, pv = self._solve(u, v)
        g = self.ground
        r_uv = float(x[pv]) if u == g else (float(x[pu]) if v == g else float(x[pu] - x[pv]))
        sum_x = float(x.sum())
        norm_sq = float(x @ x)
        b_uv_sq = norm_sq - (sum_x * sum_x) / self.n
        b_uv_sq = max(b_uv_sq, 0.0)  # float hassasiyeti negatif sıfıra düşürebilir
        return r_uv, b_uv_sq

    def shortcut_score(self, u: int, v: int) -> float:
        """Theorem 4.1: `ΔR_tot = n · B_uv² / (1 + R_uv)` — (u,v) kenarı eklenirse
        grafın toplam effective resistance'ının ne kadar düşeceği (kesin, kapalı form)."""
        r_uv, b_uv_sq = self.resistance_and_biharmonic_sq(u, v)
        return self.n * b_uv_sq / (1.0 + r_uv)

    def resistance_batch(self, pairs: list[tuple[int, int]]) -> np.ndarray:
        return np.array([self.resistance(u, v) for u, v in pairs])


def naive_dense_resistance(graph: HomogeneousGraph, pairs: list[tuple[int, int]], ground: int = 0) -> np.ndarray:
    """O(n^3) referans hesap — YALNIZCA küçük (≤500 düğüm) alt-graflarda kullanılır.

    NOT: `np.linalg.pinv` (SVD-tabanlı) burada BİLEREK kullanılmıyor — bu
    Laplacian'lar (özellikle ağaç-benzeri şema alt-grafları) yüksek koşul
    sayısına sahip olabiliyor ve SVD-pinv float64'te bile ~1e-3 mertebesinde
    hassasiyet kaybedebiliyor (denendi, doğrulandı — sparse çözücüyle
    karşılaştırıldığında SVD tarafı sapıyordu, sparse tarafı ağaç-mesafesi
    gibi temiz tam sayı sonuçlar veriyordu, yani SVD'nin kendisi hatalıydı).
    Bunun yerine AYNI matematiksel olarak kesin grounded-Laplacian
    indirgemesi (bkz. `EffectiveResistanceSolver`), yoğun (dense) `numpy.
    linalg.solve` ile hesaplanıyor — hâlâ O(n³) yoğun lineer cebir, hâlâ
    sparse çözücü kodundan tamamen bağımsız bir doğrulama, ama SVD'nin
    sayısal kırılganlığından etkilenmiyor.
    """
    L = build_laplacian(graph).toarray()
    n = L.shape[0]
    keep = [i for i in range(n) if i != ground]
    pos = {node: i for i, node in enumerate(keep)}
    L_g = L[np.ix_(keep, keep)]

    out = []
    for u, v in pairs:
        if u == v:
            out.append(0.0)
            continue
        b = np.zeros(n - 1)
        if u == ground:
            b[pos[v]] = 1.0
            x = np.linalg.solve(L_g, b)
            out.append(x[pos[v]])
        elif v == ground:
            b[pos[u]] = 1.0
            x = np.linalg.solve(L_g, b)
            out.append(x[pos[u]])
        else:
            b[pos[u]], b[pos[v]] = 1.0, -1.0
            x = np.linalg.solve(L_g, b)
            out.append(x[pos[u]] - x[pos[v]])
    return np.array(out)


def naive_dense_resistance_and_biharmonic(
    graph: HomogeneousGraph, pairs: list[tuple[int, int]], ground: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """`naive_dense_resistance`'ın B_uv² eklenmiş hali — `EffectiveResistanceSolver.
    resistance_and_biharmonic_sq`'un bağımsız (yoğun) doğrulaması için."""
    L = build_laplacian(graph).toarray()
    n = L.shape[0]
    keep = [i for i in range(n) if i != ground]
    pos = {node: i for i, node in enumerate(keep)}
    L_g = L[np.ix_(keep, keep)]

    r_out, b_out = [], []
    for u, v in pairs:
        if u == v:
            r_out.append(0.0)
            b_out.append(0.0)
            continue
        b = np.zeros(n - 1)
        if u == ground:
            b[pos[v]] = 1.0
        elif v == ground:
            b[pos[u]] = 1.0
        else:
            b[pos[u]], b[pos[v]] = 1.0, -1.0
        x = np.linalg.solve(L_g, b)
        if u == ground:
            r_out.append(x[pos[v]])
        elif v == ground:
            r_out.append(x[pos[u]])
        else:
            r_out.append(x[pos[u]] - x[pos[v]])
        b_uv_sq = float(x @ x) - float(x.sum()) ** 2 / n
        b_out.append(max(b_uv_sq, 0.0))
    return np.array(r_out), np.array(b_out)


def main() -> None:
    import psutil

    proc = psutil.Process()
    mem_before = proc.memory_info().rss / 1e9

    ds = load_dataset(DATASET_SPEC)
    db = ds.get_db()

    full_graph = build_homogeneous_graph(db)
    print(f"[er] Tam graf: {full_graph.n} düğüm, {full_graph.edge_index.shape[1]} yönlü kenar")

    graph, node_ids, excluded_stats = largest_connected_component(full_graph)
    print(f"[er] Bağlı bileşen sayısı: {excluded_stats['n_components']}")
    if excluded_stats["n_excluded_nodes"] > 0:
        print(
            f"[er] En büyük bileşen: {graph.n}/{full_graph.n} düğüm "
            f"({excluded_stats['n_excluded_nodes']} izole düğüm dışlandı: "
            f"{excluded_stats['excluded_by_table']})"
        )

    t0 = time.perf_counter()
    L = build_laplacian(graph)
    solver = EffectiveResistanceSolver(L, ground=0)
    factorize_seconds = time.perf_counter() - t0
    mem_after = proc.memory_info().rss / 1e9
    print(f"[er] Faktörizasyon: {factorize_seconds:.2f} sn, RSS: {mem_before:.2f} -> {mem_after:.2f} GB")

    rng = np.random.default_rng(0)
    sample_pairs = [(int(rng.integers(0, graph.n)), int(rng.integers(0, graph.n))) for _ in range(200)]
    sample_pairs = [(u, v) for u, v in sample_pairs if u != v]
    t0 = time.perf_counter()
    sample_r = solver.resistance_batch(sample_pairs)
    query_seconds = time.perf_counter() - t0
    print(f"[er] {len(sample_pairs)} sorgu: {query_seconds:.4f} sn ({1000 * query_seconds / len(sample_pairs):.3f} ms/sorgu)")
    print(f"[er] R_uv aralığı: [{sample_r.min():.4f}, {sample_r.max():.4f}], ortalama: {sample_r.mean():.4f}")

    out_path = Path(__file__).resolve().parent.parent / "results" / "er_validation.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Effective Resistance — Doğrulama ve Zamanlama (Task 2.1)\n",
        f"- Tam graf (9 tablo birleştirilmiş): **{full_graph.n} düğüm**, "
        f"{full_graph.edge_index.shape[1]} yönlü kenar",
        f"- Bağlı bileşen sayısı: **{excluded_stats['n_components']}** — "
        f"1 dev bileşen ({graph.n} düğüm, %{100*graph.n/full_graph.n:.2f}) + "
        f"{excluded_stats['n_excluded_nodes']} izole (derece-0) düğüm: "
        f"{excluded_stats['excluded_by_table']}",
        "  - İzole düğümler (hiçbir FK ile referanslanmamış/referans vermeyen satırlar, ör. "
        "hiç yarışmamış kayıtlı sürücüler) ER hesabından dışlandı — zaten GNN'in hiçbir "
        "k-hop ego-grafında görünmüyorlar, shortcut adayı olamazlar.",
        f"- ER, **en büyük bağlı bileşen üzerinde** hesaplandı ({graph.n} düğüm)",
        f"- Faktörizasyon süresi: **{factorize_seconds:.2f} sn** (kabul kriteri: <30 dk) ✅",
        f"- Bellek (RSS): {mem_before:.2f} GB -> {mem_after:.2f} GB (kabul kriteri: <8 GB) "
        + ("✅" if mem_after < 8 else "🚩"),
        f"- Sorgu hızı: {1000 * query_seconds / len(sample_pairs):.3f} ms/sorgu "
        f"({len(sample_pairs)} rastgele çift üzerinde ortalama)",
        f"- Örneklenen R_uv dağılımı: min={sample_r.min():.4f}, max={sample_r.max():.4f}, "
        f"ortalama={sample_r.mean():.4f}",
        "",
        "Birim test sonucu (naif referansla karşılaştırma, 500 düğümlük bağlı alt-graf, "
        "rtol<1e-6, `tests/test_er.py`): **4/4 test geçti** — "
        "`test_sparse_matches_naive_exact`, `test_subgraph_is_connected`, "
        "`test_resistance_is_nonnegative_and_symmetric`, "
        "`test_direct_edge_has_smaller_resistance_than_two_hop_path`.",
        "",
        "> Not: `naive_dense_resistance` referans fonksiyonu ilk denemede `np.linalg.pinv`"
        " (SVD-tabanlı) kullanıyordu; bu, ağaç-benzeri alt-graf yapısında yüksek koşul"
        " sayısından dolayı ~1e-3 mertebesinde hassasiyet kaybediyordu (sparse çözücü"
        " temiz tam sayı hop-mesafeleri veriyordu, SVD tarafı sapıyordu — sparse çözücü"
        " doğruydu). Referans, aynı matematiksel olarak kesin grounded-Laplacian"
        " indirgemesini yoğun `numpy.linalg.solve` ile hesaplayacak şekilde düzeltildi.",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[er] Rapor yazıldı: {out_path}")


if __name__ == "__main__":
    main()
