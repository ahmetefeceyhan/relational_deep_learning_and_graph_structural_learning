"""Bileşen-farkında kesin ER ve yerel (Rayleigh) iki taraflı ER sınırları.

Kullanım yeri: ER tanı deneyi (`docs/er_diagnostic_protocol.md`). İleride S3/hibrit çözücünün çekirdeği olabilir.

- `ComponentER`: bağlantısız grafta her çift için, çiftin kendi bağlı bileşeninde KESİN `(R_uv, B²_uv, n_c)`.
  L⁺ bileşen başına bloklu-köşegen olduğundan aynı bileşendeki çiftler için bu, tüm grafın L⁺'ından okunan
  değerle birebir aynıdır. Farklı bileşenlerdeki çiftler için direnç sonsuzdur (`inf` döner).
  Bileşen çözücüsü tembel kurulur ve önbelleğe alınır. Yöntemler: "splu" (doğrudan, mevcut
  `EffectiveResistanceSolver`) veya "cg" (Jacobi ön-koşullu eşlenik gradyan; faktörizasyonun bitmediği büyük
  bileşenler için) veya "amg" (CG + pyamg cebirsel çok-ızgaralı ön-koşullayıcı).
- `rayleigh_bounds`: (u,v) çevresindeki d-hop top. Dışarıyı KESMEK direnci artırır (üst sınır), dışarıyı tek düğüme
  KISA DEVRE etmek azaltır (alt sınır) — Rayleigh monotonluk yasası (Doyle & Snell).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg, splu

from rewiring.solvers.effective_resistance import EffectiveResistanceSolver, HomogeneousGraph


def adjacency(graph: HomogeneousGraph) -> sp.csr_matrix:
    """Ağırlıksız, çoklu kenarları tekilleştirilmiş simetrik komşuluk (build_laplacian ile aynı kural)."""
    src, dst = graph.edge_index
    A = sp.coo_matrix((np.ones(len(src)), (src, dst)), shape=(graph.n, graph.n)).tocsr()
    A.sum_duplicates()
    A.data[:] = 1.0
    A.setdiag(0)
    A.eliminate_zeros()
    return A


def _laplacian(A: sp.csr_matrix) -> sp.csc_matrix:
    deg = np.asarray(A.sum(axis=1)).ravel()
    return (sp.diags(deg) - A).tocsc()


class _CGSolver:
    """`EffectiveResistanceSolver` ile aynı arayüz (`resistance_and_biharmonic_sq`), faktörizasyonsuz."""

    def __init__(self, L: sp.csc_matrix, rtol: float, maxiter: int, ground: int = 0, precond: str = "jacobi"):
        self.n = L.shape[0]
        keep = np.delete(np.arange(self.n), ground)
        self._pos = -np.ones(self.n, dtype=np.int64)
        self._pos[keep] = np.arange(len(keep))
        self.ground = ground
        self._Lg = L[keep][:, keep].tocsr()
        if precond == "amg":  # cebirsel çok-ızgaralı ön-koşullayıcı: büyük Laplacian'larda yineleme sayısı ~sabit
            import pyamg

            # smooth=None (düz kümeleme): varsayılan yumuşatma, çok yüksek dereceli hub'larda (rel-stack: 70k
            # komşulu tek düğüm) prolongasyonu yoğunlaştırıp belleği patlatıyor (2026-11-25 probunda süreç öldü).
            self._M = pyamg.smoothed_aggregation_solver(self._Lg, symmetry="symmetric", smooth=None).aspreconditioner(
                cycle="V")
        elif precond == "jacobi":
            self._M = sp.diags(1.0 / self._Lg.diagonal())
        else:
            raise ValueError(f"bilinmeyen ön-koşullayıcı: {precond}")
        self.rtol, self.maxiter = rtol, maxiter

    def resistance_and_biharmonic_sq(self, u: int, v: int) -> tuple[float, float]:
        if u == v:
            return 0.0, 0.0
        b = np.zeros(self.n - 1)
        if u != self.ground:
            b[self._pos[u]] += 1.0
        if v != self.ground:
            b[self._pos[v]] -= 1.0
        x, info = cg(self._Lg, b, rtol=self.rtol, maxiter=self.maxiter, M=self._M)
        if info != 0:
            raise RuntimeError(f"CG yakınsamadı (info={info})")
        xu = 0.0 if u == self.ground else x[self._pos[u]]
        xv = 0.0 if v == self.ground else x[self._pos[v]]
        r = float(xu - xv)
        b2 = float(x @ x) - float(x.sum()) ** 2 / self.n
        return r, max(b2, 0.0)


class ComponentER:
    def __init__(self, A: sp.csr_matrix, method: str = "splu", cg_rtol: float = 1e-10, cg_maxiter: int = 20000,
                 cg_min_size: int = 0):
        """`method`: "splu" | "cg" (Jacobi) | "amg" (CG + pyamg ön-koşullayıcı).
        `cg_min_size`: yinelemeli yöntem seçilse bile bundan küçük bileşenlerde splu."""
        if method not in ("splu", "cg", "amg"):
            raise ValueError(f"bilinmeyen yöntem: {method}")
        self.A = A
        self.n_components, self.labels = connected_components(A, directed=False)
        self.sizes = np.bincount(self.labels)
        self.method, self.cg_rtol, self.cg_maxiter, self.cg_min_size = method, cg_rtol, cg_maxiter, cg_min_size
        self._solvers: dict[int, tuple] = {}
        # Bileşen düğümleri: etiket sırasına göre dizilmiş tek dizi (bileşen başına O(n) tarama ve n boyutlu
        # eşleme dizisi yok — rel-stack'te ~290k bileşen var).
        self._order = np.argsort(self.labels, kind="stable")
        self._starts = np.concatenate([[0], np.cumsum(self.sizes)])

    def _solver(self, c: int):
        if c not in self._solvers:
            nodes = self._order[self._starts[c]:self._starts[c + 1]]  # artan sırada (kararlı sıralama)
            L = _laplacian(self.A[nodes][:, nodes].tocsr())
            if self.method in ("cg", "amg") and len(nodes) >= self.cg_min_size:
                solver = _CGSolver(L, self.cg_rtol, self.cg_maxiter,
                                   precond="amg" if self.method == "amg" else "jacobi")
            else:
                solver = EffectiveResistanceSolver(L)
            self._solvers[c] = (solver, nodes)
        return self._solvers[c]

    def pair(self, u: int, v: int) -> tuple[float, float, int]:
        """`(R_uv, B²_uv, n_c)`; farklı bileşenlerde `(inf, nan, -1)`."""
        cu, cv = self.labels[u], self.labels[v]
        if cu != cv:
            return float("inf"), float("nan"), -1
        solver, nodes = self._solver(int(cu))
        lu, lv = np.searchsorted(nodes, [u, v])
        r, b2 = solver.resistance_and_biharmonic_sq(int(lu), int(lv))
        return r, b2, int(self.sizes[cu])


def ball(A: sp.csr_matrix, seeds: np.ndarray, d: int, cap: int) -> Optional[np.ndarray]:
    """`seeds`'ten en fazla d adımda ulaşılan düğümler (sıralı). Boyut `cap`'i aşarsa None."""
    seen = np.zeros(A.shape[0], dtype=bool)
    seen[seeds] = True
    frontier = np.unique(seeds)
    for _ in range(d):
        if len(frontier) == 0:
            break
        nb = np.unique(A[frontier].indices)
        nb = nb[~seen[nb]]
        seen[nb] = True
        if int(seen.sum()) > cap:
            return None
        frontier = nb
    return np.where(seen)[0]


def _grounded_r(L: sp.spmatrix, u: int, v: int, ground: int) -> float:
    n = L.shape[0]
    keep = np.delete(np.arange(n), ground)
    pos = -np.ones(n, dtype=np.int64)
    pos[keep] = np.arange(n - 1)
    b = np.zeros(n - 1)
    if u != ground:
        b[pos[u]] += 1.0
    if v != ground:
        b[pos[v]] -= 1.0
    Lg = L.tocsc()[keep][:, keep].tocsc()
    x = splu(Lg, permc_spec="MMD_AT_PLUS_A").solve(b)
    xu = 0.0 if u == ground else x[pos[u]]
    xv = 0.0 if v == ground else x[pos[v]]
    return float(xu - xv)


def rayleigh_bounds(A: sp.csr_matrix, u: int, v: int, d: int, cap: int) -> dict:
    """d-hop topta `(alt, üst)` ER sınırları. Top `cap`'i aşarsa `exceeded=True`, sınır yok."""
    nodes = ball(A, np.array([u, v]), d, cap)
    if nodes is None:
        return {"ball_size": None, "exceeded": True, "lower": None, "upper": None}
    local = -np.ones(A.shape[0], dtype=np.int64)
    local[nodes] = np.arange(len(nodes))
    lu, lv = int(local[u]), int(local[v])
    A_in = A[nodes][:, nodes].tocsr()
    deg_full = np.asarray(A[nodes].sum(axis=1)).ravel()
    deg_in = np.asarray(A_in.sum(axis=1)).ravel()
    w_out = deg_full - deg_in  # her top düğümünün dışarıya giden kenar sayısı

    # Üst sınır: dışarı kesilir (indüklenmiş alt graf). u,v ≤ 3 hop uzakta ve d ≥ 1 → top bağlı.
    L_cut = _laplacian(A_in)
    upper = _grounded_r(L_cut, lu, lv, ground=lu)

    # Alt sınır: dışarısı tek bir S düğümüne kısa devre edilir (çoklu kenar → ağırlık).
    if w_out.sum() == 0:  # top bileşenin tamamı → kesin
        lower = upper
    else:
        m = len(nodes)
        s_col = sp.csr_matrix((w_out, (np.arange(m), np.zeros(m, dtype=np.int64))), shape=(m, 1))
        W = sp.bmat([[A_in, s_col], [s_col.T, None]]).tocsr()
        lower = _grounded_r(_laplacian(W), lu, lv, ground=m)
    return {"ball_size": int(len(nodes)), "exceeded": False, "lower": float(lower), "upper": float(upper)}
