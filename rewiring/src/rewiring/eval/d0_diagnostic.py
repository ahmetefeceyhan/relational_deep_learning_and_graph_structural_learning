"""D0 tanı deneyi: causal aday üretimi, ölçütler, proxy target, probe ve karar kuralları.

Ön-kayıt: `docs/d0_diagnostic_protocol.md`. Sayısal parametreler config'ten gelir (`configs/diagnostic/d0.yaml`).

Leakage kuralı: seed zamanı t olan bir örnek için her şey (aday kenarlar, ölçütler, öznitelikler, base) yalnızca
zamanı **< t** olan satırlardan gelir (statik tablolar her zaman görünür; NaT zamanlı satırlar hiç görünmez).
Proxy target yalnızca [t, t+Δ) penceresini sayar; çağıran, t+Δ ≤ val_timestamp olduğunu garanti eder
(`assert_proxy_window`).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

STATIC = np.iinfo(np.int64).min  # zaman sütunu olmayan tablo: hep görünür
NEVER = np.iinfo(np.int64).max   # NaT zaman: hiç görünmez


def to_seconds(values) -> np.ndarray:
    """datetime64 benzeri → int64 saniye; NaT → NEVER."""
    a = np.asarray(values, dtype="datetime64[s]")
    out = a.astype(np.int64)
    out[np.isnat(a)] = NEVER
    return out


def node_times(db, graph) -> np.ndarray:
    t = np.full(graph.n, STATIC, dtype=np.int64)
    for name in graph.table_order:
        tbl = db.table_dict[name]
        if tbl.time_col is not None:
            off = graph.offsets[name]
            t[off:off + len(tbl.df)] = to_seconds(tbl.df[tbl.time_col].to_numpy())
    return t


def table_codes(graph) -> np.ndarray:
    code = np.empty(graph.n, dtype=np.int32)
    for i, name in enumerate(graph.table_order):
        lo = graph.offsets[name]
        hi = graph.offsets[graph.table_order[i + 1]] if i + 1 < len(graph.table_order) else graph.n
        code[lo:hi] = i
    return code


# ---------------------------------------------------------------------------------------------------------------
# Causal walk: aday kümesi + ölçütler (yalnızca G_<t)
# ---------------------------------------------------------------------------------------------------------------

class CausalWalker:
    """G_<t üzerinde u'dan çıkan walk'lar. Görünürlük maskesi son t için önbelleğe alınır (örnekler t'ye göre
    sıralı işlenmeli)."""

    def __init__(self, A: sp.csr_matrix, node_time: np.ndarray):
        self.A, self.node_time, self.n = A.tocsr(), node_time, A.shape[0]
        self._t, self._vis, self._visf = None, None, None

    def visible(self, t: int) -> np.ndarray:
        if t != self._t:
            self._t = t
            self._vis = self.node_time < t
            self._visf = self._vis.astype(np.float64)
        return self._vis

    def degree(self, idx: np.ndarray, t: int) -> np.ndarray:
        """idx düğümlerinin G_<t'deki derecesi (yalnızca görünür komşular)."""
        self.visible(t)
        if len(idx) == 0:
            return np.zeros(0)
        return np.asarray(self.A[idx] @ self._visf).ravel()

    def _step(self, idx: np.ndarray, val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = sp.csr_matrix((val, (np.zeros(len(idx), dtype=np.int64), idx)), shape=(1, self.n))
        y = (x @ self.A).tocsr()
        y.sum_duplicates()
        keep = self._vis[y.indices] & (y.data != 0)
        return y.indices[keep].astype(np.int64), y.data[keep]

    def walk(self, u: int, t: int, k_max: int, alpha: float) -> dict:
        """Döner: her l=1..k_max için walk-count desteği ve değerleri; truncated PPR (her k için ayrı kesilmiş);
        u'nun 1-hop komşuları. u görünmüyorsa None."""
        vis = self.visible(t)
        if not vis[u]:
            return None
        counts = {0: (np.array([u]), np.array([1.0]))}
        probs = {0: (np.array([u]), np.array([1.0]))}
        idx, val = counts[0]
        pidx, pval = probs[0]
        for l in range(1, k_max + 1):
            idx, val = self._step(idx, val)
            counts[l] = (idx, val)
            d = self.degree(pidx, t)
            ok = d > 0
            pidx, pval = self._step(pidx[ok], pval[ok] / d[ok])
            probs[l] = (pidx, pval)
        ppr = {}
        for k in range(1, k_max + 1):
            acc = {}
            parts_i = [probs[l][0] for l in range(k + 1)]
            parts_v = [alpha * (1 - alpha) ** l * probs[l][1] for l in range(k + 1)]
            ii = np.concatenate(parts_i)
            vv = np.concatenate(parts_v)
            uniq, inv = np.unique(ii, return_inverse=True)
            acc = np.zeros(len(uniq))
            np.add.at(acc, inv, vv)
            ppr[k] = (uniq, acc)
        return {"counts": counts, "ppr": ppr, "n1": counts[1][0]}


def candidates(w: dict, u: int, k: int, cap: int, rng: np.random.Generator) -> np.ndarray:
    """C_k(u,t): tam k adımlık walk'la ulaşılan, u ve 1-hop komşuları hariç; |C| > cap → düzgün alt-örnek."""
    c = w["counts"][k][0]
    c = c[(c != u) & ~np.isin(c, w["n1"])]
    if len(c) > cap:
        c = np.sort(rng.choice(c, size=cap, replace=False))
    return c


def lookup(sorted_idx: np.ndarray, values: np.ndarray, query: np.ndarray, default: float = 0.0) -> np.ndarray:
    pos = np.searchsorted(sorted_idx, query)
    pos = np.clip(pos, 0, max(len(sorted_idx) - 1, 0))
    hit = (len(sorted_idx) > 0) & (sorted_idx[pos] == query) if len(sorted_idx) else np.zeros(len(query), bool)
    out = np.full(len(query), default, dtype=float)
    out[hit] = values[pos[hit]]
    return out


def criteria(w: dict, walker: CausalWalker, cand: np.ndarray, k: int, t: int) -> dict:
    nt = walker.node_time[cand]
    rec = np.where(nt == STATIC, np.inf, (t - nt).astype(float))
    return {
        "ppr": lookup(*w["ppr"][k], cand),
        "walks": lookup(*w["counts"][k], cand),
        "recency": rec,
        "deg": walker.degree(cand, t),
    }


def select(rule: str, cand: np.ndarray, crit: dict, m: int, rng: np.random.Generator) -> np.ndarray:
    """Kurala göre en fazla m aday. Eşitlikler kararlı sıralamayla (aday id sırası) bozulur."""
    if len(cand) <= m:
        return cand
    if rule == "random":
        return np.sort(rng.choice(cand, size=m, replace=False))
    key = {"ppr_high": -crit["ppr"], "walks_high": -crit["walks"], "recent": crit["recency"],
           "deg_high": -crit["deg"], "deg_low": crit["deg"]}[rule]
    return cand[np.argsort(key, kind="stable")[:m]]


# ---------------------------------------------------------------------------------------------------------------
# Proxy target: u'ya FK ile bağlı satırların [t0, t1) penceresindeki sayısı
# ---------------------------------------------------------------------------------------------------------------

class EventIndex:
    def __init__(self, db, entity_table: str):
        fks, times = [], []
        for name, tbl in db.table_dict.items():
            if tbl.time_col is None:
                continue
            for col, parent in tbl.fkey_col_to_pkey_table.items():
                if parent != entity_table:
                    continue
                fk = tbl.df[col].to_numpy(dtype=float, na_value=np.nan)
                ok = np.isfinite(fk)
                tt = to_seconds(tbl.df[tbl.time_col].to_numpy())
                ok &= tt != NEVER
                fks.append(fk[ok].astype(np.int64))
                times.append(tt[ok])
        self.sources = len(fks)
        fk = np.concatenate(fks) if fks else np.zeros(0, np.int64)
        tt = np.concatenate(times) if times else np.zeros(0, np.int64)
        order = np.lexsort((tt, fk))
        self.fk, self.t = fk[order], tt[order]

    def count(self, ent: int, t0: int, t1: int) -> int:
        lo, hi = np.searchsorted(self.fk, [ent, ent + 1])
        seg = self.t[lo:hi]
        return int(np.searchsorted(seg, t1, side="left") - np.searchsorted(seg, t0, side="left"))


def assert_proxy_window(t: np.ndarray, delta_s: int, val_ts: int) -> None:
    if len(t) and int(np.max(t)) + delta_s > val_ts:
        raise AssertionError("proxy penceresi val_timestamp'i aşıyor (leakage)")


# ---------------------------------------------------------------------------------------------------------------
# Öznitelik bloğu
# ---------------------------------------------------------------------------------------------------------------

class FeatureTables:
    """Tablo başına sayısal sütun matrisleri (PK/FK hariç), global id → satır."""

    def __init__(self, db, graph):
        self.graph = graph
        self.code = table_codes(graph)
        self.mats, self.cols = [], []
        for name in graph.table_order:
            tbl = db.table_dict[name]
            excl = {tbl.pkey_col, *tbl.fkey_col_to_pkey_table.keys(), tbl.time_col}
            cols = [c for c in tbl.df.columns if c not in excl and tbl.df[c].dtype.kind in "fiub"]
            self.cols.append(cols)
            self.mats.append(np.stack([tbl.df[c].to_numpy(dtype=float, na_value=np.nan) for c in cols], 1)
                             if cols else np.zeros((len(tbl.df), 0)))
        self.width = sum(1 + len(c) for c in self.cols)

    def row(self, gid: int) -> np.ndarray:
        c = self.code[gid]
        return self.mats[c][gid - self.graph.offsets[self.graph.table_order[c]]]

    def block(self, sel: np.ndarray) -> np.ndarray:
        """Her tablo için [seçilen sayısı, sütun ortalamaları (yoksa NaN)]."""
        out = []
        codes = self.code[sel]
        for c, name in enumerate(self.graph.table_order):
            s = sel[codes == c]
            out.append([float(len(s))])
            if self.cols[c]:
                if len(s):
                    M = self.mats[c][s - self.graph.offsets[name]]
                    M = np.where(np.isfinite(M), M, np.nan)
                    n_ok = np.isfinite(M).sum(0)
                    out.append(np.where(n_ok > 0, np.nansum(M, 0) / np.maximum(n_ok, 1), np.nan))
                else:
                    out.append(np.full(len(self.cols[c]), np.nan))
        return np.concatenate([np.asarray(x, dtype=float) for x in out])


# ---------------------------------------------------------------------------------------------------------------
# Probe ve istatistik
# ---------------------------------------------------------------------------------------------------------------

def is_binary(y: np.ndarray) -> bool:
    u = np.unique(y[np.isfinite(y)])
    return len(u) <= 2 and set(u.tolist()) <= {0.0, 1.0}


def metric(y: np.ndarray, p: np.ndarray, binary: bool) -> float:
    from sklearn.metrics import roc_auc_score
    from rewiring.eval.er_diagnostic import spearman

    if binary:
        if len(np.unique(y)) < 2:
            return float("nan")
        return float(roc_auc_score(y, p))
    return spearman(p, y)


def fit_predict(Xf, yf, Xe, binary: bool, params: dict, seed: int) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    cls = HistGradientBoostingClassifier if binary else HistGradientBoostingRegressor
    use = np.isfinite(Xf).any(0)  # fit'te hiç değeri olmayan sütunlar (yalnızca fit verisine bakılarak) atılır
    Xf, Xe = Xf[:, use], Xe[:, use]
    mdl = cls(early_stopping=False, random_state=seed, **params).fit(Xf, yf)
    if binary:
        return mdl.predict_proba(Xf)[:, 1], mdl.predict_proba(Xe)[:, 1]
    return mdl.predict(Xf), mdl.predict(Xe)


def paired_gain_ci(y, p_rule, p_ref, groups, binary: bool, n_boot: int, seed: int):
    """G = metrik(p_rule) − metrik(p_ref), entity düzeyinde cluster bootstrap %95 CI (tahminler sabit).
    `p_ref` bir dizi ya da dizi listesi olabilir (liste: referans metriği = çekilişlerin metrik ortalaması)."""
    refs = p_ref if isinstance(p_ref, list) else [p_ref]

    def ref_metric(ii):
        return float(np.mean([metric(y[ii], r[ii], binary) for r in refs]))

    all_i = np.arange(len(y))
    point = metric(y, p_rule, binary) - ref_metric(all_i)
    ug = np.unique(groups)
    by = {g: np.where(groups == g)[0] for g in ug}
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([by[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        d = metric(y[idx], p_rule[idx], binary) - ref_metric(idx)
        if np.isfinite(d):
            boots.append(d)
    if len(boots) < 0.9 * n_boot:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def sign(lo: float, hi: float) -> int:
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return 0
    return 1 if lo > 0 else (-1 if hi < 0 else 0)


def agreement(task_ci: dict, proxy_ci: dict) -> str:
    """Ön-kayıt §3: her kural için (lo, hi). 'random' hariç."""
    sig = {r: sign(*ci) for r, ci in task_ci.items()}
    psig = {r: sign(*proxy_ci[r]) for r in task_ci}
    s_task = [r for r, s in sig.items() if s != 0]
    if any(psig[r] == -sig[r] for r in s_task):
        return "çelişkili"
    if s_task and sum(psig[r] == sig[r] for r in s_task) * 2 >= len(s_task):
        return "uyumlu"
    return "belirsiz"


def combined(verdicts: dict) -> str:
    """verdicts: {veri seti: [hüküm, ...]} → ön-kayıt §3 birleşik sonuç."""
    allv = [v for vs in verdicts.values() for v in vs]
    n_c, n_u = allv.count("çelişkili"), allv.count("uyumlu")
    if n_c == 0 and all("uyumlu" in vs for vs in verdicts.values()):
        return "1: D'ye devam (proxy görev faydasının makul vekili)"
    if n_c > n_u:
        return "2: D zayıf (proxy değiştir ya da C/E)"
    return "3: karışık — kullanıcıyla yorumlanır"
