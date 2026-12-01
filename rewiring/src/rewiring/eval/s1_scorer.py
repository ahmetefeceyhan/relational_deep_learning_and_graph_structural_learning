"""S1 edge scorer, Aşama A: varlık grafı (yalnızca gerçek düğümler), causal özet / aday / çift öznitelikleri, scorer.

Ön-kayıt: `docs/s1_scorer_protocol.md`. Sayısal parametreler config'ten gelir (`configs/diagnostic/s1.yaml`).

Leakage kuralı (D0 ile aynı): t anındaki bir örnek için her şey yalnızca zamanı **< t** olan satırlardan gelir. Zaman
sütunu olmayan tablolar hep görünür, NaT zamanlı satırlar hiç görünmez. Scorer yalnızca dilim örnekleriyle
eğitilir (`train_scorer` bunu assert eder).
"""

from __future__ import annotations

import numpy as np

from rewiring.data.fkeys import valid_fkey_pairs
from rewiring.eval.d0_diagnostic import NEVER, STATIC, to_seconds

DAY = 86400
MAX_DAYS = 36500.0
NEG = -np.inf


def numeric_cols(tbl) -> list[str]:
    excl = {tbl.pkey_col, tbl.time_col, *tbl.fkey_col_to_pkey_table.keys()}
    return [c for c in tbl.df.columns if c not in excl and tbl.df[c].dtype.kind in "fiub"]


def numeric_matrix(tbl, cols) -> np.ndarray:
    if not cols:
        return np.zeros((len(tbl.df), 0))
    M = np.stack([tbl.df[c].to_numpy(dtype=float, na_value=np.nan) for c in cols], 1)
    return np.where(np.isfinite(M), M, np.nan)


def row_times(tbl) -> np.ndarray:
    if tbl.time_col is None:
        return np.full(len(tbl.df), STATIC, dtype=np.int64)
    return to_seconds(tbl.df[tbl.time_col].to_numpy())


def days_since(t: int, when: np.ndarray) -> np.ndarray:
    """log(1 + gün); hiç olay yoksa (−inf / STATIC) MAX_DAYS."""
    w = np.asarray(when, dtype=float)
    d = np.where(np.isfinite(w) & (w > STATIC), (t - w) / DAY, MAX_DAYS)
    return np.log1p(np.clip(d, 0.0, MAX_DAYS))


class EntityGraph:
    """Gerçek tablolar (≤1 FK) düğüm; bağ tabloları (≥2 FK) ve gerçek→gerçek FK'ler zamanlı kenar."""

    def __init__(self, db):
        td = db.table_dict
        self.real = sorted(n for n, t in td.items() if len(t.fkey_col_to_pkey_table) <= 1)
        self.link = sorted(n for n in td if n not in self.real)
        self.offsets, cum = {}, 0
        for r in self.real:
            self.offsets[r] = cum
            cum += len(td[r].df)
        self.n = cum
        self.size = {r: len(td[r].df) for r in self.real}
        self.type = np.concatenate([np.full(self.size[r], i, np.int32) for i, r in enumerate(self.real)])
        self.node_time = np.concatenate([row_times(td[r]) for r in self.real])

        ea, eb, et = [], [], []
        for name in self.link:
            tbl = td[name]
            tt = row_times(tbl)
            par = []
            for col, p in tbl.fkey_col_to_pkey_table.items():
                if p not in self.offsets:
                    continue
                g = np.full(len(tbl.df), -1, np.int64)
                pos, idx = valid_fkey_pairs(tbl.df[col], self.size[p])
                g[pos] = self.offsets[p] + idx
                par.append(g)
            for i in range(len(par)):
                for j in range(i + 1, len(par)):
                    ok = (par[i] >= 0) & (par[j] >= 0) & (par[i] != par[j])
                    ea.append(par[i][ok]); eb.append(par[j][ok]); et.append(tt[ok])
        for name in self.real:
            tbl = td[name]
            for col, p in tbl.fkey_col_to_pkey_table.items():
                if p not in self.offsets:
                    continue
                pos, idx = valid_fkey_pairs(tbl.df[col], self.size[p])
                ea.append(self.offsets[name] + pos); eb.append(self.offsets[p] + idx); et.append(row_times(tbl)[pos])
        a = np.concatenate(ea) if ea else np.zeros(0, np.int64)
        b = np.concatenate(eb) if eb else np.zeros(0, np.int64)
        t = np.concatenate(et) if et else np.zeros(0, np.int64)
        keep = t != NEVER
        order = np.argsort(t[keep], kind="stable")
        self.ea, self.eb, self.et = a[keep][order], b[keep][order], t[keep][order]

        # Özetler: kendi sayısal sütunları + her çocuk tablo (FK → gerçek tablo) için sayım/ortalama.
        self.own = {r: numeric_matrix(td[r], numeric_cols(td[r])) for r in self.real}
        self.children = []
        for name in sorted(td):
            tbl = td[name]
            cols = numeric_cols(tbl)
            X = numeric_matrix(tbl, cols)
            tt = row_times(tbl)
            for col, p in sorted(tbl.fkey_col_to_pkey_table.items()):
                if p not in self.offsets:
                    continue
                pos, idx = valid_fkey_pairs(tbl.df[col], self.size[p])
                k = tt[pos] != NEVER
                self.children.append(dict(par=p, name=f"{name}.{col}", local=idx[k], t=tt[pos][k], X=X[pos][k]))

    # -------------------------------------------------------------------------------------------------------
    def summaries(self, t: int, recent_s: int):
        """t anındaki özetler. Döner: (gerçek tablo başına n_r × d_r matris listesi, son aktivite zamanı (n,),
        son-dönem aktivite sayısı (n,))."""
        parts = {r: [self.own[r]] for r in self.real}
        last = np.full(self.n, NEG)
        recent = np.zeros(self.n)
        for ch in self.children:
            p, n_p, off = ch["par"], self.size[ch["par"]], self.offsets[ch["par"]]
            m = ch["t"] < t
            mr = m & (ch["t"] >= t - recent_s)
            loc = ch["local"][m]
            cnt = np.bincount(loc, minlength=n_p).astype(float)
            cr = np.bincount(ch["local"][mr], minlength=n_p).astype(float)
            X = ch["X"][m]
            means = np.full((n_p, X.shape[1]), np.nan)
            for j in range(X.shape[1]):
                ok = np.isfinite(X[:, j])
                s = np.bincount(loc[ok], weights=X[ok, j], minlength=n_p)
                c = np.bincount(loc[ok], minlength=n_p)
                means[c > 0, j] = s[c > 0] / c[c > 0]
            parts[p] += [np.log1p(cnt)[:, None], np.log1p(cr)[:, None], means]
            tm = ch["t"][m].astype(float)
            tm[ch["t"][m] == STATIC] = NEG
            np.maximum.at(last, off + loc, tm)
            np.add.at(recent, off + ch["local"][mr], 1.0)
        S = [np.hstack(parts[r]) for r in self.real]
        return S, last, recent

    def adjacency(self, t: int):
        """G_<t: (A ikili, W satır sayısı, L son zaman, vis). Yoğun (gerçek düğüm sayısı küçük)."""
        k = np.searchsorted(self.et, t, side="left")
        a, b, tt = self.ea[:k], self.eb[:k], self.et[:k]
        vis = self.node_time < t
        ok = vis[a] & vis[b]
        a, b, tt = a[ok], b[ok], tt[ok].astype(float)
        tt[self.et[:k][ok] == STATIC] = NEG
        W = np.zeros((self.n, self.n), np.float64)
        np.add.at(W, (a, b), 1.0)
        np.add.at(W, (b, a), 1.0)
        L = np.full((self.n, self.n), NEG)
        np.maximum.at(L, (a, b), tt)
        np.maximum.at(L, (b, a), tt)
        A = (W > 0).astype(np.float64)
        return A, W, L, vis


def fit_scaler(S: list[np.ndarray]):
    """Tablo başına sütun ortalaması/std (nan-aware); std 0/NaN → 1."""
    out = []
    for M in S:
        with np.errstate(all="ignore"):
            mu = np.nanmean(M, 0) if len(M) else np.zeros(M.shape[1])
            sd = np.nanstd(M, 0) if len(M) else np.ones(M.shape[1])
        mu = np.where(np.isfinite(mu), mu, 0.0)
        sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        out.append((mu, sd))
    return out


def standardize(S: list[np.ndarray], scaler) -> list[np.ndarray]:
    return [np.nan_to_num((M - mu) / sd, nan=0.0).astype(np.float32) for M, (mu, sd) in zip(S, scaler)]


class Context:
    """Bir t için graf + özet; aynı t'deki örnekler paylaşır."""

    def __init__(self, G: EntityGraph, t: int, recent_s: int, scaler, alpha: float, steps: int):
        self.G, self.t = G, t
        self.A, self.W, self.L, self.vis = G.adjacency(t)
        self.deg = self.A.sum(1)
        self.S, self.last, self.recent = G.summaries(t, recent_s)
        self.Sz = standardize(self.S, scaler)
        self.alpha, self.steps = alpha, steps
        self.type_idx = [np.where(G.type == i)[0] for i in range(len(G.real))]

    def local(self, g: np.ndarray) -> np.ndarray:
        return g - np.array([self.G.offsets[self.G.real[c]] for c in range(len(self.G.real))])[self.G.type[g]]


FEATURES_BASE = ["walks", "walks_w", "ppr", "deg", "v_last", "v_recent", "path_last", "same_cos", "same", "text_cos"]
FEATURES_DIRECT = ["direct", "direct_w", "direct_last"]   # S1b (docs/s1b_scorer_protocol.md §2)
CANDIDATE_MODES = ("two_hop", "direct_and_two_hop")


def feature_names(G: EntityGraph, candidates: str = "two_hop") -> list[str]:
    assert candidates in CANDIDATE_MODES, candidates
    extra = FEATURES_DIRECT if candidates == "direct_and_two_hop" else []
    return [f"type_{r}" for r in G.real] + FEATURES_BASE[:3] + [f"via_{r}" for r in G.real] + FEATURES_BASE[3:] + extra


def pair_features(ctx: Context, u: int, text: np.ndarray, cap: int, rng: np.random.Generator,
                  candidates: str = "two_hop"):
    """C(u,t) ve φ. Döner (cand, phi, raw) — raw: kural sıralamaları için walks/ppr. u görünmez ya da aday yoksa
    boş diziler.

    candidates="two_hop" (S1): yalnızca tam 2 adımdaki gerçek düğümler. "direct_and_two_hop" (S1b): u'nun doğrudan
    komşuları (hub üzerinden bağlı gerçek düğümler) da aday; φ'ye 3 öznitelik eklenir (FEATURES_DIRECT)."""
    G, A, W, L, t = ctx.G, ctx.A, ctx.W, ctx.L, ctx.t
    direct = candidates == "direct_and_two_hop"
    nf = len(feature_names(G, candidates))
    empty = (np.zeros(0, np.int64), np.zeros((0, nf), np.float32), {"walks": np.zeros(0), "ppr": np.zeros(0)})
    if not ctx.vis[u]:
        return empty
    au = A[u]
    nbr = np.where(au > 0)[0]
    if len(nbr) == 0:
        return empty
    w2 = au @ A
    mask = (w2 > 0) & ctx.vis
    if direct:
        mask[nbr] = ctx.vis[nbr]
    else:
        mask[nbr] = False
    mask[u] = False
    cand = np.where(mask)[0]
    if len(cand) == 0:
        return empty
    if len(cand) > cap:
        cand = np.sort(rng.choice(cand, size=cap, replace=False))
    walks = w2[cand]
    walks_w = (W[u] @ W[:, cand])
    via = [au[idx] @ A[np.ix_(idx, cand)] for idx in ctx.type_idx]
    x = np.zeros(G.n); x[u] = 1.0
    acc = ctx.alpha * x
    dinv = np.divide(1.0, ctx.deg, out=np.zeros(G.n), where=ctx.deg > 0)
    for step in range(1, ctx.steps + 1):
        x = (x * dinv) @ A
        acc = acc + ctx.alpha * (1 - ctx.alpha) ** step * x
    ppr = acc[cand]
    pl = np.max(np.minimum(L[u, nbr][:, None], L[np.ix_(nbr, cand)]), axis=0)
    tu, tc = G.type[u], G.type[cand]
    lu, lc = ctx.local(np.array([u]))[0], ctx.local(cand)
    same = (tc == tu).astype(float)
    same_cos = np.zeros(len(cand))
    if same.any():
        Z = ctx.Sz[tu]
        zu = Z[lu]
        zc = Z[lc[same > 0]]
        den = np.linalg.norm(zc, axis=1) * np.linalg.norm(zu)
        same_cos[same > 0] = np.divide(zc @ zu, den, out=np.zeros(len(zc)), where=den > 0)
    text_cos = text[cand] @ text[u]
    onehot = (tc[:, None] == np.arange(len(G.real))[None, :]).astype(float)
    phi = np.column_stack([
        onehot, np.log1p(walks), np.log1p(walks_w), ppr, *[np.log1p(v) for v in via],
        np.log1p(ctx.deg[cand]), days_since(t, ctx.last[cand]), np.log1p(ctx.recent[cand]),
        days_since(t, pl), same_cos, same, text_cos,
        *([(au[cand] > 0).astype(float), np.log1p(W[u, cand]), days_since(t, L[u, cand])] if direct else []),
    ]).astype(np.float32)
    return cand, phi, {"walks": walks, "ppr": ppr}


def select_top(score: np.ndarray, cand: np.ndarray, m: int) -> np.ndarray:
    """En yüksek skorlu m aday; eşitlikte aday id sırası (kararlı)."""
    if len(cand) <= m:
        return cand
    return cand[np.argsort(-score, kind="stable")[:m]]


def block(ctx: Context, sel: np.ndarray) -> np.ndarray:
    """Her gerçek tablo için [seçilen sayısı, seçilenlerin ham özet ortalaması (yoksa NaN)]."""
    out = []
    G = ctx.G
    lc = ctx.local(sel) if len(sel) else sel
    for i in range(len(G.real)):
        s = lc[G.type[sel] == i] if len(sel) else sel
        out.append(np.array([float(len(s))]))
        M = ctx.S[i]
        if len(s):
            X = M[s]
            n_ok = np.isfinite(X).sum(0)
            with np.errstate(all="ignore"):
                out.append(np.where(n_ok > 0, np.nansum(X, 0) / np.maximum(n_ok, 1), np.nan))
        else:
            out.append(np.full(M.shape[1], np.nan))
    return np.concatenate(out)


def base_vector(ctx: Context, u: int) -> np.ndarray:
    lu = ctx.local(np.array([u]))[0]
    return np.concatenate([ctx.S[ctx.G.type[u]][lu], [np.log1p(ctx.deg[u])]])


# ---------------------------------------------------------------------------------------------------------------
# Bölmeler
# ---------------------------------------------------------------------------------------------------------------

def split_indices(t: np.ndarray, frac: float, gap_s: int):
    """Dilim: t < q; kalan: t ≥ q + gap. Döner (slice_idx, rest_idx, q)."""
    q = int(np.quantile(t, frac, method="lower"))
    if q == int(t.min()):  # quantile en küçük değere denk gelirse dilim boş kalmasın
        q = int(np.unique(t)[1])
    s = np.where(t < q)[0]
    r = np.where(t >= q + gap_s)[0]
    assert len(np.intersect1d(s, r)) == 0
    return s, r, q


def eval_cut(t_rest: np.ndarray, quantile: float, label_end: int) -> int:
    return max(int(np.quantile(t_rest, quantile, method="lower")), int(label_end))


# ---------------------------------------------------------------------------------------------------------------
# Scorer (torch). Eğitim yalnızca dilim örnekleriyle.
# ---------------------------------------------------------------------------------------------------------------

class NumpyScorer:
    """Dondurulmuş scorer: φ standardizasyonu + tek gizli katmanlı MLP (numpy)."""

    def __init__(self, mu, sd, W1, b1, W2, b2):
        self.mu, self.sd, self.W1, self.b1, self.W2, self.b2 = mu, sd, W1, b1, W2, b2

    def __call__(self, phi: np.ndarray) -> np.ndarray:
        if len(phi) == 0:
            return np.zeros(0)
        z = (phi - self.mu) / self.sd
        h = np.maximum(z @ self.W1 + self.b1, 0.0)
        return (h @ self.W2 + self.b2).ravel()


def train_scorer(datasets: dict, n_types: int, cfg: dict, seed: int, log=print) -> tuple[NumpyScorer, dict]:
    """datasets: {görev: dict(samples=[...], binary=bool, slice_end=int)}. Her örnek: dict(t, y, phi, ctype,
    Sz_u, Sz_c=[tablo başına (n_r × d_r)]). Ortak scorer: birden çok görev; head görev başına."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    for name, d in datasets.items():
        assert all(s["t"] < d["slice_end"] for s in d["samples"]), f"{name}: dilim dışı örnek (leakage)"
    allphi = np.concatenate([s["phi"] for d in datasets.values() for s in d["samples"] if len(s["phi"])])
    mu = allphi.mean(0)
    sd = allphi.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    nf = allphi.shape[1]
    h = cfg["hidden"]
    scorer = nn.Sequential(nn.Linear(nf, h), nn.ReLU(), nn.Linear(h, 1))
    heads, parts, ystats = nn.ModuleDict(), {}, {}
    for name, d in datasets.items():
        ss = sorted(d["samples"], key=lambda s: s["t"])
        n_hold = max(1, int(round(len(ss) * cfg["holdout_frac"])))
        fit, hold = ss[:-n_hold], ss[-n_hold:]
        ys = np.array([s["y"] for s in fit], float)
        ystats[name] = (0.0, 1.0) if d["binary"] else (float(ys.mean()), float(ys.std() or 1.0))
        dims = len(ss[0]["Sz_u"]) + sum(M.shape[1] + 1 for M in ss[0]["Sz_c"])
        heads[name] = nn.Sequential(nn.Linear(dims, cfg["head_hidden"]), nn.ReLU(), nn.Linear(cfg["head_hidden"], 1))
        parts[name] = (fit, hold)
    params = list(scorer.parameters()) + list(heads.parameters())
    opt = torch.optim.Adam(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    mu_t, sd_t = torch.tensor(mu), torch.tensor(sd)

    def forward(name, batch):
        xs, ys = [], []
        for s in batch:
            Su = torch.tensor(s["Sz_u"])
            if len(s["phi"]) == 0:
                agg = [torch.zeros(M.shape[1] + 1) for M in s["Sz_c"]]
            else:
                sc = scorer((torch.tensor(s["phi"]) - mu_t) / sd_t).squeeze(-1)
                w = torch.softmax(sc, 0)
                ct = torch.tensor(s["ctype"])
                agg = []
                for i, M in enumerate(s["Sz_c"]):
                    wi = w[ct == i]
                    if len(wi):
                        agg += [wi @ torch.tensor(M), wi.sum().reshape(1)]
                    else:
                        agg += [torch.zeros(M.shape[1]), torch.zeros(1)]
            xs.append(torch.cat([Su, *agg]))
            m_, s_ = ystats[name]
            ys.append((s["y"] - m_) / s_)
        out = heads[name](torch.stack(xs)).squeeze(-1)
        y = torch.tensor(ys, dtype=torch.float32)
        if datasets[name]["binary"]:
            return nn.functional.binary_cross_entropy_with_logits(out, y)
        return nn.functional.mse_loss(out, y)

    def hold_loss():
        with torch.no_grad():
            return float(sum(forward(n, parts[n][1]).item() * len(parts[n][1]) for n in parts)
                         / sum(len(parts[n][1]) for n in parts))

    best, best_state, bad, ep_best = np.inf, None, 0, 0
    for ep in range(cfg["max_epochs"]):
        jobs = []
        for name, (fit, _) in parts.items():
            order = rng.permutation(len(fit))
            jobs += [(name, [fit[i] for i in order[j:j + cfg["batch_size"]]])
                     for j in range(0, len(fit), cfg["batch_size"])]
        for j in rng.permutation(len(jobs)):
            name, batch = jobs[j]
            opt.zero_grad()
            loss = forward(name, batch)
            loss.backward()
            opt.step()
        hl = hold_loss()
        if hl < best - 1e-6:
            best, bad, ep_best = hl, 0, ep
            best_state = [p.detach().clone() for p in scorer.parameters()]
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    with torch.no_grad():
        for p, b in zip(scorer.parameters(), best_state):
            p.copy_(b)
    W1, b1 = scorer[0].weight.detach().numpy().T, scorer[0].bias.detach().numpy()
    W2, b2 = scorer[2].weight.detach().numpy().T, scorer[2].bias.detach().numpy()
    info = {"best_epoch": ep_best, "epochs_run": ep + 1, "holdout_loss": best,
            "n_fit": {n: len(p[0]) for n, p in parts.items()}, "n_hold": {n: len(p[1]) for n, p in parts.items()}}
    log(f"    scorer {list(datasets)}: en iyi epoch {ep_best}, koşulan {ep + 1}, holdout loss {best:.4f}")
    return NumpyScorer(mu, sd, W1, b1, W2, b2), info
