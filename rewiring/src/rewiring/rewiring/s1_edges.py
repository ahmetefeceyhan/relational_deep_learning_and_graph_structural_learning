"""Aşama B: dondurulmuş S1/S1b scorer'larıyla örnek başına kenar seçimi. Ön-kayıt: docs/stage_b_protocol.md §3.

Her örnek (u, t) için aday kümesi ve φ, S1'deki `pair_features` ile aynıdır (yalnızca < t satırlar). Seçim:
scorer'ın en yüksek skorlu m adayı ya da örnek başına sabit seed'le m düzgün rastgele aday. |C| < m ise C'nin
tamamı alınır.
"""

from __future__ import annotations

import numpy as np

from rewiring.eval.s1_scorer import Context, pair_features, select_top

SPLIT_CODE = {"rest": 0, "val": 1, "test": 2, "train": 3}


def random_pick(cand: np.ndarray, m: int, seed: int, split: str, row: int) -> np.ndarray:
    """Örnek başına sabit seed: aynı (seed, bölme, satır) her zaman aynı seçimi verir (işlem sırasından bağımsız)."""
    if len(cand) <= m:
        return cand
    rng = np.random.default_rng([seed, SPLIT_CODE[split], int(row)])
    return np.sort(rng.choice(cand, size=m, replace=False))


def select_split(G, text, cfg: dict, u: np.ndarray, t: np.ndarray, scaler, scorers: dict, m: int,
                 random_seed: int, split: str, cand_seed: int, log=print) -> dict:
    """Bir bölmenin bütün örnekleri için seçim. Örnekler t sırasıyla işlenir (aynı t → ortak Context); aday
    alt-örneklemesi (cand_cap) S1'deki gibi tek bir rng akışıyla yapılır.

    Döner: {"random": [...], <scorer adı>: [...]} — her biri örnek (satır) sırasında global düğüm id dizileri;
    ayrıca "ncand" (aday sayısı)."""
    import time

    n = len(u)
    out = {k: [None] * n for k in ["random", *scorers]}
    ncand = np.zeros(n, np.int64)
    rng = np.random.default_rng(cand_seed)
    order = np.argsort(t, kind="stable")
    ctx, t0 = None, time.time()
    for k, i in enumerate(order):
        ti = int(t[i])
        if ctx is None or ctx.t != ti:
            ctx = Context(G, ti, cfg["recent_days"] * 86400, scaler, cfg["ppr_alpha"], cfg["ppr_steps"])
        cand, phi, _ = pair_features(ctx, int(u[i]), text, cfg["cand_cap"], rng, cfg["candidates"])
        ncand[i] = len(cand)
        out["random"][i] = random_pick(cand, m, random_seed, split, i)
        for name, sc in scorers.items():
            out[name][i] = select_top(sc(phi), cand, m)
        if (k + 1) % 1000 == 0:
            r = (time.time() - t0) / (k + 1)
            log(f"    {split}: {k + 1}/{n} ({r * 1000:.0f} ms/örnek)")
    out["ncand"] = ncand
    return out


def pack(G, sel: list) -> dict:
    """Örnek başına global id listeleri → (ptr, type, local): tip `G.real` indeksi, local tablo satırı."""
    lens = np.array([len(s) for s in sel], np.int64)
    ptr = np.concatenate([[0], np.cumsum(lens)])
    g = np.concatenate(sel).astype(np.int64) if len(sel) and ptr[-1] else np.zeros(0, np.int64)
    typ = G.type[g].astype(np.int64)
    off = np.array([G.offsets[r] for r in G.real], np.int64)
    return {"ptr": ptr, "type": typ, "local": g - off[typ]}


def unpack(z, prefix: str, real: list):
    """Sampler'ın `inject` argümanı: (ptr, tip adları, local id)."""
    import torch

    typ = z[f"{prefix}__type"]
    return (torch.as_tensor(z[f"{prefix}__ptr"], dtype=torch.long), [real[i] for i in typ],
            torch.as_tensor(z[f"{prefix}__local"], dtype=torch.long))
