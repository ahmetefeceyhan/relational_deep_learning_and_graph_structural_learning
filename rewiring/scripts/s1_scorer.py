"""S1 edge scorer Aşama A (rel-f1, probe ile). Ön-kayıt: docs/s1_scorer_protocol.md.

İki geçiş: (1) yalnızca dilim örneklerinden öznitelik → scorer'lar eğitilip dondurulur; (2) kalan örnekler işlenir,
her seçim yöntemi için komşu bloğu üretilir; probe ile karşılaştırılır.

    cd rewiring && ../.venv/bin/python scripts/s1_scorer.py [--smoke 300]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "scripts"))
from er_diagnostic import Log  # noqa: E402


def embed_text(db, G, model_name: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(model_name, device="cpu")
    out = []
    for r in G.real:
        tbl = db.table_dict[r]
        excl = {tbl.pkey_col, tbl.time_col, *tbl.fkey_col_to_pkey_table.keys()}
        cols = [c for c in tbl.df.columns if c not in excl and tbl.df[c].dtype.kind in "OSU"
                or (c not in excl and str(tbl.df[c].dtype) == "string")]
        if cols:
            s = tbl.df[cols].fillna("").astype(str).agg(" ".join, axis=1).tolist()
            out.append(np.asarray(st.encode(s), dtype=np.float64))
        else:
            out.append(np.zeros((len(tbl.df), st.get_sentence_embedding_dimension())))
    E = np.vstack(out)
    nrm = np.linalg.norm(E, axis=1, keepdims=True)
    return np.divide(E, nrm, out=np.zeros_like(E), where=nrm > 0)


def prep_task(name, task, G, cfg, rng_smoke, smoke):
    import pandas as pd

    from rewiring.eval.d0_diagnostic import is_binary, to_seconds
    from rewiring.eval.s1_scorer import split_indices

    df = task.get_table("train").df
    t = to_seconds(df[task.time_col].to_numpy())
    y = df[task.target_col].to_numpy(dtype=float)
    ent = df[task.entity_col].to_numpy().astype(np.int64)
    gap = int(pd.Timedelta(task.timedelta).total_seconds())
    s_idx, r_idx, q = split_indices(t, cfg["slice_frac"], gap)
    info = {"n_train": int(len(t)), "n_slice": int(len(s_idx)), "n_rest": int(len(r_idx)),
            "n_gap": int(len(t) - len(s_idx) - len(r_idx)), "q": q, "gap_s": gap, "label_end": q + gap}
    if smoke:
        s_idx = np.sort(rng_smoke.choice(s_idx, size=min(smoke, len(s_idx)), replace=False))
        r_idx = np.sort(rng_smoke.choice(r_idx, size=min(smoke, len(r_idx)), replace=False))
    return dict(name=name, t=t, y=y, ent=ent, u=G.offsets[task.entity_table] + ent, s_idx=s_idx, r_idx=r_idx,
                binary=is_binary(y), info=info)


def iterate(G, text, cfg, T, idx, scaler, rng, fn, log, tag):
    """idx örneklerini t sırasıyla işler; aynı t'deki örnekler Context paylaşır."""
    import time

    from rewiring.eval.s1_scorer import Context, pair_features

    order = idx[np.argsort(T["t"][idx], kind="stable")]
    ctx, t0 = None, time.time()
    for n, i in enumerate(order):
        ti = int(T["t"][i])
        if ctx is None or ctx.t != ti:
            ctx = Context(G, ti, cfg["recent_days"] * 86400, scaler, cfg["ppr_alpha"], cfg["ppr_steps"])
        cand, phi, raw = pair_features(ctx, int(T["u"][i]), text, cfg["cand_cap"], rng, cfg["candidates"])
        fn(i, ctx, cand, phi, raw)
        if (n + 1) % 1000 == 0:
            r = (time.time() - t0) / (n + 1)
            log(f"    {tag}: {n + 1}/{len(order)} ({r * 1000:.0f} ms/örnek, kalan ~{r * (len(order) - n - 1) / 60:.1f} dk)")


def slice_samples(G, text, cfg, T, scaler, log):
    samples = []
    rng = np.random.default_rng(cfg["seeds"]["candidates"])

    def fn(i, ctx, cand, phi, raw):
        tu = G.type[T["u"][i]]
        lu = ctx.local(np.array([T["u"][i]]))[0]
        ct = G.type[cand]
        lc = ctx.local(cand) if len(cand) else cand
        samples.append(dict(t=int(T["t"][i]), y=float(T["y"][i]), phi=phi, ctype=ct.astype(np.int64),
                            Sz_u=ctx.Sz[tu][lu], Sz_c=[ctx.Sz[r][lc[ct == r]] for r in range(len(G.real))]))

    iterate(G, text, cfg, T, T["s_idx"], scaler, rng, fn, log, f"{T['name']} dilim")
    return samples


def rest_blocks(G, text, cfg, T, scaler, scorers, log):
    from rewiring.eval.s1_scorer import base_vector, block, select_top

    m, nr = cfg["m"], cfg["n_random"]
    rng = np.random.default_rng(cfg["seeds"]["candidates"] + 1)
    rrng = np.random.default_rng(cfg["seeds"]["random_rule"])
    names = [f"random{j}" for j in range(nr)] + list(cfg["rules"]) + ["all"] + list(scorers)
    rows = {k: [] for k in ["i", "base", "ncand"] + names}

    def fn(i, ctx, cand, phi, raw):
        rows["i"].append(i)
        rows["base"].append(base_vector(ctx, int(T["u"][i])))
        rows["ncand"].append(len(cand))
        for j in range(nr):
            sel = cand if len(cand) <= m else np.sort(rrng.choice(cand, size=m, replace=False))
            rows[f"random{j}"].append(block(ctx, sel))
        rows["walks_high"].append(block(ctx, select_top(raw["walks"], cand, m)))
        rows["ppr_high"].append(block(ctx, select_top(raw["ppr"], cand, m)))
        rows["all"].append(block(ctx, cand))
        for name, sc in scorers.items():
            rows[name].append(block(ctx, select_top(sc(phi), cand, m)))

    iterate(G, text, cfg, T, T["r_idx"], scaler, rng, fn, log, f"{T['name']} kalan")
    return {k: np.array(v) for k, v in rows.items()}


def analyse(cfg, T, Z, E, log) -> dict:
    from rewiring.eval.d0_diagnostic import fit_predict, metric, paired_gain_ci, sign

    i = Z["i"]
    t, y, ent = T["t"][i], T["y"][i], T["ent"][i]
    binary = T["binary"]
    f, e = np.where(t < E)[0], np.where(t >= E)[0]
    rnd = [f"random{j}" for j in range(cfg["n_random"])]
    methods = [k for k in Z if k not in ("i", "base", "ncand")]
    preds, fitm = {}, {}
    for name in ["base"] + methods:
        X = Z["base"] if name == "base" else np.hstack([Z["base"], Z[name]])
        pf, pe = fit_predict(X[f], y[f], X[e], binary, cfg["probe"], cfg["seeds"]["probe"])
        preds[name], fitm[name] = pe, metric(y[f], pf, binary)
    ev = {n: metric(y[e], p, binary) for n, p in preds.items()}
    ev["random"] = float(np.mean([ev[r] for r in rnd]))
    fitm["random"] = float(np.mean([fitm[r] for r in rnd]))
    ci = lambda a, b: paired_gain_ci(y[e], preds[a], b, ent[e], binary, cfg["n_boot"], cfg["seeds"]["bootstrap"])
    gains = {}
    for name in methods:
        if name in rnd:
            continue
        g, lo, hi = ci(name, [preds[q] for q in rnd])
        gains[name] = {"gain": g, "ci": [lo, hi]}
    nb, nlo, nhi = ci("base", [preds[q] for q in rnd])
    vs_rules, verdict = {}, {}
    for s in [m for m in methods if m == "own" or m == "joint"]:
        dw = ci(s, preds["walks_high"])
        dp = ci(s, preds["ppr_high"])
        vs_rules[s] = {"walks_high": {"gain": dw[0], "ci": [dw[1], dw[2]]},
                       "ppr_high": {"gain": dp[0], "ci": [dp[1], dp[2]]}}
        sw, sp_ = sign(dw[1], dw[2]), sign(dp[1], dp[2])
        rel = "iyi" if (sw == 1 and sp_ == 1) else ("kötü" if (sw == -1 or sp_ == -1) else "denk")
        verdict[s] = {"level1": sign(*gains[s]["ci"]) == 1, "vs_rules": rel}
    res = {"binary": binary, "E": int(E), "n_fit": int(len(f)), "n_eval": int(len(e)),
           "ncand_median": float(np.median(Z["ncand"])), "ncand_zero_frac": float(np.mean(Z["ncand"] == 0)),
           "eval": ev, "fit": fitm, "neighbors_vs_base": {"gain": -nb, "ci": [-nhi, -nlo]},
           "gains": gains, "vs_rules": vs_rules, "verdict": verdict}
    log(f"  {T['name']}: base {ev['base']:.3f} random {ev['random']:.3f} | "
        + " ".join(f"{k} {g['gain']:+.3f}[{g['ci'][0]:+.3f},{g['ci'][1]:+.3f}]" for k, g in gains.items()))
    return res


def combined(res: dict) -> dict:
    out = {}
    for v in ["own", "joint"]:
        vs = [r["verdict"][v] for r in res.values() if v in r["verdict"]]
        n1 = sum(x["level1"] for x in vs)
        bad = any(x["vs_rules"] == "kötü" for x in vs)
        if n1 >= 2 and not bad:
            out[v] = "1: Aşama B'ye geç"
        elif n1 <= 1:
            out[v] = "2: scorer başarısız (bu kurulumla)"
        else:
            out[v] = "3: kullanıcıyla yorumlanır"
    return out


def _c(g):
    lo, hi = g["ci"]
    return f"{g['gain']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def render(cfg, summary) -> str:
    from datetime import datetime, timezone

    d = lambda s: datetime.fromtimestamp(s, tz=timezone.utc).date().isoformat()
    L = ["# S1 edge scorer — Aşama A (rel-f1)", "",
         "Ön-kayıt: `docs/s1_scorer_protocol.md`. G = metrik(base+yöntem) − metrik(base+random), kalan kısmın eval "
         "bölümünde; %95 CI entity cluster bootstrap.", "", "## Bölmeler", "",
         "| görev | train | dilim | boşluk | kalan | dilim sonu q₃₀ | eval başlangıcı E | probe fit/eval |",
         "|---|---|---|---|---|---|---|---|"]
    for tn, r in summary["tasks"].items():
        s = summary["splits"][tn]
        L.append(f"| {tn} | {s['n_train']} | {s['n_slice']} | {s['n_gap']} | {s['n_rest']} | {d(s['q'])} | "
                 f"{d(r['E'])} | {r['n_fit']}/{r['n_eval']} |")
    L += ["", "## Scorer eğitimi", ""]
    for k, v in summary["scorers"].items():
        L.append(f"- `{k}`: en iyi epoch {v['best_epoch']} / koşulan {v['epochs_run']}, holdout loss "
                 f"{v['holdout_loss']:.4f}, fit {v['n_fit']}, holdout {v['n_hold']}")
    for tn, r in summary["tasks"].items():
        met = "AUROC" if r["binary"] else "ρ"
        L += ["", f"## {tn} ({met}; medyan aday {r['ncand_median']:.0f}, adaysız örnek oranı "
                  f"{r['ncand_zero_frac']:.2f})", "",
              f"base {r['eval']['base']:.3f} (fit {r['fit']['base']:.3f}); random {r['eval']['random']:.3f} "
              f"(fit {r['fit']['random']:.3f}); komşu kazancı (random − base) {_c(r['neighbors_vs_base'])}", "",
              "| yöntem | eval | fit | G (random'a karşı) |", "|---|---|---|---|"]
        for k, g in r["gains"].items():
            L.append(f"| {k} | {r['eval'][k]:.3f} | {r['fit'][k]:.3f} | {_c(g)} |")
        for s, vr in r["vs_rules"].items():
            v = r["verdict"][s]
            L.append("")
            L.append(f"- `{s}` − walks_high {_c(vr['walks_high'])}; − ppr_high {_c(vr['ppr_high'])} → Seviye 1: "
                     f"**{'evet' if v['level1'] else 'hayır'}**, basit kurallara göre: **{v['vs_rules']}**")
    L += ["", "## Birleşik sonuç (ön-kayıt §7)", ""]
    for k, v in summary["combined"].items():
        L.append(f"- `{k}`: **{v}**")
    L += ["", "## Görevler arası (betimsel)", "", "| hedef görev | " + " | ".join(
        f"from_{t}" for t in cfg["tasks"]) + " |", "|---|" + "---|" * len(cfg["tasks"])]
    for tn, r in summary["tasks"].items():
        cells = [(_c(r["gains"][f"from_{s}"]) if f"from_{s}" in r["gains"] else "(own)") for s in cfg["tasks"]]
        L.append(f"| {tn} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_DIR / "configs/diagnostic/s1.yaml"))
    ap.add_argument("--smoke", type=int, default=0, help="görev başına dilim/kalan örnek sayısı (yalnızca hat testi)")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if "base_config" in cfg:   # S1b: yalnızca farkları yazar, gerisi temel config'ten
        base = yaml.safe_load((REPO_DIR / cfg.pop("base_config")).read_text())
        cfg = {**base, **cfg}
    cfg.setdefault("candidates", "two_hop")

    from relbench import load_dataset

    from rewiring.eval.d0_diagnostic import to_seconds
    from rewiring.eval.s1_scorer import EntityGraph, eval_cut, feature_names, fit_scaler, train_scorer

    out = REPO_DIR / ("results/_smoke/s1" if a.smoke else cfg["output"]["root"])
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "log.txt")
    log(f"=== S1 başladı; smoke={a.smoke}")
    ds = load_dataset(cfg["dataset"])
    db = ds.get_db()
    val_ts = int(to_seconds(np.array([np.datetime64(ds.val_timestamp)]))[0])
    G = EntityGraph(db)
    log(f"varlık grafı: gerçek {G.real} ({G.n} düğüm); bağ {G.link}; {len(G.ea)} zamanlı kenar; "
        f"adaylar {cfg['candidates']}, öznitelikler {feature_names(G, cfg['candidates'])}")
    text = embed_text(db, G, cfg["text_model"])
    rng_smoke = np.random.default_rng(0)
    T = {n: prep_task(n, ds.load_task(n), G, cfg, rng_smoke, a.smoke) for n in cfg["tasks"]}
    for n, Ti in T.items():
        assert Ti["info"]["label_end"] <= val_ts
        log(f"  {n}: {Ti['info']}")
    L_end = max(Ti["info"]["label_end"] for Ti in T.values())

    # Geçiş 1: yalnızca dilim
    scalers, slices = {}, {}
    for n, Ti in T.items():
        scalers[n] = fit_scaler(G.summaries(Ti["info"]["q"], cfg["recent_days"] * 86400)[0])
        slices[n] = slice_samples(G, text, cfg, Ti, scalers[n], log)
        log(f"  {n}: dilim örnekleri {len(slices[n])}, medyan aday "
            f"{np.median([len(s['phi']) for s in slices[n]]):.0f}")
    scfg, seed = cfg["scorer"], cfg["seeds"]["scorer"]
    nt = len(G.real)
    ds_of = lambda n, ss: {n: dict(samples=ss, binary=T[n]["binary"], slice_end=T[n]["info"]["q"])}
    scorers, sinfo = {}, {}
    frng = np.random.default_rng(cfg["seeds"]["fractions"])
    for n in T:
        scorers[(n, "own")], sinfo[f"{n}/own"] = train_scorer(ds_of(n, slices[n]), nt, scfg, seed, log)
        for fr in scfg["fractions"]:
            k = int(round(len(slices[n]) * fr))
            sub = [slices[n][j] for j in np.sort(frng.choice(len(slices[n]), size=k, replace=False))]
            tag = f"own_{int(fr * 100)}"
            scorers[(n, tag)], sinfo[f"{n}/{tag}"] = train_scorer(ds_of(n, sub), nt, scfg, seed, log)
    joint_ds = {n: ds_of(n, slices[n])[n] for n in T}
    scorers[("*", "joint")], sinfo["joint"] = train_scorer(joint_ds, nt, scfg, seed, log)
    del slices

    # Geçiş 2: kalan
    summary = {"splits": {n: Ti["info"] for n, Ti in T.items()}, "scorers": sinfo, "tasks": {}}
    for n, Ti in T.items():
        use = {"own": scorers[(n, "own")], "joint": scorers[("*", "joint")]}
        for fr in scfg["fractions"]:
            use[f"own_{int(fr * 100)}"] = scorers[(n, f"own_{int(fr * 100)}")]
        for o in T:
            if o != n:
                use[f"from_{o}"] = scorers[(o, "own")]
        Z = rest_blocks(G, text, cfg, Ti, scalers[n], use, log)
        np.savez(out / f"rest_{n}.npz", **Z)
        E = eval_cut(Ti["t"][Ti["r_idx"]], cfg["eval_quantile"], L_end)
        assert E >= L_end
        summary["tasks"][n] = analyse(cfg, Ti, Z, E, log)
    summary["combined"] = combined(summary["tasks"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    (out / "report.md").write_text(render(cfg, summary), encoding="utf-8")
    log(f"=== bitti; birleşik: {summary['combined']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
