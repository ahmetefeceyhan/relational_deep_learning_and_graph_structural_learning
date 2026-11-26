"""D0 tanı deneyi — ön-kayıt: `docs/d0_diagnostic_protocol.md`.

Kullanım:
    python scripts/d0_diagnostic.py --config configs/diagnostic/d0.yaml --dataset rel-f1
    python scripts/d0_diagnostic.py --config configs/diagnostic/d0.yaml --report      # birleşik rapor

Çıktılar `<output.root>/<veri seti>/`: `samples_<görev>.npz` (örnek başına base, kural blokları, target'lar),
`summary.json`, `report.md`, `log.txt`. Örnek dosyası varsa yeniden üretilmez (analiz tekrar koşabilir).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "scripts"))
from er_diagnostic import Log  # noqa: E402

DAY = 86400


def build_samples(cfg, name, task, db, graph, walker, ft, events, val_ts, log, out_path: Path):
    from rewiring.eval.d0_diagnostic import assert_proxy_window, candidates, criteria, select, to_seconds

    dcfg = cfg["datasets"][name]
    d90, d365 = cfg["proxy_days"]["primary"] * DAY, cfg["proxy_days"]["robustness"] * DAY
    train = task.get_table("train").df
    t_all = to_seconds(train[task.time_col].to_numpy())
    ok = np.where(t_all + d90 <= val_ts)[0]
    rng = np.random.default_rng(cfg["seeds"]["samples"])
    pick = ok if len(ok) <= dcfg["n_samples"] else rng.choice(ok, size=dcfg["n_samples"], replace=False)
    pick = pick[np.argsort(t_all[pick], kind="stable")]  # t'ye göre sıralı (görünürlük önbelleği)
    ent = train[task.entity_col].to_numpy()[pick].astype(np.int64)
    tt = t_all[pick]
    y = train[task.target_col].to_numpy(dtype=float)[pick]
    assert_proxy_window(tt, d90, val_ts)
    log(f"  {task_name(task)}: train {len(train)}, uygun {len(ok)}, örnek {len(pick)}")

    off = graph.offsets[task.entity_table]
    ks, rules, m = cfg["ks"], cfg["rules"], cfg["m"]
    crng = np.random.default_rng(cfg["seeds"]["candidates"])
    rrng = np.random.default_rng(cfg["seeds"]["random_rule"])
    base, p90, p365, keep = [], [], [], []
    nr = cfg["n_random"]
    names = [r for r in rules if r != "random"] + [f"random{j}" for j in range(nr)]
    blocks = {k: {r: [] for r in names} for k in ks}
    ncand = {k: [] for k in ks}
    t0 = time.time()
    for i, (e, t) in enumerate(zip(ent, tt)):
        u = off + int(e)
        w = walker.walk(u, int(t), max(ks), cfg["ppr_alpha"])
        if w is None:
            continue
        keep.append(i)
        past = events.count(int(e), int(t) - d90, int(t))
        base.append(np.concatenate([ft.row(u), [walker.degree(np.array([u]), int(t))[0], np.log1p(past)]]))
        p90.append(np.log1p(events.count(int(e), int(t), int(t) + d90)))
        p365.append(np.log1p(events.count(int(e), int(t), int(t) + d365)) if t + d365 <= val_ts else np.nan)
        for k in ks:
            c = candidates(w, u, k, cfg["cand_cap"], crng)
            ncand[k].append(len(c))
            cr = criteria(w, walker, c, k, int(t))
            for r in names:
                rule = "random" if r.startswith("random") else r
                blocks[k][r].append(ft.block(select(rule, c, cr, m, rrng)))
        if (i + 1) % 1000 == 0:
            rate = (time.time() - t0) / (i + 1)
            log(f"    {i + 1}/{len(pick)} ({rate * 1000:.0f} ms/örnek, kalan ~{rate * (len(pick) - i - 1) / 60:.1f} dk)")
    keep = np.array(keep, dtype=np.int64)
    arrays = {"ent": ent[keep], "t": tt[keep], "y": y[keep], "p90": np.array(p90), "p365": np.array(p365),
              "base": np.array(base)}
    for k in ks:
        arrays[f"ncand_k{k}"] = np.array(ncand[k])
        for r in names:
            arrays[f"blk_k{k}_{r}"] = np.array(blocks[k][r])
    np.savez(out_path, **arrays)
    log(f"  örnekler yazıldı: {out_path.name} ({len(keep)} örnek; u görünmediği için atlanan {len(pick) - len(keep)})")


def task_name(task) -> str:
    return type(task).__name__


def analyse_task(cfg, z, log, tname) -> dict:
    from rewiring.eval.d0_diagnostic import agreement, fit_predict, is_binary, metric, paired_gain_ci
    from rewiring.eval.er_diagnostic import spearman

    rules = [r for r in cfg["rules"] if r != "random"]
    res = {"n": int(len(z["t"])), "rho_proxy_task": spearman(z["p90"], z["y"]), "k": {}}
    targets = {"task": (z["y"], is_binary(z["y"])), "proxy90": (z["p90"], False), "proxy365": (z["p365"], False)}
    for k in cfg["ks"]:
        rk = {"ncand_median": float(np.median(z[f"ncand_k{k}"])), "targets": {}}
        for tg, (yv, binary) in targets.items():
            ok = np.isfinite(yv)
            if ok.sum() < 200:
                rk["targets"][tg] = {"skipped": "yetersiz örnek"}
                continue
            idx = np.where(ok)[0]
            ts = z["t"][idx]
            split = np.quantile(ts, cfg["split_quantile"])
            f, e = idx[ts < split], idx[ts >= split]
            if len(f) < 100 or len(e) < 100:
                rk["targets"][tg] = {"skipped": "fit/eval çok küçük"}
                continue
            yv_f, yv_e = yv[f], yv[e]
            preds, fitm = {}, {}
            rnd = [f"random{j}" for j in range(cfg["n_random"])]
            for name in ["base"] + rules + rnd:
                X = z["base"] if name == "base" else np.hstack([z["base"], z[f"blk_k{k}_{name}"]])
                pf, pe = fit_predict(X[f], yv_f, X[e], binary, cfg["probe"], cfg["seeds"]["probe"])
                preds[name], fitm[name] = pe, metric(yv_f, pf, binary)
            ev = {n: metric(yv_e, p, binary) for n, p in preds.items()}
            ev["random"] = float(np.mean([ev[r] for r in rnd]))
            fitm["random"] = float(np.mean([fitm[r] for r in rnd]))
            gains = {}
            for r in rules:
                g, lo, hi = paired_gain_ci(yv_e, preds[r], [preds[q] for q in rnd], z["ent"][e], binary,
                                           cfg["n_boot"], cfg["seeds"]["bootstrap"])
                gains[r] = {"gain": g, "ci": [lo, hi]}
            # komşu kazancı: random çekilişlerinin ortalama metriği − base (base referans; işaret ters çevrilir)
            nb, nlo, nhi = paired_gain_ci(yv_e, preds["base"], [preds[q] for q in rnd], z["ent"][e], binary,
                                          cfg["n_boot"], cfg["seeds"]["bootstrap"])
            nb, nlo, nhi = -nb, -nhi, -nlo
            rk["targets"][tg] = {"binary": binary, "n_fit": int(len(f)), "n_eval": int(len(e)),
                                 "eval": ev, "fit": fitm, "neighbors_vs_base": {"gain": nb, "ci": [nlo, nhi]},
                                 "gains": gains}
            log(f"  {tname} k={k} {tg}: base {ev['base']:.3f} random {ev['random']:.3f} | "
                + " ".join(f"{r} {gains[r]['gain']:+.3f}[{gains[r]['ci'][0]:+.3f},{gains[r]['ci'][1]:+.3f}]"
                           for r in rules))
        tt, tp = rk["targets"].get("task", {}), rk["targets"].get("proxy90", {})
        if "gains" in tt and "gains" in tp:
            rk["agreement"] = agreement({r: tuple(tt["gains"][r]["ci"]) for r in rules},
                                        {r: tuple(tp["gains"][r]["ci"]) for r in rules})
            rk["rank_rho_task_proxy"] = spearman(np.array([tt["gains"][r]["gain"] for r in rules]),
                                                 np.array([tp["gains"][r]["gain"] for r in rules]))
            log(f"  {tname} k={k}: proxy uyumu → {rk['agreement']} (kural sırası ρ={rk['rank_rho_task_proxy']:.2f})")
        res["k"][str(k)] = rk
    return res


def run_dataset(cfg: dict, name: str) -> None:
    from relbench import load_dataset

    from rewiring.eval.d0_diagnostic import CausalWalker, EventIndex, FeatureTables, node_times, to_seconds
    from rewiring.solvers.effective_resistance import build_homogeneous_graph
    from rewiring.solvers.er_local import adjacency

    dcfg = cfg["datasets"][name]
    out = REPO_DIR / cfg["output"]["root"] / name
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "log.txt")
    log(f"=== {name} başladı; config: {json.dumps(dcfg)}")
    dataset = load_dataset(name)
    db = dataset.get_db()
    for tbl in db.table_dict.values():
        keep = {tbl.pkey_col, tbl.time_col, *tbl.fkey_col_to_pkey_table.keys()}
        tbl.df = tbl.df.drop(columns=[c for c in tbl.df.columns if c not in keep and tbl.df[c].dtype.kind not in "fiub"])
    graph = build_homogeneous_graph(db)
    A = adjacency(graph)
    walker = CausalWalker(A, node_times(db, graph))
    ft = FeatureTables(db, graph)
    val_ts = int(to_seconds(np.array([np.datetime64(dataset.val_timestamp)]))[0])
    log(f"graf: {graph.n} düğüm, {A.nnz // 2} kenar; val_timestamp {dataset.val_timestamp}; blok genişliği {ft.width}")
    tasks = {t: dataset.load_task(t) for t in dcfg["tasks"]}
    summary = {"dataset": name, "tasks": {}}
    events = {}
    for tname, task in tasks.items():
        if task.entity_table not in events:
            events[task.entity_table] = EventIndex(db, task.entity_table)
            log(f"proxy kaynakları ({task.entity_table}): {events[task.entity_table].sources} (tablo, FK) çifti")
        path = out / f"samples_{tname}.npz"
        if not path.exists():
            build_samples(cfg, name, task, db, graph, walker, ft, events[task.entity_table], val_ts, log, path)
        summary["tasks"][tname] = analyse_task(cfg, np.load(path), log, tname)
        (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "report.md").write_text(render_dataset(cfg, summary), encoding="utf-8")
    log(f"=== {name} bitti")


def _f(x, nd=3):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}" if nd < 0 else f"{x:.{nd}f}"


def render_dataset(cfg, s: dict) -> str:
    rules = [r for r in cfg["rules"] if r != "random"]
    L = [f"# D0 tanısı — {s['dataset']}", "", "Ön-kayıt: `docs/d0_diagnostic_protocol.md`. G = metrik(base+kural) − "
         "metrik(base+random), eval (zamansal holdout), %95 CI entity cluster bootstrap.", ""]
    for tname, r in s["tasks"].items():
        L += [f"## {tname} (n={r['n']}, ρ(proxy90, task)={_f(r['rho_proxy_task'])})", ""]
        for k, rk in r["k"].items():
            L += [f"### k={k} (medyan aday {rk['ncand_median']:.0f}) — proxy uyumu: **{rk.get('agreement', '—')}**",
                  "", "| target | base | +random | komşu kazancı (random−base) | " + " | ".join(rules) + " |",
                  "|---|---|---|---|" + "---|" * len(rules)]
            for tg, d in rk["targets"].items():
                if "skipped" in d:
                    L.append(f"| {tg} | {d['skipped']} |")
                    continue
                cell = lambda g: f"{g['gain']:+.3f} [{g['ci'][0]:+.3f}, {g['ci'][1]:+.3f}]"
                L.append(f"| {tg} ({'AUROC' if d['binary'] else 'ρ'}; fit {d['n_fit']}/eval {d['n_eval']}) | "
                         f"{d['eval']['base']:.3f} (fit {d['fit']['base']:.3f}) | {d['eval']['random']:.3f} "
                         f"(fit {d['fit']['random']:.3f}) | {cell(d['neighbors_vs_base'])} | "
                         + " | ".join(cell(d["gains"][q]) for q in rules) + " |")
            L.append("")
    return "\n".join(L) + "\n"


def combined_report(cfg: dict) -> Path:
    from rewiring.eval.d0_diagnostic import combined, sign

    root = REPO_DIR / cfg["output"]["root"]
    verdicts, useful, L = {}, {}, ["# D0 tanısı — birleşik sonuç (ön-kayıt §3)", ""]
    for name in cfg["datasets"]:
        p = root / name / "summary.json"
        if not p.exists():
            L.append(f"- {name}: sonuç yok")
            continue
        s = json.loads(p.read_text())
        verdicts[name] = []
        for tname, r in s["tasks"].items():
            for k, rk in r["k"].items():
                v = rk.get("agreement", "—")
                verdicts[name].append(v)
                L.append(f"- {name} / {tname} / k={k}: proxy uyumu **{v}**")
                for q, g in rk["targets"].get("task", {}).get("gains", {}).items():
                    useful.setdefault(q, {}).setdefault((name, tname), {})[k] = sign(*g["ci"])
    L += ["", f"**Birleşik sonuç:** {combined(verdicts) if verdicts else '—'}", "", "## Ölçüt seçimi (§3)", ""]
    for q, d in useful.items():
        good = [f"{n}/{t}" for (n, t), ks in d.items() if len(ks) == len(cfg["ks"]) and all(v == 1 for v in ks.values())]
        L.append(f"- {q}: {'öncelikli girdi (' + ', '.join(good) + ')' if good else 'iki k’de de faydalı olduğu görev yok'}")
    path = root / "report.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_DIR / "configs/diagnostic/d0.yaml"))
    ap.add_argument("--dataset")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.report:
        print(combined_report(cfg))
        return 0
    run_dataset(cfg, a.dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
