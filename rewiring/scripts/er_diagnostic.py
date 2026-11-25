"""ER tanı deneyi (M1–M3) — ön-kayıt: `docs/er_diagnostic_protocol.md`.

Kullanım (her veri seti ayrı süreçte; uzun koşular kullanıcının kendi terminalinde):
    python scripts/er_diagnostic.py --config configs/diagnostic/er.yaml --dataset rel-f1
    python scripts/er_diagnostic.py --config configs/diagnostic/er.yaml --report      # birleşik rapor

Çıktılar `<output.root>/<veri seti>/`: `pairs_k<k>.npz` (çiftler + kesin R, B², n_c, dereceler),
`m3_k<k>.npz`, `summary.json`, `report.md`, `log.txt`. Kesin ER döngüsü ara kayıtlıdır; yeniden çalıştırınca
kaldığı yerden devam eder. Birleşik rapor: `<output.root>/report.md`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import yaml

REPO_DIR = Path(__file__).resolve().parent.parent


class Log:
    def __init__(self, path: Path):
        self.path, self.t0 = path, time.time()

    def __call__(self, msg: str) -> None:
        import psutil

        rss = psutil.Process().memory_info().rss / 2**30
        free = psutil.virtual_memory().available / 2**30
        line = f"[{time.strftime('%H:%M:%S')} +{time.time() - self.t0:7.1f}s rss {rss:4.1f}G boş {free:4.1f}G] {msg}"
        print(line, flush=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def _exact_er(cer, u, v, out_path: Path, every: int, log) -> dict:
    """Kesin (R, B², n_c) — ara kayıtlı."""
    n = len(u)
    R, B2, NC = np.full(n, np.nan), np.full(n, np.nan), np.full(n, -1, dtype=np.int64)
    start = 0
    part = out_path.with_suffix(".partial.npz")
    if part.exists():
        z = np.load(part)
        if np.array_equal(z["u"], u) and np.array_equal(z["v"], v):
            R, B2, NC, start = z["R"].copy(), z["B2"].copy(), z["NC"].copy(), int(z["done"])
            log(f"  ara kayıttan devam: {start}/{n}")
    t = time.time()
    for i in range(start, n):
        R[i], B2[i], NC[i] = cer.pair(int(u[i]), int(v[i]))
        if (i + 1) % every == 0 or i + 1 == n:
            np.savez(part, u=u, v=v, R=R, B2=B2, NC=NC, done=i + 1)
            rate = (time.time() - t) / (i + 1 - start)
            log(f"  kesin ER {i + 1}/{n}  ({rate:.3f} sn/çift, kalan ~{rate * (n - i - 1) / 60:.1f} dk)")
    return {"R": R, "B2": B2, "NC": NC}


def run_dataset(cfg: dict, name: str) -> None:
    from relbench import load_dataset

    from rewiring.data.anchors import select_anchors
    from rewiring.eval.er_diagnostic import sample_pairs
    from rewiring.solvers.effective_resistance import build_homogeneous_graph
    from rewiring.solvers.er_local import ComponentER, adjacency, rayleigh_bounds

    dcfg = cfg["datasets"][name]
    out = REPO_DIR / cfg["output"]["root"] / name
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "log.txt")
    log(f"=== {name} başladı; config: {json.dumps(dcfg)}")

    dataset = load_dataset(name)
    db = dataset.get_db()
    # Bellek: yalnızca anahtar, zaman ve sayısal sütunlar gerekiyor (M2 öznitelikleri sayısal); metin vb. atılır.
    for tbl in db.table_dict.values():
        keep = {tbl.pkey_col, tbl.time_col, *tbl.fkey_col_to_pkey_table.keys()}
        drop = [c for c in tbl.df.columns if c not in keep and tbl.df[c].dtype.kind not in "fiub"]
        tbl.df = tbl.df.drop(columns=drop)
    log("db yüklendi (sayısal olmayan sütunlar atıldı)")
    tasks = {t: dataset.load_task(t) for t in dcfg["tasks"]}
    entity_tables = {tk.entity_table for tk in tasks.values()}
    if len(entity_tables) != 1:
        raise ValueError(f"görevler farklı varlık tablolarında: {entity_tables}")
    entity_table = entity_tables.pop()
    graph = build_homogeneous_graph(db)
    A = adjacency(graph)
    deg = np.asarray(A.sum(axis=1)).ravel()
    log(f"graf: {graph.n} düğüm, {A.nnz // 2} kenar; varlık tablosu {entity_table}")

    cer = ComponentER(A, method=dcfg["solver"], cg_rtol=cfg["cg"]["rtol"], cg_maxiter=cfg["cg"]["maxiter"],
                      cg_min_size=cfg["cg"]["min_size"])
    lcc = int(cer.sizes.max())
    log(f"bileşen: {cer.n_components}, LCC {lcc} (%{100 * lcc / graph.n:.2f})")
    anchors = select_anchors(graph, entity_table, dcfg["max_anchors"], cfg["seeds"]["anchor"])
    anchor_out_lcc = int(sum(cer.sizes[cer.labels[a]] != lcc for a in anchors))
    log(f"anchor: {len(anchors)} (LCC dışında {anchor_out_lcc})")

    cap = max(1, int(cfg["m3"]["ball_cap_frac"] * graph.n))
    for k in cfg["ks"]:
        pairs_path = out / f"pairs_k{k}.npz"
        if pairs_path.exists():
            log(f"k={k}: {pairs_path.name} var, atlanıyor")
            continue
        log(f"k={k}: aday örnekleme")
        u, v, total = sample_pairs(A, anchors, k, dcfg["pairs_per_k"], cfg["seeds"]["pairs"] + k)
        log(f"k={k}: toplam aday {total}, örneklenen {len(u)}")
        ex = _exact_er(cer, u, v, pairs_path, cfg["checkpoint_every"], log)
        np.savez(pairs_path, u=u, v=v, R=ex["R"], B2=ex["B2"], NC=ex["NC"], deg_u=deg[u], deg_v=deg[v],
                 total=total, n=graph.n)
        pairs_path.with_suffix(".partial.npz").unlink(missing_ok=True)

        m3_path = out / f"m3_k{k}.npz"
        if not m3_path.exists():
            rng = np.random.default_rng(cfg["seeds"]["pairs"] + 100 + k)
            pick = rng.choice(len(u), size=min(dcfg["m3_pairs"], len(u)), replace=False)
            depths = cfg["m3"]["depths"]
            size = np.full((len(pick), len(depths)), -1, dtype=np.int64)
            lo = np.full((len(pick), len(depths)), np.nan)
            hi = np.full((len(pick), len(depths)), np.nan)
            t = time.time()
            for i, p in enumerate(pick):
                for j, d in enumerate(depths):
                    r = rayleigh_bounds(A, int(u[p]), int(v[p]), d, cap)
                    if not r["exceeded"]:
                        size[i, j], lo[i, j], hi[i, j] = r["ball_size"], r["lower"], r["upper"]
                if (i + 1) % 100 == 0:
                    log(f"  M3 {i + 1}/{len(pick)} ({(time.time() - t) / (i + 1):.2f} sn/çift)")
            np.savez(m3_path, pick=pick, depths=np.array(depths), size=size, lower=lo, upper=hi, cap=cap)
    analyse_dataset(cfg, name, out, db, graph, tasks, log, dataset.val_timestamp)


def _features(db, graph, v: np.ndarray, table_of_pair: np.ndarray, cutoff) -> dict:
    """Tablo başına [n_pairs, c] sayısal öznitelik dizisi (PK/FK hariç); sütunu yoksa None.

    Zaman sütunu olan tablolarda zamanı `cutoff`'tan (val_timestamp) sonra/eşit olan satırların öznitelikleri NaN
    yapılır: val/test dönemine ait bilgi alaka ölçümüne girmez."""
    feats = {}
    for t in np.unique(table_of_pair):
        tbl = db.table_dict[t]
        excl = {tbl.pkey_col, *tbl.fkey_col_to_pkey_table.keys()}
        cols = [c for c in tbl.df.columns if c not in excl and tbl.df[c].dtype.kind in "fiub"]
        if not cols:
            feats[t] = None
            continue
        sel = table_of_pair == t
        rows = v[sel] - graph.offsets[t]
        X = np.full((len(v), len(cols)), np.nan)
        for j, c in enumerate(cols):
            X[sel, j] = tbl.df[c].to_numpy(dtype=float, na_value=np.nan)[rows]
        if tbl.time_col is not None:
            late = (tbl.df[tbl.time_col].to_numpy()[rows] >= np.datetime64(cutoff))
            X[np.where(sel)[0][late]] = np.nan
        feats[t] = X
    return feats


def analyse_dataset(cfg, name, out, db, graph, tasks, log, cutoff) -> dict:
    from rewiring.eval.er_diagnostic import bootstrap_delta, m2_verdict, m3_viable, quantile_bins, relevance, spearman

    m2c = cfg["m2"]
    summary = {"dataset": name, "n": int(graph.n), "k": {}}
    for k in cfg["ks"]:
        z = np.load(out / f"pairs_k{k}.npz")
        u, v, R, B2, NC = z["u"], z["v"], z["R"], z["B2"], z["NC"]
        deg_term = 1.0 / z["deg_u"] + 1.0 / z["deg_v"]
        crit = {"R": R, "dRtot_nc": NC * B2 / (1.0 + R)}
        ks = {"total_candidates": int(z["total"]), "pairs": int(len(u)),
              "pairs_outside_lcc": int((NC != NC.max()).sum()),
              "m1": {c: spearman(x, deg_term) for c, x in crit.items()},
              "rho_R_vs_dRtot": spearman(R, crit["dRtot_nc"]), "m2": {}}
        ks["m1_degenerate"] = bool(ks["m1"]["R"] >= cfg["m1"]["degenerate_rho"])
        log(f"k={k} M1: ρ(R, 1/du+1/dv)={ks['m1']['R']:.3f}  ρ(ΔRtot, ·)={ks['m1']['dRtot_nc']:.3f}  "
            f"ρ(R, ΔRtot)={ks['rho_R_vs_dRtot']:.3f}")

        table_of_pair = graph.table_of[v]
        feats = _features(db, graph, v, table_of_pair, cutoff)
        for tname, task in tasks.items():
            train = task.get_table("train").df
            y_ent = train.groupby(task.entity_col)[task.target_col].mean()
            ent = u - graph.offsets[task.entity_table]
            y = y_ent.reindex(ent).to_numpy(dtype=float)
            has = np.isfinite(y)
            idx = np.where(has)[0]
            res = {"pairs_with_label": int(has.sum())}
            for c, x in crit.items():
                xs = x[idx]
                bins = quantile_bins(xs, m2c["n_bins"])
                sub_t, sub_y, sub_a = table_of_pair[idx], y[idx], u[idx]
                sub_f = {t: (None if X is None else X[idx]) for t, X in feats.items()}
                per_bin = []
                for b in range(m2c["n_bins"]):
                    s, cov, per_table = relevance(np.where(bins == b)[0], sub_t, sub_f, sub_y, m2c["min_pairs"])
                    per_bin.append({"bin": b, "relevance": s, "coverage": cov,
                                    "tables": {t: list(vv) for t, vv in per_table.items()}})
                point, lo, hi = bootstrap_delta(bins, sub_a, sub_t, sub_f, sub_y, m2c["min_pairs"],
                                                m2c["n_boot"], cfg["seeds"]["bootstrap"], top=m2c["n_bins"] - 1)
                res[c] = {"bins": per_bin, "delta": point, "ci": [lo, hi], "verdict": m2_verdict(lo, hi)}
                log(f"k={k} M2 {tname} [{c}]: alaka Q1..Q5 = "
                    + " ".join(f"{p['relevance']:.3f}" for p in per_bin)
                    + f"  Δ={point:+.3f} GA[{lo:+.3f}, {hi:+.3f}] → {res[c]['verdict']}")
            ks["m2"][tname] = res

        m3p = out / f"m3_k{k}.npz"
        if m3p.exists():
            m = np.load(m3p)
            pick, depths = m["pick"], m["depths"].tolist()
            exact = R[pick]
            m3 = {"cap": int(m["cap"]), "by_depth": {}}
            for j, d in enumerate(depths):
                ok = m["size"][:, j] >= 0
                gap = (m["upper"][:, j] - m["lower"][:, j]) / exact
                m3["by_depth"][str(d)] = {
                    "share_within_cap": float(ok.mean()),
                    "ball_size_median": float(np.median(m["size"][ok, j])) if ok.any() else None,
                    "ball_size_p90": float(np.percentile(m["size"][ok, j], 90)) if ok.any() else None,
                    "rel_gap_median": float(np.nanmedian(gap[ok])) if ok.any() else None,
                    "bounds_hold": bool(np.all((m["lower"][ok, j] <= exact[ok] * (1 + 1e-6) + 1e-9)
                                               & (exact[ok] <= m["upper"][ok, j] * (1 + 1e-6) + 1e-9))),
                }
                if d == cfg["m3"]["decision_depth"]:
                    viable, share = m3_viable(ok, np.where(ok, gap, np.nan), cfg["m3"]["gap_max"],
                                              cfg["m3"]["share_min"])
                    m3["s3_viable"], m3["share_good"] = viable, share
            ks["m3"] = m3
            log(f"k={k} M3: " + json.dumps(m3["by_depth"]) + f"  S3 tek başına yeterli: {m3.get('s3_viable')}")
        summary["k"][str(k)] = ks
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "report.md").write_text(render_dataset(summary), encoding="utf-8")
    log(f"=== {name} bitti; rapor: {out / 'report.md'}")
    return summary


def _f(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def render_dataset(s: dict) -> str:
    L = [f"# ER tanı deneyi — {s['dataset']}", "", f"Graf: {s['n']} düğüm. Protokol: `docs/er_diagnostic_protocol.md`.", ""]
    for k, ks in s["k"].items():
        L += [f"## k = {k}", "",
              f"Toplam aday {ks['total_candidates']}, örneklenen {ks['pairs']} (LCC dışı {ks['pairs_outside_lcc']}).", "",
              "**M1** — Spearman ρ(ölçüt, 1/d_u + 1/d_v): "
              f"R = {_f(ks['m1']['R'])}, ΔR_tot(n_c) = {_f(ks['m1']['dRtot_nc'])}; ρ(R, ΔR_tot) = {_f(ks['rho_R_vs_dRtot'])}. "
              f"R ≈ derece: **{'evet' if ks['m1_degenerate'] else 'hayır'}**.", "",
              "**M2** — alaka (dilim başına; Q1 = en düşük ER):", "",
              "| Görev | Ölçüt | Q1 | Q2 | Q3 | Q4 | Q5 | Δ (Q5−Q1) | %95 GA | Karar |", "|---|---|---|---|---|---|---|---|---|---|"]
        for tname, res in ks["m2"].items():
            for c in ("R", "dRtot_nc"):
                r = res[c]
                L.append(f"| {tname} | {c} | " + " | ".join(_f(b["relevance"]) for b in r["bins"])
                         + f" | {_f(r['delta'])} | [{_f(r['ci'][0])}, {_f(r['ci'][1])}] | {r['verdict']} |")
        L += ["", "Kapsama (alakası ölçülebilen çift oranı, Q1..Q5): " + "; ".join(
            f"{t}/{c}: " + " ".join(_f(b["coverage"], 2) for b in res[c]["bins"])
            for t, res in ks["m2"].items() for c in ("R",)), ""]
        if "m3" in ks:
            m3 = ks["m3"]
            L += [f"**M3** — yerel top (sınır {m3['cap']} düğüm):", "",
                  "| d | sınır içinde | top medyan | top p90 | göreli aralık medyan | sınırlar tutuyor |", "|---|---|---|---|---|---|"]
            for d, r in m3["by_depth"].items():
                L.append(f"| {d} | {_f(r['share_within_cap'], 2)} | {_f(r['ball_size_median'], 0)} | "
                         f"{_f(r['ball_size_p90'], 0)} | {_f(r['rel_gap_median'])} | {r['bounds_hold']} |")
            L += ["", f"S3 tek başına yeterli (d=karar derinliği): **{m3.get('s3_viable')}** "
                      f"(uygun çift oranı {_f(m3.get('share_good'), 2)}).", ""]
    return "\n".join(L) + "\n"


def combined_report(cfg: dict) -> Path:
    root = REPO_DIR / cfg["output"]["root"]
    sums = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(root.glob("*/summary.json"))]
    L = ["# ER tanı deneyi — birleşik sonuç", "", "Protokol §4 birleşik kuralı: yalnızca k=2 ve k=3'te ve "
         "bütün ölçülen veri setlerinde aynı yönde çıkan sonuç 'tutarlı' sayılır.", "",
         f"Ölçülen veri setleri: {', '.join(s['dataset'] for s in sums)}.", "",
         "| Veri seti | k | M1 R≈derece | Görev | Karar (R) | Karar (ΔR_tot) | M3 S3 yeterli |", "|---|---|---|---|---|---|---|"]
    verdicts = {"R": set(), "dRtot_nc": set()}
    for s in sums:
        for k, ks in s["k"].items():
            for t, res in ks["m2"].items():
                L.append(f"| {s['dataset']} | {k} | {'evet' if ks['m1_degenerate'] else 'hayır'} | {t} | "
                         f"{res['R']['verdict']} | {res['dRtot_nc']['verdict']} | {ks.get('m3', {}).get('s3_viable')} |")
                for c in verdicts:
                    verdicts[c].add(res[c]["verdict"])
    L += ["", "Ölçüt başına görülen kararlar: " + "; ".join(f"{c}: {sorted(v)}" for c, v in verdicts.items()),
          "", "Birleşik kural (§4) bu tabloya elle uygulanır ve sonucu progress.md'ye yazılır.", ""]
    path = root / "report.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dataset")
    g.add_argument("--report", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    if a.report:
        print(combined_report(cfg))
    else:
        if a.dataset not in cfg["datasets"]:
            raise SystemExit(f"{a.dataset} config'te yok")
        run_dataset(cfg, a.dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
