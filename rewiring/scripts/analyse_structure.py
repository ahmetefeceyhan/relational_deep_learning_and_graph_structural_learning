"""Yapı deneyinin analizi (docs/structure_protocol.md §5–6): bütün config'leri birlikte okur, eksik koşu varsa yalnızca
tamamlanmış görevleri raporlar. Çıktı: `results/structure/{summary.json,report.md}`.

    python scripts/analyse_structure.py [--configs a.yaml b.yaml ...] [--out results/structure]

Çıkış: 0 bütün görevler tam · 1 eksik var (rapor yine yazılır).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_structure import REPO_DIR, Setup, write_json_atomic  # noqa: E402

from rewiring.eval.structure_stats import SECONDARY, combined, compare  # noqa: E402

DEFAULT = [f"configs/structure/{n}.yaml" for n in ("rel-f1", "rel-trial_outcome", "rel-trial_adverse")]


def collect(cfg_paths: list[str]) -> dict:
    res = {"tasks": {}, "missing": {}, "commits": [], "devices": [], "exploratory": False}
    n_tasks, commits, devices = 0, set(), set()
    for cp in cfg_paths:
        S = Setup(REPO_DIR / cp)
        res["exploratory"] |= bool(S.cfg.get("exploratory"))
        st, arms = S.cfg["stats"], list(S.cfg["arms"])
        for task in S.cfg["tasks"]:
            n_tasks += 1
            key = f"{S.cfg['dataset']}/{task}"
            runs = {a: [json.loads(S.out(task, a, s).read_text(encoding="utf-8")) for s in S.seeds
                        if S.out(task, a, s).exists()] for a in arms}
            miss = {a: len(S.seeds) - len(r) for a, r in runs.items() if len(r) < len(S.seeds)}
            if miss:
                res["missing"][key] = miss
                continue
            every = [r for rs in runs.values() for r in rs]
            commits |= {r["meta"]["git"]["commit"] for r in every}
            devices |= {str(r["meta"]["device_name"] or r["meta"]["device"]) for r in every}
            shas = {(r["meta"]["cl_config_sha256"], r["meta"]["gnn_config_sha256"]) for r in every}
            steps = {r["total_steps"] for r in every}
            assert len(shas) == 1, f"{key}: koşular farklı config'lerle üretilmiş"
            assert len(steps) == 1, f"{key}: adım bütçesi eşit değil {steps}"     # eşit bütçe (§4)
            T = compare({a: np.array([r["score"] for r in rs]) for a, rs in runs.items()}, alpha=st["alpha"],
                        k_primary=st["k_primary"], k_secondary=st["k_secondary"], ci=st["ci"])
            T.update(metric=every[0]["metric"], n_seeds=len(S.seeds), steps=steps.pop(), arms={
                a: {"mean": float(np.mean([r["value"] for r in rs])),
                    "std": float(np.std([r["value"] for r in rs], ddof=1)),
                    "train_seconds": float(np.mean([r["train_seconds"] for r in rs])),
                    "best_epoch": [r["best_epoch"] for r in rs], "best_threshold": [r["best_threshold"] for r in rs],
                    "column_open": [float(np.mean(list(r["gates_at_best"]["column_open_frac"].values() or [1.0]))) for r in rs],
                    "templates_open": [len(r["gates_at_best"]["templates_open"]) for r in rs],
                    "n_templates": rs[0]["gates_at_best"]["n_templates"],
                    "routes_open": [len(r["gates_at_best"]["routes_open"]) for r in rs],
                    "n_routes": rs[0]["gates_at_best"]["n_routes"]} for a, rs in runs.items()})
            res["tasks"][key] = T
    res["commits"], res["devices"], res["n_tasks"] = sorted(commits), sorted(devices), n_tasks
    res["combined"] = None if res["exploratory"] else combined([t["verdict"] for t in res["tasks"].values()], n_tasks)
    return res


def _f(x: dict) -> str:
    return (f"{x['mean']:+.4f} [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}] p={x['p_t']:.4f}, "
            f"{x['n_positive']}/{x['n']} seed +" + (" **✓**" if x["sig"] else ""))


def render(res: dict) -> str:
    L = ["# Yapı deneyi — sonuç", "", "Ön-kayıt: `docs/structure_protocol.md`. Farklar pozitif = daha iyi (MAE işareti "
         "çevrildi), seed eşleştirmeli; ✓ = Bonferroni sonrası p < 0.01 (t-test).", "",
         "**Keşif koşusu** (protokol §9): ana sonuç görüldükten sonra tasarlandı, birleşik karara girmez."
         if res["exploratory"] else f"**Birleşik sonuç:** {res['combined']}", "", f"Commit: {', '.join(c[:7] for c in res['commits'])} · "
         f"cihaz: {', '.join(res['devices'])}", ""]
    for key, m in res["missing"].items():
        L += [f"- EKSİK {key}: {m} (rapora girmedi)"]
    for key, T in res["tasks"].items():
        L += ["", f"## {key} ({T['metric']}, n={T['n_seeds']}, {T['steps']} adım)", "",
              "| kol | test ort. ± std | eğitim (sn) | açık şablon | açık rota |", "|---|---|---|---|---|"]
        for a, v in T["arms"].items():
            L.append(f"| {a} | {v['mean']:.4f} ± {v['std']:.4f} | {v['train_seconds']:.0f} | "
                     f"{np.mean(v['templates_open']):.1f} / {v['n_templates']} | "
                     f"{np.mean(v['routes_open']):.1f} / {v['n_routes']} |")
        if res["exploratory"]:
            L += ["", "| kol | en iyi epoch (medyan, aralık) | kapı eşiği (medyan) | açık kanal oranı |", "|---|---|---|---|"]
            L += [f"| {a} | {np.median(v['best_epoch']):.0f} ({min(v['best_epoch'])}–{max(v['best_epoch'])}) | "
                  f"{np.median(v['best_threshold']):.2f} | {np.mean(v['column_open']):.2f} |" for a, v in T["arms"].items()]
        L += ["", f"- **Birincil, full − v0:** {_f(T['primary'])} → **{T['verdict']}**"]
        L += [f"- {a} − {b}: {_f(T['secondary'][f'{a}-{b}'])}" for a, b in SECONDARY]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=DEFAULT)
    ap.add_argument("--out", default="results/structure")
    a = ap.parse_args()
    res = collect(a.configs)
    out = REPO_DIR / a.out
    write_json_atomic(out / "summary.json", res)
    (out / "report.md").write_text(render(res), encoding="utf-8")
    print(render(res), flush=True)
    return 1 if res["missing"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
