"""Final raporun tablolarını ve grafiğini dondurulmuş sonuç dosyalarından üretir; elle sayı girilmez.

    python scripts/make_report_assets.py      # → paper/final_report/generated/{*.tex,effects.pdf}

Kaynak: results/structure/summary.json, results/structure_long/summary.json, results/stage_b/rel-f1/summary_final.json.
Yayınlanan RelBench değerleri: arXiv 2407.20060, Tablo 3–4 (test, RDL).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

REPO_DIR = Path(__file__).resolve().parent.parent
OUT = REPO_DIR / "paper/final_report/generated"
TASKS = ["rel-f1/driver-top3", "rel-f1/driver-dnf", "rel-f1/driver-position", "rel-trial/study-outcome",
         "rel-trial/study-adverse"]
LONG = "rel-trial/study-outcome"
ARMS = ["v0", "filter", "atomic", "cl", "full"]
PUBLISHED = {"rel-f1/driver-top3": "0.755", "rel-f1/driver-dnf": "0.726", "rel-f1/driver-position": "4.022",
             "rel-trial/study-outcome": "0.686", "rel-trial/study-adverse": "44.47"}
BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e7e7e7"


def load(p: str) -> dict:
    return json.loads((REPO_DIR / p).read_text(encoding="utf-8"))


def digits(task: str) -> int:
    return 2 if task.endswith("adverse") else 3


def p_tex(p: float) -> str:
    return "<0.0001" if p < 1e-4 else f"{p:.4f}" if p < 0.01 else f"{p:.2f}"


def table_arms(main: dict, long: dict) -> str:
    rows = []
    for t in TASKS + ["long"]:
        T = long["tasks"][LONG] if t == "long" else main["tasks"][t]
        key = LONG if t == "long" else t
        d = digits(key)
        name = key.split("/")[1] + (" (long)" if t == "long" else "")
        arrow = r"$\downarrow$" if T["metric"] == "mae" else r"$\uparrow$"
        cells = [f"${T['arms'][a]['mean']:.{d}f}{{\\scriptstyle\\pm{T['arms'][a]['std']:.{d}f}}}$" for a in ARMS]
        if t == "long":
            rows.append(r"\midrule")
        rows.append(" & ".join([f"{name} {arrow}", str(T["n_seeds"]), str(T["steps"]), PUBLISHED[key], *cells]) + r"\\")
    return "\n".join(rows) + "\n"


def table_effects(main: dict, long: dict) -> str:
    rows = []
    for t in TASKS + ["long"]:
        T = long["tasks"][LONG] if t == "long" else main["tasks"][t]
        key = LONG if t == "long" else t
        d, x = digits(key), T["primary"]
        name = key.split("/")[1] + (" (long)" if t == "long" else "")
        verdict = {1: "helps", -1: r"\textbf{hurts}", 0: "no difference"}[x["sign"]]
        if t == "long":
            rows.append(r"\midrule")
        rows.append(f"{name} & ${x['mean']:+.{d}f}$ & $[{x['ci'][0]:+.{d}f}, {x['ci'][1]:+.{d}f}]$ & ${p_tex(x['p_t'])}$ & "
                    f"{x['n_positive']}/{x['n']} & {verdict}" + r"\\")
    return "\n".join(rows) + "\n"


def table_gates(main: dict, long: dict) -> str:
    rows = []
    for t in TASKS + ["long"]:
        T = long["tasks"][LONG] if t == "long" else main["tasks"][t]
        key = LONG if t == "long" else t
        cfg = REPO_DIR / "configs" / f"{key}.yaml"
        lr = next(float(x.split(":")[1].split("#")[0]) for x in cfg.read_text(encoding="utf-8").splitlines()
                  if x.strip().startswith("lr:"))
        f = T["arms"]["full"]
        m = lambda v: sum(v) / len(v)
        name = key.split("/")[1] + (" (long)" if t == "long" else "")
        if t == "long":
            rows.append(r"\midrule")
        rows.append(f"{name} & {lr * T['steps']:.2f} & {m(f['templates_open']):.0f}/{f['n_templates']} & "
                    f"{m(f['routes_open']):.1f}/{f['n_routes']}" + r"\\")
    return "\n".join(rows) + "\n"


def table_stage_b(S: dict) -> str:
    names = {"own": "per-task, 2-hop", "joint": "joint, 2-hop", "own_b": r"per-task, $\le$2-hop",
             "joint_b": r"joint, $\le$2-hop"}
    rows = []
    for t in ("driver-top3", "driver-dnf", "driver-position"):
        for i, (s, label) in enumerate(names.items()):
            r = S["tasks"][t][s]
            f = lambda x: f"${x['mean']:+.3f}$" + (r"$^{*}$" if x["sig"] else "")
            rows.append(f"{t if i == 0 else ''} & {label} & {f(r['sel'])} & {f(r['add'])} & {f(r['full'])}" + r"\\")
        rows.append(r"\midrule")
    return "\n".join(rows[:-1]) + "\n"


def figure(main: dict, long: dict) -> None:
    """Her kolun V0'dan farkı, %95 CI. AUROC ve MAE ayrı panellerde: ölçekler karşılaştırılamaz."""
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": INK2, "text.color": INK,
                         "xtick.color": INK2, "ytick.color": INK, "pdf.fonttype": 42})
    panels = [(t, main["tasks"][t], "") for t in TASKS]
    panels.insert(4, (LONG, long["tasks"][LONG], ", long"))
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.3), sharey=True)
    labels = ["filter", "atomic", "cl", "full"]
    for ax, (t, T, extra) in zip(axes.flat, panels):
        for y, a in enumerate(labels):
            x = T["primary"] if a == "full" else T["secondary"][f"{a}-v0"]
            ax.plot(x["ci"], [y, y], color=BLUE, lw=1.6, solid_capstyle="round", zorder=2)
            ax.plot(x["mean"], y, "o", ms=6, mec=BLUE, mfc=BLUE if x["sig"] else "white", mew=1.4, zorder=3)
        ax.axvline(0, color=INK2, lw=0.8, zorder=1)
        ax.set_yticks(range(4), labels)
        ax.set_ylim(3.6, -0.6)
        ax.locator_params(axis="x", nbins=4)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        unit = "MAE reduction" if T["metric"] == "mae" else "AUROC gain"
        ax.set_title(f"{t.split('/')[1]}{extra}", fontsize=8.5, loc="left")
        ax.set_xlabel(f"{unit} over V0", fontsize=7.5, color=INK2)
    fig.tight_layout(w_pad=1.2, h_pad=1.0)
    fig.savefig(OUT / "effects.pdf", metadata={"CreationDate": None})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    m, l = load("results/structure/summary.json"), load("results/structure_long/summary.json")
    b = load("results/stage_b/rel-f1/summary_final.json")
    for name, txt in {"arms": table_arms(m, l), "effects": table_effects(m, l), "gates": table_gates(m, l),
                      "stage_b": table_stage_b(b)}.items():
        (OUT / f"{name}.tex").write_text(txt, encoding="utf-8")
    figure(m, l)


if __name__ == "__main__":
    main()
