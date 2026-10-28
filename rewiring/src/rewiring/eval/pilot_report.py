"""Pilot raporu: yalnızca diskteki dosyalardan (plan.json, state.json, koşu klasörleri) üretilir.

Bu yüzden her an — koşu sürerken, çökme sonrası, `--report-only` ile — yeniden üretilebilir;
yarım kalmış koşuların eğrileri de events.jsonl'den okunup çizilir.

Çıktılar: <görev>/report.md, <görev>/figures/*.png, <pilot kökü>/summary.md
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rewiring.training.runlog import now_iso, read_json, read_jsonl  # noqa: E402

OK, CHOSEN, TIED, BAD = "#2b6cb0", "#c05621", "#68a063", "#c53030"


# ---------------------------------------------------------------------------
# veri toplama
# ---------------------------------------------------------------------------
def load_run(run_dir: Path) -> dict:
    status = read_json(run_dir / "status.json")
    result = read_json(run_dir / "result.json")
    events = read_jsonl(run_dir / "events.jsonl")
    if result and result.get("mode") == "train":
        epochs = result["epochs"]
    else:
        epochs = [e for e in events if e.get("event") == "epoch"]
    n_attempts = len(list((run_dir / "attempts").glob("attempt*"))) if (run_dir / "attempts").exists() else 0
    if status is None:
        st = "running/kesildi" if events else "bekliyor"
    elif status.get("status") == "done":
        st = "done"
    else:
        st = f"error:{status.get('kind')}"
    last = events[-1] if events else None
    return {"status": st, "status_raw": status, "result": result, "epochs": epochs,
            "last_event": last, "attempts": n_attempts, "dir": run_dir}


def collect_block(task_dir: Path, block: dict, seeds: List[int]) -> dict:
    bdir = task_dir / "blocks" / block["name"]
    cands = {}
    for c in block["candidates"]:
        cid = c["id"]
        runs = {s: load_run(bdir / "runs" / cid / f"seed{s}") for s in seeds}
        probe = load_run(bdir / "probe" / cid)
        verdict = read_json(bdir / "probe" / cid / "verdict.json")
        cands[cid] = {"params": c["params"], "runs": runs, "probe": probe, "verdict": verdict}
    return {"dir": bdir, "decision": read_json(bdir / "decision.json"), "cands": cands}


def _mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def _sd(xs):
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def cand_scores(cand: dict) -> List[float]:
    return [r["result"]["best_score"] for r in cand["runs"].values()
            if r["result"] and r["result"].get("best_score") is not None]


# ---------------------------------------------------------------------------
# grafikler
# ---------------------------------------------------------------------------
def _short(cid: str) -> str:
    return cid.replace("_", "\n")


def fig_scores(blk: dict, block: dict, metric: str, out: Path) -> Optional[Path]:
    dec = (blk["decision"] or {}).get("decision") or {}
    chosen, tied = dec.get("chosen"), set(dec.get("tied_with_best", []))
    keys = list(block["params"])
    if len(keys) == 2:
        k1, k2 = keys
        v1, v2 = block["params"][k1], block["params"][k2]
        fig, ax = plt.subplots(figsize=(1.6 * len(v2) + 2.5, 1.1 * len(v1) + 2))
        grid = [[float("nan")] * len(v2) for _ in v1]
        for cid, c in blk["cands"].items():
            i, j = v1.index(c["params"][k1]), v2.index(c["params"][k2])
            sc = cand_scores(c)
            grid[i][j] = _mean(sc) if sc else float("nan")
            txt = f"{_mean(sc):.4f}\n±{_sd(sc):.4f}\nn={len(sc)}" if sc else (
                "ertelendi" if c["verdict"] and not c["verdict"].get("feasible") else "—")
            ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                    color="black", fontweight="bold" if cid == chosen else "normal")
            if cid == chosen:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=CHOSEN, lw=3))
            elif cid in tied:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=TIED, lw=2, ls="--"))
        im = ax.imshow(grid, cmap="viridis", aspect="auto")
        fig.colorbar(im, ax=ax, label=f"ortalama best-val {metric}")
        ax.set_xticks(range(len(v2)), [str(v) for v in v2])
        ax.set_yticks(range(len(v1)), [str(v) for v in v1])
        ax.set_xlabel(k2)
        ax.set_ylabel(k1)
        ax.set_title(f"{block['name']}: seed ortalaması (turuncu=seçilen, yeşil kesikli=1-SE eşit)",
                     fontsize=9)
    else:
        fig, ax = plt.subplots(figsize=(max(5, 1.3 * len(blk["cands"])), 4))
        for x, (cid, c) in enumerate(blk["cands"].items()):
            sc = cand_scores(c)
            if not sc:
                ax.text(x, 0.5, "veri yok", transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
                continue
            col = CHOSEN if cid == chosen else (TIED if cid in tied else OK)
            ax.scatter([x] * len(sc), sc, color=col, alpha=.4, s=14)
            ax.errorbar(x, _mean(sc), yerr=_sd(sc) / math.sqrt(len(sc)), fmt="o", color=col,
                        capsize=5, ms=8)
        ax.set_xticks(range(len(blk["cands"])), [_short(c) for c in blk["cands"]], fontsize=8)
        ax.set_ylabel(f"best-val {metric} (nokta=seed, çubuk=ort±SE)")
        ax.set_title(f"{block['name']} (turuncu=seçilen, yeşil=1-SE eşit)", fontsize=9)
        ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def fig_curves(blk: dict, block: dict, key: str, ylabel: str, out: Path) -> Optional[Path]:
    cands = list(blk["cands"].items())
    if not any(r["epochs"] for _, c in cands for r in c["runs"].values()):
        return None
    n = len(cands)
    cols = min(4, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 2.6 * rows), squeeze=False, sharey=True)
    chosen = ((blk["decision"] or {}).get("decision") or {}).get("chosen")
    for ax, (cid, c) in zip(axes.flat, cands):
        series = []
        for seed, r in c["runs"].items():
            ys = [e.get(key) for e in r["epochs"]]
            if not ys:
                continue
            ok = r["status"] == "done"
            ax.plot(range(1, len(ys) + 1), ys, lw=.9, alpha=.6,
                    color=OK if ok else BAD, ls="-" if ok else "--")
            if ok:
                series.append(ys)
        if series:
            L = min(len(s) for s in series)
            ax.plot(range(1, L + 1), [_mean([s[i] for s in series]) for i in range(L)],
                    color="black", lw=1.8)
        ax.set_title(cid + ("  ★" if cid == chosen else ""), fontsize=8,
                     color=CHOSEN if cid == chosen else "black")
        ax.grid(alpha=.3)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.supxlabel("epoch", fontsize=9)
    fig.supylabel(ylabel, fontsize=9)
    fig.suptitle(f"{block['name']} — {ylabel} (ince=seed, kalın=ortalama, kırmızı kesikli=yarım/hatalı)",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out


def fig_resources(blk: dict, block: dict, out: Path) -> Optional[Path]:
    rows = []
    for cid, c in blk["cands"].items():
        eps = [e for r in c["runs"].values() for e in r["epochs"]]
        sec = _mean([e["train_secs"] for e in eps if e.get("train_secs") is not None]) if eps else None
        peaks = [r["result"].get("peak_dev_gb") for r in c["runs"].values() if r["result"]]
        probe_peak = (c["probe"]["result"] or {}).get("peak_dev_gb")
        rows.append((cid, sec, max([p for p in peaks if p] or [probe_peak or 0])))
    if not any(r[1] or r[2] for r in rows):
        return None
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(max(8, 0.9 * len(rows) * 2), 3.6))
    x = range(len(rows))
    a1.bar(x, [r[1] or 0 for r in rows], color=OK)
    a1.set_ylabel("ort. eğitim sn / epoch")
    a2.bar(x, [r[2] or 0 for r in rows], color="#805ad5")
    a2.set_ylabel("tepe cihaz belleği (GB)")
    for a in (a1, a2):
        a.set_xticks(list(x), [_short(r[0]) for r in rows], fontsize=7)
        a.grid(alpha=.3, axis="y")
    fig.suptitle(f"{block['name']} — kaynak kullanımı", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out


def fig_epochs(blk: dict, block: dict, metric: str, out: Path) -> Optional[Path]:
    ed = (blk["decision"] or {}).get("epoch_decision")
    if not ed:
        return None
    stats = ed["stats"]
    es = sorted(stats, key=lambda k: int(k[1:]))
    xs = [int(k[1:]) for k in es]
    ms = [stats[k]["mean"] for k in es]
    se = [stats[k]["std"] / math.sqrt(ed["n_seeds"]) for k in es]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(xs, ms, color=OK, lw=1.8, label="epoch E'deki val (seed ort.)")
    ax.fill_between(xs, [m - s for m, s in zip(ms, se)], [m + s for m, s in zip(ms, se)],
                    color=OK, alpha=.2, label="± SE")
    e_sel = int(ed["chosen"][1:])
    e_best = int(ed["best_by_mean"][1:])
    ax.axvline(e_sel, color=CHOSEN, lw=2, label=f"seçilen E={e_sel}")
    ax.axvline(e_best, color="gray", ls=":", label=f"en iyi ortalama E={e_best}")
    ax.set_xlabel("epoch E")
    ax.set_ylabel(metric)
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)
    ax.set_title(f"{block['name']} — epoch seçimi (1-SE, en küçük E)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# markdown
# ---------------------------------------------------------------------------
def _f(v, nd=4):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def build_task_report(task_dir: Path) -> Path:
    task_dir = Path(task_dir)
    plan = read_json(task_dir / "plan.json")
    if plan is None:
        raise FileNotFoundError(f"{task_dir}/plan.json yok")
    state = read_json(task_dir / "state.json") or {}
    figs = task_dir / "figures"
    figs.mkdir(exist_ok=True)
    seeds = plan["seeds"]

    metric = "skor"
    for b in plan["blocks"]:
        for c in b["candidates"]:
            r = read_json(task_dir / "blocks" / b["name"] / "probe" / c["id"] / "result.json")
            if r and r.get("tune_metric"):
                metric = f"{r['tune_metric']} ({'yüksek' if r['higher_is_better'] else 'düşük'} iyi)"
                break
        if metric != "skor":
            break

    L: List[str] = []
    L += [f"# Pilot raporu — {plan['dataset']} / {plan['task']}", "",
          f"_Otomatik üretildi: {now_iso()} · protokol: `{plan['protocol']}` · "
          f"config sha256: `{plan['config_sha256'][:12]}`_", "",
          f"- **Durum:** {state.get('status', '—')} (çıkış kodu {state.get('exit_code', '—')}) · "
          f"son güncelleme {state.get('updated_at', '—')}",
          f"- **Metrik:** {metric} · **seed'ler:** {seeds} · yalnızca val (test hiç yüklenmedi)",
          f"- **Sabit (tasarım):** {plan['model']} · **eğitim sınırları:** {plan['train']}"]
    if state.get("current"):
        L.append(f"- **Şu an koşan:** `{state['current']['label']}` (deneme {state['current']['attempt']}, "
                 f"{state['current']['since']}'den beri)")
    L.append("")

    L += ["## Blok özeti", "", "| Blok | Durum | Seçilen | Not |", "|---|---|---|---|"]
    blocks_data = {}
    for b in plan["blocks"]:
        blk = collect_block(task_dir, b, seeds)
        blocks_data[b["name"]] = blk
        d = blk["decision"] or {}
        n_done = sum(r["status"] == "done" for c in blk["cands"].values() for r in c["runs"].values())
        n_all = len(blk["cands"]) * len(seeds)
        st = d.get("status") or ("koşuyor" if n_done else "başlamadı")
        note = "; ".join(d.get("warnings", [])) or (f"{n_done}/{n_all} koşu bitti" if st != "decided" else "")
        L.append(f"| {b['name']} | {st} | `{d.get('selected_params', '—')}` | {note} |")
    L.append("")

    for b in plan["blocks"]:
        blk = blocks_data[b["name"]]
        if not any(c["probe"]["status"] != "bekliyor" for c in blk["cands"].values()):
            continue
        d = blk["decision"] or {}
        dec = d.get("decision") or {}
        stats = dec.get("stats", {})
        L += [f"## {b['name']}", "", f"Adaylar: `{b['params']}`", ""]
        if d.get("status") == "deferred":
            L += ["**ERTELENDİ — lokalde koşulamayan aday(lar):**", ""]
            L += [f"- `{k}`: {v}" for k, v in d["deferred"].items()] + [""]

        L += ["| Aday | Probe | Bitti | Ort. | Std | Fark→en iyi | SE | 1-SE eşit | Maliyet (sn) | Tepe GB | Not |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for cid, c in blk["cands"].items():
            sc = cand_scores(c)
            s = stats.get(cid, {})
            v = c["verdict"] or {}
            probe = ("✅" if v.get("feasible") else ("⛔" if v else c["probe"]["status"]))
            done = sum(r["status"] == "done" for r in c["runs"].values())
            errs = [f"seed{sd}:{r['status']}" for sd, r in c["runs"].items()
                    if r["status"].startswith("error")]
            mark = " ★" if cid == dec.get("chosen") else ""
            note = ", ".join(errs)
            if cid in dec.get("excluded", {}):
                note = dec["excluded"][cid]
            L.append(
                f"| `{cid}`{mark} | {probe} | {done}/{len(seeds)} | {_f(_mean(sc) if sc else None)} | "
                f"{_f(_sd(sc) if sc else None)} | {_f(s.get('mean_gap_to_best'))} | {_f(s.get('se_gap'))} | "
                f"{'evet' if s.get('tied_with_best') else ('hayır' if s else '—')} | {_f(s.get('cost'), 1)} | "
                f"{_f(s.get('peak_mem'), 2)} | {note} |")
        L.append("")
        if dec:
            L += [f"**Karar:** `{dec['chosen']}` · en iyi ortalama `{dec['best_by_mean']}` · "
                  f"eşitler {dec['tied_with_best']} · kural: {dec['rule']}", ""]
        ed = d.get("epoch_decision")
        if ed:
            L += [f"**Epoch seçimi:** E = **{ed['chosen'][1:]}** (en iyi ortalama E = "
                  f"{ed['best_by_mean'][1:]}; durma nedenleri: {ed['stop_reasons']})", ""]

        for name, fn in (
            ("scores", lambda p: fig_scores(blk, b, metric, p)),
            ("val_curves", lambda p: fig_curves(blk, b, "score", f"val {metric}", p)),
            ("train_loss", lambda p: fig_curves(blk, b, "train_loss", "train loss", p)),
            ("epochs", lambda p: fig_epochs(blk, b, metric, p)),
            ("resources", lambda p: fig_resources(blk, b, p)),
        ):
            path = figs / f"{b['name']}_{name}.png"
            try:
                made = fn(path)
            except Exception as e:  # tek grafik hatası raporu düşürmesin
                L.append(f"> grafik `{name}` üretilemedi: `{e!r}`")
                continue
            if made:
                L.append(f"![{b['name']} {name}](figures/{path.name})")
        L.append("")

        problems = [(cid, sd, r) for cid, c in blk["cands"].items() for sd, r in c["runs"].items()
                    if r["status"] not in ("done", "bekliyor") or r["attempts"]]
        problems += [(cid, "probe", c["probe"]) for cid, c in blk["cands"].items()
                     if c["probe"]["status"] not in ("done", "bekliyor") or c["probe"]["attempts"]]
        if problems:
            L += ["### Hatalar / yeniden denemeler", "",
                  "| Koşu | Durum | Önceki deneme | Tür / aşama | Mesaj | Son olay | Log klasörü |",
                  "|---|---|---|---|---|---|---|"]
            for cid, sd, r in problems:
                raw = r["status_raw"] or {}
                last = r["last_event"] or {}
                rel = r["dir"].relative_to(task_dir)
                msg = (raw.get("message") or "").replace("|", "/").replace("\n", " ")[:160]
                L.append(f"| `{cid}/{sd}` | {r['status']} | {r['attempts']} | "
                         f"{raw.get('kind', '—')} / {raw.get('stage', '—')} | {msg} | "
                         f"{last.get('event', '—')} @ {last.get('t', '—')} | `{rel}` |")
            L += ["", "Her klasörde: `stderr.log` (traceback), `fault.log` (yerel çökme/askı yığın izi), "
                  "`events.jsonl` (son olaylar + bellek), `status.json`; önceki denemeler `attempts/` altında.", ""]

    L += ["## Dosyalar", "",
          "- `driver.log` — sürücünün insan-okur günlüğü (tüm oturumlar)",
          "- `timeline.jsonl` — sürücü olayları (makine-okur)",
          "- `state.json` — anlık durum · `plan.json` — bu görevin ön-kayıtlı planı",
          "- `blocks/<blok>/decision.json` — dondurulmuş karar (1-SE istatistikleriyle)",
          "- `blocks/<blok>/probe/<aday>/` ve `blocks/<blok>/runs/<aday>/seed<N>/` — koşu klasörleri", ""]
    out = task_dir / "report.md"
    tmp = out.with_suffix(".md.tmp")
    tmp.write_text("\n".join(L), encoding="utf-8")
    tmp.replace(out)
    return out


def build_summary(pilot_root: Path) -> Path:
    pilot_root = Path(pilot_root)
    rows = ["# Pilot özeti (tüm görevler)", "", f"_Otomatik üretildi: {now_iso()}_", "",
            "| Veri seti | Görev | Durum | Bloklar (seçilen / durum) | Güncelleme | Rapor |",
            "|---|---|---|---|---|---|"]
    for plan_path in sorted(pilot_root.glob("*/*/plan.json")):
        tdir = plan_path.parent
        plan = read_json(plan_path) or {}
        state = read_json(tdir / "state.json") or {}
        parts = []
        for b in plan.get("blocks", []):
            d = read_json(tdir / "blocks" / b["name"] / "decision.json") or {}
            if d.get("status") == "decided":
                parts.append(f"{b['name']}: `{d['selected_params']}`")
            elif d.get("status"):
                parts.append(f"{b['name']}: **{d['status']}**")
        rows.append(f"| {plan.get('dataset')} | {plan.get('task')} | {state.get('status', '—')} | "
                    f"{'<br>'.join(parts) or '—'} | {state.get('updated_at', '—')} | "
                    f"[report]({tdir.relative_to(pilot_root).as_posix()}/report.md) |")
    out = pilot_root / "summary.md"
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return out
