"""Hafta 2 profili: legacy skorlama hattı rel-trial / rel-hm'de hangi aşamada tıkanıyor?

Legacy'de `semantic_topm` skor ısıtması (k=3, m=250, 1000 anchor) iki veri setinde de 4 saat zaman aşımına
takıldı; darboğaz ölçülmedi (`legacy/tasks/kapanis.md` §4, §6). Bu betik aynı hattı (taşındı, legacy ile
eşdeğer: `tests/test_shortcut_injection.py`) aşama aşama ölçer:

    load_db → trim_text → materialize (yalnız semantik) → homogeneous_graph → typed_adjacency
    → [ER: er_lcc → er_laplacian → er_factorize] / [semantik: embeddings]          (anchor'dan bağımsız, bir kez)
    → her anchor sayısı için: khop_candidates → edge_objects → er_score
                              / type_correlations → cosine → corr_score → topm  (anchor'a bağlı)

Her (veri seti, filtre) işi ayrı OS sürecinde, zaman aşımıyla koşar; ölçümler `<root>/<veri seti>/<filtre>.jsonl`'a
anında yazılır (süreç ölse de kalır). Uzun döngüler aşama bütçesini aşınca tahmini toplam süre kaydedilip o işin
daha büyük anchor sayıları atlanır. Bitince `<root>/report.md` yazılır.

Kullanım:  python scripts/profile_scoring.py --config configs/profile/scoring.yaml
Biten işler atlanır (kaldığı yerden devam); yarım kalan işin JSONL'ı `.jsonl.N` olarak saklanıp iş yeniden koşar.
"""

from __future__ import annotations

import argparse
import gc
import subprocess
import sys
from pathlib import Path

import yaml

REPO_DIR = Path(__file__).resolve().parent.parent  # rewiring/

from rewiring.training.profiling import RAM_GUARD_EXIT  # noqa: E402
from rewiring.training.watchdog import watch_path_for  # noqa: E402
from rewiring.training.runlog import describe_returncode, env_snapshot, read_jsonl  # noqa: E402

REQUIRED = {
    "datasets": None, "filters": None, "k": None, "m": None, "anchor_counts": None, "anchor_seed": None,
    "data": ("cache_dir", "missing"),
    "embeddings": ("batch_rows",),
    "runtime": ("stage_budget_minutes", "job_timeout_minutes", "heartbeat_seconds", "sample_seconds",
                "min_free_ram_gb"),
    "output": ("root",),
}


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key, sub in REQUIRED.items():
        if key not in cfg:
            raise ValueError(f"{path}: '{key}' eksik")
        for s in sub or ():
            if s not in cfg[key]:
                raise ValueError(f"{path}: '{key}.{s}' eksik")
    for name, d in cfg["datasets"].items():
        missing = {"task", "text_dim", "max_text_len"} - set(d)
        if missing:
            raise ValueError(f"{path}: datasets.{name} içinde eksik: {sorted(missing)}")
    warn = cfg["runtime"].get("swap_warn_phys_gb")  # isteğe bağlı: yoksa raporda swap işareti yok
    if warn is not None and not float(warn) >= 0:
        raise ValueError(f"{path}: runtime.swap_warn_phys_gb negatif olamaz")
    if list(cfg["anchor_counts"]) != sorted(cfg["anchor_counts"]):
        raise ValueError("anchor_counts artan sırada olmalı (bütçe aşılınca büyükler atlanır)")
    return cfg


def job_path(cfg: dict, dataset: str, filt: str) -> Path:
    return REPO_DIR / cfg["output"]["root"] / dataset / f"{filt}.jsonl"


def _events(path: Path) -> list:
    return read_jsonl(path) if path.exists() else []


def _watch_events(path: Path) -> list:
    """Süreç-dışı bekçinin kayıtları (`<filtre>.watch.jsonl`): heartbeat + ram_guard_exit."""
    return _events(watch_path_for(path))


def _append(path: Path, rec: dict) -> None:
    import json
    import time

    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": round(time.time(), 3), **rec}, ensure_ascii=False) + "\n")


# --- orkestra ---------------------------------------------------------------------------------

def orchestrate(cfg: dict, config_path: Path) -> int:
    failures = 0
    for dataset in cfg["datasets"]:
        for filt in cfg["filters"]:
            path = job_path(cfg, dataset, filt)
            ev = _events(path)
            if any(r["event"] in ("job_end", "job_timeout", "job_ram_guard") for r in ev):
                print(f"[orkestra] {dataset}/{filt}: kayıt var, atlanıyor", flush=True)
                continue
            wpath = watch_path_for(path)
            if path.exists() or wpath.exists():  # yarım kalmış (çökme/kesinti): sakla, yeniden koş
                n = 1
                while path.with_name(f"{path.name}.{n}").exists() or wpath.with_name(f"{wpath.name}.{n}").exists():
                    n += 1
                for q in (path, wpath):
                    if q.exists():
                        q.rename(q.with_name(f"{q.name}.{n}"))
            path.parent.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, str(Path(__file__).resolve()), "--config", str(config_path),
                   "--job", f"{dataset}:{filt}"]
            timeout = cfg["runtime"]["job_timeout_minutes"] * 60
            print(f"[orkestra] {dataset}/{filt}: başlıyor (zaman aşımı {timeout / 60:.0f} dk)", flush=True)
            with open(path.with_suffix(".log"), "a", encoding="utf-8") as lf:
                try:
                    rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=timeout).returncode
                except subprocess.TimeoutExpired:
                    _append(path, {"event": "job_timeout", "timeout_minutes": timeout / 60})
                    print(f"[orkestra] {dataset}/{filt}: ZAMAN AŞIMI (ölçüm kaydı korunuyor)", flush=True)
                    continue
            if rc == RAM_GUARD_EXIT or any(r["event"] == "ram_guard_exit" for r in _watch_events(path)):
                _append(path, {"event": "job_ram_guard", "returncode": rc})
                print(f"[orkestra] {dataset}/{filt}: RAM bekçisi durdurdu (ölçüm kaydı korunuyor)", flush=True)
            elif rc != 0:
                failures += 1
                _append(path, {"event": "job_crash", "returncode": rc, "hint": describe_returncode(rc)})
                print(f"[orkestra] {dataset}/{filt}: ÇÖKTÜ rc={rc} ({describe_returncode(rc)})", flush=True)
            else:
                print(f"[orkestra] {dataset}/{filt}: bitti", flush=True)
    report = write_report(cfg)
    print(f"[orkestra] rapor: {report}", flush=True)
    return 1 if failures else 0


# --- iş (çocuk süreç) -------------------------------------------------------------------------

def run_job(cfg: dict, dataset_name: str, filt: str) -> None:
    from relbench import load_dataset

    from rewiring.data.anchors import select_anchors
    from rewiring.rewiring.shortcut_injection import SEMANTIC_FILTERS, prepare_context, score_candidates
    from rewiring.solvers.effective_resistance import build_homogeneous_graph
    from rewiring.training.profiling import StageBudgetExceeded, StageProfiler

    dcfg, rt = cfg["datasets"][dataset_name], cfg["runtime"]
    prof = StageProfiler(job_path(cfg, dataset_name, filt), stage_budget_s=rt["stage_budget_minutes"] * 60,
                         heartbeat_s=rt["heartbeat_seconds"], sample_s=rt["sample_seconds"],
                         min_free_ram_gb=rt["min_free_ram_gb"])
    prof.context.update(dataset=dataset_name, filter=filt)
    prof.log("job_start", env=env_snapshot(REPO_DIR.parent), config=cfg)
    status = "ok"
    try:
        with prof.stage("load_db"):
            dataset = load_dataset(dataset_name)
            task = dataset.load_task(dcfg["task"])
            db = dataset.get_db()
        prof.log("tables", rows={k: len(v.df) for k, v in db.table_dict.items()},
                 total_rows=sum(len(v.df) for v in db.table_dict.values()), entity_table=task.entity_table)
        if dcfg["max_text_len"]:
            from rewiring.data.text_utils import trim_large_text_columns

            with prof.stage("trim_text"):
                trim_large_text_columns(db, int(dcfg["max_text_len"]))

        data = col_stats_dict = None
        if filt in SEMANTIC_FILTERS:
            from torch_frame.config.text_embedder import TextEmbedderConfig

            from rewiring.data.missing import make_graph, stable_stype_proposal
            from rewiring.data.text_embedder import GloveTextEmbedding

            suffix = f"_txt{dcfg['text_dim']}" if dcfg["text_dim"] else ""
            cache_root = (REPO_DIR / cfg["data"]["cache_dir"]).resolve() / f"{dataset_name}{suffix}"
            with prof.stage("materialize", cache_existed=cache_root.exists()):
                data, col_stats_dict, _ = make_graph(
                    db,
                    col_to_stype_dict=stable_stype_proposal(db),
                    text_embedder_cfg=TextEmbedderConfig(
                        text_embedder=GloveTextEmbedding(device="cpu", out_dim=dcfg["text_dim"]), batch_size=256
                    ),
                    cache_root=cache_root,
                    remove_columns=task.hidden_columns(),
                    train_cutoff=dataset.val_timestamp,
                    strategy=cfg["data"]["missing"]["strategy"],
                )

        with prof.stage("homogeneous_graph"):
            full_graph = build_homogeneous_graph(db)
        prof.log("graph", n_nodes=int(full_graph.n), n_edges_directed=int(full_graph.edge_index.shape[1]))

        ctx = prepare_context(db, filt, data=data, col_stats_dict=col_stats_dict, full_graph=full_graph, prof=prof,
                              embed_batch_rows=cfg["embeddings"]["batch_rows"])
        del data, col_stats_dict
        gc.collect()

        n_entities = int((full_graph.table_of == task.entity_table).sum())
        for n in cfg["anchor_counts"]:
            anchors = select_anchors(full_graph, task.entity_table, n, cfg["anchor_seed"])
            prof.context["n_anchors"] = len(anchors)
            try:
                edges, log = score_candidates(ctx, db, task, cfg["k"], filt, cfg["m"], anchors, prof=prof)
                prof.log("anchors_end", **log)
                del edges
            except (StageBudgetExceeded, MemoryError) as e:
                prof.log("anchors_stopped", reason=type(e).__name__, msg=str(e)[:500],
                         skipped_counts=[c for c in cfg["anchor_counts"] if c > n])
                status = f"stopped_at_{len(anchors)}_anchors"
                break
            finally:
                prof.context.pop("n_anchors", None)
                gc.collect()
            if n >= n_entities:  # daha büyük sayılar aynı anchor kümesini verir
                break
    except (StageBudgetExceeded, MemoryError) as e:
        status = "stopped_in_prepare"
        prof.log("prepare_stopped", reason=type(e).__name__, msg=str(e)[:500])
    prof.log("job_end", status=status)
    prof.close()


# --- rapor ------------------------------------------------------------------------------------

def _n(x) -> str:
    """Binlik ayırıcı nokta (Türkçe)."""
    return f"{x:,}".replace(",", ".") if isinstance(x, int) else str(x)


def _fmt_s(s) -> str:
    if s is None:
        return ""
    return f"{s:.1f} sn" if s < 120 else (f"{s / 60:.1f} dk" if s < 7200 else f"{s / 3600:.1f} sa")


def write_report(cfg: dict) -> Path:
    root = REPO_DIR / cfg["output"]["root"]
    lines = ["# Skorlama hattı profili (Hafta 2)", "",
             f"k={cfg['k']}, m={cfg['m']}, anchor sayıları {cfg['anchor_counts']}, "
             f"aşama bütçesi {cfg['runtime']['stage_budget_minutes']} dk, "
             f"iş zaman aşımı {cfg['runtime']['job_timeout_minutes']} dk.", ""]
    warn = cfg["runtime"].get("swap_warn_phys_gb")
    if warn is not None:
        lines += [f"⚠️ swap = aşama sırasında boş fiziksel RAM {warn} GB altına indi; o aşamanın süresi diski de "
                      "ölçer, algoritma maliyeti olarak okunmamalı.", ""]

    def _swap_note(min_phys) -> str:
        if warn is None or min_phys is None or min_phys >= warn:
            return ""
        return f"⚠️ swap (boş fiziksel RAM en az {min_phys:.2f} GB)"
    for dataset in cfg["datasets"]:
        for filt in cfg["filters"]:
            ev = _events(job_path(cfg, dataset, filt))
            if not ev:
                continue
            wev = _watch_events(job_path(cfg, dataset, filt))
            ev_all = sorted(ev + wev, key=lambda r: r.get("t", 0))  # bekçi kayıtları zaman sırasıyla araya
            end = next((r for r in ev if r["event"] in ("job_end", "job_timeout", "job_crash", "job_ram_guard")), None)
            status = (end.get("status") or end["event"]) if end else "yarım"
            graph = next((r for r in ev if r["event"] == "graph"), {})
            tables = next((r for r in ev if r["event"] == "tables"), {})
            lines += [f"## {dataset} / {filt} — durum: `{status}`", "",
                      f"Satır: {_n(tables.get('total_rows', '?'))} · düğüm: {_n(graph.get('n_nodes', '?'))} · "
                      f"yönlü kenar: {_n(graph.get('n_edges_directed', '?'))}", "",
                      "| Aşama | Anchor | Süre | Tepe RSS (GB) | Aday | Not |", "|---|---|---|---|---|---|"]
            open_stage = None
            for r in ev:
                if r["event"] == "stage_start":
                    open_stage = r
                elif r["event"] in ("stage_end", "stage_abort"):
                    open_stage = None
                    note = ""
                    if r["event"] == "stage_abort":
                        note = f"⛔ {r['error']}"
                        if "est_total_s" in r:
                            note += (f" ({r['what']} {_n(r['done'])}/{_n(r['total'])}; "
                                     f"tahmini toplam {_fmt_s(r['est_total_s'])})")
                    start = next((s for s in reversed(ev[: ev.index(r)]) if s["event"] == "stage_start"
                                  and s["stage"] == r["stage"]), {})
                    # GIL'i tutan aşamada süreç içi örnekleyici tepeyi kaçırabilir; bekçinin gördüğü tepe de alınır
                    mine = [h for h in wev if h["event"] in ("heartbeat", "stage_watch")
                            and "t" in start and h.get("stage_t") == start["t"]]
                    peak = max([r["peak_rss_gb"]] + [h["peak_rss_gb"] for h in mine])
                    phys = [h["min_phys_avail_gb"] for h in mine if "min_phys_avail_gb" in h]
                    note = " ".join(x for x in (note, _swap_note(min(phys) if phys else None)) if x)
                    lines.append(f"| {r['stage']} | {r.get('n_anchors', '')} | {_fmt_s(r['secs'])} | "
                                 f"{peak:.2f} | {_n(start.get('n_candidates', ''))} | {note} |")
            if open_stage is not None:  # zaman aşımı/çökme: son aşama kapanmadı
                hb = [r for r in ev_all if r["event"] == "heartbeat" and r["stage"] == open_stage["stage"]
                      and r.get("stage_t", open_stage.get("t")) == open_stage.get("t")]
                last = hb[-1] if hb else {}
                phys = [h["min_phys_avail_gb"] for h in hb if "min_phys_avail_gb" in h]
                note = " ".join(x for x in (f"⛔ kapanmadı ({status})", _swap_note(min(phys) if phys else None)) if x)
                lines.append(f"| {open_stage['stage']} | {open_stage.get('n_anchors', '')} | "
                             f"≥{_fmt_s(last.get('elapsed_s', 0))} | {last.get('peak_rss_gb', 0):.2f} | | "
                             f"{note} |")
            elif status in ("job_timeout", "job_crash", "job_ram_guard"):
                lines.append(f"| — | | | | | ⛔ {status}: aşamalar arasında kesildi |")
            for r in ev_all:
                if r["event"] == "anchors_end":
                    lines.append(f"\n- {r['n_anchors']} anchor: {_n(r['n_candidates_before_filter'])} aday")
                if r["event"] in ("anchors_stopped", "prepare_stopped"):
                    lines.append(f"\n- Durdu: {r['msg']}")
                if r["event"] == "ram_guard_exit":
                    lines.append(f"\n- RAM bekçisi: `{r['stage']}` aşamasında boş RAM+swap {r['avail_gb']} GB, "
                                 f"süreç RSS {r['rss_gb']} GB")
            lines.append("")
    out = root / "report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--job", help="iç kullanım: '<veri seti>:<filtre>' tek işi bu süreçte koşar")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    config_path = Path(args.config).resolve()
    cfg = load_config(config_path)
    if args.report_only:
        print(write_report(cfg))
        return 0
    if args.job:
        dataset, filt = args.job.split(":")
        run_job(cfg, dataset, filt)
        return 0
    return orchestrate(cfg, config_path)


if __name__ == "__main__":
    raise SystemExit(main())
