"""Yapı deneyi: V0, filtreleme, atomic route, Cheng & Luo ve hepsi birlikte — eşit bütçede. Ön-kayıt:
docs/structure_protocol.md. Cheng & Luo uyarlamasının ayrıntısı: docs/cheng_luo_baseline.md.

Her (görev, kol, seed) ayrı OS sürecinde koşar (legacy dersi). Çıktı `<root>/<görev>/<kol>/seed<N>.json`; varsa
atlanır, kesilen koşu aynı komutla devam eder. Eğitim V0 sürücüsüyle (`scripts/run_baseline.py`) aynıdır (Adam,
lr, bs, epoch, max_steps, val metriğine göre en iyi epoch); kapılı kollarda kapı eşiği de val'de epoch ile birlikte
seçilir (C&L `train.py`). GNN değerleri `configs/<veri seti>/<görev>.yaml`'dan, yöntem değerleri
`configs/structure/*.yaml`'dan okunur.

    python scripts/run_structure.py --config configs/structure/rel-f1.yaml            # bütün koşular
    python scripts/run_structure.py --config configs/structure/rel-f1.yaml --probe    # süre ve GPU belleği ölçümü
    python scripts/analyse_structure.py                                               # analiz

Çıkış: 0 tamam · 1 eksik koşu · 3 bozuk sonuç (`_invalid/` altına yazılır) · 5 koruma (kilitsiz config).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO_DIR = Path(__file__).resolve().parent.parent
EXIT_SANITY, EXIT_GUARD = 3, 5
PROBE_ARMS, PROBE_STEPS, PROBE_SEED = ("v0", "full"), 8, 101   # ölçüm; sonuç üretmez


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")
    os.replace(tmp, path)


def git_state() -> dict:
    g = lambda *a: subprocess.run(["git", *a], cwd=REPO_DIR, capture_output=True, text=True).stdout.strip()
    return {"commit": g("rev-parse", "HEAD"), "dirty": bool(g("status", "--porcelain", "--untracked-files=no", "--", "src", "scripts", "configs"))}


class Setup:
    def __init__(self, cfg_path: Path):
        self.cfg_path = cfg_path
        self.cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        self.root = REPO_DIR / self.cfg["output"]["root"]
        self.seeds = list(self.cfg["seeds"])

    def gnn_cfg_path(self, task: str) -> Path:
        return REPO_DIR / self.cfg["gnn_config"].format(task=task)

    def gnn_cfg(self, task: str) -> dict:
        return deep_merge(yaml.safe_load(self.gnn_cfg_path(task).read_text(encoding="utf-8")), self.cfg.get("gnn_overrides"))

    def cl_cfg(self, arm: str) -> dict:
        return deep_merge(self.cfg["cl"], self.cfg["arms"][arm])

    def out(self, task: str, arm: str, seed: int) -> Path:
        return self.root / task / arm / f"seed{seed}.json"

    def invalid_out(self, task: str, arm: str, seed: int) -> Path:
        return self.root / "_invalid" / task / arm / f"seed{seed}.json"

    def guard(self) -> list[str]:
        errs = []
        if self.cfg.get("status") != "locked":
            errs.append(f"{self.cfg_path.name}: status={self.cfg.get('status')!r} — config kilitlenmeden koşulmaz "
                        "(docs/structure_protocol.md)")
        if not self.cfg.get("smoke"):
            for t in self.cfg["tasks"]:
                if yaml.safe_load(self.gnn_cfg_path(t).read_text(encoding="utf-8")).get("pilot_sampler") != "fixed":
                    errs.append(f"{self.gnn_cfg_path(t).relative_to(REPO_DIR)}: `pilot_sampler: fixed` yok")
        return errs


# --------------------------------------------------------------------------------------------------------------
# Tek koşu (ayrı süreç)
# --------------------------------------------------------------------------------------------------------------

def threshold_selection(scores: dict, higher_is_better: bool):
    """{eşik: skor} → (en iyi eşik, skor). Eşitlikte küçük eşik (listede önce gelen) kalır."""
    best_t, best_s = None, None
    for t, s in scores.items():
        if best_s is None or (s > best_s if higher_is_better else s < best_s):
            best_t, best_s = t, s
    return best_t, best_s


def sanity_curve(scores: list[float], is_auc: bool) -> list[float]:
    """Akıl sağlığı denetimine giden val eğrisi. Kapılar her şeyi kapatırsa tahmin sabittir ve AUROC tam 0.5 tekrar
    eder: bu yöntemin meşru bir sonucudur, bozuk hesap değildir; tekrar sayılmasın diye ayrıştırılır."""
    return [s + 1e-9 * i if is_auc and s == 0.5 else s for i, s in enumerate(scores, 1)]


def run_one(S: Setup, task_name: str, arm: str, seed: int, probe: bool = False) -> dict:
    import torch
    from torch.nn import BCEWithLogitsLoss, L1Loss
    from torch_frame.config.text_embedder import TextEmbedderConfig
    from torch_geometric.seed import seed_everything

    from relbench import load_dataset
    from relbench.base import Table, TaskType
    from relbench.modeling.graph import get_node_train_table_input

    from rewiring.backbones.structural_optimizer import StructuralOptimizer
    from rewiring.data.missing import make_graph, stable_stype_proposal
    from rewiring.data.temporal_sampler import TemporalHeteroLoader
    from rewiring.data.text_embedder import GloveTextEmbedding
    from rewiring.eval.run_sanity import check_run, longest_identical_run
    from rewiring.filtering.gates import anneal_tau
    from rewiring.rewiring.templates import TemplateFields, fk_fields, manifest, template_fields_names
    from rewiring.training.device import get_device

    C = S.gnn_cfg(task_name)
    cl = S.cl_cfg(arm)
    seed_everything(seed)
    device = torch.device(S.cfg["device"]) if S.cfg.get("device") else get_device()
    dataset = load_dataset(S.cfg["dataset"])
    task = dataset.load_task(task_name)
    assert task.task_type in (TaskType.BINARY_CLASSIFICATION, TaskType.REGRESSION)
    db = dataset.get_db()
    text_dim = C["data"]["text_dim"]
    data, col_stats_dict, _ = make_graph(
        db, col_to_stype_dict=stable_stype_proposal(db),
        text_embedder_cfg=TextEmbedderConfig(text_embedder=GloveTextEmbedding(device="cpu", out_dim=text_dim),
                                             batch_size=256),
        cache_root=(REPO_DIR / C["data"]["cache_dir"]).resolve() / f"{S.cfg['dataset']}{f'_txt{text_dim}' if text_dim else ''}",
        remove_columns=task.hidden_columns(), train_cutoff=dataset.val_timestamp,
        strategy=C["data"]["missing"]["strategy"])
    del db
    fields = fk_fields(data)
    entity = task.entity_table

    def head_rows(tbl, n):
        return Table(df=tbl.df.iloc[:n].reset_index(drop=True), fkey_col_to_pkey_table=tbl.fkey_col_to_pkey_table,
                     pkey_col=tbl.pkey_col, time_col=tbl.time_col)

    tables = {"train": task.get_table("train"), "val": task.get_table("val"),
              "test": task.get_table("test", mask_input_cols=False)}
    if S.cfg.get("smoke_rows"):
        tables["val"] = head_rows(tables["val"], S.cfg["smoke_rows"])
        tables["test"] = head_rows(tables["test"], S.cfg["smoke_rows"])

    L = C["model"]["num_layers"]
    loaders = {}
    for sp, tbl in tables.items():
        ti = get_node_train_table_input(table=tbl, task=task)
        loaders[sp] = TemporalHeteroLoader(
            data, num_neighbors=[int(C["sampler"]["num_neighbors"] / 2**i) for i in range(L)], time_attr="time",
            input_nodes=ti.nodes, input_time=ti.time, transform=TemplateFields(ti.transform, entity, fields),
            batch_size=C["train"]["batch_size"], temporal_strategy=C["sampler"]["temporal_strategy"],
            shuffle=(sp == "train"))

    if task.task_type == TaskType.BINARY_CLASSIFICATION:
        loss_fn, tune, hib, clamp = BCEWithLogitsLoss(), "roc_auc", True, None
    else:
        loss_fn, tune, hib = L1Loss(), "nmae", False
        clamp = tuple(float(v) for v in np.percentile(tables["train"].df[task.target_col].to_numpy(), [2, 98]))

    def to_device(batch):
        if device.type == "mps":
            batch = batch.apply(lambda x: x.float() if x.dtype == torch.float64 else x)
        return batch.to(device)

    # GPU tavanı: aşılırsa koşu OOM ile düşer, zincir sürer; Windows'ta paylaşılan belleğe taşıp makine donmaz.
    memc = S.cfg.get("memory") or {}
    gpu = device.type == "cuda"
    if gpu and memc.get("gpu_mem_fraction"):
        torch.cuda.set_per_process_memory_fraction(float(memc["gpu_mem_fraction"]), torch.cuda.current_device())

    def gpu_peak():
        """Son çağrıdan beri tepe (ayrılan, rezerve) GB."""
        if not gpu:
            return None
        v = (torch.cuda.max_memory_allocated(device) / 1e9, torch.cuda.max_memory_reserved(device) / 1e9)
        torch.cuda.reset_peak_memory_stats(device)
        return v

    model = StructuralOptimizer(data, col_stats_dict, channels=C["model"]["channels"], num_layers=L,
                                aggr=C["model"]["aggr"], norm=C["model"]["norm"], out_channels=1,
                                temporal_fields=template_fields_names(fields), cl=cl,
                                trim_layers=bool(memc.get("trim_layers")),
                                checkpoint_encoder=bool(memc.get("checkpoint_encoder"))).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=C["train"]["lr"], weight_decay=float(cl["weight_decay"]))
    thresholds = [float(t) for t in cl["gate_thresholds"]]

    @torch.no_grad()
    def predict_by_threshold(loader, ths):
        """Aynı kapı maskesini veren eşikler tek geçişte değerlendirilir (C&L `validation`)."""
        model.eval()
        groups: dict = {}
        for t in ths:
            groups.setdefault(model.gate_signature(t), []).append(t)
        out = {t: [] for t in ths}
        edge_counts = {}
        for b in loader:
            b = to_device(b)
            for grp in groups.values():
                model.gate_threshold = grp[0]
                p, _ = model(b, entity)
                p = p.view(-1)
                p = (torch.sigmoid(p) if clamp is None else torch.clamp(p, *clamp)).cpu()
                for t in grp:
                    out[t].append(p)
                    for i, c in model.last_edge_counts.items():
                        edge_counts.setdefault(t, {}).setdefault(i, 0)
                        edge_counts[t][i] += c
        return {t: torch.cat(v).numpy() for t, v in out.items()}, edge_counts

    steps_per_epoch = min(len(loaders["train"]), C["train"]["max_steps_per_epoch"])
    total_steps = steps_per_epoch * C["train"]["epochs"]
    warmup = int(round(float(cl["warmup_frac"]) * total_steps))
    max_same = int(S.cfg["sanity"]["max_identical_val_epochs"])

    def train_step(b):
        model.set_tau(anneal_tau(step, total_steps, warmup, cl["hc_tau_start"], cl["hc_tau_end"]))
        b = to_device(b)
        opt.zero_grad()
        p, reg = model(b, entity)
        task_loss = loss_fn(p.view(-1).float(), b[entity].y.float())
        reg_loss = model.regularization(reg)
        loss = task_loss + reg_loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"sonlu olmayan kayıp: {task_name} {arm} seed {seed} adım {step}")
        loss.backward()
        opt.step()
        return float(task_loss.detach()), float(reg_loss.detach())

    if probe:
        secs, step, model_edges = [], 0, 0
        model.train()
        t1 = time.perf_counter()
        for b in loaders["train"]:
            step += 1
            train_step(b)
            model_edges = max(model_edges, sum(model.last_edge_counts.values()))
            secs.append(time.perf_counter() - t1)
            t1 = time.perf_counter()
            if step >= PROBE_STEPS:
                break
        predict_by_threshold(loaders["val"], thresholds)
        val = time.perf_counter() - t1
        s = float(np.median(secs[1:] or secs))
        return {"task": task_name, "arm": arm, "secs_per_step": s, "steps_per_epoch": steps_per_epoch,
                "val_secs": val, "epochs": C["train"]["epochs"], "gpu_peak_gb": gpu_peak(),
                "template_edges_max": model_edges, "n_templates": len(model.templates), "n_routes": len(model.routes),
                "run_hours": (steps_per_epoch * s + val) * C["train"]["epochs"] / 3600}

    best, best_ep, best_t, best_state, curve, step, peaks = None, None, None, None, [], 0, []
    t0 = time.perf_counter()
    for ep in range(1, C["train"]["epochs"] + 1):
        model.train()
        n, sums = 0, {"task": 0.0, "reg": 0.0}
        for b in loaders["train"]:
            step += 1
            task_loss, reg_loss = train_step(b)
            n += 1
            sums["task"] += task_loss
            sums["reg"] += reg_loss
            if n >= C["train"]["max_steps_per_epoch"]:
                break
        preds, _ = predict_by_threshold(loaders["val"], thresholds)
        scores = {t: float(task.evaluate(v, tables["val"])[tune]) for t, v in preds.items()}
        t_ep, s_ep = threshold_selection(scores, hib)
        g = model.gate_report(t_ep)
        curve.append({"epoch": ep, "by_threshold": scores, "best_threshold": t_ep, "score": s_ep,
                      "train_task_loss": sums["task"] / max(n, 1), "train_reg_loss": sums["reg"] / max(n, 1),
                      "tau": float(model.structure_gate.tau), "templates_open": len(g["templates_open"]),
                      "routes_open": len(g["routes_open"])})
        peaks.append(gpu_peak())
        print(f"[{task_name} {arm} seed {seed}] epoch {ep:02d} val_{tune}={s_ep:.4f} (eşik {t_ep}) "
              f"şablon {len(g['templates_open'])}/{g['n_templates']} rota {len(g['routes_open'])}/{g['n_routes']}"
              + (f" gpu_peak={peaks[-1][0]:.2f}/{peaks[-1][1]:.2f}GB" if gpu else ""), flush=True)
        if best is None or (s_ep > best if hib else s_ep < best):   # eşitlikte ilk epoch kalır
            best, best_ep, best_t, best_state = s_ep, ep, t_ep, copy.deepcopy(model.state_dict())
        if longest_identical_run(sanity_curve([c["score"] for c in curve], clamp is None)) > max_same and not S.cfg.get("smoke"):
            print(f"[{task_name} {arm} seed {seed}] val {max_same + 1} epoch bit bit aynı — eğitim kesildi", flush=True)
            break
    secs = time.perf_counter() - t0

    model.load_state_dict(best_state)
    preds, edge_counts = predict_by_threshold(loaders["test"], [best_t])
    pred = preds[best_t]
    test_metrics = {k: float(v) for k, v in task.evaluate(pred, tables["test"]).items()}
    res = {"task": task_name, "arm": arm, "seed": seed, "best_val": best, "best_epoch": best_ep,
           "best_threshold": best_t, "val_curve": curve, "test_metrics": test_metrics, "total_steps": step,
           "train_seconds": secs, "tune_metric": tune, "higher_is_better": hib,
           "gates_at_best": model.gate_report(best_t),
           "test_template_edges": {model.templates[i].name(): c for i, c in edge_counts.get(best_t, {}).items()},
           "templates": manifest(model.templates),
           "test_pred": [round(float(v), 6) for v in pred], "gpu_peak_gb": peaks if gpu else None,
           "n_params": int(sum(p.numel() for p in model.parameters()))}
    if clamp is None:
        res["metric"], res["value"], res["score"] = "roc_auc", test_metrics["roc_auc"], test_metrics["roc_auc"]
    else:
        y = tables["test"].df[task.target_col].to_numpy(dtype=float)
        mae = float(np.mean(np.abs(pred - y)))
        res["metric"], res["value"], res["score"] = "mae", mae, -mae   # pozitif = daha iyi
    res["meta"] = {"git": git_state(), "device": str(device),
                   "device_name": torch.cuda.get_device_name(device) if gpu else None,
                   "cl_config": S.cfg, "cl_arm": cl, "gnn_config": C,
                   "gnn_config_sha256": sha256(S.gnn_cfg_path(task_name)), "cl_config_sha256": sha256(S.cfg_path)}
    res["sanity_errors"] = [] if S.cfg.get("smoke") else check_run(
        pred, sanity_curve([c["score"] for c in curve], clamp is None), test_metrics, clamp, max_same)
    print(f"[{task_name} {arm} seed {seed}] best epoch {best_ep} eşik {best_t}, test {res['metric']}="
          f"{res['value']:.4f} ({secs:.0f} sn)", flush=True)
    return res


# --------------------------------------------------------------------------------------------------------------
# Orkestra
# --------------------------------------------------------------------------------------------------------------

def run_child(cmd: list[str], timeout_h: float) -> int:
    try:
        return subprocess.run(cmd, timeout=float(timeout_h) * 3600).returncode
    except subprocess.TimeoutExpired:   # süreç öldürülmüş durumda
        print(f"[orkestra] {timeout_h} saat sınırı aşıldı, koşu öldürüldü", flush=True)
        return 124


def probe_all(S: Setup, cfg_arg: str) -> int:
    """Her görevde en ucuz ve en pahalı kol için birkaç adım: süre ve GPU belleği. Sonuç üretmez."""
    rows, rc = [], 0
    for task in S.cfg["tasks"]:
        for arm in PROBE_ARMS:
            out = S.root / "_probe" / f"{task}__{arm}.json"
            if not out.exists():
                rc |= int(run_child([sys.executable, str(Path(__file__).resolve()), "--config", cfg_arg, "--task", task,
                                     "--arm", arm, "--seed", str(PROBE_SEED), "--probe"], 1) != 0)
            if out.exists():
                r = json.loads(out.read_text(encoding="utf-8"))
                rows.append(r)
                print(f"[ölçüm] {task} {arm}: {r['secs_per_step']:.2f} sn/adım, koşu ~{r['run_hours']:.2f} sa, "
                      f"GPU tepe {r['gpu_peak_gb']}", flush=True)
            else:
                print(f"[ölçüm] {task} {arm}: BAŞARISIZ", flush=True)
    by = {(r["task"], r["arm"]): r["run_hours"] for r in rows}
    for task in S.cfg["tasks"]:
        if all((task, a) in by for a in PROBE_ARMS):   # filter, atomic ≈ v0; cl ≈ full
            h = len(S.seeds) * (3 * by[task, "v0"] + 2 * by[task, "full"])
            print(f"[ölçüm] {task}: {len(S.seeds)} seed × 5 kol ≈ {h:.1f} saat (kurulum hariç)", flush=True)
    return rc


def orchestrate(S: Setup, cfg_arg: str) -> int:
    errs = S.guard()
    if errs:
        for e in errs:
            print(f"[koruma] {e}", flush=True)
        return EXIT_GUARD
    failed = []
    for task in S.cfg["tasks"]:
        for seed in S.seeds:              # seed dış döngüde: yarıda kalsa da biten seed'lerde kollar eşleşik
            for arm in S.cfg["arms"]:
                out = S.out(task, arm, seed)
                if out.exists():
                    continue
                print(f"[orkestra] {task} {arm} seed {seed}: başlıyor", flush=True)
                t0 = time.perf_counter()
                cmd = [sys.executable, str(Path(__file__).resolve()), "--config", cfg_arg, "--task", task,
                       "--arm", arm, "--seed", str(seed)]
                rc = run_child(cmd, S.cfg["runtime"]["run_timeout_h"])
                ok = rc == 0 and out.exists()
                print(f"[orkestra] {task} {arm} seed {seed}: çıkış {rc}, {'tamam' if ok else 'BAŞARISIZ'} "
                      f"({time.perf_counter() - t0:.0f} sn)", flush=True)
                if not ok:
                    failed.append((task, arm, seed))
    if failed:
        print(f"[orkestra] eksik: {failed}; aynı komutla devam edilebilir.", flush=True)
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/structure/rel-f1.yaml")
    ap.add_argument("--task")
    ap.add_argument("--arm")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    cfg_path = Path(a.config) if Path(a.config).is_absolute() else REPO_DIR / a.config
    S = Setup(cfg_path)
    if a.seed is None:
        return probe_all(S, str(cfg_path)) if a.probe else orchestrate(S, str(cfg_path))
    assert a.task in S.cfg["tasks"] and a.arm in S.cfg["arms"] and (a.probe or a.seed in S.seeds)
    errs = S.guard()
    if errs:
        print("\n".join(errs), flush=True)
        return EXIT_GUARD
    if a.probe:
        write_json_atomic(S.root / "_probe" / f"{a.task}__{a.arm}.json", run_one(S, a.task, a.arm, a.seed, probe=True))
        return 0
    res = run_one(S, a.task, a.arm, a.seed)
    if res["sanity_errors"]:
        write_json_atomic(S.invalid_out(a.task, a.arm, a.seed), res)
        for e in res["sanity_errors"]:
            print(f"[akıl sağlığı] {a.task} {a.arm} seed {a.seed}: {e}", flush=True)
        return EXIT_SANITY
    write_json_atomic(S.out(a.task, a.arm, a.seed), res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
