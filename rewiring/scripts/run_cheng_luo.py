"""Cheng & Luo (ICML 2026) baseline'ı — V0 ile eşit bütçede. Tasarım: docs/cheng_luo_baseline.md.

Her (görev, kol, seed) ayrı OS sürecinde koşar (legacy dersi). Çıktı `<root>/<görev>/<kol>/seed<N>.json`; varsa
atlanır, kesilen koşu aynı komutla devam eder. Eğitim V0 sürücüsüyle (`scripts/run_baseline.py`) aynıdır (Adam,
lr, bs, epoch, max_steps, val metriğine göre en iyi epoch); Cheng & Luo'dan gelen tek ek: kapı eşiği de val'de
epoch ile birlikte seçilir (C&L `train.py`). GNN değerleri `configs/<veri seti>/<görev>.yaml`'dan, C&L değerleri
`configs/cheng_luo/<veri seti>.yaml`'dan okunur.

    cd rewiring && ../.venv/bin/python scripts/run_cheng_luo.py --config configs/cheng_luo/rel-f1.yaml
    cd rewiring && ../.venv/bin/python scripts/run_cheng_luo.py --config configs/cheng_luo/rel-f1.yaml --analyse

Çıkış: 0 tamam · 1 eksik koşu · 5 koruma (config kilitli değil ya da GNN config'i yeniden sabitlenmemiş).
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
EXIT_GUARD = 5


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
    return {"commit": g("rev-parse", "HEAD"), "dirty": bool(g("status", "--porcelain", "--untracked-files=no"))}


class Setup:
    def __init__(self, cfg_path: Path):
        self.cfg_path = cfg_path
        self.cfg = yaml.safe_load(cfg_path.read_text())
        self.root = REPO_DIR / self.cfg["output"]["root"]
        self.seeds = list(self.cfg["seeds"])

    def gnn_cfg_path(self, task: str) -> Path:
        return REPO_DIR / self.cfg["gnn_config"].format(task=task)

    def gnn_cfg(self, task: str) -> dict:
        return deep_merge(yaml.safe_load(self.gnn_cfg_path(task).read_text()), self.cfg.get("gnn_overrides"))

    def cl_cfg(self, arm: str) -> dict:
        return deep_merge(self.cfg["cl"], self.cfg["arms"][arm])

    def out(self, task: str, arm: str, seed: int) -> Path:
        return self.root / task / arm / f"seed{seed}.json"

    def guard(self) -> list[str]:
        errs = []
        if self.cfg.get("status") != "locked":
            errs.append(f"{self.cfg_path.name}: status={self.cfg.get('status')!r} — config kilitlenmeden koşulmaz "
                        "(docs/cheng_luo_baseline.md §5)")
        if not self.cfg.get("smoke"):
            for t in self.cfg["tasks"]:
                if yaml.safe_load(self.gnn_cfg_path(t).read_text()).get("pilot_sampler") != "fixed":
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


def run_one(S: Setup, task_name: str, arm: str, seed: int) -> dict:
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

    model = StructuralOptimizer(data, col_stats_dict, channels=C["model"]["channels"], num_layers=L,
                                aggr=C["model"]["aggr"], norm=C["model"]["norm"], out_channels=1,
                                temporal_fields=template_fields_names(fields), cl=cl).to(device)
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
    best, best_ep, best_t, best_state, curve, step, reg_log = None, None, None, None, [], 0, []
    t0 = time.perf_counter()
    for ep in range(1, C["train"]["epochs"] + 1):
        model.train()
        n, sums = 0, {"task": 0.0, "reg": 0.0}
        for b in loaders["train"]:
            step += 1
            model.set_tau(anneal_tau(step, total_steps, warmup, cl["hc_tau_start"], cl["hc_tau_end"]))
            b = to_device(b)
            opt.zero_grad()
            p, reg = model(b, entity)
            task_loss = loss_fn(p.view(-1).float(), b[entity].y.float())
            reg_loss = model.regularization(reg)
            loss = task_loss + reg_loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"sonlu olmayan kayıp: {task_name} {arm} seed {seed} epoch {ep}")
            loss.backward()
            opt.step()
            n += 1
            sums["task"] += float(task_loss.detach())
            sums["reg"] += float(reg_loss.detach())
            if n >= C["train"]["max_steps_per_epoch"]:
                break
        preds, _ = predict_by_threshold(loaders["val"], thresholds)
        scores = {t: float(task.evaluate(v, tables["val"])[tune]) for t, v in preds.items()}
        t_ep, s_ep = threshold_selection(scores, hib)
        curve.append({"epoch": ep, "by_threshold": scores, "best_threshold": t_ep, "score": s_ep,
                      "train_task_loss": sums["task"] / max(n, 1), "train_reg_loss": sums["reg"] / max(n, 1),
                      "tau": float(model.structure_gate.tau), "gates": model.gate_report(t_ep)})
        print(f"[{task_name} {arm} seed {seed}] epoch {ep:02d} val_{tune}={s_ep:.4f} (eşik {t_ep}) "
              f"açık şablon {len(curve[-1]['gates']['templates_open'])}/{len(model.templates)}", flush=True)
        if best is None or (s_ep > best if hib else s_ep < best):   # eşitlikte ilk epoch kalır
            best, best_ep, best_t, best_state = s_ep, ep, t_ep, copy.deepcopy(model.state_dict())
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
           "n_params": int(sum(p.numel() for p in model.parameters()))}
    if clamp is None:
        res["metric"], res["value"], res["score"] = "roc_auc", test_metrics["roc_auc"], test_metrics["roc_auc"]
    else:
        y = tables["test"].df[task.target_col].to_numpy(dtype=float)
        mae = float(np.mean(np.abs(pred - y)))
        res["metric"], res["value"], res["score"] = "mae", mae, -mae   # pozitif = daha iyi
    res["meta"] = {"git": git_state(), "device": str(device), "cl_config": S.cfg, "cl_arm": cl, "gnn_config": C,
                   "gnn_config_sha256": sha256(S.gnn_cfg_path(task_name)), "cl_config_sha256": sha256(S.cfg_path)}
    print(f"[{task_name} {arm} seed {seed}] best epoch {best_ep} eşik {best_t}, test {res['metric']}="
          f"{res['value']:.4f} ({secs:.0f} sn)", flush=True)
    return res


# --------------------------------------------------------------------------------------------------------------
# Orkestra ve analiz
# --------------------------------------------------------------------------------------------------------------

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
                rc = subprocess.run(cmd).returncode
                ok = rc == 0 and out.exists()
                print(f"[orkestra] {task} {arm} seed {seed}: çıkış {rc}, {'tamam' if ok else 'BAŞARISIZ'} "
                      f"({time.perf_counter() - t0:.0f} sn)", flush=True)
                if not ok:
                    failed.append((task, arm, seed))
    if failed:
        print(f"[orkestra] eksik: {failed} — analiz yazılmadı; aynı komutla devam edilebilir.", flush=True)
        return 1
    return analyse_all(S)


def v0_scores(S: Setup, task: str):
    """V0 seed JSON'larından "pozitif = iyi" skorlar (Aşama B ile aynı ölçüt: sınıflandırmada AUROC, regresyonda
    −MAE). V0 dosyası MAE'yi değil nmae'yi tutar; MAE tahmin CSV'sinden yeniden hesaplanmaz → regresyonda V0
    karşılaştırması `test_metrics["mae"]` alanı varsa yapılır, yoksa atlanır."""
    d = REPO_DIR / S.cfg["v0_results"].format(task=task)
    out = []
    for s in S.seeds:
        p = d / f"seed{s}.json"
        if not p.exists():
            return None
        r = json.loads(p.read_text())
        m = r["test_metrics"]
        if "roc_auc" in m:
            out.append(m["roc_auc"])
        elif "mae" in m:
            out.append(-m["mae"])
        else:
            return None
    return np.array(out)


def analyse_all(S: Setup) -> int:
    from rewiring.eval.stage_b_stats import paired

    st = S.cfg["stats"]
    arms = list(S.cfg["arms"])
    res, missing = {"tasks": {}, "meta": {"seeds": S.seeds, "arms": arms, "stats": st}}, []
    commits = set()
    for task in S.cfg["tasks"]:
        runs = {}
        for arm in arms:
            rs = []
            for seed in S.seeds:
                p = S.out(task, arm, seed)
                if p.exists():
                    rs.append(json.loads(p.read_text()))
                else:
                    missing.append(str(p.relative_to(REPO_DIR)))
            runs[arm] = rs
        if any(len(v) != len(S.seeds) for v in runs.values()):
            continue
        commits |= {r["meta"]["git"]["commit"] for rs in runs.values() for r in rs}
        T = {"metric": runs[arms[0]][0]["metric"], "arms": {}, "vs_v0": {}, "vs_cl": {}}
        for arm, rs in runs.items():
            v = np.array([r["value"] for r in rs])
            T["arms"][arm] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else None,
                              "best_threshold": [r["best_threshold"] for r in rs],
                              "templates_open": [len(r["gates_at_best"]["templates_open"]) for r in rs],
                              "n_templates": rs[0]["gates_at_best"]["n_templates"],
                              "steps": sorted({r["total_steps"] for r in rs})}
        k = len(arms) * len(S.cfg["tasks"])
        v0 = v0_scores(S, task)
        for arm, rs in runs.items():
            sc = np.array([r["score"] for r in rs])
            if v0 is not None:
                T["vs_v0"][arm] = paired(sc, v0, st["alpha"], k, st["ci"], False)
            if arm != "cl" and "cl" in runs:
                T["vs_cl"][arm] = paired(sc, np.array([r["score"] for r in runs["cl"]]), st["alpha"], k, st["ci"],
                                         False)
        res["tasks"][task] = T
    res["meta"]["commits"] = sorted(commits)
    res["meta"]["missing"] = missing
    write_json_atomic(S.root / "summary.json", res)
    (S.root / "report.md").write_text(render(res), encoding="utf-8")
    print(render(res), flush=True)
    return 1 if missing else 0


def render(res: dict) -> str:
    m = res["meta"]
    L = [f"# Cheng & Luo baseline — özet", "",
         f"Seed'ler {m['seeds']}. Farklar pozitif = daha iyi (MAE işareti çevrildi), seed eşleştirmeli t-test; "
         f"✓ = Bonferroni sonrası p < {m['stats']['alpha']}.", "",
         f"Commit(ler): {', '.join(c[:7] for c in m['commits'])}", ""]
    if m["missing"]:
        L += [f"Eksik koşu: {len(m['missing'])} (ör. `{m['missing'][0]}`)", ""]
    for task, T in res["tasks"].items():
        L += [f"## {task} ({T['metric']})", "", "| kol | test | açık şablon / toplam | seçilen eşikler | − V0 | − cl |",
              "|---|---|---|---|---|---|"]
        for arm, a in T["arms"].items():
            def f(x):
                return "—" if x is None else (f"{x['mean']:+.4f} [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}] p={x['p_t']:.3f}"
                                             + (" ✓" if x["sig"] else ""))
            L.append(f"| {arm} | {a['mean']:.4f} ± {a['std'] or 0:.4f} | "
                     f"{'/'.join(map(str, a['templates_open']))} / {a['n_templates']} | {a['best_threshold']} | "
                     f"{f(T['vs_v0'].get(arm))} | {f(T['vs_cl'].get(arm))} |")
        L.append("")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/cheng_luo/rel-f1.yaml")
    ap.add_argument("--task")
    ap.add_argument("--arm")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--analyse", action="store_true")
    a = ap.parse_args()
    cfg_path = Path(a.config) if Path(a.config).is_absolute() else REPO_DIR / a.config
    S = Setup(cfg_path)
    if a.analyse:
        return analyse_all(S)
    if a.seed is None:
        return orchestrate(S, str(cfg_path))
    assert a.task in S.cfg["tasks"] and a.arm in S.cfg["arms"] and a.seed in S.seeds
    errs = S.guard()
    if errs:
        print("\n".join(errs), flush=True)
        return EXIT_GUARD
    res = run_one(S, a.task, a.arm, a.seed)
    write_json_atomic(S.out(a.task, a.arm, a.seed), res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
