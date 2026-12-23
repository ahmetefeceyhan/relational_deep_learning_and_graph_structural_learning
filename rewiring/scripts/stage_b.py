"""Aşama B, adım 2: 8 kollu GNN koşusu ve analiz. Ön-kayıt: docs/stage_b_protocol.md (Ek 1 dahil).

Her (görev, kol, seed) ayrı OS sürecinde koşar (legacy dersi). Çıktı `<root>/<görev>/<kol>/seed<N>.json`.
Varsa atlanır: kesilen koşu aynı komutla devam eder. Eğitim ve model seçimi V0 sürücüsüyle
(`scripts/run_baseline.py`) aynıdır: val metriğine göre en iyi epoch, rapor edilen test metriği.

GNN hiperparametreleri yalnızca `configs/rel-f1/<görev>.yaml`'dan okunur. Kollar:
- `full`: train'in tamamı, eklenen kenar yok.
- `rest`: kalan train (dilim + boşluk hariç), eklenen kenar yok.
- `rest+<seçim>`: kalan train; seçim dosyasındaki kenarlar train/val/test'te tohum başına eklenir.

    cd rewiring && ../.venv/bin/python scripts/stage_b.py [--config configs/stage_b/rel-f1.yaml] [--final]
    cd rewiring && ../.venv/bin/python scripts/stage_b.py --analyse [--final]

Çıkış: 0 tamam · 1 eksik koşu var · 3 akıl sağlığı denetimi düştü (sonuç `<root>/_invalid/` altına yazılır,
asıl yola yazılmaz; `rewiring.eval.run_sanity`) · 5 ön-kayıt koruması (config yeniden sabitlenmemiş / seçim
doğrulanmamış).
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
EXIT_SANITY = 3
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
    def __init__(self, cfg_path: Path, final: bool):
        self.cfg_path = cfg_path
        self.cfg = yaml.safe_load(cfg_path.read_text())
        self.root = REPO_DIR / self.cfg["output"]["root"]
        self.sel_dir = self.root / "selections"
        self.seeds = list(range(1, int(self.cfg["final_seeds"]) + 1)) if final else list(self.cfg["seeds"])
        self.final = final

    def gnn_cfg_path(self, task: str) -> Path:
        return REPO_DIR / self.cfg["gnn_config"].format(task=task)

    def gnn_cfg(self, task: str) -> dict:
        return deep_merge(yaml.safe_load(self.gnn_cfg_path(task).read_text()), self.cfg.get("gnn_overrides"))

    def out(self, task: str, arm: str, seed: int) -> Path:
        return self.root / task / arm / f"seed{seed}.json"

    def invalid_out(self, task: str, arm: str, seed: int) -> Path:
        """Denetimden düşen ya da elle karantinaya alınan sonuçlar; orkestra ve analiz bunları görmez."""
        return self.root / "_invalid" / task / arm / f"seed{seed}.json"

    def guard(self) -> list[str]:
        """Ön-kayıt korumaları (§4, §3): GNN config'leri düzeltilmiş sampler'lı pilotla yeniden sabitlenmiş olmalı;
        seçim dosyaları yeniden eğitilen scorer'ların Aşama A ile tuttuğunu kaydetmiş ve değişmemiş olmalı."""
        g, errs = self.cfg["guards"], []
        if g["refixed_gnn_configs"]:
            for t in self.cfg["tasks"]:
                if yaml.safe_load(self.gnn_cfg_path(t).read_text()).get("pilot_sampler") != "fixed":
                    errs.append(f"{self.gnn_cfg_path(t).relative_to(REPO_DIR)}: `pilot_sampler: fixed` yok "
                                "(config düzeltilmiş sampler'lı pilotla yeniden sabitlenmedi)")
        meta_p = self.sel_dir / "meta.json"
        if not meta_p.exists():
            return errs + [f"{meta_p.relative_to(REPO_DIR)} yok (önce scripts/stage_b_select.py)"]
        meta = json.loads(meta_p.read_text())
        if g["selection_holdout"] and not meta.get("guard_ok"):
            errs.append("seçim meta.json guard_ok=false (yeniden eğitilen scorer'lar Aşama A ile tutmuyor)")
        for name, h in meta["files"].items():
            if sha256(self.sel_dir / name) != h:
                errs.append(f"{name} meta.json'daki hash ile tutmuyor")
        return errs


# --------------------------------------------------------------------------------------------------------------
# Tek koşu (ayrı süreç)
# --------------------------------------------------------------------------------------------------------------

def run_one(S: Setup, task_name: str, arm: str, seed: int) -> dict:
    import pandas as pd
    import torch
    from torch.nn import BCEWithLogitsLoss, L1Loss
    from torch_frame.config.text_embedder import TextEmbedderConfig
    from torch_geometric.seed import seed_everything

    from relbench import load_dataset
    from relbench.base import Table, TaskType
    from relbench.modeling.graph import get_node_train_table_input

    from rewiring.backbones import memory_efficient
    from rewiring.backbones.model import Model
    from rewiring.eval.run_sanity import check_run, longest_identical_run
    from rewiring.data.missing import make_graph, stable_stype_proposal
    from rewiring.data.temporal_sampler import TemporalHeteroLoader, add_injected_edge_types
    from rewiring.data.text_embedder import GloveTextEmbedding
    from rewiring.eval.d0_diagnostic import to_seconds
    from rewiring.eval.s1_scorer import split_indices
    from rewiring.rewiring.s1_edges import unpack
    from rewiring.training.device import get_device

    C = S.gnn_cfg(task_name)
    s1 = yaml.safe_load((REPO_DIR / S.cfg["s1_config"]).read_text())
    seed_everything(seed)
    # Yalnızca smoke config'i "device: cpu" verir: MPS boş kenar tiplerinde backward'da iç hata veriyor (yalnızca Mac).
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

    sel_path = S.sel_dir / f"{task_name}.npz"
    z = np.load(sel_path)
    real = [str(x) for x in z["real"]]
    entity = task.entity_table
    assert str(z["entity"]) == entity
    key = arm.split("+", 1)[1] if "+" in arm else None
    if key is not None:
        add_injected_edge_types(data, real, entity)

    def subset(tbl, rows):
        return Table(df=tbl.df.iloc[rows].reset_index(drop=True), fkey_col_to_pkey_table=tbl.fkey_col_to_pkey_table,
                     pkey_col=tbl.pkey_col, time_col=tbl.time_col)

    train = task.get_table("train")
    tables, sel_prefix = {}, {}
    if arm == "full":
        tables["train"] = train
    else:
        t = to_seconds(train.df[task.time_col].to_numpy())
        gap = int(pd.Timedelta(task.timedelta).total_seconds())
        _, r_idx, _ = split_indices(t, s1["slice_frac"], gap)
        rows = z["rest__row"]
        assert np.isin(rows, r_idx).all() and (S.cfg.get("smoke") or np.array_equal(rows, r_idx)), \
            "seçim dosyasının kalan satırları bölmeyle tutmuyor"
        tables["train"] = subset(train, rows)
        sel_prefix["train"] = "rest"
    for sp in ("val", "test"):
        rows = z[f"{sp}__row"]
        full = task.get_table(sp, mask_input_cols=False) if sp == "test" else task.get_table(sp)
        assert S.cfg.get("smoke") or len(rows) == len(full.df), f"{sp} seçimi bütün satırları kapsamıyor"
        tables[sp] = subset(full, rows)
        sel_prefix[sp] = sp

    L = C["model"]["num_layers"]
    loaders, inj_stats = {}, {}
    for sp, tbl in tables.items():
        ti = get_node_train_table_input(table=tbl, task=task)
        inject = None
        if key is not None:
            inject = unpack(z, f"{sel_prefix[sp]}__{key}", real)
            inj_stats[sp] = {"edges_per_example": float(np.diff(inject[0].numpy()).mean()),
                             "max_per_example": int(np.diff(inject[0].numpy()).max(initial=0))}
            assert inj_stats[sp]["max_per_example"] <= S.cfg["m"]
        loaders[sp] = TemporalHeteroLoader(
            data, num_neighbors=[int(C["sampler"]["num_neighbors"] / 2**i) for i in range(L)], time_attr="time",
            input_nodes=ti.nodes, input_time=ti.time, transform=ti.transform, batch_size=C["train"]["batch_size"],
            temporal_strategy=C["sampler"]["temporal_strategy"], shuffle=(sp == "train"), inject=inject)

    if task.task_type == TaskType.BINARY_CLASSIFICATION:
        loss_fn, tune, hib, clamp = BCEWithLogitsLoss(), "roc_auc", True, None
    else:
        loss_fn, tune, hib = L1Loss(), "nmae", False
        clamp = tuple(float(v) for v in np.percentile(train.df[task.target_col].to_numpy(), [2, 98]))

    def to_device(batch):
        if device.type == "mps":
            batch = batch.apply(lambda x: x.float() if x.dtype == torch.float64 else x)
        return batch.to(device)

    model = Model(data=data, col_stats_dict=col_stats_dict, num_layers=L, channels=C["model"]["channels"],
                  out_channels=1, aggr=C["model"]["aggr"], norm=C["model"]["norm"], gnn=C["model"]["gnn"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=C["train"]["lr"])
    # Bellek (docs/memory_efficient_forward.md): aynı hesabı daha az GPU belleğiyle yapan ileri geçiş; tavan aşılırsa
    # koşu OOM ile düşer (orkestra BAŞARISIZ yazar, sonrakine geçer), Windows'ta paylaşılan belleğe taşıp donmaz.
    memc = S.cfg.get("memory") or {}
    if memc.get("trim_layers") or memc.get("checkpoint_encoder"):
        def forward(b):
            return memory_efficient.forward(model, b, entity, trim_layers=bool(memc.get("trim_layers")),
                                            checkpoint_encoder=bool(memc.get("checkpoint_encoder")))
    else:
        def forward(b):
            return model(b, entity)
    if device.type == "cuda" and memc.get("gpu_mem_fraction"):
        torch.cuda.set_per_process_memory_fraction(float(memc["gpu_mem_fraction"]), torch.cuda.current_device())

    @torch.no_grad()
    def predict(loader):
        model.eval()
        out = []
        for b in loader:
            b = to_device(b)
            p = forward(b).view(-1)
            out.append((torch.sigmoid(p) if clamp is None else torch.clamp(p, *clamp)).cpu())
        return torch.cat(out).numpy()

    best, best_ep, best_state, curve, steps_total = None, None, None, [], 0
    max_same = int(S.cfg["sanity"]["max_identical_val_epochs"])
    gpu = device.type == "cuda"
    gpu_mem = {"epoch_peak_alloc_gb": [], "epoch_peak_reserved_gb": []} if gpu else None
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
        try:
            gpu_mem["device_total_gb"] = torch.cuda.mem_get_info(device)[1] / 1e9
        except Exception:   # bazı ROCm sürümlerinde desteklenmiyor; yalnızca kayıt
            gpu_mem["device_total_gb"] = None
    t0 = time.perf_counter()
    for ep in range(1, C["train"]["epochs"] + 1):
        model.train()
        steps = 0
        for b in loaders["train"]:
            b = to_device(b)
            opt.zero_grad()
            p = forward(b).view(-1)
            loss = loss_fn(p.float(), b[entity].y.float())
            loss.backward()
            opt.step()
            steps += 1
            if steps >= C["train"]["max_steps_per_epoch"]:
                break
        steps_total += steps
        score = float(task.evaluate(predict(loaders["val"]), tables["val"])[tune])
        curve.append(score)
        mem = ""
        if gpu:   # epoch tepe belleği (train + val); bir sonraki epoch için sıfırlanır
            a_gb = torch.cuda.max_memory_allocated(device) / 1e9
            r_gb = torch.cuda.max_memory_reserved(device) / 1e9
            gpu_mem["epoch_peak_alloc_gb"].append(a_gb)
            gpu_mem["epoch_peak_reserved_gb"].append(r_gb)
            torch.cuda.reset_peak_memory_stats(device)
            mem = f" gpu_peak={a_gb:.2f}/{r_gb:.2f}GB"
        print(f"[{task_name} {arm} seed {seed}] epoch {ep:02d} val_{tune}={score:.4f}{mem}", flush=True)
        if best is None or (score > best if hib else score < best):   # eşitlikte ilk epoch kalır
            best, best_ep, best_state = score, ep, copy.deepcopy(model.state_dict())
        if longest_identical_run(curve) > max_same:   # bozuk hesap (2026-12-16): saatlerce sürmeden kes
            print(f"[{task_name} {arm} seed {seed}] val {max_same + 1} epoch art arda bit bit aynı — eğitim kesildi", flush=True)
            break
    secs = time.perf_counter() - t0
    model.load_state_dict(best_state)
    pred = predict(loaders["test"])
    test_metrics = {k: float(v) for k, v in task.evaluate(pred, tables["test"]).items()}
    res = {"task": task_name, "arm": arm, "seed": seed, "best_val": best, "best_epoch": best_ep, "val_curve": curve,
           "test_metrics": test_metrics, "n_train_rows": len(tables["train"].df), "total_steps": steps_total,
           "train_seconds": secs, "injected": inj_stats, "tune_metric": tune, "higher_is_better": hib}
    if gpu:
        gpu_mem["peak_alloc_gb"] = max(gpu_mem["epoch_peak_alloc_gb"], default=None)
        gpu_mem["peak_reserved_gb"] = max(gpu_mem["epoch_peak_reserved_gb"], default=None)
        res["gpu_mem"] = gpu_mem
    if clamp is None:
        res["metric"], res["value"], res["score"] = "roc_auc", test_metrics["roc_auc"], test_metrics["roc_auc"]
    else:
        y = tables["test"].df[task.target_col].to_numpy(dtype=float)
        mae = float(np.mean(np.abs(pred - y)))
        res["metric"], res["value"], res["score"] = "mae", mae, -mae   # pozitif = daha iyi (§5)
    res["meta"] = {"git": git_state(), "device": str(device),
                   "device_name": torch.cuda.get_device_name(device) if gpu else None,   # donanım karşılaştırması
                   "stage_b_config": S.cfg, "gnn_config": C,
                   "gnn_config_sha256": sha256(S.gnn_cfg_path(task_name)), "selection_sha256": sha256(sel_path)}
    res["sanity_errors"] = check_run(pred, curve, test_metrics, clamp, max_same)
    print(f"[{task_name} {arm} seed {seed}] best epoch {best_ep}, test {res['metric']}={res['value']:.4f} "
          f"({secs:.0f} sn)", flush=True)
    return res


# --------------------------------------------------------------------------------------------------------------
# Orkestra ve analiz
# --------------------------------------------------------------------------------------------------------------

def orchestrate(S: Setup, cfg_arg: str, final: bool) -> int:
    errs = S.guard()
    if errs:
        for e in errs:
            print(f"[ön-kayıt koruması] {e}", flush=True)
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
                       "--arm", arm, "--seed", str(seed)] + (["--final"] if final else [])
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


def analyse_all(S: Setup) -> int:
    from rewiring.eval.stage_b_stats import SCORERS, analyse

    st = S.cfg["stats"]
    scores, runs, missing = {}, {}, []
    for task in S.cfg["tasks"]:
        scores[task], runs[task] = {}, {}
        for arm in S.cfg["arms"]:
            rs = []
            for seed in S.seeds:
                p = S.out(task, arm, seed)
                if p.exists():
                    rs.append(json.loads(p.read_text()))
                else:
                    missing.append(str(p.relative_to(REPO_DIR)))
            runs[task][arm] = rs
            scores[task][arm] = np.array([r["score"] for r in rs])
    if missing:
        print(f"[analiz] eksik koşu dosyaları ({len(missing)}): {missing[:5]} ...", flush=True)
        return 1
    commits = {r["meta"]["git"]["commit"] for t in runs.values() for rs in t.values() for r in rs}
    steps = {t: {a: sorted({r["total_steps"] for r in rs}) for a, rs in arms.items()} for t, arms in runs.items()}
    for t, a in steps.items():   # (ii)–(iv) eşit adım bütçesi (§4)
        rest_steps = {tuple(v) for k, v in a.items() if k != "full"}
        assert len(rest_steps) == 1, f"{t}: kalan kollarında adım sayıları farklı {a}"
    scorers = [s for s in SCORERS if f"rest+{s}" in S.cfg["arms"]]
    res = analyse(scores, scorers, st["alpha"], st["bonferroni_k"], st["ci"], S.final)
    res["meta"] = {"seeds": S.seeds, "final": S.final, "commits": sorted(commits), "steps": steps,
                   "arm_means": {t: {a: {"metric": rs[0]["metric"], "mean": float(np.mean([r["value"] for r in rs])),
                                         "std": float(np.std([r["value"] for r in rs], ddof=1)) if len(rs) > 1 else None}
                                     for a, rs in arms.items()} for t, arms in runs.items()},
                   "stats": st}
    name = "summary_final" if S.final else "summary"
    write_json_atomic(S.root / f"{name}.json", res)
    (S.root / f"{'report_final' if S.final else 'report'}.md").write_text(render(res), encoding="utf-8")
    print(json.dumps(res["combined"], ensure_ascii=False, indent=2), flush=True)
    return 0


def _d(x: dict, final: bool) -> str:
    s = f"{x['mean']:+.4f} [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}] p_t={x['p_t']:.4f}"
    if final:
        s += f" p_w={x['p_w']:.4f}"
    return s + (" **✓**" if x["sig"] else "")


def render(res: dict) -> str:
    m, final = res["meta"], res["meta"]["final"]
    k, a = m["stats"]["bonferroni_k"], m["stats"]["alpha"]
    L = [f"# Aşama B — {'son raporlama' if final else 'ara aşama'} (rel-f1)", "",
         f"Ön-kayıt: `docs/stage_b_protocol.md`. Seed'ler {m['seeds'][0]}–{m['seeds'][-1]} (n={len(m['seeds'])}). "
         f"Farklar pozitif = daha iyi (MAE işareti çevrildi), seed eşleştirmeli; ✓ = p × {k} < {a}"
         + (" hem t-test hem Wilcoxon'da." if final else " (eşleştirilmiş t-test)."), "",
         f"Commit(ler): {', '.join(c[:7] for c in m['commits'])}", "", "## Kol ortalamaları (test)", ""]
    arms = list(next(iter(m["arm_means"].values())))
    L += ["| görev | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    for t, am in m["arm_means"].items():
        L.append(f"| {t} ({next(iter(am.values()))['metric']}) | "
                 + " | ".join(f"{v['mean']:.4f} ± {v['std'] or 0:.4f}" for v in am.values()) + " |")
    L += ["", "## Farklar ve kararlar (§6)", "",
          "| görev | scorer | Δ_sel | Δ_add | Δ_full | karar | veri ayırma |", "|---|---|---|---|---|---|---|"]
    for t, ss in res["tasks"].items():
        for s, d in ss.items():
            L.append(f"| {t} | {s} | {_d(d['sel'], final)} | {_d(d['add'], final)} | {_d(d['full'], final)} | "
                     f"{d['verdict']} | {d['separation']} |")
    L += ["", "## Birleşik sonuç", ""] + [f"- `{s}`: **{v}**" for s, v in res["combined"].items()]
    L += ["", "## Betimsel", "", "| görev | random − rest | random_b − rest | rest − full |", "|---|---|---|---|"]
    for t, d in res["descriptive"].items():
        L.append(f"| {t} | {_d(d['random_vs_rest'], final)} | {_d(d['random_b_vs_rest'], final)} | "
                 f"{_d(d['rest_vs_full'], final)} |")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage_b/rel-f1.yaml")
    ap.add_argument("--task")
    ap.add_argument("--arm")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--final", action="store_true", help="son raporlama: seed 1–final_seeds, t-test + Wilcoxon")
    ap.add_argument("--analyse", action="store_true")
    a = ap.parse_args()
    cfg_path = Path(a.config) if Path(a.config).is_absolute() else REPO_DIR / a.config
    S = Setup(cfg_path, a.final)
    if a.analyse:
        return analyse_all(S)
    if a.seed is None:
        return orchestrate(S, str(cfg_path), a.final)
    assert a.task in S.cfg["tasks"] and a.arm in S.cfg["arms"] and a.seed in S.seeds
    errs = S.guard()
    if errs:
        print("\n".join(errs), flush=True)
        return EXIT_GUARD
    res = run_one(S, a.task, a.arm, a.seed)
    if res["sanity_errors"]:
        bad = S.invalid_out(a.task, a.arm, a.seed)
        write_json_atomic(bad, res)
        for e in res["sanity_errors"]:
            print(f"[akıl sağlığı] {a.task} {a.arm} seed {a.seed}: {e}", flush=True)
        print(f"[akıl sağlığı] sonuç geçersiz; {bad.relative_to(REPO_DIR)} altına yazıldı.", flush=True)
        return EXIT_SANITY
    write_json_atomic(S.out(a.task, a.arm, a.seed), res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
