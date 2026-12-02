"""Aşama B, adım 1: dondurulmuş scorer'larla örnek başına kenar seçimi. Ön-kayıt: docs/stage_b_protocol.md §3, Ek 1.

S1 ve S1b scorer'ları Aşama A'da diske yazılmadı. Burada aynı dilim örnekleri ve aynı seed'lerle yeniden
eğitilir. Holdout loss'ları Aşama A `summary.json` değerleriyle karşılaştırılır. Tutmazsa seçim yazılmaz
(çıkış 5).

Her görev için kalan train, val ve test örnekleri işlenir. Kollar:
- S1 adayları: own, joint, random.
- S1b adayları: own_b, joint_b, random_b.
Seçimler `<root>/selections/<görev>.npz`'ye bir kez yazılır; bütün GNN seed'leri bu dosyayı okur.

    cd rewiring && ../.venv/bin/python scripts/stage_b_select.py [--config configs/stage_b/rel-f1.yaml]
    (hat testi: --config configs/stage_b/rel-f1_smoke.yaml --smoke 150)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "scripts"))
from er_diagnostic import Log  # noqa: E402
from s1_scorer import embed_text, prep_task, slice_samples  # noqa: E402

EXIT_GUARD = 5


def load_s1_cfg(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text())
    if "base_config" in cfg:
        base = yaml.safe_load((REPO_DIR / cfg.pop("base_config")).read_text())
        cfg = {**base, **cfg}
    cfg.setdefault("candidates", "two_hop")
    return cfg


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def retrain(G, text, cfg, T, scalers, log, smoke: bool):
    """Aşama A ile aynı: görev başına own, ortak joint (aynı seed). Döner (scorers, info, check)."""
    from rewiring.eval.s1_scorer import train_scorer

    slices = {n: slice_samples(G, text, cfg, Ti, scalers[n], log) for n, Ti in T.items()}
    scfg, seed, nt = cfg["scorer"], cfg["seeds"]["scorer"], len(G.real)
    ds_of = lambda n: dict(samples=slices[n], binary=T[n]["binary"], slice_end=T[n]["info"]["q"])
    scorers, info = {}, {}
    for n in T:
        scorers[(n, "own")], info[f"{n}/own"] = train_scorer({n: ds_of(n)}, nt, scfg, seed, log)
    scorers[("*", "joint")], info["joint"] = train_scorer({n: ds_of(n) for n in T}, nt, scfg, seed, log)
    ref = json.loads((REPO_DIR / cfg["output"]["root"] / "summary.json").read_text())["scorers"]
    check = {}
    for k, v in info.items():
        a, b = float(v["holdout_loss"]), float(ref[k]["holdout_loss"])
        check[k] = {"retrained": a, "stage_a": b, "ok": bool(np.isclose(a, b, rtol=1e-4, atol=1e-6)),
                    "best_epoch": [v["best_epoch"], ref[k]["best_epoch"]]}
    if not smoke:
        bad = {k: c for k, c in check.items() if not c["ok"]}
        if bad:
            log(f"!!! yeniden eğitilen scorer'lar Aşama A ile tutmuyor: {bad}")
    return scorers, info, check


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_DIR / "configs/stage_b/rel-f1.yaml"))
    ap.add_argument("--smoke", type=int, default=0, help="bölme başına örnek sayısı (yalnızca hat testi)")
    a = ap.parse_args()
    bcfg = yaml.safe_load(Path(a.config).read_text())

    from relbench import load_dataset

    from rewiring.eval.d0_diagnostic import to_seconds
    from rewiring.eval.s1_scorer import EntityGraph, fit_scaler
    from rewiring.rewiring.s1_edges import pack, select_split

    assert bool(a.smoke) == bool(bcfg.get("smoke")), "--smoke yalnızca smoke config'iyle (gerçek seçimler ezilmesin)"
    root = REPO_DIR / bcfg["output"]["root"] / "selections"
    root.mkdir(parents=True, exist_ok=True)
    log = Log(root / "log.txt")
    log(f"=== Aşama B seçim başladı; smoke={a.smoke}")
    ds = load_dataset(bcfg["dataset"])
    db = ds.get_db()
    G = EntityGraph(db)
    variants = {"": load_s1_cfg(REPO_DIR / bcfg["s1_config"]), "_b": load_s1_cfg(REPO_DIR / bcfg["s1b_config"])}
    assert variants[""]["candidates"] == "two_hop" and variants["_b"]["candidates"] == "direct_and_two_hop"
    for cfg in variants.values():
        assert cfg["m"] == bcfg["m"], "m Aşama A ile aynı olmalı (ön-kayıt §3)"
    text = embed_text(db, G, variants[""]["text_model"])
    tasks = {n: ds.load_task(n) for n in bcfg["tasks"]}

    meta = {"config": bcfg, "s1_configs": {k or "s1": v for k, v in variants.items()},
            "commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_DIR, capture_output=True,
                                     text=True).stdout.strip(), "scorers": {}, "holdout_check": {}, "files": {}}
    selections = {n: {} for n in tasks}
    guard_fail = False
    for suf, cfg in variants.items():
        log(f"--- aday modu {cfg['candidates']} (kollar own{suf}, joint{suf}, random{suf})")
        rng_smoke = np.random.default_rng(0)   # her aday modunda aynı smoke alt-kümesi (satırlar eşleşmeli)
        T = {n: prep_task(n, t, G, cfg, rng_smoke, a.smoke) for n, t in tasks.items()}
        scalers = {n: fit_scaler(G.summaries(Ti["info"]["q"], cfg["recent_days"] * 86400)[0]) for n, Ti in T.items()}
        scorers, info, check = retrain(G, text, cfg, T, scalers, log, bool(a.smoke))
        meta["scorers"][suf or "s1"] = info
        meta["holdout_check"][suf or "s1"] = check
        guard_fail |= not all(c["ok"] for c in check.values())
        for (n, k), sc in scorers.items():
            np.savez(root / f"scorer{suf}_{k}_{n.replace('*', 'all')}.npz", mu=sc.mu, sd=sc.sd, W1=sc.W1, b1=sc.b1,
                     W2=sc.W2, b2=sc.b2)
        for n, Ti in T.items():
            task = tasks[n]
            use = {f"own{suf}": scorers[(n, "own")], f"joint{suf}": scorers[("*", "joint")]}
            splits = {"rest": (Ti["u"][Ti["r_idx"]], Ti["t"][Ti["r_idx"]], Ti["r_idx"])}
            for sp in ("val", "test"):
                df = task.get_table(sp).df
                u = G.offsets[task.entity_table] + df[task.entity_col].to_numpy().astype(np.int64)
                t = to_seconds(df[task.time_col].to_numpy())
                rows = np.arange(len(df))
                if a.smoke:
                    rows = np.sort(rng_smoke.choice(rows, size=min(a.smoke, len(rows)), replace=False))
                splits[sp] = (u[rows], t[rows], rows)
            seed0 = cfg["seeds"]["candidates"]
            cand_seed = {"rest": seed0 + 1, "val": seed0 + 2, "test": seed0 + 3}   # rest: S1 Geçiş 2 ile aynı akış
            for sp, (u, t, rows) in splits.items():
                log(f"  {n} {sp}: {len(u)} örnek")
                out = select_split(G, text, cfg, u, t, scalers[n], use, bcfg["m"], bcfg["random_seed"], sp,
                                   cand_seed[sp], log)
                S = selections[n]
                if f"{sp}__row" in S:   # S1 ve S1b seçimleri aynı satırlara ait olmalı
                    assert np.array_equal(S[f"{sp}__row"], rows), f"{n} {sp}: aday modları farklı satırlar"
                S[f"{sp}__row"] = rows
                S[f"{sp}__ncand{suf}"] = out.pop("ncand")
                for arm, sel in out.items():
                    arm = arm if arm != "random" else f"random{suf}"
                    for k, v in pack(G, sel).items():
                        S[f"{sp}__{arm}__{k}"] = v
                    nsel = np.diff(S[f"{sp}__{arm}__ptr"])
                    assert nsel.max(initial=0) <= bcfg["m"]
                    log(f"    {arm}: örnek başına seçim ort. {nsel.mean():.2f}, boş oranı {np.mean(nsel == 0):.3f}")
    for n, S in selections.items():
        p = root / f"{n}.npz"
        np.savez_compressed(p, real=np.array(G.real), entity=np.array(tasks[n].entity_table), **S)
        meta["files"][p.name] = sha256(p)
    meta["guard_ok"] = not guard_fail
    (root / "meta.json").write_text(json.dumps(meta, indent=2, default=float), encoding="utf-8")
    if guard_fail and not a.smoke:
        log("=== seçimler yazıldı AMA scorer kontrolü başarısız (meta.json guard_ok=false) — GNN koşusu başlamaz")
        return EXIT_GUARD
    log("=== bitti")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
