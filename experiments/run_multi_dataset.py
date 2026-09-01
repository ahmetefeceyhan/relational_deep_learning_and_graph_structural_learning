"""Faz 6 (2026-09-02): Feasibility deneyini RelBench makalesindeki TÜM 7 veri
setinde tekrarla -- kullanıcı kararı: "GENİŞLET" (bkz. plan.md ★ KARAR NOKTASI,
Faz 3.5 sonrası). Aynı yöntem/varyant matrisi (V0-V5, ER+semantik hibrit skor)
korunuyor, yalnızca veri seti değişiyor.

rel-f1 (74K satır) zaten Faz 1-3.5'te tamamlandı (`results/baseline.json`,
`results/variants.json`) -- burada YENİDEN KOŞULMUYOR, sonuçları doğrudan
birleştirilen tabloya alınıyor.

Kalan 6 veri seti, BOYUTA GÖRE ARTAN sırayla işlenir (kullanıcı talebi: "sabah
ilk sonuçları görmüş oluruz" -- küçük veri setleri önce biter):
  rel-stack (4.2M satır) < rel-trial (5.4M) < rel-hm (16.7M) < rel-avito (20.7M)
  < rel-amazon (~büyük, ham indirme 7.7GB) < rel-event (41.3M, en büyük)

Her veri seti için TEK bir ikili-sınıflandırma görevi seçildi (driver-top3'ün
rolü -- aynı metodoloji/metrik AUROC korunsun diye; regresyon/öneri görevleri
D1'in "resmi model" ve D7'nin korelasyon tanımı ikili hedefe göre yazıldığı için
KAPSAM DIŞI, ayrı bir strateji değişikliği olurdu):
  rel-amazon/user-churn, rel-avito/user-visits, rel-event/user-repeat,
  rel-hm/user-churn, rel-stack/user-engagement, rel-trial/study-outcome

🚨 ÖLÇEK UYARISI: rel-f1 (74K düğüm) ile en büyük yeni veri seti (rel-event,
41.3M düğüm) arasında ~560× fark var. rel-f1'de sparse-LU tabanlı effective
resistance ve tam/örneklemesiz aday taraması (Task 3.2, kullanıcı onayıyla)
işe yaradı, ama bu ölçekte AYNEN uygulanırsa (a) aday üretimi (k=3 BFS)
kombinatoryal patlayabilir, (b) sparse LU faktörizasyonu 16 GB RAM'i aşabilir.
İKİ SAVUNMA HATTI eklendi (D4'ün ORİJİNAL, rel-f1'in tam-taramasıyla bilinçli
olarak ATLANMIŞ varsayılanına dönüş -- strateji değişikliği değil, D4'ün zaten
öngördüğü kısayol):
  1. **Anchor sayısı sınırlı** (`MAX_ANCHORS=1000`, rel-f1'in 857'siyle aynı
     mertebede) -- `anchor_utils.select_anchors`, sabit seed'li örnekleme.
     rel-f1'de n_entities(857) <= 1000 olduğu için TÜMÜ kullanılır, davranış
     DEĞİŞMEZ (geriye dönük uyumlu).
  2. **Her ağır adım zaman aşımlı bir alt süreçte**: skor ısıtma
     (`warm_score_cache.py`, SCORE_TIMEOUT) ve her seed eğitimi
     (`run_single_seed.py`, SEED_TIMEOUT) ayrı OS süreçlerinde, zaman aşımında
     o adım "atlandı" olarak loglanır, script BİR SONRAKİ varyanta/veri setine
     geçer -- tek bir veri setinin takılması günlerce süren tüm koşuyu
     kilitlemez.

Hataya dayanıklılık (Faz 3.5'in run_seed_isolated deseninin genellemesi):
her seed AYRI bir OS sürecinde (bellek birikimi riski yok, bkz.
run_single_seed.py docstring'i); OOM'da batch_size otomatik yarılanıp yeniden
denenir; bir varyant/veri seti tamamen başarısız olursa hata loglanıp bir
SONRAKİ adıma geçilir; her adım sonrası `results/multi_dataset_partial.json`'a
ANINDA ara-kayıt yapılır. Hiçbir dosya SİLİNMEZ.

Çalıştırma (hedef makine, arka planda, saatler/günler sürer):
    Start-Process -FilePath "python" -ArgumentList "run_multi_dataset.py" `
        -RedirectStandardOutput "..\results\multi_dataset.log" `
        -RedirectStandardError "..\results\multi_dataset.err.log" -WindowStyle Hidden
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = Path(__file__).resolve().parent
OUT_PATH = REPO_ROOT / "results" / "multi_dataset.json"
PARTIAL_PATH = REPO_ROOT / "results" / "multi_dataset_partial.json"
TABLE_PATH = REPO_ROOT / "results" / "multi_dataset_table.md"

SEEDS = [1, 2, 3, 4, 5]
DEFAULT_M = 250  # Task 3.2'nin orijinal varsayılanı (confound-check'in m=30584'ü değil)
MAX_ANCHORS = 1000
ANCHOR_SEED = 0
SCORE_TIMEOUT = 4 * 3600  # skor ısıtma (ER+semantik tam tarama) için üst sınır
SEED_TIMEOUT = 2 * 3600  # tek seed eğitimi için üst sınır
MAX_SEED_RETRIES = 3  # OOM'da batch_size yarılama deneme sayısı

# Boyuta göre ARTAN sırayla (kullanıcı: "sabah ilk sonuçları görmüş oluruz")
DATASETS = [
    {"dataset": "rel-stack", "task": "user-engagement", "n_rows": 4_247_264},
    {"dataset": "rel-trial", "task": "study-outcome", "n_rows": 5_434_924},
    {"dataset": "rel-hm", "task": "user-churn", "n_rows": 16_664_809},
    {"dataset": "rel-avito", "task": "user-visits", "n_rows": 20_679_117},
    {"dataset": "rel-amazon", "task": "user-churn", "n_rows": None},
    {"dataset": "rel-event", "task": "user-repeat", "n_rows": 41_328_337},
]

# V1/V2 (filtresiz) için Task 3.2'nin dersiyle tutarlı, temkinli başlangıç
# batch_size'ı -- shortcut'lar hub tiplerine bağlanınca patlama riski
# (rel-f1'de V1 varsayılan 512'de 3.04M düğüm/batch'e çıkmıştı).
VARIANTS = [
    {"name": "V1_cheng_luo", "k": 2, "filter": "none", "m": None, "batch_size": 64},
    {"name": "V2_naive_k3", "k": 3, "filter": "none", "m": None, "batch_size": 64},
    {"name": "V3_er_filtered", "k": 3, "filter": "er_topm", "m": DEFAULT_M, "batch_size": 512},
    {"name": "V4_semantic_filtered", "k": 3, "filter": "semantic_topm", "m": DEFAULT_M, "batch_size": 512},
    {"name": "V5_hybrid", "k": 3, "filter": "hybrid_topm", "m": DEFAULT_M, "batch_size": 512},
]


def env_for(ds: str, task: str) -> dict:
    import os

    return {**os.environ, "RDL_DATASET": ds, "RDL_TASK": task}


def run_seed_isolated(env: dict, seed: int, batch_size: int, k=None, filter_name=None, m=None) -> dict:
    """`run_single_seed.py`'yi ayrı bir OS sürecinde çalıştırır -- Faz 3.5'in
    `run_seed_isolated` deseninin genellemesi (env ile veri seti/görev geçirir,
    OOM'da batch_size yarılayıp yeniden dener)."""
    bs = batch_size
    for attempt in range(MAX_SEED_RETRIES + 1):
        cmd = [sys.executable, "run_single_seed.py", "--seed", str(seed), "--batch-size", str(bs),
               "--max-anchors", str(MAX_ANCHORS), "--anchor-seed", str(ANCHOR_SEED)]
        if filter_name is not None:
            cmd += ["--k", str(k), "--filter", filter_name]
            if m is not None:
                cmd += ["--m", str(m)]
        try:
            proc = subprocess.run(
                cmd, cwd=str(EXP_DIR), env=env, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=SEED_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            print(f"    [timeout] seed={seed} bs={bs} -- {SEED_TIMEOUT}s içinde bitmedi")
            if attempt == MAX_SEED_RETRIES:
                raise RuntimeError(f"seed {seed}: {MAX_SEED_RETRIES + 1} denemede de zaman aşımı")
            bs = max(1, bs // 2)
            continue
        if proc.returncode != 0:
            tail = proc.stderr[-2500:]
            print(f"    [fail] seed={seed} bs={bs} -- alt süreç başarısız (exit {proc.returncode}):\n{tail}")
            if attempt == MAX_SEED_RETRIES:
                raise RuntimeError(f"seed {seed}: {MAX_SEED_RETRIES + 1} denemede de başarısız:\n{tail}")
            bs = max(1, bs // 2)
            continue
        line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT_JSON:")), None)
        if line is None:
            raise RuntimeError(f"seed {seed}: RESULT_JSON bulunamadı, stdout kuyruğu:\n{proc.stdout[-1500:]}")
        return json.loads(line[len("RESULT_JSON:"):])
    raise RuntimeError("unreachable")


def warm_scores(env: dict, k: int, filter_name: str, m: int) -> dict:
    """`warm_score_cache.py`'yi zaman-aşımlı bir alt süreçte çalıştırır. Zaman
    aşımı/başarısızlıkta None döner (çağıran bu varyantı atlar)."""
    cmd = [sys.executable, "warm_score_cache.py", "--k", str(k), "--filter", filter_name,
           "--m", str(m), "--max-anchors", str(MAX_ANCHORS), "--anchor-seed", str(ANCHOR_SEED)]
    try:
        proc = subprocess.run(
            cmd, cwd=str(EXP_DIR), env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=SCORE_TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        print(f"    [timeout] skor ısıtma ({filter_name}) -- {SCORE_TIMEOUT}s içinde bitmedi")
        return None
    if proc.returncode != 0:
        print(f"    [fail] skor ısıtma ({filter_name}) başarısız (exit {proc.returncode}):\n{proc.stderr[-2500:]}")
        return None
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("LOG_JSON:")), None)
    return json.loads(line[len("LOG_JSON:"):]) if line else None


def run_variant(env: dict, spec: dict) -> dict:
    t0 = time.perf_counter()
    score_log = None
    if spec["filter"] not in (None, "none"):
        score_log = warm_scores(env, spec["k"], spec["filter"], spec["m"])
        if score_log is None:
            return {**spec, "skipped": True, "reason": "skor ısıtma zaman aşımı/başarısız",
                    "test_auroc_mean": None, "test_auroc_std": None}
    setup_seconds = time.perf_counter() - t0

    runs = []
    for seed in SEEDS:
        result = run_seed_isolated(env, seed, spec["batch_size"], k=spec["k"],
                                    filter_name=spec["filter"], m=spec["m"])
        runs.append(result)
        print(f"    seed={seed} test_auroc={result['test_auroc']:.4f}")

    test_aurocs = np.array([r["test_auroc"] for r in runs])
    return {
        **spec,
        "skipped": False,
        "n_edges_added": score_log["n_edges_added"] if score_log else (None if spec["filter"] not in (None, "none") else 0),
        "setup_seconds": setup_seconds,
        "runs": runs,
        "test_auroc_mean": float(test_aurocs.mean()),
        "test_auroc_std": float(test_aurocs.std()),
        "mean_train_seconds_per_seed": float(np.mean([r["train_seconds"] for r in runs])),
    }


def load_existing_relf1() -> dict:
    """rel-f1'in Faz 1-3.5'teki sonuçlarını (yeniden koşmadan) tabloya alır."""
    variants = json.loads((REPO_ROOT / "results" / "variants.json").read_text(encoding="utf-8"))
    results = []
    for r in variants["results"]:
        results.append({
            "name": r["variant"], "k": r.get("k"), "filter": r.get("filter"), "m": r.get("m"),
            "batch_size": r.get("batch_size"), "skipped": False,
            "n_edges_added": r.get("n_edges_added"),
            "test_auroc_mean": r.get("test_auroc_mean"), "test_auroc_std": r.get("test_auroc_std"),
            "mean_train_seconds_per_seed": r.get("mean_train_seconds_per_seed"),
        })
    return {"dataset": "rel-f1", "task": "driver-top3", "n_rows": 74_063,
            "already_done_phase": "Faz 1-3.5", "results": results}


def render_table(all_results: list[dict]) -> str:
    lines = ["# Çoklu Veri Seti Varyant Matrisi — Faz 6\n",
             "| Veri seti | Görev | Satır | Varyant | Test AUROC (ort±std) | Kenar | Eğitim/seed |",
             "|---|---|---|---|---|---|---|"]
    for ds in all_results:
        for r in ds["results"]:
            if r.get("skipped"):
                lines.append(f"| {ds['dataset']} | {ds['task']} | {ds.get('n_rows') or '—'} | "
                              f"{r['name']} | 🚩 ATLANDI ({r.get('reason','')}) | | |")
            elif r.get("test_auroc_mean") is None:
                lines.append(f"| {ds['dataset']} | {ds['task']} | {ds.get('n_rows') or '—'} | "
                              f"{r['name']} | 🚩 BAŞARISIZ | | |")
            else:
                lines.append(
                    f"| {ds['dataset']} | {ds['task']} | {ds.get('n_rows') or '—'} | {r['name']} | "
                    f"{r['test_auroc_mean']:.4f} ± {r['test_auroc_std']:.4f} | "
                    f"{r.get('n_edges_added') if r.get('n_edges_added') is not None else '—'} | "
                    f"{r.get('mean_train_seconds_per_seed', 0):.1f} sn |"
                )
    return "\n".join(lines) + "\n"


def save(all_results: list[dict]) -> None:
    PARTIAL_PATH.write_text(json.dumps({"results": all_results}, indent=2), encoding="utf-8")


def main() -> None:
    all_results = [load_existing_relf1()]
    save(all_results)

    for ds_spec in DATASETS:
        ds, task = ds_spec["dataset"], ds_spec["task"]
        print(f"\n{'='*70}\n=== VERI SETI: {ds} / {task} (n_rows~{ds_spec['n_rows']}) ===\n{'='*70}")
        env = env_for(ds, task)
        ds_result = {"dataset": ds, "task": task, "n_rows": ds_spec["n_rows"], "results": []}

        # V0 baseline (shortcut YOK -- filter=None Python None'dır, "none" STRING'i
        # DEĞİL: run_single_seed.py bu ikisini ayırt eder -- None hiç --filter
        # geçirmez (temiz rb.data), "none" string'i k-hop shortcut'ları FİLTRESİZ
        # ekler (V1/V2'nin anlamı). V0 burada kesinlikle None olmalı.
        v0_spec = {"name": "V0_baseline", "k": None, "filter": None, "m": None, "batch_size": 512}
        try:
            print(f"  --- {v0_spec['name']} ---")
            result = run_variant(env, v0_spec)
            ds_result["results"].append(result)
            if not result.get("skipped") and result.get("test_auroc_mean") is not None:
                print(f"  {v0_spec['name']}: AUROC={result['test_auroc_mean']:.4f}±{result['test_auroc_std']:.4f}")
        except Exception:
            print(f"  🚩 {v0_spec['name']} BAŞARISIZ:")
            traceback.print_exc()
            ds_result["results"].append({**v0_spec, "error": traceback.format_exc(),
                                          "test_auroc_mean": None, "test_auroc_std": None})
        finally:
            all_results.append(ds_result)
            save(all_results)
            all_results.pop()

        for spec in VARIANTS:
            print(f"  --- {spec['name']} (k={spec['k']}, filter={spec['filter']}, m={spec['m']}) ---")
            try:
                result = run_variant(env, spec)
                ds_result["results"].append(result)
                if not result.get("skipped") and result.get("test_auroc_mean") is not None:
                    print(f"  {spec['name']}: AUROC={result['test_auroc_mean']:.4f}±{result['test_auroc_std']:.4f}, "
                          f"edges={result.get('n_edges_added')}")
            except Exception:
                print(f"  🚩 {spec['name']} BAŞARISIZ — bir sonraki varyanta geçiliyor:")
                traceback.print_exc()
                ds_result["results"].append({**spec, "error": traceback.format_exc(),
                                              "test_auroc_mean": None, "test_auroc_std": None})
            finally:
                all_results.append(ds_result)
                save(all_results)
                all_results.pop()

        all_results.append(ds_result)
        save(all_results)
        print(f"=== {ds} TAMAMLANDI ===")

    OUT_PATH.write_text(json.dumps({"results": all_results}, indent=2), encoding="utf-8")
    table = render_table(all_results)
    TABLE_PATH.write_text(table, encoding="utf-8")
    print("\n" + table)
    print(f"[run_multi_dataset] Yazıldı: {OUT_PATH}, {TABLE_PATH}")


if __name__ == "__main__":
    main()
