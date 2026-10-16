"""Task 3.2: Varyant matrisini çalıştır — V0-V5, her biri 5 seed.

| # | Varyant | k | Filtre | Amaç |
|---|---|---|---|---|
| V0 | Baseline | — | — | Referans (Task 1.1'den yeniden kullanılıyor, tekrar koşulmuyor) |
| V1 | Cheng & Luo taklidi | 2 | none | Rakip |
| V2 | Naif derinleştirme | 3 | none | H2'nin kontrolü |
| V3 | ER-filtreli | 3 | er_topm | Topolojik skorun katkısı |
| V4 | Semantik-filtreli | 3 | semantic_topm | Semantik skorun katkısı |
| V5 | Hibrit | 3 | hybrid_topm | Ana iddia |

V3-V5 için `m` (top-m bütçesi) plan.md'nin Task 3.2'sinde açıkça belirtilmemişti —
Task 3.3'ün sweep aralığının ({50,100,250,500,1000}) ortası olan **m=250**
varsayılan olarak kullanıldı (kullanıcı onayıyla, 2026-08-31).

🚩 **V1 VE V2 ikisi de varsayılan batch_size=512'de GPU OOM'a yol açıyordu**
(shortcut'lar races/constructors gibi hub tiplerine bağlanınca, her tohum sürücü
o hub'ın tüm native komşuluğunu kendi ayrık alt-grafında tekrar keşfediyor — V1'de
3.04M düğüm/batch, V2'de 918K düğüm/batch). Ölçülüp doğrulanan güvenli değerler:
V1 → batch_size=16 (2.88 GB tepe bellek), V2 → batch_size=64 (4.34 GB) — ikisi de
geniş güvenlik payıyla. Diğer varyantlar (V3-V5, yalnızca m=250 kenar) resmi 512'de
kalıyor.

🚩 **ER/semantik filtreleme, top-m seçmeden önce TÜM adayları (V2'de 3.87M) puanlar**
— bu, plan.md'nin D4 kararının ("şema-seviyesi/örneklenmiş tarama, tam değil")
önerdiği kısayolu KULLANMIYOR, kullanıcının açık isteğiyle (2026-08-31: "günün
sonunda optimizasyon ile hedeflediğimiz mutlak peak noktasını bir kez görelim
yeter"). Bilinen maliyet: ER puanlaması ~2.3 ms/sorgu × 3.87M ≈ **~150 dakika**
(V3 ve V5'in her biri için ayrı ayrı). Zaman sınırı yok, gece boyu koşacak şekilde
tasarlandı.

Her varyant için TAZE bir `data`/`col_stats_dict` inşa edilir (aynı GloVe önbelleğini
kullanarak, ~15 sn) — varyantlar arasında shortcut sızıntısı riskini tamamen ortadan
kaldırmak için (bir önceki varyantın kenarlarının bir sonrakine bulaşmaması).

**Hataya dayanıklılık (unattended gece koşusu için, kullanıcı onayıyla):** Bir seed
GPU OOM verirse, `batch_size` otomatik yarıya indirilip o seed yeniden denenir (en
fazla 3 kez). Bir varyantın tamamı başarısız olursa hata loglanır, script bir
SONRAKİ varyanta geçer (tüm koşuyu durdurmaz) — plana sadık kalarak, onay
beklemeden. Hiçbir dosya SİLİNMEZ (kullanıcı talimatı: `rm` yetkisi yok);
kısmi/başarısız sonuçlar `results/variants_partial.json`'a her varyant sonrası
ANINDA yazılır (script ortada kesilirse bile o ana kadarki sonuçlar kaybolmaz).
"""

from __future__ import annotations

import gc
import json
import time
import traceback
from pathlib import Path

import numpy as np
import run_baseline as rb
import torch
from effective_resistance import DATASET_SPEC, build_homogeneous_graph
from graph_with_shortcuts import add_shortcuts_to_data
from relbench import load_dataset
from relbench.modeling.graph import make_pkey_fkey_graph
from relbench.modeling.utils import get_stype_proposal
from shortcut_injection import inject_shortcuts
from text_embedder import GloveTextEmbedding
from torch_frame.config.text_embedder import TextEmbedderConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_M = 250
SEEDS = [1, 2, 3, 4, 5]
DEFAULT_BATCH_SIZE = rb.BATCH_SIZE
PARTIAL_PATH = REPO_ROOT / "results" / "variants_partial.json"

# V1/V2 varsayılan batch_size=512'de GPU OOM veriyordu (ölçülüp doğrulandı,
# 2026-08-31) — güvenli değerler burada sabitlendi.
VARIANTS = [
    {"name": "V1_cheng_luo", "k": 2, "filter": "none", "m": None, "batch_size": 16},
    {"name": "V2_naive_k3", "k": 3, "filter": "none", "m": None, "batch_size": 64},
    {"name": "V3_er_filtered", "k": 3, "filter": "er_topm", "m": DEFAULT_M, "batch_size": DEFAULT_BATCH_SIZE},
    {"name": "V4_semantic_filtered", "k": 3, "filter": "semantic_topm", "m": DEFAULT_M, "batch_size": DEFAULT_BATCH_SIZE},
    {"name": "V5_hybrid", "k": 3, "filter": "hybrid_topm", "m": DEFAULT_M, "batch_size": DEFAULT_BATCH_SIZE},
]


def run_seed_with_oom_retry(seed: int, initial_batch_size: int, max_retries: int = 3) -> dict:
    """`rb.run_seed(seed)`'i çalıştırır; GPU OOM olursa `rb.BATCH_SIZE`'ı yarıya
    indirip yeniden dener (en fazla `max_retries` kez) — unattended gece koşusu
    tek bir OOM'da tamamen durmasın diye (kullanıcı onayıyla, 2026-08-31).

    Her denemeden sonra (başarılı ya da OOM) `model`/`optimizer`/`loader_dict`
    `rb.run_seed` döndüğünde yerel kapsamdan çıkıyor, ama CPython'un referans
    sayımı döngüsel referanslar (autograd graph, DataLoader callback'leri) için
    yetersiz kalabilir -- bunlar yalnızca periyodik döngüsel GC taramasında
    toplanır. Faz 3.5'te (2026-09-01) art arda 5 seed'in AYNI süreç içinde
    çalıştığı görüldü ve tam olarak 5. seed'de sistem commit'i (RAM+pagefile)
    tükenip süreç donmuş halde bulundu (0.67/31.93 GB boş, sürecin kendi
    ayak izi 8 GB'a çıkmıştı) -- süreç öldürülünce boş RAM 1.43->8.23 GB'a
    sıçradı, yani birikim gerçekten BU sürecin GC'siz kalan nesnelerindendi.
    Bu yüzden her seed sonrası ZORUNLU `gc.collect()` + `torch.cuda.empty_cache()`
    eklendi (kullanıcı talimatı)."""
    bs = initial_batch_size
    for attempt in range(max_retries + 1):
        try:
            rb.BATCH_SIZE = bs
            result = rb.run_seed(seed)
            result["actual_batch_size"] = bs
            return result
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if attempt == max_retries:
                raise
            bs = max(1, bs // 2)
            print(f"  [OOM] seed={seed} batch_size={bs*2} -> yeniden deneniyor batch_size={bs}")
        finally:
            gc.collect()
            torch.cuda.empty_cache()
    raise RuntimeError("unreachable")


def build_fresh_data(db):
    """`rb`'nin resmi grafını (edge_index'i shortcut'sız/temiz) yeniden üretir —
    her varyant için taze, izole bir kopya (varyantlar arası kirlenme riski yok)."""
    col_to_stype_dict = get_stype_proposal(db)
    data, col_stats_dict = make_pkey_fkey_graph(
        db,
        col_to_stype_dict=col_to_stype_dict,
        text_embedder_cfg=TextEmbedderConfig(text_embedder=GloveTextEmbedding(device="cpu", out_dim=rb.TEXT_DIM), batch_size=256),
        cache_dir=str(rb.CACHE_DIR),
        remove_columns=rb.task.hidden_columns(),
    )
    return data, col_stats_dict


def run_variant(db, full_graph, all_drivers, spec: dict) -> dict:
    t0 = time.perf_counter()
    edges, log = inject_shortcuts(db, k=spec["k"], filter_name=spec["filter"], m=spec["m"], anchors=all_drivers)
    data, col_stats_dict = build_fresh_data(db)
    add_shortcuts_to_data(data, edges, full_graph.table_of, full_graph.offsets, k=spec["k"])
    setup_seconds = time.perf_counter() - t0

    rb.data = data
    rb.col_stats_dict = col_stats_dict

    runs = []
    for seed in SEEDS:
        result = run_seed_with_oom_retry(seed, spec["batch_size"])
        runs.append(result)
        print(f"  seed={seed} test_auroc={result['test_auroc']:.4f}")

    test_aurocs = np.array([r["test_auroc"] for r in runs])

    return {
        "variant": spec["name"],
        "k": spec["k"],
        "filter": spec["filter"],
        "m": spec["m"],
        "batch_size": spec["batch_size"],
        "n_candidates_before_filter": log["n_candidates_before_filter"],
        "n_edges_added": log["n_edges_added"],
        "setup_seconds": setup_seconds,
        "runs": runs,
        "test_auroc_mean": float(test_aurocs.mean()),
        "test_auroc_std": float(test_aurocs.std()),
        "mean_train_seconds_per_seed": float(np.mean([r["train_seconds"] for r in runs])),
    }


def render_table(results: list[dict], diff: float, pooled_std: float) -> str:
    lines = [
        "# Varyant Matrisi — Task 3.2\n",
        "| # | Varyant | k | Filtre | m | Eklenen kenar | Test AUROC (ort±std) | Eğitim/seed |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        if r.get("test_auroc_mean") is None:
            lines.append(f"| | {r.get('variant') or r.get('name')} | | | | | 🚩 BAŞARISIZ | |")
            continue
        lines.append(
            f"| | {r['variant']} | {r['k'] or '—'} | {r['filter'] or '—'} | {r['m'] or '—'} | "
            f"{r['n_edges_added']:,} | {r['test_auroc_mean']:.4f} ± {r['test_auroc_std']:.4f} | "
            f"{r.get('mean_train_seconds_per_seed', 0):.1f} sn |"
        )
    lines.append("")
    lines.append(f"**V5 vs V1 farkı:** {diff:+.4f} (havuzlanmış std: {pooled_std:.4f})")
    if abs(diff) > pooled_std:
        lines.append("→ Fark, havuzlanmış std'den büyük — **istatistiksel olarak anlamlı görünüyor** ✅")
    else:
        lines.append("→ Fark, havuzlanmış std'nin altında — **anlamlı değil, dikkatli yorumlanmalı** 🚩")
    return "\n".join(lines) + "\n"


def main() -> None:
    db = load_dataset(DATASET_SPEC).get_db()
    full_graph = build_homogeneous_graph(db)
    driver_offset = full_graph.offsets["drivers"]
    n_drivers = int((full_graph.table_of == "drivers").sum())
    all_drivers = [driver_offset + i for i in range(n_drivers)]

    baseline_path = REPO_ROOT / "results" / "baseline.json"
    v0_raw = json.loads(baseline_path.read_text(encoding="utf-8"))
    results = [
        {
            "variant": "V0_baseline",
            "k": None,
            "filter": None,
            "m": None,
            "batch_size": DEFAULT_BATCH_SIZE,
            "n_candidates_before_filter": 0,
            "n_edges_added": 0,
            "setup_seconds": 0.0,
            "runs": v0_raw["runs"],
            "test_auroc_mean": v0_raw["test_auroc_mean"],
            "test_auroc_std": v0_raw["test_auroc_std"],
            "mean_train_seconds_per_seed": v0_raw["mean_train_seconds_per_seed"],
        }
    ]

    # results/baseline.json'ı burada kaydediyoruz ki script ortada kesilirse bile
    # V0 kaybolmasın (hiçbir dosya SİLİNMİYOR, yalnızca üzerine yazılıyor — kullanıcı talimatı).
    PARTIAL_PATH.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")

    for spec in VARIANTS:
        print(f"\n=== {spec['name']} (k={spec['k']}, filter={spec['filter']}, m={spec['m']}, bs={spec['batch_size']}) ===")
        t0 = time.perf_counter()
        try:
            result = run_variant(db, full_graph, all_drivers, spec)
            results.append(result)
            print(
                f"{spec['name']}: AUROC={result['test_auroc_mean']:.4f}±{result['test_auroc_std']:.4f}, "
                f"edges={result['n_edges_added']:,}, setup={result['setup_seconds']:.1f}s, "
                f"toplam={time.perf_counter()-t0:.1f}s"
            )
        except Exception:
            print(f"🚩 {spec['name']} BAŞARISIZ OLDU — hata loglanıyor, bir sonraki varyanta geçiliyor:")
            traceback.print_exc()
            results.append({**spec, "error": traceback.format_exc(), "test_auroc_mean": None, "test_auroc_std": None})
        finally:
            # Her varyant sonrası ANINDA ara-kayıt — script gece ortasında kesilirse
            # o ana kadarki sonuçlar kaybolmasın.
            PARTIAL_PATH.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
            torch.cuda.empty_cache()

    completed = [r for r in results if r.get("test_auroc_mean") is not None]
    v1 = next((r for r in completed if r["variant"] == "V1_cheng_luo"), None)
    v5 = next((r for r in completed if r["variant"] == "V5_hybrid"), None)
    if v1 and v5:
        diff = v5["test_auroc_mean"] - v1["test_auroc_mean"]
        pooled_std = float(np.sqrt(v1["test_auroc_std"] ** 2 + v5["test_auroc_std"] ** 2))
    else:
        diff, pooled_std = None, None

    out = {"seeds": SEEDS, "default_m": DEFAULT_M, "results": results, "v5_vs_v1_diff": diff, "v5_vs_v1_pooled_std": pooled_std}
    (REPO_ROOT / "results" / "variants.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    if diff is not None:
        table = render_table(results, diff, pooled_std)
        (REPO_ROOT / "results" / "variants_table.md").write_text(table, encoding="utf-8")
        print("\n" + table)
    print("[run_variants] Yazıldı: results/variants.json" + (", results/variants_table.md" if diff is not None else " (tablo için V1 ve V5 gerekiyor, biri eksik)"))


if __name__ == "__main__":
    main()
