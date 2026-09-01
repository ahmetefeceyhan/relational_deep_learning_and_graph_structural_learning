"""Faz 3.5 / Task 3.4 + 3.5: Karar Noktası öncesi confound doğrulama.

Task 3.2'nin ölçümü karar tablosunun "V5 < V1 → DUR" satırına düşüyor, ama bu
karşılaştırma İKİ yapısal confound taşıyor (bkz. plan.md §Faz 3.5):

  C1) batch_size — V1 bs=16 (epoch başına 85 gradyan adımı) vs V0/V3/V4/V5 bs=512
      (~3 adım). 10 epoch'ta 850 vs 30 güncelleme, 28 kat fark. V1 tam da karar
      tablosunun eşiği olduğu için bu doğrudan "DUR" hükmünü etkiliyor.
  C2) kenar bütçesi — V1 grafa 30.584 kenar ekliyor, V5 yalnızca 250. 74K düğümlü
      bir grafta 250 kenar topolojik olarak neredeyse görünmez.

Bu script iki koşuyu yapar:

  Task 3.4 — V0 @ bs=16 (shortcut YOK, sadece batch_size değişti)
      C1'i tek başına izole eder. Yorum kuralı plan.md'de koşudan ÖNCE sabitlendi:
        V0@16 ≈ 0.80  -> V1'in üstünlüğü batch_size'dan, "DUR" GEÇERSİZ
        V0@16 ≈ 0.785 -> batch_size etkisiz, "DUR" ayakta
        V0@16 düşük   -> küçük batch zarar veriyor, ayrıca incelenmeli

  Task 3.5 — V5 @ m=30584, bs=16 (V1 ile kenar bütçesi VE batch_size eşit)
      C1 ve C2'yi AYNI ANDA kapatır. İkisini ayrı ayrı kapatmak D5'i ("her fazda
      tek değişken değişir") yine ihlal ederdi: V5@30584'ü bs=512'de koşmak, m'i
      düzeltirken batch_size'ı bozuk bırakırdı. H1 ve H2'nin adil testi budur.

🚩 SKOR CACHE'İ: V5'in hibrit skorlaması TÜM 3.87M adayı puanlar (Task 3.2'de
ölçüldü: ~11.580 sn ≈ 193 dk). Top-m kesme noktası puanlamadan SONRA geldiği için
m'i büyütmek puanlama maliyetini HİÇ artırmaz. Bu script skorları bir kez hesaplayıp
`results/_scores/`'a yazar; sonraki çağrılar (ve Task 3.3'ün m-sweep'i) cache'ten
okur. Cache anahtarı (k, filtre, anchor kümesi) üçlüsünün hash'i — anchor kümesi
değişirse cache otomatik geçersiz olur.

Çalıştırma (hedef makine, venv içinde):
    .venv\\Scripts\\python.exe experiments\\verify_confounds.py

⚠️ ~1.5-4.5 saat sürer (skor cache'i yoksa). Task 3.2'nin dersi: Bash'in
`run_in_background`'ı ~10 dk'da sessizce öldürüyor — bu koşu için tamamen ayrık bir
OS süreci kullanın:
    Start-Process -FilePath ".venv\\Scripts\\python.exe" `
        -ArgumentList "experiments\\verify_confounds.py" `
        -RedirectStandardOutput "confound_run.log" `
        -RedirectStandardError "confound_run.err" -NoNewWindow

Hataya dayanıklılık (Task 3.2'nin `run_variants.py`'siyle aynı sözleşme): OOM'da
batch_size otomatik yarılanır (3 deneme), bir koşu tamamen başarısız olursa hata
loglanıp bir sonrakine geçilir, her koşu sonrası `confound_check.json`'a ANINDA
ara-kayıt yapılır. Hiçbir dosya SİLİNMEZ.

Çıktılar:
  results/confound_check.json   ← ham sonuçlar + mekanik yorumlar (git'e girer)
  results/confound_check.md     ← okunabilir rapor (git'e girer)
  results/_scores/*.npz         ← skor cache'i (.gitignore'da `*.npz` — repoya
                                  GİRMEZ, bilinçli: ~62 MB ara veri. Hedef
                                  makinede kalır, Task 3.3'ün sweep'i kullanır.)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from effective_resistance import DATASET_SPEC, build_homogeneous_graph
from relbench import load_dataset
from shortcut_injection import inject_shortcuts

EXP_DIR = Path(__file__).resolve().parent
SEED_TIMEOUT_SECONDS = 1800

REPO_ROOT = Path(__file__).resolve().parent.parent
SEEDS = [1, 2, 3, 4, 5]
OUT_PATH = REPO_ROOT / "results" / "confound_check.json"
SCORE_CACHE_DIR = REPO_ROOT / "results" / "_scores"

# V1'in Task 3.2'de gerçekten eklediği kenar sayısı (results/variants.json'dan
# okunur — burada sabit yazmak, V1 yeniden koşulursa sessizce yanlış olurdu).
V1_VARIANT_NAME = "V1_cheng_luo"
CONFOUND_BATCH_SIZE = 16  # V1'in kullandığı değer


def load_v1_reference() -> dict:
    """Task 3.2'nin V1 sonucunu okur — kenar sayısı ve batch_size buradan gelir."""
    variants = json.loads((REPO_ROOT / "results" / "variants.json").read_text(encoding="utf-8"))
    v1 = next((r for r in variants["results"] if r.get("variant") == V1_VARIANT_NAME), None)
    if v1 is None:
        raise RuntimeError(
            f"results/variants.json içinde {V1_VARIANT_NAME} bulunamadı — "
            "Task 3.2 tamamlanmadan bu script çalıştırılamaz."
        )
    return v1


def _cache_key(k: int, filter_name: str, anchors: list[int]) -> str:
    """Anchor kümesi de anahtara girer — anchor'lar değişirse cache geçersiz olmalı."""
    h = hashlib.sha256()
    h.update(f"{k}|{filter_name}|{len(anchors)}|".encode())
    h.update(np.asarray(anchors, dtype=np.int64).tobytes())
    return h.hexdigest()[:16]


def inject_with_score_cache(db, k: int, filter_name: str, m: int, anchors: list[int]) -> tuple[list, dict]:
    """`inject_shortcuts`'ın cache'li sarmalayıcısı.

    İlk çağrıda TÜM adayları puanlar (pahalı: ~193 dk) ve `(u, v, skor)` üçlülerini
    diske yazar. Sonraki çağrılar puanlamayı tamamen atlar — yalnızca top-m kesimi
    yeniden yapılır, ki bu m'den bağımsız olarak saniyeler sürer.

    NOT: cache yalnızca (u, v, score) tutar; `ShortcutEdge`'in `n_paths`/
    `relation_paths` metadata'sı DIŞARIDA bırakıldı (3.87M kenar × yol listesi
    belleğe/diske sığmaz ve GNN'e zaten beslenmiyor — bkz. Task 3.1 notu, D1).
    Bu metadata'ya ihtiyaç duyan bir ablasyon ileride yapılırsa cache'siz yola
    dönülmelidir.

    Cache formatı `.npz` (Python tuple listesi DEĞİL): 3.87M aday için tuple
    listesi ~0.57 GB tutar ve pickle sırasında bir kopya daha çıkarır; aynı veri
    üç NumPy dizisi olarak ~62 MB. Bu makinede (16 GB RAM) fark önemli.
    """
    SCORE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = _cache_key(k, filter_name, anchors)
    ds_name = os.environ.get("RDL_DATASET", "rel-f1")
    cache_path = SCORE_CACHE_DIR / f"scores_{ds_name}_k{k}_{filter_name}_{key}.npz"

    if cache_path.exists():
        print(f"  [cache] Skorlar okunuyor: {cache_path.name}")
        t0 = time.perf_counter()
        with np.load(cache_path) as z:
            u_arr, v_arr, s_arr = z["u"], z["v"], z["score"]
            n_candidates = int(z["n_candidates_before_filter"])
        print(f"  [cache] {len(u_arr):,} skorlanmış aday, {time.perf_counter()-t0:.1f} sn")
    else:
        print(f"  [cache] YOK — tam puanlama yapılıyor (~193 dk bekleniyor, k={k}, {filter_name})")
        t0 = time.perf_counter()
        # m=None -> top-m kesimi YOK, tüm adaylar skorlarıyla birlikte döner.
        edges, log = inject_shortcuts(db, k=k, filter_name=filter_name, m=None, anchors=anchors)
        u_arr = np.fromiter((e.u for e in edges), dtype=np.int64, count=len(edges))
        v_arr = np.fromiter((e.v for e in edges), dtype=np.int64, count=len(edges))
        s_arr = np.fromiter(
            ((e.score if e.score is not None else 0.0) for e in edges),
            dtype=np.float64, count=len(edges),
        )
        n_candidates = log["n_candidates_before_filter"]
        del edges  # 3.87M ShortcutEdge (~1.9 GB) — eğitim başlamadan bırakılmalı
        np.savez_compressed(
            cache_path, u=u_arr, v=v_arr, score=s_arr,
            n_candidates_before_filter=np.array(n_candidates),
        )
        print(f"  [cache] Puanlama {time.perf_counter()-t0:.1f} sn, yazıldı: {cache_path.name}")

    # `inject_shortcuts` filtreli yolda zaten skora göre azalan sıralıyor; cache'in
    # bu garantiyi koruduğuna güvenmek yerine burada tekrar sıralıyoruz (ucuz, ve
    # cache formatı ileride değişirse sessiz bir hata olmasın).
    if m is not None and m < len(s_arr):
        # argpartition + kısmi sıralama: tam argsort (3.87M) yerine yalnızca
        # top-m'i sıralar.
        part = np.argpartition(-s_arr, m - 1)[:m]
        order = part[np.argsort(-s_arr[part])]
    else:
        order = np.argsort(-s_arr)
    top = [(int(u_arr[i]), int(v_arr[i]), float(s_arr[i])) for i in order]

    class _Edge:
        """`add_shortcuts_to_data`'nın ihtiyaç duyduğu minimal arayüz (u, v)."""
        __slots__ = ("u", "v", "score")

        def __init__(self, u, v, score):
            self.u, self.v, self.score = u, v, score

    edges_out = [_Edge(u, v, s) for u, v, s in top]
    log_out = {
        "k": k,
        "filter": filter_name,
        "m": m,
        "n_anchors": len(anchors),
        "n_candidates_before_filter": n_candidates,
        "n_edges_added": len(edges_out),
        "score_cache": cache_path.name,
    }
    return edges_out, log_out


def run_seed_isolated(
    seed: int, batch_size: int, k: int = None, filter_name: str = None, m: int = None,
    max_retries: int = 2,
) -> dict:
    """Seed'i `run_single_seed.py` alt sürecinde çalıştırır -- TAM süreç
    izolasyonu (bkz. modül docstring'i, Faz 3.5 bulgusu 2026-09-01: art arda 5
    seed AYNI süreçte çalışınca 5. seed'de sistem RAM/commit tükenip süreç
    CPU'suz şekilde donuyordu; `gc.collect()`/`torch.cuda.empty_cache()` bunu
    çözmedi; seed=5 İZOLE çalıştırıldığında 159.6 sn'de sorunsuz tamamlandı --
    kanıt: sorun seed'in verisinde değil, önceki seed'lerin süreçte bıraktığı,
    Python/CUDA GC'sinin göremediği birikimde). Her seed kendi taze OS
    sürecinde çalışır, süreç bitince işletim sistemi TÜM belleği garanti geri
    alır.

    Alt süreç zaman aşımına uğrarsa veya başarısız olursa (`max_retries` kez),
    `batch_size` yarıya indirilip yeniden denenir -- `run_variants.py`'nin
    OOM-retry sözleşmesiyle aynı ruhta."""
    bs = batch_size
    for attempt in range(max_retries + 1):
        cmd = [sys.executable, "run_single_seed.py", "--seed", str(seed), "--batch-size", str(bs)]
        if filter_name is not None:
            cmd += ["--k", str(k), "--filter", filter_name, "--m", str(m)]
        try:
            proc = subprocess.run(
                cmd, cwd=str(EXP_DIR), capture_output=True, text=True,
                encoding="utf-8", errors="replace",
                timeout=SEED_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            print(f"  [timeout] seed={seed} bs={bs} -- {SEED_TIMEOUT_SECONDS}s içinde bitmedi")
            if attempt == max_retries:
                raise RuntimeError(f"seed {seed}: {max_retries + 1} denemede de zaman aşımına uğradı")
            bs = max(1, bs // 2)
            continue
        if proc.returncode != 0:
            tail = proc.stderr[-3000:]
            print(f"  [fail] seed={seed} bs={bs} -- alt süreç başarısız (exit {proc.returncode}):\n{tail}")
            if attempt == max_retries:
                raise RuntimeError(f"seed {seed}: {max_retries + 1} denemede de başarısız:\n{tail}")
            bs = max(1, bs // 2)
            continue
        line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT_JSON:")), None)
        if line is None:
            raise RuntimeError(f"seed {seed}: RESULT_JSON bulunamadı, stdout:\n{proc.stdout[-2000:]}")
        return json.loads(line[len("RESULT_JSON:"):])
    raise RuntimeError("unreachable")


def run_configuration(db, full_graph, all_drivers, spec: dict) -> dict:
    """Tek bir konfigürasyonu 5 seed ile koşar -- her seed AYRI bir OS
    sürecinde (bkz. `run_seed_isolated`).

    `spec["filter"] is None` -> shortcut YOK (V0 rejimi, Task 3.4).
    """
    t0 = time.perf_counter()

    if spec["filter"] is None:
        log = {"n_candidates_before_filter": 0, "n_edges_added": 0}
    else:
        # Yalnızca skor cache'ini ısıtmak (yoksa hesaplamak, ~193 dk) ve `log`
        # bilgisini almak için -- `data`/shortcut enjeksiyonu artık burada
        # DEĞİL, her seed'in kendi izole alt sürecinde yapılıyor
        # (`run_single_seed.py`), cache sayesinde bu saniyeler sürüyor.
        _edges, log = inject_with_score_cache(
            db, k=spec["k"], filter_name=spec["filter"], m=spec["m"], anchors=all_drivers
        )

    setup_seconds = time.perf_counter() - t0

    runs = []
    for seed in SEEDS:
        result = run_seed_isolated(
            seed, spec["batch_size"], k=spec["k"], filter_name=spec["filter"], m=spec["m"]
        )
        runs.append(result)
        print(f"  seed={seed} test_auroc={result['test_auroc']:.4f}")

    test_aurocs = np.array([r["test_auroc"] for r in runs])
    return {
        "name": spec["name"],
        "task": spec["task"],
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


def interpret_task_34(v0_bs16_mean: float, v0_512_mean: float, v1_mean: float) -> dict:
    """plan.md Task 3.4'ün yorum tablosunu MEKANİK olarak uygular.

    Tablo koşudan önce sabitlendi (duygusal yorum yapmamak için). Karar, V0@16'nın
    iki referanstan (V0@512 ve V1) hangisine daha yakın olduğuna bakar.
    """
    d_to_v1 = abs(v0_bs16_mean - v1_mean)
    d_to_v0 = abs(v0_bs16_mean - v0_512_mean)

    if v0_bs16_mean < v0_512_mean - 0.02:
        verdict = "V0@16_BELIRGIN_DUSUK"
        meaning = (
            "Küçük batch bu görevde zarar veriyor. V1 shortcut'a RAĞMEN düşük bir "
            "rejimde 0.8034 almış demektir — ayrıca incelenmeli."
        )
        decision_impact = "Karar tablosu doğrudan uygulanamaz, ek inceleme gerekir."
    elif d_to_v1 < d_to_v0:
        verdict = "BATCH_SIZE_ACIKLIYOR"
        meaning = (
            "V0@16, V1'e V0@512'den daha yakın — V1'in üstünlüğü shortcut "
            "mekanizmasından değil, batch_size'dan (28× daha fazla gradyan "
            "güncellemesi) geliyor."
        )
        decision_impact = (
            "🚩 'V5 < V1 → DUR' hükmü GEÇERSİZ. Karar tablosu, eşik olarak V1 yerine "
            "V0@16 alınarak yeniden uygulanmalı."
        )
    else:
        verdict = "BATCH_SIZE_ETKISIZ"
        meaning = (
            "V0@16, V0@512'ye yakın kaldı — batch_size tek başına V1'in skorunu "
            "açıklamıyor, V1'in üstünlüğü gerçek görünüyor."
        )
        decision_impact = "'DUR' hükmü ayakta kalır; C1 confound'u kapandı."

    # V0@16 iki referansın tam ortasına düşerse "hangisine daha yakın" testi
    # yazı-tura'ya döner. Böyle bir sonucu kesin hüküm gibi raporlamak yanıltıcı
    # olur — ayrıca işaretlenir.
    #
    # Eşik ORAN olarak tanımlı, mutlak fark olarak değil: V0@512 ile V1 arası
    # yalnızca 0.018 olduğu için, mutlak bir eşik (ör. std/2 = 0.0116) neredeyse
    # her sonucu "belirsiz" ilan ederdi — 3 kat daha yakın olan net bir sonuç
    # bile. Yakın referans, uzak referansın en fazla %70'i kadar uzaktaysa ayrım
    # gerçek sayılır; aksi halde belirsiz.
    nearer, farther = min(d_to_v1, d_to_v0), max(d_to_v1, d_to_v0)
    ambiguous = nearer > 0.7 * farther

    return {
        "verdict": verdict,
        "ambiguous": ambiguous,
        "ambiguity_note": (
            "🚩 V0@16 iki referansın neredeyse tam ortasına düştü — bu hüküm "
            "gürültüden ayırt edilemiyor, tek başına karar dayanağı yapılmamalı. "
            "R3/R11'in öngördüğü güç sorununun bir başka görünümü; seed sayısını "
            "10'a çıkarmak ayrımı netleştirebilir."
        ) if ambiguous else None,
        "meaning": meaning,
        "decision_impact": decision_impact,
        "v0_bs16_mean": v0_bs16_mean,
        "v0_bs512_mean": v0_512_mean,
        "v1_mean": v1_mean,
        "distance_to_v1": d_to_v1,
        "distance_to_v0_512": d_to_v0,
    }


def interpret_task_35(v5_fair_mean: float, v5_fair_std: float, v1_mean: float, v1_std: float,
                      v0_512_mean: float, v2_mean: float) -> dict:
    """H1 ve H2'nin ADİL testi — kenar bütçesi ve batch_size eşitlenmiş halde."""
    diff = v5_fair_mean - v1_mean
    pooled_std = float(np.sqrt(v5_fair_std**2 + v1_std**2))
    significant = abs(diff) > pooled_std

    h1 = "✅ SAĞLANDI" if (v5_fair_mean > v1_mean and v5_fair_mean > v0_512_mean) else "❌ SAĞLANMADI"
    h2 = "✅ SAĞLANDI" if v5_fair_mean > v2_mean else "❌ SAĞLANMADI"

    if not significant:
        note = (
            "🚩 Fark havuzlanmış std'nin ALTINDA — istatistiksel olarak anlamlı değil. "
            "Bu durumda karar tablosunun 'V5 ≈ V1 ≈ V0 → GENİŞLET' satırı, "
            "'V5 < V1 → DUR' satırından daha doğru bir okumadır (bkz. plan.md R11)."
        )
    else:
        note = "Fark havuzlanmış std'den büyük — istatistiksel olarak anlamlı görünüyor."

    return {
        "v5_fair_mean": v5_fair_mean,
        "v5_fair_std": v5_fair_std,
        "v1_mean": v1_mean,
        "diff_v5_vs_v1": diff,
        "pooled_std": pooled_std,
        "statistically_significant": significant,
        "H1_verdict": h1,
        "H2_verdict": h2,
        "note": note,
    }


def render_report(payload: dict) -> str:
    lines = [
        "# Confound Doğrulama — Task 3.4 + 3.5\n",
        "> Karar Noktası'ndan ÖNCE koşulması zorunlu (plan.md §Faz 3.5).",
        "> Amaç 'DUR'u iptal etmek değil, kararın **doğru sebeple** verildiğinden emin olmak.\n",
        "## Koşulan konfigürasyonlar\n",
        "| Konf. | Görev | k | Filtre | m | Kenar | batch_size | Test AUROC (ort±std) | Eğitim/seed |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in payload["results"]:
        if r.get("test_auroc_mean") is None:
            lines.append(f"| {r.get('name')} | {r.get('task')} | | | | | | 🚩 BAŞARISIZ | |")
            continue
        lines.append(
            f"| {r['name']} | {r['task']} | {r['k'] or '—'} | {r['filter'] or '—'} | "
            f"{r['m'] or '—'} | {r['n_edges_added']:,} | {r['batch_size']} | "
            f"{r['test_auroc_mean']:.4f} ± {r['test_auroc_std']:.4f} | "
            f"{r['mean_train_seconds_per_seed']:.1f} sn |"
        )

    lines.append("\n## Task 3.4 — batch_size confound'u (C1)\n")
    t34 = payload.get("task_3_4_interpretation")
    if t34:
        lines += [
            f"- V0 @ bs=512 (Task 1.1): **{t34['v0_bs512_mean']:.4f}**",
            f"- V0 @ bs=16 (bu koşu): **{t34['v0_bs16_mean']:.4f}**",
            f"- V1 @ bs=16 (Task 3.2): **{t34['v1_mean']:.4f}**",
            f"- |V0@16 − V1| = {t34['distance_to_v1']:.4f}, "
            f"|V0@16 − V0@512| = {t34['distance_to_v0_512']:.4f}",
            "",
            f"**Hüküm: `{t34['verdict']}`**",
            "",
            f"{t34['meaning']}",
            "",
            f"➡️ {t34['decision_impact']}",
        ]
        if t34.get("ambiguous"):
            lines += ["", t34["ambiguity_note"]]
    else:
        lines.append("🚩 Koşulmadı veya başarısız oldu.")

    lines.append("\n## Task 3.5 — kenar bütçesi eşitlenmiş adil karşılaştırma (C1 + C2)\n")
    t35 = payload.get("task_3_5_interpretation")
    if t35:
        lines += [
            f"- V5 @ m={payload.get('v1_edge_count'):,}, bs=16 (bu koşu): "
            f"**{t35['v5_fair_mean']:.4f} ± {t35['v5_fair_std']:.4f}**",
            f"- V1 @ 30.584 kenar, bs=16 (Task 3.2): **{t35['v1_mean']:.4f}**",
            f"- Fark: **{t35['diff_v5_vs_v1']:+.4f}** (havuzlanmış std: {t35['pooled_std']:.4f})",
            "",
            f"- **H1** (V5 > V0 ve V5 > V1): {t35['H1_verdict']}",
            f"- **H2** (V5 > V2): {t35['H2_verdict']}",
            "",
            t35["note"],
        ]
    else:
        lines.append("🚩 Koşulmadı veya başarısız oldu.")

    lines.append("\n---\n")
    lines.append(
        "> Bu rapor `experiments/verify_confounds.py` tarafından otomatik üretildi. "
        "Yorum tabloları plan.md'de **koşudan önce** sabitlenmişti."
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    v1 = load_v1_reference()
    v1_edge_count = int(v1["n_edges_added"])
    v1_mean, v1_std = float(v1["test_auroc_mean"]), float(v1["test_auroc_std"])
    print(f"[confound] V1 referansı: {v1_edge_count:,} kenar, bs={v1['batch_size']}, "
          f"AUROC={v1_mean:.4f}±{v1_std:.4f}")

    baseline = json.loads((REPO_ROOT / "results" / "baseline.json").read_text(encoding="utf-8"))
    v0_512_mean = float(baseline["test_auroc_mean"])

    variants = json.loads((REPO_ROOT / "results" / "variants.json").read_text(encoding="utf-8"))
    v2 = next(r for r in variants["results"] if r.get("variant") == "V2_naive_k3")
    v2_mean = float(v2["test_auroc_mean"])

    db = load_dataset(DATASET_SPEC).get_db()
    full_graph = build_homogeneous_graph(db)
    driver_offset = full_graph.offsets["drivers"]
    n_drivers = int((full_graph.table_of == "drivers").sum())
    all_drivers = [driver_offset + i for i in range(n_drivers)]

    configs = [
        {
            "name": "V0_bs16",
            "task": "3.4",
            "k": None,
            "filter": None,
            "m": None,
            "batch_size": CONFOUND_BATCH_SIZE,
        },
        {
            "name": "V5_fair_budget",
            "task": "3.5",
            "k": 3,
            "filter": "hybrid_topm",
            "m": v1_edge_count,  # V1 ile BİREBİR aynı kenar bütçesi
            "batch_size": CONFOUND_BATCH_SIZE,  # V1 ile BİREBİR aynı batch_size
        },
    ]

    payload = {
        "seeds": SEEDS,
        "v1_edge_count": v1_edge_count,
        "v1_reference": {"test_auroc_mean": v1_mean, "test_auroc_std": v1_std,
                         "batch_size": v1["batch_size"]},
        "v0_bs512_reference": v0_512_mean,
        "v2_reference": v2_mean,
        "results": [],
    }

    for spec in configs:
        print(f"\n=== {spec['name']} (Task {spec['task']}, k={spec['k']}, "
              f"filter={spec['filter']}, m={spec['m']}, bs={spec['batch_size']}) ===")
        t0 = time.perf_counter()
        try:
            result = run_configuration(db, full_graph, all_drivers, spec)
            payload["results"].append(result)
            print(f"{spec['name']}: AUROC={result['test_auroc_mean']:.4f}"
                  f"±{result['test_auroc_std']:.4f}, edges={result['n_edges_added']:,}, "
                  f"toplam={time.perf_counter()-t0:.1f}s")
        except Exception:
            print(f"🚩 {spec['name']} BAŞARISIZ — hata loglanıyor, bir sonrakine geçiliyor:")
            traceback.print_exc()
            payload["results"].append({**spec, "error": traceback.format_exc(),
                                       "test_auroc_mean": None, "test_auroc_std": None})
        finally:
            # Her koşu sonrası ANINDA ara-kayıt (Task 3.2'nin sözleşmesi).
            OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
            OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    v0_16 = next((r for r in payload["results"]
                  if r.get("name") == "V0_bs16" and r.get("test_auroc_mean") is not None), None)
    if v0_16:
        payload["task_3_4_interpretation"] = interpret_task_34(
            v0_16["test_auroc_mean"], v0_512_mean, v1_mean
        )

    v5_fair = next((r for r in payload["results"]
                    if r.get("name") == "V5_fair_budget" and r.get("test_auroc_mean") is not None), None)
    if v5_fair:
        payload["task_3_5_interpretation"] = interpret_task_35(
            v5_fair["test_auroc_mean"], v5_fair["test_auroc_std"],
            v1_mean, v1_std, v0_512_mean, v2_mean
        )

    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    report = render_report(payload)
    (REPO_ROOT / "results" / "confound_check.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"[confound] Yazıldı: {OUT_PATH}, results/confound_check.md")


if __name__ == "__main__":
    main()
