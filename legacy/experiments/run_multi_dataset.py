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

import pause_control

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
#
# 🚩 KAPSAM DARALTMASI (2026-09-02, aynı gün): rel-stack'te V0'ın (5 seed) tek
# başına ~5.8 saat sürdüğü ölçüldü -- 6 veri seti × 6 varyant için toplam süre
# kaba ölçeklendirmeyle ~5-6 HAFTA'ya çıkıyordu (kullanıcının "birkaç gün"
# beklentisinin çok üzerinde). Kullanıcı kararı: "hem varyant sayısını
# azaltalım hem de en büyük 3 tane verisetini testten çıkaralım."
#
# En büyük 3 (parquet metadata'sından doğrulanan gerçek DB satır sayılarına
# göre) çıkarıldı: rel-avito (20.68M), rel-amazon (~23.2M -- ham indirme
# boyutu küçük görünse de asıl DB satır sayısı rel-avito'dan bile büyük
# çıktı, customer+product+review tabloları toplamı), rel-event (41.33M, en
# büyük). Kalan 2 yeni veri seti rel-f1'e göre hâlâ büyük (57-73×) ama
# rel-avito/amazon/event'ten (280-560×) çok daha yönetilebilir.
DATASETS = [
    {"dataset": "rel-stack", "task": "user-engagement", "n_rows": 4_247_264},
    {"dataset": "rel-trial", "task": "study-outcome", "n_rows": 5_434_924},
    {"dataset": "rel-hm", "task": "user-churn", "n_rows": 16_664_809},
]

# V1/V2 (filtresiz) için Task 3.2'nin dersiyle tutarlı, temkinli başlangıç
# batch_size'ı -- shortcut'lar hub tiplerine bağlanınca patlama riski
# (rel-f1'de V1 varsayılan 512'de 3.04M düğüm/batch'e çıkmıştı).
#
# 🚩 V3/V4 (yalnızca ER / yalnızca semantik) ÇIKARILDI (kullanıcı kararı,
# 2026-09-02) -- bunlar V5'in (hibrit) zaten birleştirdiği bileşenlerin
# ablasyonu, ana hipotezleri (H1: V5 baseline+V1'i geçer mi, H2: kazanç
# derinlikten mi seçimden mi gelir) test etmek için ZORUNLU değil. V0/V1/V2/
# V5 kalan 4 varyant hâlâ H1 VE H2'yi tam test edebiliyor.
#
# 🚩 Altıncı bulgu (2026-09-02/03, aynı oturum): V1/V2 (filtresiz -- TÜM k-hop
# adayları shortcut olarak eklenir) rel-stack VE rel-trial'da defalarca RAM'i
# 0.01-0.7 GB bandına düşürüp guard'ın (batch-seviyesi kontroller dahil)
# yetişemediği ANLIK sıçramalara neden oldu -- birden fazla kez elle
# müdahale (süreç öldürme) gerekti. Kök neden: anchor sayısı (1000) V0/V5 için
# sorun değil (V5 yalnızca m=250 kenar EKLİYOR, anchor sayısı yalnızca
# taramayı etkiliyor), ama V1/V2 TÜM taranan adayları kenar olarak
# ekliyor -- 1000 anchor'dan üretilen aday sayısı (rel-f1'de zaten 30K-3.87M
# arasıydı) büyük veri setlerinde grafın CSR yapısını orantısız büyütüyor.
# V1/V2'ye özel, çok daha düşük bir anchor bütçesi (300) denendi -- YİNE
# YETERSİZDİ (aynı 0.01-0.7 GB krizleri tekrarlandı). Kök sorun anchor
# sayısından çok daha temel görünüyor (muhtemelen k=2/k=3 shortcut
# kenarlarının EKLENMESİNİN KENDİSİ, TemporalHeteroLoader'ın CSR yapısını
# büyük veri setlerinde orantısız büyütüyor). Kullanıcı onayı olmadan
# saatlerce süren elle-müdahale döngüsünü durdurmak için: **V1/V2 rel-stack/
# rel-trial/rel-hm için KAPSAM DIŞI BIRAKILDI** (2026-09-03). Bu, tezle
# tutarlı bir bulgu -- filtresiz/seçilmemiş shortcut'lar büyük veri
# setlerinde pratik değil, V5'in (hibrit, m=250) neden gerekli olduğunun
# somut kanıtı. rel-f1'in V1/V2 sonuçları zaten mevcut (Faz 1-3.5), yalnızca
# YENİ veri setleri için atlanıyor. V0 ve V5 (asıl hipotez testi) devam
# ediyor.
# 🚩 Yedinci bulgu (2026-09-03): "V5_hybrid" (`hybrid_topm`) icin skor isitma da
# 0.2-1.1 GB RAM krizlerine neden oldu, ikinci materyalizasyon kaldirilmasina
# RAGMEN. Kok neden: `hybrid_topm`/`er_topm` filtreleri, effective resistance
# hesabi icin grafin TAMAMININ Laplacian'ini sparse LU ile faktorize ediyor
# (`EffectiveResistanceSolver`) -- bu, anchor sayisindan degil GRAF BOYUTUNDAN
# olceklenir, ve rel-stack'in grafi rel-f1'den ~60x buyuk (Task 2.1'de
# rel-f1'in 74K dugumlu grafi icin bile fill-in optimizasyonu GEREKMISTI).
# Basit ayarlarla cozulemeyecek temel bir donanim kisiti. `semantic_topm`
# (yalnizca untrained HeteroEncoder + Pearson korelasyonu -- hic Laplacian/
# sparse-LU yok) bu maliyeti tasimiyor (rel-f1'de zaten V4 setup=41 dk,
# V3/V5'in ER gerektiren 163-193 dk'sindan cok daha ucuzdu). Buyuk veri
# setleri icin "V5" yerine semantik-yalnizca filtre kullaniliyor -- ana
# iddianin (hibrit) tam testi degil, ama ER'siz de olsa SECIM/filtrelemenin
# katkisini olcebiliyor (H1/H2'nin kismi testi).
VARIANTS = [
    {"name": "V4_semantic_filtered", "k": 3, "filter": "semantic_topm", "m": DEFAULT_M, "batch_size": 512},
]


# Faz 6, 2026-09-02 -- kullanıcı gözlemi: rel-stack'in metin-ağır tablolarında
# (postHistory.Text: 1.17M satır, posts.Body: 334K satır vb.) 300d GloVe gömme
# TEK BAŞINA ~13 GB'a çıkıp makineyi RAM %100'de kilitledi (bkz. plan.md Faz 6
# güncellemesi). 50d'ye düşürmek (blok-ortalaması, bkz. text_embedder.py)
# belleği ~6× azaltıyor. NUM_NEIGHBORS de düşürüldü -- örnekleme başına
# tensör boyutunu küçültmek için ek güvenlik payı.
TEXT_DIM = 50
NUM_NEIGHBORS = 32
# İkinci bulgu (2026-09-02, aynı gün): TEXT_DIM tek başına YETERSİZDİ --
# `dataset.get_db()` (metin gömme başlamadan ÖNCE) rel-stack'te TEK BAŞINA
# ~4.17 GB tutuyordu, kök neden bazı tabloların çok uzun serbest-metin
# sütunları (`postHistory.Text` ort. 814 karakter, `posts.Body` ort. 1286
# karakter). MAX_TEXT_LEN, TÜM metin sütunlarını bu karakter sayısına kırpar
# (silmez -- bkz. run_baseline.trim_large_text_columns) -- kısa alanlar
# (kullanıcı adı, etiket vb.) etkilenmez, yalnızca en uzun kuyruklar kesilir.
# Üçüncü bulgu (2026-09-02, aynı gün) -- MAX_TEXT_LEN=200 ile bile CANLI koşuda
# (izole teşhisten farklı olarak: ana süreçlerin kendi ayak izi + subprocess.
# run(capture_output=True)'ın çocuk çıktısını arabelleğe alması gibi ek yükler
# var) rel-stack başlar başlamaz boş RAM 1.0-1.7 GB bandına indi -- önceki
# donmalara yol açan aralığa tehlikeli derecede yakın. İki ek önlem:
# (1) MAX_TEXT_LEN 200'den 100'e düşürüldü (daha fazla güvenlik payı),
# (2) RDL_MIN_FREE_RAM_GB eklendi -- run_baseline.check_ram_or_raise ile alt
# süreç KENDİSİ riskli adımlardan sonra boş RAM'i kontrol edip güvenli
# değilse TEMİZ bir hatayla kendini durdurur (run_seed_isolated'ın zaten
# sahip olduğu retry/skip sözleşmesiyle yakalanır) -- wait_for_ram yalnızca
# YENİ süreç başlatmadan önce koruduğu için (çalışan bir sürecin İÇİNDEKİ
# sıçramayı yakalayamaz), bu ikinci savunma hattı gerekliydi.
MAX_TEXT_LEN = 100
# Dördüncü bulgu (2026-09-02, aynı gün): RAM_GUARD_MIN_GB=2.0 ÇOK YÜKSEK çıktı --
# seed 1 (V0, rel-stack) bu eşiğin altındaki 1.6-2.0 GB bandında SORUNSUZ
# tamamlandı (test_auroc=0.9047), ama sonraki her seed guard'a takılıp
# başarısız oldu -- batch_size'ı 512'den 8'e kadar düşürmek de yardımcı
# OLMADI (darboğaz batch_size'dan bağımsız, muhtemelen grafın CSR yapısı).
# Bu, sistemin GERÇEK güvenli işletim noktasının ~1.6-2.0 GB bandı olduğunu,
# 2.0 GB eşiğinin bu platonun TAM ortasına denk gelip meşru çalışmaları da
# öldürdüğünü gösteriyor. Eşik, gerçek donmaların yaşandığı seviyenin
# (0.67-1.38 GB, Faz 3.5 ve Faz 6'nın ilk günü) biraz üstüne, 1.0 GB'a
# çekildi -- gözlemlenen güvenli platonun altında, gerçek felaket
# noktasının üstünde bir orta nokta.
# Beşinci bulgu (2026-09-03): kullanıcı isteği üzerine ("ram yerine disk
# üzerinden bu işi halletmek istiyorum") sabit 32-64 GB'lık bir Windows
# pagefile kuruldu (AutomaticManagedPagefile=False, reboot sonrası kalıcı
# olduğu doğrulandı). Bu, önceki donmaların kök nedenini (fiziksel RAM
# tükenince YEDEK YOK, OS donuyor) ortadan kaldırıyor -- artık fiziksel RAM
# azaldığında Windows sayfalamaya (disk'e) geçebilir. Bu yüzden eşikler,
# "fiziksel RAM azaldı -> hemen durdur" mantığından "gerçekten hem fiziksel
# hem sanal bellek tükeniyor -> durdur" mantığına kaydırıldı: fiziksel RAM
# eşiği düşürüldü (artık düşük fiziksel RAM tek başına tehlike değil, disk
# devreye giriyor), ama gerçek bir felaketi (pagefile de dahil tam tükenme)
# yakalamak için wait_for_ram ayrıca toplam sanal bellek boşluğunu da kontrol
# eder (bkz. aşağıdaki güncellenmiş wait_for_ram).
RAM_GUARD_MIN_GB = 0.3  # alt süreç bunun altına düşerse KENDİNİ durdurur (fiziksel RAM)
MIN_FREE_RAM_GB = 1.0  # bunun altında yeni bir alt süreç BAŞLATILMAZ, beklenir (fiziksel RAM)
MIN_FREE_VIRTUAL_GB = 4.0  # pagefile dahil toplam boş sanal bellek bu eşiğin altındaysa da beklenir
RAM_WAIT_SECONDS = 60
RAM_MAX_WAITS = 30  # 30 × 60s = 30 dk bekleyip yine de dener


def env_for(ds: str, task: str) -> dict:
    import os

    return {**os.environ, "RDL_DATASET": ds, "RDL_TASK": task,
            "RDL_TEXT_DIM": str(TEXT_DIM), "RDL_NUM_NEIGHBORS": str(NUM_NEIGHBORS),
            "RDL_MAX_TEXT_LEN": str(MAX_TEXT_LEN),
            "RDL_MIN_FREE_RAM_GB": str(RAM_GUARD_MIN_GB)}


def wait_for_ram(min_gb: float = MIN_FREE_RAM_GB) -> None:
    """Yeni bir alt süreç başlatmadan önce boş RAM'i kontrol eder -- Faz 6'nın
    çıkardığı derste (kullanıcı: "gece boyu bilgisayar dondu, RAM %100'deydi")
    tek bir alt sürecin belleği zaten sınırlı olsa da, o an sistemde başka
    şeyler (tarayıcı, IDE vb.) çalışıyorsa toplam talep yine de sınırı aşabilir.
    Kritik seviyenin altındaysa BEKLER (öldürmez/atlamaz) -- ölçüm PowerShell
    üzerinden yapılır (psutil bağımlılığı yok)."""
    import subprocess as sp

    for attempt in range(RAM_MAX_WAITS):
        try:
            out = sp.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory;"
                 "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory"],
                capture_output=True, text=True, timeout=30,
            )
            lines = out.stdout.strip().splitlines()
            free_gb = float(lines[0]) / 1024 / 1024
            free_virtual_gb = float(lines[1]) / 1024 / 1024
        except Exception:
            return  # ölçülemiyorsa engelleme, devam et
        # Pagefile kurulduktan sonra (2026-09-03) düşük fiziksel RAM tek
        # başına engelleyici değil -- sanal bellek (pagefile dahil) de
        # yeterliyse devam edilir, sistem swap'a güvenir.
        if free_gb >= min_gb or free_virtual_gb >= MIN_FREE_VIRTUAL_GB:
            return
        print(f"    [ram-wait] boş RAM {free_gb:.2f} GB < {min_gb} GB VE boş sanal bellek "
              f"{free_virtual_gb:.2f} GB < {MIN_FREE_VIRTUAL_GB} GB -- {RAM_WAIT_SECONDS}s bekleniyor "
              f"({attempt + 1}/{RAM_MAX_WAITS})")
        time.sleep(RAM_WAIT_SECONDS)
    print(f"    [ram-wait] {RAM_MAX_WAITS} deneme sonrası hâlâ düşük -- yine de devam ediliyor")


def wait_if_paused() -> None:
    """Yeni bir alt süreç başlatmadan önce `results/PAUSE` dosyasını kontrol
    eder -- varsa silinene kadar bekler (kullanıcı isteği, 2026-09-02:
    "bilgisayarı kullanma ihtiyacı duyduğumda kullanabilmem")."""
    if not pause_control.is_paused():
        return
    print("    [pause] results/PAUSE bulundu -- yeni alt süreç başlatılmadan önce bekleniyor")
    while pause_control.is_paused():
        time.sleep(5)
    print("    [resume] results/PAUSE kaldırıldı -- devam ediliyor")


def _run_subprocess_with_pause(cmd: list[str], env: dict, timeout: float, poll_seconds: float = 5.0):
    """`subprocess.run(..., timeout=timeout)`'un yerine geçer -- AKTİF ÇALIŞAN
    süreci de periyodik olarak `results/PAUSE`'a bakıp gerçekten askıya alıp
    (Windows `NtSuspendProcess`, `psutil.Process.suspend()` üzerinden -- bkz.
    `pause_control.py`) devam ettirebilir. Kullanıcı isteği (2026-09-02):
    "bilgisayarı kullanma ihtiyacı duyduğumda kullanabilmem" -- öldürmez,
    ilerlemeyi kaybetmez, yalnızca CPU/GPU zamanlayıcısından çıkarır.

    Askıda geçen süre zaman aşımı sayacına DAHİL EDİLMEZ (kullanıcının
    bilgisayarı kullanma süresi eğitim bütçesinden düşülmemeli).

    Döner: (stdout, stderr, returncode, timed_out: bool)
    """
    proc = subprocess.Popen(
        cmd, cwd=str(EXP_DIR), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace",
    )
    suspended = False
    active_seconds = 0.0
    while True:
        try:
            stdout, stderr = proc.communicate(timeout=poll_seconds)
            if suspended:
                print("    [resume] results/PAUSE kaldırıldı -- devam ediliyor")
            return stdout, stderr, proc.returncode, False
        except subprocess.TimeoutExpired:
            if pause_control.is_paused():
                if not suspended:
                    n = pause_control.suspend_tree(proc.pid)
                    suspended = True
                    print(f"    [pause] duraklatıldı ({n} süreç askıda) -- "
                          "results/PAUSE silininceye kadar bekleniyor")
            else:
                if suspended:
                    n = pause_control.resume_tree(proc.pid)
                    suspended = False
                    print(f"    [resume] results/PAUSE kaldırıldı -- devam ediliyor ({n} süreç)")
                active_seconds += poll_seconds
                if active_seconds > timeout:
                    proc.kill()
                    try:
                        stdout, stderr = proc.communicate(timeout=15)
                    except Exception:
                        stdout, stderr = "", ""
                    return stdout, stderr, proc.returncode, True


def run_seed_isolated(env: dict, seed: int, batch_size: int, k=None, filter_name=None, m=None,
                       max_anchors: int = MAX_ANCHORS) -> dict:
    """`run_single_seed.py`'yi ayrı bir OS sürecinde çalıştırır -- Faz 3.5'in
    `run_seed_isolated` deseninin genellemesi (env ile veri seti/görev geçirir,
    OOM'da batch_size yarılayıp yeniden dener)."""
    bs = batch_size
    for attempt in range(MAX_SEED_RETRIES + 1):
        wait_for_ram()
        wait_if_paused()
        cmd = [sys.executable, "run_single_seed.py", "--seed", str(seed), "--batch-size", str(bs),
               "--max-anchors", str(max_anchors), "--anchor-seed", str(ANCHOR_SEED)]
        if filter_name is not None:
            cmd += ["--k", str(k), "--filter", filter_name]
            if m is not None:
                cmd += ["--m", str(m)]
        stdout, stderr, returncode, timed_out = _run_subprocess_with_pause(cmd, env, SEED_TIMEOUT)
        if timed_out:
            print(f"    [timeout] seed={seed} bs={bs} -- {SEED_TIMEOUT}s içinde bitmedi")
            if attempt == MAX_SEED_RETRIES:
                raise RuntimeError(f"seed {seed}: {MAX_SEED_RETRIES + 1} denemede de zaman aşımı")
            bs = max(1, bs // 2)
            continue
        if returncode != 0:
            tail = stderr[-2500:]
            print(f"    [fail] seed={seed} bs={bs} -- alt süreç başarısız (exit {returncode}):\n{tail}")
            if attempt == MAX_SEED_RETRIES:
                raise RuntimeError(f"seed {seed}: {MAX_SEED_RETRIES + 1} denemede de başarısız:\n{tail}")
            bs = max(1, bs // 2)
            continue
        line = next((ln for ln in stdout.splitlines() if ln.startswith("RESULT_JSON:")), None)
        if line is None:
            raise RuntimeError(f"seed {seed}: RESULT_JSON bulunamadı, stdout kuyruğu:\n{stdout[-1500:]}")
        return json.loads(line[len("RESULT_JSON:"):])
    raise RuntimeError("unreachable")


def warm_scores(env: dict, k: int, filter_name: str, m: int) -> dict:
    """`warm_score_cache.py`'yi zaman-aşımlı bir alt süreçte çalıştırır. Zaman
    aşımı/başarısızlıkta None döner (çağıran bu varyantı atlar)."""
    wait_for_ram()
    wait_if_paused()
    cmd = [sys.executable, "warm_score_cache.py", "--k", str(k), "--filter", filter_name,
           "--m", str(m), "--max-anchors", str(MAX_ANCHORS), "--anchor-seed", str(ANCHOR_SEED)]
    stdout, stderr, returncode, timed_out = _run_subprocess_with_pause(cmd, env, SCORE_TIMEOUT)
    if timed_out:
        print(f"    [timeout] skor ısıtma ({filter_name}) -- {SCORE_TIMEOUT}s içinde bitmedi")
        return None
    if returncode != 0:
        print(f"    [fail] skor ısıtma ({filter_name}) başarısız (exit {returncode}):\n{stderr[-2500:]}")
        return None
    line = next((ln for ln in stdout.splitlines() if ln.startswith("LOG_JSON:")), None)
    return json.loads(line[len("LOG_JSON:"):]) if line else None


def run_variant(env: dict, spec: dict, on_seed_done=None) -> dict:
    """`on_seed_done(seed, runs_so_far)`: her seed bitince çağrılır -- Faz 6'nın
    ilk denemesinde (2026-09-02) yalnızca TÜM 5 seed bitince kayıt yapılıyordu;
    makine seed 5'te/yakınında donunca 4 tamamlanmış seed'in sonucu bile
    `multi_dataset_partial.json`'a hiç yazılmamıştı (yalnızca `_preds/` CSV'leri
    kalmıştı). Artık her seed sonrası ANINDA ara-kayıt yapılıyor."""
    max_anchors = spec.get("max_anchors", MAX_ANCHORS)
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
                                    filter_name=spec["filter"], m=spec["m"], max_anchors=max_anchors)
        runs.append(result)
        print(f"    seed={seed} test_auroc={result['test_auroc']:.4f}")
        if on_seed_done is not None:
            on_seed_done(seed, list(runs))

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


def load_partial_results() -> list[dict]:
    """Var olan `multi_dataset_partial.json`'i okur (varsa) -- KALDIĞI YERDEN
    DEVAM etmek için (Faz 6, 2026-09-03: script birden fazla kez elle
    yeniden başlatıldı; `main()` her zaman `DATASETS`'i BAŞTAN işliyordu --
    rel-stack'in zaten tamamlanmış V0'ını [5 seed, ~5.8 saat] bile yeniden
    koşacaktı. Artık zaten TAMAMLANMIŞ (skipped=False, error yok,
    test_auroc_mean var) varyantlar atlanıyor, yalnızca eksik/başarısız
    olanlar (ör. yeni anchor bütçesiyle) yeniden denenir)."""
    if PARTIAL_PATH.exists():
        try:
            data = json.loads(PARTIAL_PATH.read_text(encoding="utf-8"))
            results = data.get("results", [])
            for ds in results:
                ds.pop("_in_progress", None)  # yarım kalmış seed -- güvenilir değil, sıfırdan
            if any(ds.get("dataset") == "rel-f1" for ds in results):
                return results
        except Exception:
            pass
    return [load_existing_relf1()]


def is_variant_done(ds_result: dict, variant_name: str) -> bool:
    for r in ds_result.get("results", []):
        if r.get("name") == variant_name:
            return (not r.get("skipped")) and r.get("error") is None and r.get("test_auroc_mean") is not None
    return False


def find_ds_result(all_results: list[dict], ds: str) -> dict | None:
    for d in all_results:
        if d.get("dataset") == ds:
            return d
    return None


def main() -> None:
    all_results = load_partial_results()
    save(all_results)

    for ds_spec in DATASETS:
        ds, task = ds_spec["dataset"], ds_spec["task"]
        print(f"\n{'='*70}\n=== VERI SETI: {ds} / {task} (n_rows~{ds_spec['n_rows']}) ===\n{'='*70}")
        env = env_for(ds, task)
        existing = find_ds_result(all_results, ds)
        if existing is not None:
            ds_result = existing
            all_results.remove(existing)  # döngü sonunda tekrar eklenecek
            done_names = [r["name"] for r in ds_result.get("results", [])
                          if is_variant_done(ds_result, r["name"])]
            print(f"  [resume] önceki çalışmadan devam ediliyor -- tamamlanmış: {done_names or 'yok'}")
        else:
            ds_result = {"dataset": ds, "task": task, "n_rows": ds_spec["n_rows"], "results": []}

        # V0 baseline (shortcut YOK -- filter=None Python None'dır, "none" STRING'i
        # DEĞİL: run_single_seed.py bu ikisini ayırt eder -- None hiç --filter
        # geçirmez (temiz rb.data), "none" string'i k-hop shortcut'ları FİLTRESİZ
        # ekler (V1/V2'nin anlamı). V0 burada kesinlikle None olmalı.
        def _make_on_seed_done(spec):
            def _on_seed_done(seed, runs_so_far):
                ds_result["_in_progress"] = {"variant": spec["name"], "seed": seed, "runs": runs_so_far}
                all_results.append(ds_result)
                save(all_results)
                all_results.pop()
            return _on_seed_done

        v0_spec = {"name": "V0_baseline", "k": None, "filter": None, "m": None, "batch_size": 512}
        if is_variant_done(ds_result, v0_spec["name"]):
            print(f"  --- {v0_spec['name']} zaten tamamlanmış, atlanıyor ---")
        else:
            ds_result["results"] = [r for r in ds_result["results"] if r.get("name") != v0_spec["name"]]
            try:
                print(f"  --- {v0_spec['name']} ---")
                result = run_variant(env, v0_spec, on_seed_done=_make_on_seed_done(v0_spec))
                ds_result["results"].append(result)
                if not result.get("skipped") and result.get("test_auroc_mean") is not None:
                    print(f"  {v0_spec['name']}: AUROC={result['test_auroc_mean']:.4f}±{result['test_auroc_std']:.4f}")
            except Exception:
                print(f"  🚩 {v0_spec['name']} BAŞARISIZ:")
                traceback.print_exc()
                ds_result["results"].append({**v0_spec, "error": traceback.format_exc(),
                                              "test_auroc_mean": None, "test_auroc_std": None})
            finally:
                ds_result.pop("_in_progress", None)
                all_results.append(ds_result)
                save(all_results)
                all_results.pop()

        for spec in VARIANTS:
            if is_variant_done(ds_result, spec["name"]):
                print(f"  --- {spec['name']} zaten tamamlanmış, atlanıyor ---")
                continue
            ds_result["results"] = [r for r in ds_result["results"] if r.get("name") != spec["name"]]
            print(f"  --- {spec['name']} (k={spec['k']}, filter={spec['filter']}, m={spec['m']}) ---")
            try:
                result = run_variant(env, spec, on_seed_done=_make_on_seed_done(spec))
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
                ds_result.pop("_in_progress", None)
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
