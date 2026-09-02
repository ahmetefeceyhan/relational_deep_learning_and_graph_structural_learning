"""Kullanıcı-tetikli duraklatma (Faz 6, 2026-09-02).

Kullanıcı: "sistem belirli aralıklarla sonucunu kaydedebilsin ve ben
bilgisayarı kullanma ihtiyacı duyduğumda kullanabilmem açısından pause
özelliği ekleyelim". Ara-kayıt zaten vardı (her seed sonrası
`results/multi_dataset_partial.json`) -- eksik olan, kullanıcı bilgisayarı
kullanmak istediğinde CPU/GPU'yu GERÇEKTEN boşaltacak bir mekanizmaydı.

Yöntem: `results/PAUSE` dosyasının VARLIĞI = duraklat, YOKLUĞU = devam et.
`run_multi_dataset.py`, aktif alt süreci (ve TÜM alt-alt süreçlerini --
venv shim + gerçek Python312 worker) `psutil.Process.suspend()` ile
gerçekten askıya alır (Windows'ta NtSuspendProcess kullanır, işlemi
BELLEKTE tutar ama CPU/GPU zamanlayıcısından tamamen çıkarır) -- öldürmez,
ilerlemeyi kaybetmez. `PAUSE` dosyası silinince `resume()` ile kaldığı
yerden devam eder.

Kullanım (kullanıcı için):
    Duraklat:  results\\PAUSE dosyası oluştur (içerik önemsiz, boş olabilir)
               PowerShell: New-Item -ItemType File results\\PAUSE
    Devam et:  results\\PAUSE dosyasını sil
               PowerShell: Remove-Item results\\PAUSE
"""

from __future__ import annotations

from pathlib import Path

import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent
PAUSE_FILE = REPO_ROOT / "results" / "PAUSE"


def is_paused() -> bool:
    return PAUSE_FILE.exists()


def suspend_tree(pid: int) -> int:
    """`pid` ve TÜM alt süreçlerini (recursive) askıya alır. Kaç sürecin
    askıya alındığını döner (0 = süreç zaten bitmiş/bulunamadı)."""
    n = 0
    try:
        parent = psutil.Process(pid)
        procs = [parent] + parent.children(recursive=True)
    except psutil.NoSuchProcess:
        return 0
    for p in procs:
        try:
            p.suspend()
            n += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return n


def resume_tree(pid: int) -> int:
    """`pid` ve TÜM alt süreçlerini (recursive) devam ettirir."""
    n = 0
    try:
        parent = psutil.Process(pid)
        procs = [parent] + parent.children(recursive=True)
    except psutil.NoSuchProcess:
        return 0
    for p in procs:
        try:
            p.resume()
            n += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return n
