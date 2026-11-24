"""Süreç-dışı bekçi: izlenen sürecin GIL'inden bağımsız heartbeat + RAM bekçisi.

Neden ayrı süreç: aynı süreçteki örnekleyici thread, GIL'i bırakmayan uzun C çağrılarında (ör. SuperLU
`splu`) hiç koşamıyor. Windows Hafta 2 profilinde rel-trial `er_factorize`'ın ilk ~73 dk'sında, rel-hm'de ise
3 saat boyunca tek heartbeat yazılmadı; RAM bekçisi de o süre boyunca kördü (`docs/windows_week2_report.md`).

Bekçi `StageProfiler` tarafından başlatılır ve:
- izlenen sürecin JSONL'ını okur (yalnızca okur): `stage_start` / `stage_end` / `stage_abort` ile o anki aşamayı
  bilir;
- her `sample_s`'de izlenen sürecin RSS'ini ve sistemin boş RAM+swap'ını dışarıdan örnekler;
- açık bir aşama varken her `heartbeat_s`'de kendi dosyasına (`<ad>.watch.jsonl`, yazma çakışması olmasın diye
  ayrı) `heartbeat` yazar; kayıtta aşamanın `stage_t`'si (stage_start zamanı), bekçinin gördüğü aşama tepesi ve
  aşamadaki en düşük boş fiziksel RAM vardır; aşama kapanınca aynı bilgilerle `stage_watch` özeti yazar (rapor
  swap altında geçen aşamaları bununla işaretler);
- boş RAM+swap `min_free_ram_gb` altında `grace_s` boyunca kalırsa `ram_guard_exit` yazar ve izlenen süreci
  öldürür (Windows'ta çıkış kodu `RAM_GUARD_EXIT`; POSIX'te SIGKILL — orkestra durumu bu kayıttan okur);
- izlenen süreç bitince kendisi de çıkar.

Kullanım (iç): python -m rewiring.training.watchdog --pid P --events E --out O --sample-s S --heartbeat-s H
               [--min-free-ram-gb G --grace-s T]
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from pathlib import Path
from typing import Optional

import psutil

GB = 1e9
RAM_GUARD_EXIT = 86  # Windows'ta öldürülen sürecin çıkış kodu (orkestra bunu "ram_guard" olarak kaydeder)
STAGE_FIELDS = ("dataset", "filter", "n_anchors")  # stage_start kaydından heartbeat'e taşınan bağlam


def watch_path_for(log_path: Path) -> Path:
    log_path = Path(log_path)
    return log_path.with_name(f"{log_path.stem}.watch{log_path.suffix}")


def avail_gb() -> float:
    return (psutil.virtual_memory().available + psutil.swap_memory().free) / GB


def _kill(pid: int) -> None:
    if os.name == "nt":
        import ctypes

        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x0001, False, pid)  # PROCESS_TERMINATE
        if h:
            k32.TerminateProcess(h, RAM_GUARD_EXIT)
            k32.CloseHandle(h)
    else:
        os.kill(pid, signal.SIGKILL)


class _EventTail:
    """Büyüyen bir JSONL'ı satır satır okur; yarım (henüz yazılmakta olan) son satırı bekletir."""

    def __init__(self, path: Path):
        self.path, self._pos, self._buf = Path(path), 0, ""

    def new_records(self) -> list[dict]:
        if not self.path.exists():
            return []
        with open(self.path, "r", encoding="utf-8") as f:
            f.seek(self._pos)
            chunk = f.read()
            self._pos = f.tell()
        self._buf += chunk
        *lines, self._buf = self._buf.split("\n")
        out = []
        for line in lines:
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return out


def watch(pid: int, events: Path, out: Path, sample_s: float, heartbeat_s: float,
          min_free_ram_gb: Optional[float] = None, grace_s: float = 10.0) -> int:
    try:
        proc = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return 0
    tail = _EventTail(events)
    stage: Optional[dict] = None  # açık aşamanın stage_start kaydı
    peak = 0
    min_phys = float("inf")  # açık aşamadaki en düşük boş fiziksel RAM (swap uyarısı için)
    last_hb = time.time()
    low_since: Optional[float] = None

    with open(out, "a", encoding="utf-8") as f:
        def log(event: str, **fields) -> None:
            f.write(json.dumps({"t": round(time.time(), 3), "event": event, **fields}, ensure_ascii=False) + "\n")
            f.flush()

        log("watch_start", pid=pid, sample_s=sample_s, heartbeat_s=heartbeat_s, min_free_ram_gb=min_free_ram_gb)
        while True:
            try:
                if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
                    return 0
                rss = proc.memory_info().rss
            except psutil.NoSuchProcess:
                return 0
            phys = psutil.virtual_memory().available / GB
            for r in tail.new_records():
                if r.get("event") == "stage_start":
                    stage, peak, min_phys = r, rss, phys
                elif r.get("event") in ("stage_end", "stage_abort") and stage is not None:
                    # aşama özeti: kısa (heartbeat'siz) aşamalarda da bekçinin gördüğü tepe + en düşük boş RAM
                    log("stage_watch", **{k: stage[k] for k in STAGE_FIELDS if k in stage}, stage=stage["stage"],
                        stage_t=stage["t"], peak_rss_gb=round(max(peak, rss) / GB, 3),
                        min_phys_avail_gb=round(min(min_phys, phys), 2))
                    stage = None
            peak = max(peak, rss)
            min_phys = min(min_phys, phys)
            now = time.time()
            avail = avail_gb()
            ctx = {k: stage[k] for k in STAGE_FIELDS if stage and k in stage}
            if min_free_ram_gb is not None and avail < min_free_ram_gb:
                low_since = low_since if low_since is not None else now
                if now - low_since >= grace_s:
                    log("ram_guard_exit", **ctx, stage=stage["stage"] if stage else None,
                        elapsed_s=round(now - stage["t"], 1) if stage else None,
                        rss_gb=round(rss / GB, 3), peak_rss_gb=round(peak / GB, 3), avail_gb=round(avail, 2))
                    _kill(pid)
                    return 0
            else:
                low_since = None
            if stage is not None and now - last_hb >= heartbeat_s:
                last_hb = now
                log("heartbeat", **ctx, stage=stage["stage"], stage_t=stage["t"],
                    elapsed_s=round(now - stage["t"], 1), rss_gb=round(rss / GB, 3),
                    peak_rss_gb=round(peak / GB, 3), avail_gb=round(avail, 2),
                    phys_avail_gb=round(phys, 2), min_phys_avail_gb=round(min_phys, 2))
            time.sleep(sample_s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample-s", type=float, required=True)
    ap.add_argument("--heartbeat-s", type=float, required=True)
    ap.add_argument("--min-free-ram-gb", type=float)
    ap.add_argument("--grace-s", type=float, default=10.0)
    a = ap.parse_args()
    return watch(a.pid, Path(a.events), Path(a.out), a.sample_s, a.heartbeat_s, a.min_free_ram_gb, a.grace_s)


if __name__ == "__main__":
    raise SystemExit(main())
