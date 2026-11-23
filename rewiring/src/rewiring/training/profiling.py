"""Aşama profili: her aşamanın süresi ve bellek tepesi, süreç ölse bile okunabilir bir JSONL'a yazılır.

- `stage(name)` bir aşamayı sarar: `stage_start` / `stage_end` (ya da hata ile `stage_abort`) kayıtları;
  süre, başlangıç/bitiş RSS'i ve aşama içindeki RSS tepesi (arka plan örnekleyici).
- `progress(done, total, what)` uzun döngülerin içinden çağrılır: belirli aralıklarla ilerleme ve
  tahmini toplam süreyi yazar; aşama `stage_budget_s`'yi aşarsa `StageBudgetExceeded` fırlatır
  (tahmin kayda geçer). Böylece 4 saatlik bir aşamanın maliyeti 4 saat beklemeden ölçülür.
- Döngüsüz, kesilemeyen aşamalar (ör. sparse faktörizasyon) için örnekleyici `heartbeat` kaydı düşer;
  süreç dışarıdan öldürülse bile son aşama ve bellek izi JSONL'da kalır.
- RAM bekçisi (boş RAM+swap < `min_free_ram_gb`): döngüde `progress` `MemoryError` fırlatır (iş kibarca durur);
  döngüsüz bir aşamada durum `ram_guard_grace_s` boyunca sürerse örnekleyici kaydı yazıp süreci
  `RAM_GUARD_EXIT` koduyla sonlandırır (legacy dersi: OS donmasın).
"""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import psutil

GB = 1e9
RAM_GUARD_EXIT = 86  # örnekleyicinin sert çıkış kodu (orkestra bunu "ram_guard" olarak kaydeder)


class StageBudgetExceeded(RuntimeError):
    def __init__(self, stage: str, what: str, done: int, total: int, elapsed: float):
        self.stage, self.what, self.done, self.total, self.elapsed = stage, what, done, total, elapsed
        self.est_total_s = elapsed * total / done if done else float("inf")
        super().__init__(
            f"{stage}/{what}: {elapsed:.0f} sn bütçe aşıldı ({done}/{total}); "
            f"tahmini toplam {self.est_total_s:.0f} sn"
        )


class StageProfiler:
    def __init__(
        self,
        log_path: Path,
        stage_budget_s: float,
        heartbeat_s: float = 30.0,
        sample_s: float = 0.5,
        min_free_ram_gb: Optional[float] = None,
        ram_guard_grace_s: float = 10.0,
    ):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.stage_budget_s = stage_budget_s
        self.heartbeat_s = heartbeat_s
        self.sample_s = sample_s
        self.min_free_ram_gb = min_free_ram_gb
        self.ram_guard_grace_s = ram_guard_grace_s
        self.context: dict = {}  # her kayda eklenir (ör. n_anchors)

        self._f = open(self.log_path, "a", encoding="utf-8")
        self._lock = threading.Lock()
        self._proc = psutil.Process()
        self._stage: Optional[str] = None
        self._t0 = 0.0
        self._peak = 0
        self._last_progress = 0.0
        self._low_ram: Optional[float] = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    # --- kayıt -------------------------------------------------------------------------------
    def log(self, event: str, **fields) -> None:
        rec = {"t": round(time.time(), 3), "event": event, **self.context, **fields}
        line = json.dumps(rec, ensure_ascii=False, default=str)
        with self._lock:
            self._f.write(line + "\n")
            self._f.flush()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self._f.close()

    # --- örnekleyici --------------------------------------------------------------------------
    @staticmethod
    def _avail_gb() -> float:
        return (psutil.virtual_memory().available + psutil.swap_memory().free) / GB

    def _sample_loop(self) -> None:
        last_hb = time.perf_counter()
        low_since: Optional[float] = None
        while not self._stop.wait(self.sample_s):
            rss = self._proc.memory_info().rss
            avail = self._avail_gb()
            with self._lock:
                self._peak = max(self._peak, rss)
                stage, t0, peak = self._stage, self._t0, self._peak
            now = time.perf_counter()
            if self.min_free_ram_gb is not None and avail < self.min_free_ram_gb:
                self._low_ram = avail
                low_since = low_since if low_since is not None else now
                if now - low_since >= self.ram_guard_grace_s:
                    self.log("ram_guard_exit", stage=stage, elapsed_s=round(now - t0, 1) if stage else None,
                             rss_gb=round(rss / GB, 3), peak_rss_gb=round(peak / GB, 3), avail_gb=round(avail, 2))
                    os._exit(RAM_GUARD_EXIT)
            else:
                self._low_ram, low_since = None, None
            if stage is not None and now - last_hb >= self.heartbeat_s:
                last_hb = now
                self.log("heartbeat", stage=stage, elapsed_s=round(now - t0, 1),
                         rss_gb=round(rss / GB, 3), peak_rss_gb=round(peak / GB, 3),
                         avail_gb=round(avail, 2),
                         phys_avail_gb=round(psutil.virtual_memory().available / GB, 2))

    # --- aşamalar -----------------------------------------------------------------------------
    @contextmanager
    def stage(self, name: str, **info):
        rss0 = self._proc.memory_info().rss
        with self._lock:
            self._stage, self._t0, self._peak = name, time.perf_counter(), rss0
        self._last_progress = self._t0
        self.log("stage_start", stage=name, rss_gb=round(rss0 / GB, 3), **info)
        try:
            yield
        except BaseException as e:
            self.log("stage_abort", stage=name, secs=round(time.perf_counter() - self._t0, 3),
                     peak_rss_gb=round(self._peak / GB, 3), error=type(e).__name__, msg=str(e)[:500],
                     **({"est_total_s": round(e.est_total_s, 1), "done": e.done, "total": e.total,
                         "what": e.what} if isinstance(e, StageBudgetExceeded) else {}))
            raise
        else:
            rss1 = self._proc.memory_info().rss
            self.log("stage_end", stage=name, secs=round(time.perf_counter() - self._t0, 3),
                     rss_start_gb=round(rss0 / GB, 3), rss_end_gb=round(rss1 / GB, 3),
                     peak_rss_gb=round(max(self._peak, rss1) / GB, 3))
        finally:
            with self._lock:
                self._stage = None

    def progress(self, done: int, total: int, what: str = "") -> None:
        if self._low_ram is not None:
            raise MemoryError(f"[ram-guard] {self._stage}: boş RAM+swap {self._low_ram:.2f} GB "
                              f"< {self.min_free_ram_gb} GB")
        now = time.perf_counter()
        elapsed = now - self._t0
        if now - self._last_progress >= self.heartbeat_s:
            self._last_progress = now
            self.log("progress", stage=self._stage, what=what, done=done, total=total,
                     elapsed_s=round(elapsed, 1),
                     est_total_s=round(elapsed * total / done, 1) if done else None)
        if elapsed > self.stage_budget_s:
            raise StageBudgetExceeded(self._stage or "?", what, done, total, elapsed)
