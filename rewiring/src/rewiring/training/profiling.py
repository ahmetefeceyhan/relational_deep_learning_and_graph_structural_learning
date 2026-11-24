"""Aşama profili: her aşamanın süresi ve bellek tepesi, süreç ölse bile okunabilir bir JSONL'a yazılır.

- `stage(name)` bir aşamayı sarar: `stage_start` / `stage_end` (ya da hata ile `stage_abort`) kayıtları;
  süre, başlangıç/bitiş RSS'i ve aşama içindeki RSS tepesi (süreç içi örnekleyici thread).
- `progress(done, total, what)` uzun döngülerin içinden çağrılır: belirli aralıklarla ilerleme ve
  tahmini toplam süreyi yazar; aşama `stage_budget_s`'yi aşarsa `StageBudgetExceeded` fırlatır
  (tahmin kayda geçer). Böylece 4 saatlik bir aşamanın maliyeti 4 saat beklemeden ölçülür.
- Heartbeat ve sert RAM bekçisi **ayrı bir süreçte** (`rewiring.training.watchdog`) koşar ve
  `<ad>.watch.jsonl`'a yazar: süreç içi thread, GIL'i bırakmayan uzun C çağrılarında (ör. `splu`) hiç
  koşamıyordu (Windows Hafta 2: rel-hm `er_factorize`'da 3 saat sıfır heartbeat). Süreç dışarıdan
  öldürülse bile son aşama ve bellek izi iki dosyada kalır.
- RAM bekçisi (boş RAM+swap < `min_free_ram_gb`): döngüde `progress` `MemoryError` fırlatır (iş kibarca durur;
  süreç içi thread'in bayrağı); durum `ram_guard_grace_s` boyunca sürerse bekçi süreç `ram_guard_exit` yazıp
  süreci öldürür (legacy dersi: OS donmasın).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import psutil

from rewiring.training.watchdog import RAM_GUARD_EXIT, avail_gb, watch_path_for  # noqa: F401 (yeniden ihraç)

GB = 1e9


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

        self.watch_path = watch_path_for(self.log_path)
        cmd = [sys.executable, "-m", "rewiring.training.watchdog", "--pid", str(os.getpid()),
               "--events", str(self.log_path), "--out", str(self.watch_path),
               "--sample-s", str(sample_s), "--heartbeat-s", str(heartbeat_s), "--grace-s", str(ram_guard_grace_s)]
        if min_free_ram_gb is not None:
            cmd += ["--min-free-ram-gb", str(min_free_ram_gb)]
        self._watchdog = subprocess.Popen(cmd, stdin=subprocess.DEVNULL)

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
        self._watchdog.terminate()
        try:
            self._watchdog.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._watchdog.kill()
        self._f.close()

    # --- örnekleyici (süreç içi: aşama tepesi + progress'in RAM bayrağı) -----------------------
    @staticmethod
    def _avail_gb() -> float:
        return avail_gb()

    def _sample_loop(self) -> None:
        while not self._stop.wait(self.sample_s):
            rss = self._proc.memory_info().rss
            with self._lock:
                self._peak = max(self._peak, rss)
            low = self.min_free_ram_gb is not None and (avail := self._avail_gb()) < self.min_free_ram_gb
            self._low_ram = avail if low else None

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
