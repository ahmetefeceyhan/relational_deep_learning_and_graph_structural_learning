import json
import time
import types

import numpy as np
import pytest

from rewiring.data.anchors import select_anchors
from rewiring.training.profiling import StageBudgetExceeded, StageProfiler


def _records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_stage_records_time_and_memory(tmp_path):
    prof = StageProfiler(tmp_path / "p.jsonl", stage_budget_s=60)
    prof.context["n_anchors"] = 7
    with prof.stage("a", note=1):
        _ = np.ones(10_000_000)  # ~80 MB
    prof.close()
    start, end = _records(tmp_path / "p.jsonl")
    assert (start["event"], end["event"]) == ("stage_start", "stage_end")
    assert start["note"] == 1 and end["n_anchors"] == 7
    assert end["secs"] >= 0 and end["peak_rss_gb"] >= end["rss_start_gb"]


def test_budget_exceeded_logs_extrapolation(tmp_path):
    prof = StageProfiler(tmp_path / "p.jsonl", stage_budget_s=0.05, heartbeat_s=0.01)
    with pytest.raises(StageBudgetExceeded) as ei:
        with prof.stage("loop"):
            for i in range(1, 1001):
                time.sleep(0.001)
                prof.progress(i, 1000, "items")
    prof.close()
    abort = _records(tmp_path / "p.jsonl")[-1]
    assert abort["event"] == "stage_abort" and abort["error"] == "StageBudgetExceeded"
    assert abort["done"] < 1000 and abort["est_total_s"] > ei.value.elapsed
    assert any(r["event"] == "progress" for r in _records(tmp_path / "p.jsonl"))


def test_heartbeat_marks_uninterruptible_stage(tmp_path):
    prof = StageProfiler(tmp_path / "p.jsonl", stage_budget_s=60, heartbeat_s=0.05, sample_s=0.01)
    with prof.stage("factorize"):
        time.sleep(1.0)
    prof.close()
    hb = [r for r in _records(tmp_path / "p.watch.jsonl") if r["event"] == "heartbeat"]
    start = next(r for r in _records(tmp_path / "p.jsonl") if r["event"] == "stage_start")
    assert hb and all(r["stage"] == "factorize" and r["stage_t"] == start["t"] for r in hb)


def test_heartbeat_survives_gil_holding_stage(tmp_path):
    """Windows Hafta 2 hatası: GIL'i bırakmayan C çağrısında (orada `splu`) heartbeat düşmüyordu.
    `sum(range(N))` tamamen C'de, GIL'i bırakmadan koşar; süreç-dışı bekçi yine de yazmalı."""
    prof = StageProfiler(tmp_path / "p.jsonl", stage_budget_s=60, heartbeat_s=0.1, sample_s=0.02)
    time.sleep(0.5)  # bekçi süreci ayağa kalksın
    with prof.stage("gil_bound"):
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 1.5:
            sum(range(30_000_000))  # her çağrı GIL'i bırakmadan ~0,3+ sn
    prof.close()
    hb = [r for r in _records(tmp_path / "p.watch.jsonl") if r["event"] == "heartbeat" and r["stage"] == "gil_bound"]
    assert len(hb) >= 5, hb


def test_watchdog_exits_when_parent_dies(tmp_path):
    import subprocess
    import sys

    import psutil

    code = f"""
import os, time
from rewiring.training.profiling import StageProfiler
p = StageProfiler(r"{tmp_path / 'd.jsonl'}", stage_budget_s=60, sample_s=0.02)
print(p._watchdog.pid, flush=True)
os._exit(0)
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60).stdout
    wd = int(out.strip())
    deadline = time.time() + 10
    while psutil.pid_exists(wd) and psutil.Process(wd).status() != psutil.STATUS_ZOMBIE and time.time() < deadline:
        time.sleep(0.05)
    assert not psutil.pid_exists(wd) or psutil.Process(wd).status() == psutil.STATUS_ZOMBIE


def test_select_anchors_all_when_small_else_seeded_subset():
    g = types.SimpleNamespace(offsets={"e": 100}, table_of=np.array(["x"] * 100 + ["e"] * 50))
    assert select_anchors(g, "e", 1000) == list(range(100, 150))
    a = select_anchors(g, "e", 10, sample_seed=3)
    assert a == select_anchors(g, "e", 10, sample_seed=3) and a == sorted(a) and len(set(a)) == 10
    assert a != select_anchors(g, "e", 10, sample_seed=4)


def test_ram_guard_hard_exit_in_loopless_stage(tmp_path):
    """Döngüsüz aşamada RAM eşiği aşılırsa bekçi süreç kayıt yazıp izlenen süreci öldürür (OS donmasın)."""
    import os
    import subprocess
    import sys

    from rewiring.training.profiling import RAM_GUARD_EXIT

    code = f"""
import time
from rewiring.training.profiling import StageProfiler
p = StageProfiler(r"{tmp_path / 'g.jsonl'}", stage_budget_s=60, sample_s=0.02, min_free_ram_gb=1e9,
                  ram_guard_grace_s=0.1)
with p.stage("big_alloc"):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 20:
        sum(range(30_000_000))  # GIL'i tutan aşama: süreç içi thread koşamaz
"""
    rc = subprocess.run([sys.executable, "-c", code], timeout=60).returncode
    assert rc == (RAM_GUARD_EXIT if os.name == "nt" else -9)
    last = _records(tmp_path / "g.watch.jsonl")[-1]
    assert last["event"] == "ram_guard_exit" and last["stage"] == "big_alloc"
