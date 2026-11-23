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
        time.sleep(0.3)
    prof.close()
    hb = [r for r in _records(tmp_path / "p.jsonl") if r["event"] == "heartbeat"]
    assert hb and all(r["stage"] == "factorize" for r in hb)


def test_select_anchors_all_when_small_else_seeded_subset():
    g = types.SimpleNamespace(offsets={"e": 100}, table_of=np.array(["x"] * 100 + ["e"] * 50))
    assert select_anchors(g, "e", 1000) == list(range(100, 150))
    a = select_anchors(g, "e", 10, sample_seed=3)
    assert a == select_anchors(g, "e", 10, sample_seed=3) and a == sorted(a) and len(set(a)) == 10
    assert a != select_anchors(g, "e", 10, sample_seed=4)


def test_ram_guard_hard_exit_in_loopless_stage(tmp_path):
    """Döngüsüz aşamada RAM eşiği aşılırsa süreç kayıt yazıp RAM_GUARD_EXIT ile çıkar (OS donmasın)."""
    import subprocess
    import sys

    from rewiring.training.profiling import RAM_GUARD_EXIT

    code = f"""
import time
from rewiring.training.profiling import StageProfiler
p = StageProfiler(r"{tmp_path / 'g.jsonl'}", stage_budget_s=60, sample_s=0.02, min_free_ram_gb=1e9,
                  ram_guard_grace_s=0.1)
with p.stage("big_alloc"):
    time.sleep(10)
"""
    rc = subprocess.run([sys.executable, "-c", code], timeout=60).returncode
    assert rc == RAM_GUARD_EXIT
    last = _records(tmp_path / "g.jsonl")[-1]
    assert last["event"] == "ram_guard_exit" and last["stage"] == "big_alloc"
