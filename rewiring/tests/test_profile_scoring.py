"""Profil betiğinin raporu: zaman aşımında kapanmayan aşama ve bütçe tahmini rapora geçiyor mu."""

import importlib.util
import json
import time
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "profile_scoring.py"


@pytest.fixture
def ps():
    spec = importlib.util.spec_from_file_location("profile_scoring", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cfg(tmp_path):
    return {"datasets": {"d": {"task": "t", "text_dim": None, "max_text_len": None}},
            "filters": ["er_topm", "semantic_topm"], "k": 3, "m": 250, "anchor_counts": [10, 100], "anchor_seed": 0,
            "data": {"cache_dir": "x", "missing": {"strategy": "s"}},
            "embeddings": {"batch_rows": 8},
            "runtime": {"stage_budget_minutes": 1, "job_timeout_minutes": 1, "heartbeat_seconds": 1,
                        "sample_seconds": 1, "min_free_ram_gb": 1},
            "output": {"root": str(tmp_path)}}


def _write(path, recs):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))


def test_report_shows_open_stage_and_budget_estimate(ps, tmp_path, monkeypatch):
    monkeypatch.setattr(ps, "REPO_DIR", Path("/"))
    cfg = _cfg(tmp_path)
    _write(tmp_path / "d" / "er_topm.jsonl", [
        {"event": "graph", "n_nodes": 5_000_000, "n_edges_directed": 20_000_000},
        {"event": "stage_start", "stage": "er_factorize"},
        {"event": "heartbeat", "stage": "er_factorize", "elapsed_s": 7200.0, "peak_rss_gb": 14.5},
        {"event": "job_timeout"},
    ])
    _write(tmp_path / "d" / "semantic_topm.jsonl", [
        {"event": "stage_start", "stage": "corr_score", "n_anchors": 10, "n_candidates": 400000},
        {"event": "stage_abort", "stage": "corr_score", "n_anchors": 10, "secs": 1200.0, "peak_rss_gb": 3.0,
         "error": "StageBudgetExceeded", "what": "corr_pairs", "done": 4096, "total": 400000,
         "est_total_s": 117187.5},
        {"event": "job_end", "status": "stopped_at_10_anchors"},
    ])
    text = ps.write_report(cfg).read_text(encoding="utf-8")
    assert "durum: `job_timeout`" in text and "5.000.000" in text
    assert "| er_factorize |  | ≥2.0 sa | 14.50 |" in text and "kapanmadı" in text
    assert "400.000" in text and "tahmini toplam 32.6 sa" in text


def test_config_rejects_missing_dataset_fields(ps, tmp_path):
    cfg = _cfg(tmp_path)
    del cfg["datasets"]["d"]["text_dim"]
    p = tmp_path / "c.yaml"
    p.write_text(json.dumps(cfg))  # JSON geçerli YAML'dır
    with pytest.raises(ValueError, match="text_dim"):
        ps.load_config(p)


def test_report_reads_watchdog_heartbeats_and_peak(ps, tmp_path, monkeypatch):
    """Bekçi kayıtları ayrı dosyada: açık aşamanın süresi ve kapalı aşamanın tepesi oradan da okunur."""
    monkeypatch.setattr(ps, "REPO_DIR", Path("/"))
    cfg = _cfg(tmp_path)
    _write(tmp_path / "d" / "er_topm.jsonl", [
        {"t": 1.0, "event": "stage_start", "stage": "er_laplacian"},
        {"t": 2.0, "event": "stage_end", "stage": "er_laplacian", "secs": 1.0, "peak_rss_gb": 1.0},
        {"t": 3.0, "event": "stage_start", "stage": "er_factorize"},
        {"t": 9.0, "event": "job_timeout"},
    ])
    _write(tmp_path / "d" / "er_topm.watch.jsonl", [
        {"t": 1.5, "event": "heartbeat", "stage": "er_laplacian", "stage_t": 1.0, "elapsed_s": 0.5,
         "peak_rss_gb": 6.0},
        {"t": 8.0, "event": "heartbeat", "stage": "er_factorize", "stage_t": 3.0, "elapsed_s": 7200.0,
         "peak_rss_gb": 14.5},
    ])
    text = ps.write_report(cfg).read_text(encoding="utf-8")
    assert "| er_laplacian |  | 1.0 sn | 6.00 |" in text
    assert "| er_factorize |  | ≥2.0 sa | 14.50 |" in text


def test_report_flags_stages_under_swap(ps, tmp_path, monkeypatch):
    """Boş fiziksel RAM eşiğin altına indiği aşama işaretlenir (koşu durmaz); eşik yoksa işaret yok."""
    monkeypatch.setattr(ps, "REPO_DIR", Path("/"))
    cfg = _cfg(tmp_path)
    _write(tmp_path / "d" / "er_topm.jsonl", [
        {"t": 1.0, "event": "stage_start", "stage": "ok_stage"},
        {"t": 2.0, "event": "stage_end", "stage": "ok_stage", "secs": 1.0, "peak_rss_gb": 1.0},
        {"t": 3.0, "event": "stage_start", "stage": "swappy"},
        {"t": 4.0, "event": "stage_end", "stage": "swappy", "secs": 1.0, "peak_rss_gb": 1.0},
        {"t": 5.0, "event": "stage_start", "stage": "er_factorize"},
        {"t": 9.0, "event": "job_timeout"},
    ])
    _write(tmp_path / "d" / "er_topm.watch.jsonl", [
        {"t": 2.1, "event": "stage_watch", "stage": "ok_stage", "stage_t": 1.0, "peak_rss_gb": 1.0,
         "min_phys_avail_gb": 3.0},
        {"t": 4.1, "event": "stage_watch", "stage": "swappy", "stage_t": 3.0, "peak_rss_gb": 9.0,
         "min_phys_avail_gb": 0.12},
        {"t": 8.0, "event": "heartbeat", "stage": "er_factorize", "stage_t": 5.0, "elapsed_s": 60.0,
         "peak_rss_gb": 11.0, "min_phys_avail_gb": 0.0},
    ])
    plain = ps.write_report(cfg).read_text(encoding="utf-8")
    assert "⚠️" not in plain
    cfg["runtime"]["swap_warn_phys_gb"] = 0.5
    text = ps.write_report(cfg).read_text(encoding="utf-8")
    assert "| ok_stage |  | 1.0 sn | 1.00 |  |  |" in text
    assert "| swappy |  | 1.0 sn | 9.00 |  | ⚠️ swap (boş fiziksel RAM en az 0.12 GB) |" in text
    assert "⛔ kapanmadı (job_timeout) ⚠️ swap (boş fiziksel RAM en az 0.00 GB)" in text


def test_watchdog_writes_stage_summary_with_min_phys(tmp_path):
    from rewiring.training.profiling import StageProfiler

    prof = StageProfiler(tmp_path / "p.jsonl", stage_budget_s=60, heartbeat_s=10, sample_s=0.02)
    time.sleep(0.5)
    with prof.stage("short"):
        time.sleep(0.3)
    time.sleep(0.3)  # bekçi stage_end'i okusun
    prof.close()
    recs = [json.loads(x) for x in (tmp_path / "p.watch.jsonl").read_text(encoding="utf-8").splitlines()]
    summ = [r for r in recs if r["event"] == "stage_watch"]
    assert len(summ) == 1 and summ[0]["stage"] == "short" and summ[0]["min_phys_avail_gb"] > 0
