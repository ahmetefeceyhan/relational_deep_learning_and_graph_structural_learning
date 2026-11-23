"""Sürücünün çökme sınıflandırması, yeniden deneme/arşivleme, devam etme ve karar+rapor akışı.
Gerçek model yerine sahte bir çocuk süreç kullanılır (torch/veri gerekmez, hızlı)."""

import json
import sys
import textwrap
from pathlib import Path

import pytest

from rewiring.training import pilot_driver as pd
from rewiring.training.runlog import read_json

FAKE_WORKER = textwrap.dedent(r'''
    import json, os, sys, time
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    run = spec["run_dir"]
    behavior = spec["params"].get("aggr", "ok")
    ev = open(os.path.join(run, "events.jsonl"), "a", encoding="utf-8")
    def log(**r):
        ev.write(json.dumps(r) + "\n"); ev.flush()
    def dump(name, obj):
        json.dump(obj, open(os.path.join(run, name), "w", encoding="utf-8"))
    log(event="stage", stage="train_epoch")
    if behavior == "crash":
        os._exit(3)
    if behavior == "hang":
        time.sleep(60)
    if behavior == "pyerr":
        dump("status.json", {"status": "error", "kind": "python_exception", "stage": "x",
                             "message": "boom"})
        sys.exit(10)
    if spec["mode"] == "probe":
        dump("result.json", {"mode": "probe", "tune_metric": "roc_auc", "higher_is_better": True,
                             "train_batches_per_epoch": 10, "val_batches": 2, "val_batch_secs": 0.01,
                             "secs_per_step_median": 0.01, "peak_dev_gb": 1.0, "device_total_gb": 16.0})
    else:
        lr, seed = spec["params"]["lr"], spec["seed"]
        top = 0.9 if lr == 0.01 else 0.7
        eps = []
        for e in range(1, spec["params"]["epochs"] + 1):
            sc = top * min(1, e / 3) + 0.001 * (seed % 3)
            rec = {"epoch": e, "score": sc, "train_loss": 1 / e, "train_secs": 0.1,
                   "cum_train_secs": 0.1 * e}
            eps.append(rec); log(event="epoch", **rec)
        best = max(range(len(eps)), key=lambda i: eps[i]["score"])
        dump("result.json", {"mode": "train", "higher_is_better": True, "tune_metric": "roc_auc",
                             "epochs": eps, "best_score": eps[best]["score"], "best_epoch": best + 1,
                             "cost_secs_to_best": eps[best]["cum_train_secs"], "peak_dev_gb": 1.0,
                             "stop_reason": "max_epochs"})
    dump("status.json", {"status": "done"})
''')


@pytest.fixture
def setup(tmp_path):
    worker = tmp_path / "fake_worker.py"
    worker.write_text(FAKE_WORKER, encoding="utf-8")
    cfg = {
        "protocol_doc": "x", "seeds": [1, 2, 3],
        "model": {"num_layers": 2, "gnn": "sage", "norm": "batch_norm"},
        "defaults": {"num_neighbors": 8, "channels": 8, "aggr": "ok", "temporal_strategy": "uniform"},
        "blocks": [{"name": "b1", "params": {"batch_size": [4], "lr": [0.01, 0.001]},
                    "select_epochs": True}],
        "train": {"max_epochs": 6, "max_total_steps": 1000, "max_steps_per_epoch": 100},
        "data": {"cache_dir": ".", "missing": {"strategy": "median_mode_mask"}}, "datasets": {},
        "runtime": {"min_free_ram_gb": None, "heartbeat_every_steps": 1, "hang_minutes": 0.03,
                    "hang_minutes_setup": 0.03, "run_timeout_hours": 1, "max_attempts": 2,
                    "retry_wait_seconds": 0, "poll_seconds": 0.2, "probe_batches": 1,
                    "probe_max_device_mem_frac": 0.85, "report_every_runs": 100},
        "output": {"root": str(tmp_path / "out")},
    }
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("x", encoding="utf-8")

    def make(cfg_over=None):
        c = json.loads(json.dumps(cfg))
        if cfg_over:
            cfg_over(c)
        return pd.TaskPilot("ds", "tk", c, cfg_path,
                            cmd_factory=lambda spec: [sys.executable, str(worker), str(spec)],
                            out_root=tmp_path / "out")
    return make


PARAMS = {"batch_size": 4, "lr": 0.01, "num_neighbors": 8, "channels": 8,
          "temporal_strategy": "uniform", "epochs": 2, "max_steps_per_epoch": 10, "max_total_steps": 100}


@pytest.mark.parametrize("behavior,kind,attempts", [
    ("pyerr", "python_exception", 1),   # Python hatası yeniden denenmez
    ("crash", "crashed", 2),            # yerel çökme: status.json yok → yeniden denenir
    ("hang", "hang", 2),                # olay yok → öldürülür, yeniden denenir
])
def test_failure_classification_and_archiving(setup, behavior, kind, attempts):
    p = setup()
    rd = p.dir / "r"
    out = p.run_one("train", {**PARAMS, "aggr": behavior}, 1, rd, "lbl")
    assert out["status"] == "error" and out["kind"] == kind
    archived = list((rd / "attempts").glob("attempt*")) if (rd / "attempts").exists() else []
    assert len(archived) == attempts - 1          # son deneme klasörde, öncekiler arşivde
    st = read_json(rd / "status.json")
    assert st["kind"] == kind
    if kind == "crashed":
        assert "returncode_hint" in st and "last_events" in st
    tl = (p.dir / "timeline.jsonl").read_text(encoding="utf-8")
    assert tl.count('"run_end"') == attempts


def test_done_runs_are_skipped_on_resume(setup):
    p = setup()
    rd = p.dir / "r"
    assert p.run_one("train", {**PARAMS, "aggr": "ok"}, 1, rd, "lbl")["status"] == "done"
    again = p.run_one("train", {**PARAMS, "aggr": "ok"}, 1, rd, "lbl")
    assert again.get("skipped") is True


def test_end_to_end_decision_report_and_frozen_guard(setup):
    p = setup()
    assert p.run() == pd.EXIT_OK
    dec = read_json(p.dir / "blocks" / "b1" / "decision.json")
    assert dec["status"] == "decided"
    assert dec["selected_params"]["lr"] == 0.01
    assert dec["selected_params"]["epochs"] == 3     # fake eğri E=3'te platoya giriyor
    report = (p.dir / "report.md").read_text(encoding="utf-8")
    assert "b1" in report and "★" in report
    assert (p.dir / "figures" / "b1_scores.png").exists()
    assert (p.dir / "figures" / "b1_epochs.png").exists()
    assert (p.dir.parent.parent / "summary.md").exists()

    # ön-kayıt: karar verilmiş bloğun adayları değişirse sürücü durur
    def change(c):
        c["blocks"][0]["params"]["lr"] = [0.01, 0.1]
    assert setup(change).run() == pd.EXIT_FROZEN


def test_probe_infeasible_defers_block(setup):
    def low_frac(c):
        c["runtime"]["probe_max_device_mem_frac"] = 0.01
    p = setup(low_frac)
    assert p.run() == pd.EXIT_DEFERRED
    dec = read_json(p.dir / "blocks" / "b1" / "decision.json")
    assert dec["status"] == "deferred" and len(dec["deferred"]) == 2
    assert "ERTELENDİ" in (p.dir / "report.md").read_text(encoding="utf-8")


def test_block_before_bs_lr_runs_with_defaults_and_passes_choice_on(setup):
    """pilot_v2 düzeni (§12): bs×lr'den önce gelen blok default bs/lr ve max_epochs ile koşar,
    seçimi sonraki bloğa aktarılır."""
    def temporal_first(c):
        c["defaults"].update(batch_size=4, lr=0.01)
        c["blocks"] = [{"name": "b1_temporal", "params": {"temporal_strategy": ["uniform", "last"]}},
                       *c["blocks"]]
    p = setup(temporal_first)
    assert p.run() == pd.EXIT_OK
    t_sel = read_json(p.dir / "blocks" / "b1_temporal" / "decision.json")["selected_params"]
    assert set(t_sel) == {"temporal_strategy"}
    specs = [json.loads(f.read_text(encoding="utf-8"))
             for f in (p.dir / "blocks").glob("*/runs/*/seed*/spec.json")]
    first = [s for s in specs if "b1_temporal" in s["run_dir"]]
    later = [s for s in specs if "b1_temporal" not in s["run_dir"]]
    assert first and later
    assert all(s["params"]["epochs"] == 6 and s["params"]["batch_size"] == 4 for s in first)
    assert all(s["params"]["temporal_strategy"] == t_sel["temporal_strategy"] for s in later)


def test_config_rejects_block_without_values_for_all_params(tmp_path):
    import yaml
    cfg = {"defaults": {"num_neighbors": 8, "channels": 8, "aggr": "sum", "temporal_strategy": "uniform"},
           "blocks": [{"name": "t", "params": {"temporal_strategy": ["uniform", "last"]}},
                      {"name": "b", "params": {"batch_size": [4], "lr": [0.01]}}]}
    f = tmp_path / "c.yaml"
    f.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="t bloğu"):
        pd.load_config(f)
