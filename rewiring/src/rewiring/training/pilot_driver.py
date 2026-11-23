"""Pilot sürücüsü (ebeveyn süreç) — bir (veri seti, görev) için tüm blokları yürütür.

Protokol: docs/pilot_protocol.md. Hiperparametre/aday kümeleri yalnızca
configs/pilot.yaml'dan okunur; görev script'leri (scripts/pilot/<dataset>/<task>.py)
yalnızca hangi görevin koşulacağını söyler.

Akış (blok başına):
  1. Bellek probu — her aday için tek süreçte birkaç train adımı + bir val batch'i.
     Lokal sınırı aşan aday "ertelendi" olarak kaydedilir; blok kararı VERİLMEZ, sürücü durur.
  2. Koşular — her (aday, seed) ayrı OS sürecinde; seed-dış döngü (önce tüm adaylar seed 101,
     sonra 102 ...) böylece çökme olursa da elde tüm adayların ilk görüntüsü bulunur.
  3. Karar — eval/selection.py (1-SE kuralı); Blok 1'de ardından epoch seçimi.

Çökme dayanıklılığı:
  - Her koşu kendi klasöründe: spec.json, events.jsonl, stdout.log, stderr.log, fault.log,
    status.json, result.json. Önceki denemeler silinmez, `attempts/attemptN/`'e taşınır.
  - Sürücü yeniden başlatıldığında tamamlanmış (status=done) koşular atlanır; gerisi baştan koşar.
  - Askıda kalma: events.jsonl `hang_minutes` boyunca büyümezse süreç öldürülür (çocuk, ölmeden
    önce faulthandler ile yığın izini fault.log'a döker).
  - Sürücünün kendi günlükleri: driver.log (insan), timeline.jsonl (makine), state.json (anlık).
  - Her çıkışta (başarı, hata, Ctrl+C, sürücü çökmesi) rapor yeniden üretilir.

Çıkış kodları: 0 tüm bloklar karara bağlandı · 2 kalıcı koşu hatası · 3 lokalde koşulamayan
aday (ertelendi) · 4 sürücü çöktü · 5 ön-kayıt ihlali (karar verilmiş bloğun adayları değişmiş)
· 130 kullanıcı durdurdu.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Callable, Dict, List, Optional

import yaml

from rewiring.eval.selection import Candidate, select_epochs, select_one_se
from rewiring.training.runlog import (
    EventLog,
    atomic_write_json,
    describe_returncode,
    env_snapshot,
    now_iso,
    read_json,
    tail,
)

REPO_ROOT = Path(__file__).resolve().parents[3]  # rewiring/
PARAM_KEYS = ("batch_size", "lr", "num_neighbors", "channels", "aggr", "temporal_strategy")
RETRYABLE = {"oom_device", "oom_host", "ram_guard", "crashed", "hang", "timeout"}

EXIT_OK, EXIT_FAILED, EXIT_DEFERRED, EXIT_DRIVER, EXIT_FROZEN, EXIT_INT = 0, 2, 3, 4, 5, 130


class FrozenViolation(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# config / aday üretimi
# ---------------------------------------------------------------------------
def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    covered = set(cfg["defaults"])
    for b in cfg["blocks"]:
        covered |= set(b["params"])
    missing = [k for k in PARAM_KEYS if k not in covered]
    if missing:
        raise ValueError(f"configs: şu parametreler için ne default ne blok var: {missing}")
    # Her blok koşarken tüm parametrelerin bir değeri olmalı: default'lar + bu bloğa kadarki bloklar.
    # (ör. bs×lr bloğundan önce gelen bir blok için defaults'ta batch_size/lr gerekir.)
    known = set(cfg["defaults"])
    for b in cfg["blocks"]:
        known |= set(b["params"])
        gap = [k for k in PARAM_KEYS if k not in known]
        if gap:
            raise ValueError(f"configs: {b['name']} bloğu koşarken şu parametrelerin değeri yok: {gap}")
    return cfg


def _fmt(v) -> str:
    return f"{v:g}" if isinstance(v, float) else str(v)


def cand_id(params: dict) -> str:
    short = {"batch_size": "bs", "lr": "lr", "num_neighbors": "fan", "channels": "ch",
             "aggr": "aggr", "temporal_strategy": "temp"}
    return "_".join(f"{short.get(k, k)}{_fmt(v)}" for k, v in params.items())


def block_candidates(block: dict) -> List[dict]:
    keys = list(block["params"])
    return [dict(zip(keys, vals)) for vals in itertools.product(*(block["params"][k] for k in keys))]


def block_hash(block: dict, seeds: List[int]) -> str:
    blob = json.dumps({"block": block, "seeds": seeds}, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


# ---------------------------------------------------------------------------
# tek çocuk süreç
# ---------------------------------------------------------------------------
def default_worker_cmd(spec_path: Path) -> List[str]:
    return [sys.executable, "-u", "-m", "rewiring.training.pilot_worker", "--spec", str(spec_path)]


RUN_FILES = ("spec.json", "events.jsonl", "stdout.log", "stderr.log", "fault.log",
             "status.json", "result.json")


def archive_previous_attempt(run_dir: Path) -> Optional[Path]:
    present = [f for f in RUN_FILES if (run_dir / f).exists()]
    if not present:
        return None
    adir = run_dir / "attempts"
    k = 1
    while (adir / f"attempt{k}").exists():
        k += 1
    dest = adir / f"attempt{k}"
    dest.mkdir(parents=True)
    for f in present:
        shutil.move(str(run_dir / f), str(dest / f))
    return dest


def run_child(
    spec: dict,
    run_dir: Path,
    rt: dict,
    log: logging.Logger,
    cmd_factory: Callable[[Path], List[str]] = default_worker_cmd,
) -> dict:
    """Çocuğu başlatır, izler, sınıflandırır. Döner: {"status": done|error, "kind", ...}."""
    run_dir.mkdir(parents=True, exist_ok=True)
    spec_path = run_dir / "spec.json"
    atomic_write_json(spec_path, spec)
    events = run_dir / "events.jsonl"
    events.touch()
    from rewiring.training.pilot_worker import SETUP_STAGES

    timeout_s = rt["run_timeout_hours"] * 3600
    t0 = time.time()
    killed: Optional[str] = None
    with open(run_dir / "stdout.log", "ab") as out, open(run_dir / "stderr.log", "ab") as err:
        proc = subprocess.Popen(cmd_factory(spec_path), stdout=out, stderr=err, cwd=str(REPO_ROOT))
        log.debug(f"  pid={proc.pid} cmd={cmd_factory(spec_path)}")
        try:
            while proc.poll() is None:
                time.sleep(rt["poll_seconds"])
                now = time.time()
                idle = now - events.stat().st_mtime
                stage = _current_stage(events)
                hang_s = 60 * (rt["hang_minutes_setup"] if stage in SETUP_STAGES else rt["hang_minutes"])
                if idle > hang_s:
                    killed = "hang"
                elif now - t0 > timeout_s:
                    killed = "timeout"
                if killed:
                    log.error(f"  {killed}: {idle / 60:.1f} dk olay yok / {(now - t0) / 3600:.2f} sa "
                              f"geçti — süreç öldürülüyor (pid={proc.pid})")
                    proc.kill()
                    proc.wait()
                    break
        except KeyboardInterrupt:
            proc.kill()
            proc.wait()
            atomic_write_json(run_dir / "status.json", {
                "status": "error", "kind": "interrupted", "t": now_iso(),
                "message": "sürücü Ctrl+C aldı, çocuk öldürüldü"})
            raise
    rc = proc.returncode
    wall = time.time() - t0
    status = read_json(run_dir / "status.json")
    if killed:
        status = {"status": "error", "kind": killed, "t": now_iso(),
                  "message": f"sürücü tarafından öldürüldü ({killed})",
                  "last_events": [e for e in _last_lines(events, 5)]}
        atomic_write_json(run_dir / "status.json", status)
    elif status is None:
        status = {"status": "error", "kind": "crashed", "t": now_iso(),
                  "message": "çocuk status.json yazamadan öldü (yerel çökme / OS öldürmesi)",
                  "returncode_hint": describe_returncode(rc),
                  "stderr_tail": tail(run_dir / "stderr.log", 30),
                  "fault_log_tail": tail(run_dir / "fault.log", 60),
                  "last_events": [e for e in _last_lines(events, 5)]}
        atomic_write_json(run_dir / "status.json", status)
    elif status.get("status") == "done" and rc != 0:
        status = {**status, "warning": f"done ama rc={describe_returncode(rc)}"}
    return {**status, "returncode": rc, "returncode_hint": describe_returncode(rc), "wall": wall}


def _last_lines(path: Path, n: int) -> List[str]:
    return [l.rstrip() for l in tail(path, n).splitlines()]


def _current_stage(events: Path) -> str:
    """Son 'stage' olayının adı; henüz yoksa 'init' (kurulum sayılır)."""
    for line in reversed(_last_lines(events, 20)):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("event") == "stage":
            return rec.get("stage", "init")
    return "init"


# ---------------------------------------------------------------------------
# görev pilotu
# ---------------------------------------------------------------------------
class TaskPilot:
    def __init__(self, dataset: str, task: str, cfg: dict, config_path: Path,
                 cmd_factory: Callable[[Path], List[str]] = default_worker_cmd,
                 out_root: Optional[Path] = None):
        self.dataset, self.task, self.cfg = dataset, task, cfg
        self.config_path = config_path
        self.cmd_factory = cmd_factory
        root = out_root or (REPO_ROOT / cfg["output"]["root"])
        self.dir = root / dataset / task
        self.dir.mkdir(parents=True, exist_ok=True)
        self.seeds = list(cfg["seeds"])
        self.rt = cfg["runtime"]
        self.timeline = EventLog(self.dir / "timeline.jsonl")
        self.log = self._make_logger()
        self.state: dict = read_json(self.dir / "state.json") or {}
        self.runs_since_report = 0

    # ---- günlük -------------------------------------------------------------
    def _make_logger(self) -> logging.Logger:
        lg = logging.getLogger(f"pilot.{self.dataset}.{self.task}")
        lg.setLevel(logging.DEBUG)
        lg.handlers.clear()
        lg.propagate = False
        fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S")
        fh = logging.FileHandler(self.dir / "driver.log", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(fmt)
        sh = logging.StreamHandler(sys.stdout)
        sh.setLevel(logging.INFO)
        sh.setFormatter(fmt)
        lg.addHandler(fh)
        lg.addHandler(sh)
        return lg

    def save_state(self, **upd) -> None:
        self.state.update(upd)
        self.state["updated_at"] = now_iso()
        atomic_write_json(self.dir / "state.json", self.state)

    def report(self, final: bool = False) -> None:
        try:
            from rewiring.eval.pilot_report import build_summary, build_task_report

            build_task_report(self.dir)
            build_summary(self.dir.parent.parent)
            self.runs_since_report = 0
        except Exception:
            # rapor üretimi koşuyu asla düşürmez; hata kaydedilir
            self.log.error("rapor üretilemedi:\n" + traceback.format_exc())
            self.timeline.log("report_error", traceback=traceback.format_exc())

    # ---- plan ---------------------------------------------------------------
    def write_plan(self) -> None:
        plan = {
            "dataset": self.dataset,
            "task": self.task,
            "seeds": self.seeds,
            "protocol": self.cfg.get("protocol_doc"),
            "config_path": str(self.config_path),
            "config_sha256": hashlib.sha256(Path(self.config_path).read_bytes()).hexdigest(),
            "defaults": self.cfg["defaults"],
            "model": self.cfg["model"],
            "train": self.cfg["train"],
            "blocks": [
                {"name": b["name"], "params": b["params"],
                 "select_epochs": bool(b.get("select_epochs")),
                 "hash": block_hash(b, self.seeds),
                 "candidates": [{"id": cand_id(c), "params": c} for c in block_candidates(b)]}
                for b in self.cfg["blocks"]
            ],
        }
        atomic_write_json(self.dir / "plan.json", plan)

    def block_dir(self, block: dict) -> Path:
        return self.dir / "blocks" / block["name"]

    def selected_so_far(self, upto: int) -> dict:
        sel: dict = {}
        for b in self.cfg["blocks"][:upto]:
            d = read_json(self.block_dir(b) / "decision.json")
            if not d or d.get("status") != "decided":
                raise RuntimeError(f"{b['name']} karara bağlanmamış; sonraki blok koşulamaz.")
            sel.update(d["selected_params"])
        return sel

    def make_spec(self, mode: str, params: dict, seed: int, run_dir: Path) -> dict:
        data_cfg = dict(self.cfg["datasets"].get(self.dataset, {}))
        data_cfg["cache_dir"] = str((REPO_ROOT / self.cfg["data"]["cache_dir"]).resolve())
        data_cfg["missing"] = self.cfg["data"]["missing"]
        return {
            "mode": mode, "dataset": self.dataset, "task": self.task, "seed": seed,
            "run_dir": str(run_dir), "repo_dir": str(REPO_ROOT),
            "params": params, "model": self.cfg["model"], "data": data_cfg,
            "runtime": {k: self.rt[k] for k in
                        ("min_free_ram_gb", "heartbeat_every_steps", "hang_minutes",
                         "hang_minutes_setup", "probe_batches")},
        }

    # ---- tek koşu (yeniden deneme dahil) -------------------------------------
    def run_one(self, mode: str, params: dict, seed: int, run_dir: Path, label: str) -> dict:
        st = read_json(run_dir / "status.json")
        if st and st.get("status") == "done" and (run_dir / "result.json").exists():
            return {"status": "done", "skipped": True}
        outcome: dict = {}
        for attempt in range(1, int(self.rt["max_attempts"]) + 1):
            arch = archive_previous_attempt(run_dir)
            if arch:
                self.log.info(f"  önceki deneme arşivlendi: {arch.relative_to(self.dir)}")
            self.log.info(f"▶ {label} (deneme {attempt}/{self.rt['max_attempts']})")
            self.timeline.log("run_start", label=label, mode=mode, seed=seed, params=params,
                              attempt=attempt, run_dir=str(run_dir.relative_to(self.dir)))
            self.save_state(current={"label": label, "attempt": attempt, "since": now_iso(),
                                     "run_dir": str(run_dir.relative_to(self.dir))})
            outcome = run_child(self.make_spec(mode, params, seed, run_dir), run_dir, self.rt,
                                self.log, self.cmd_factory)
            self.timeline.log("run_end", label=label, attempt=attempt,
                              **{k: v for k, v in outcome.items() if k not in ("traceback",)})
            if outcome["status"] == "done":
                self.log.info(f"✔ {label} bitti ({outcome['wall']:.0f} sn)")
                return outcome
            kind = outcome.get("kind")
            self.log.error(
                f"✘ {label} HATA tür={kind} aşama={outcome.get('stage')} "
                f"rc={outcome['returncode_hint']}\n    mesaj: {outcome.get('message', '')[:500]}\n"
                f"    loglar: {run_dir.relative_to(self.dir)}/(stderr.log, fault.log, events.jsonl)")
            if kind == "interrupted":
                raise KeyboardInterrupt
            if kind not in RETRYABLE:
                break
            if attempt < int(self.rt["max_attempts"]):
                self.log.info(f"  {self.rt['retry_wait_seconds']} sn bekleyip yeniden denenecek")
                time.sleep(self.rt["retry_wait_seconds"])
        return outcome

    # ---- blok ---------------------------------------------------------------
    def run_block(self, idx: int, block: dict) -> int:
        bdir = self.block_dir(block)
        bhash = block_hash(block, self.seeds)
        dec = read_json(bdir / "decision.json")
        if dec and dec.get("status") == "decided":
            if dec.get("block_hash") != bhash:
                raise FrozenViolation(
                    f"{block['name']} daha önce karara bağlandı ama configs'teki aday/seed kümesi "
                    f"değişmiş (hash {dec.get('block_hash')} → {bhash}). Ön-kayıt gereği karar "
                    "değiştirilemez; bilinçli değişiklikse yeni bir tarihli protokol bölümü yazıp "
                    "bu bloğun klasörünü elle arşivleyin.")
            self.log.info(f"■ {block['name']}: karar zaten var → {dec['selected_params']}")
            return EXIT_OK

        base = {**self.cfg["defaults"], **self.selected_so_far(idx)}
        train = self.cfg["train"]
        epochs = base.pop("epochs", None) or train["max_epochs"]
        cands = block_candidates(block)
        self.log.info(f"■ BLOK {idx + 1}/{len(self.cfg['blocks'])} {block['name']} — "
                      f"{len(cands)} aday × {len(self.seeds)} seed; taban={base}, epoch={epochs}")
        self.timeline.log("block_start", block=block["name"], base=base, epochs=epochs,
                          candidates=[cand_id(c) for c in cands])
        self.save_state(block=block["name"], block_status="probing")

        def full_params(c):
            p = {**base, **c}
            p.update(epochs=epochs, max_steps_per_epoch=train["max_steps_per_epoch"],
                     max_total_steps=train["max_total_steps"])
            return {k: p[k] for k in (*PARAM_KEYS, "epochs", "max_steps_per_epoch", "max_total_steps")}

        # 1) bellek probu
        deferred, failed = {}, {}
        est_total = 0.0
        for c in cands:
            cid = cand_id(c)
            pdir = bdir / "probe" / cid
            out = self.run_one("probe", full_params(c), self.seeds[0], pdir, f"{block['name']}/{cid}/probe")
            res = read_json(pdir / "result.json")
            if out["status"] != "done":
                if out.get("kind") in RETRYABLE:
                    deferred[cid] = f"probe {out.get('kind')}: {out.get('message', '')[:200]}"
                else:
                    failed[cid] = f"probe {out.get('kind')}: {out.get('message', '')[:300]}"
                continue
            verdict = self.judge_probe(res)
            atomic_write_json(pdir / "verdict.json", verdict)
            if not verdict["feasible"]:
                deferred[cid] = verdict["reason"]
            else:
                est_total += verdict["est_secs_per_seed"] * len(self.seeds)
            self.log.info(f"  probe {cid}: tepe cihaz={res.get('peak_dev_gb')} GB, "
                          f"{res.get('secs_per_step_median')} sn/adım → {verdict['reason']}")
        self.log.info(f"  blok süre tahmini (yalnızca uygun adaylar): ~{est_total / 3600:.1f} sa")
        self.timeline.log("probe_summary", block=block["name"], deferred=deferred, failed=failed,
                          est_hours=est_total / 3600)
        if failed:
            self.save_state(block_status="failed_probe", failed=failed)
            self.log.error(f"  probe Python hatası (hata/bug, ertelenmedi): {failed}")
            return EXIT_FAILED
        if deferred:
            atomic_write_json(bdir / "decision.json", {
                "status": "deferred", "block": block["name"], "block_hash": bhash,
                "deferred": deferred, "t": now_iso(),
                "note": "Protokol §6: adaylar düşürülmez; bu adaylar kiralık donanımda koşulana "
                        "kadar blok kararı verilmez."})
            self.save_state(block_status="deferred", deferred=deferred)
            self.log.warning(f"  lokalde koşulamayan aday(lar) → blok ertelendi: {deferred}")
            return EXIT_DEFERRED

        # 2) koşular (seed-dış döngü)
        self.save_state(block_status="running")
        failed = {}
        for seed in self.seeds:
            for c in cands:
                cid = cand_id(c)
                rdir = bdir / "runs" / cid / f"seed{seed}"
                out = self.run_one("train", full_params(c), seed, rdir,
                                   f"{block['name']}/{cid}/seed{seed}")
                if out["status"] != "done":
                    failed[f"{cid}/seed{seed}"] = f"{out.get('kind')}: {out.get('message', '')[:300]}"
                self.runs_since_report += 1
                if self.runs_since_report >= int(self.rt["report_every_runs"]):
                    self.report()
        if failed:
            self.save_state(block_status="failed_runs", failed=failed)
            self.log.error(f"  {len(failed)} koşu kalıcı olarak başarısız → karar verilmedi: "
                           f"{list(failed)}")
            return EXIT_FAILED

        # 3) karar
        self.decide(block, bhash, cands, epochs)
        return EXIT_OK

    def judge_probe(self, res: dict) -> dict:
        frac = float(self.rt["probe_max_device_mem_frac"])
        peak = res.get("peak_dev_gb") or 0.0
        dev_total = res.get("device_total_gb")
        train = self.cfg["train"]
        steps_per_epoch = min(res["train_batches_per_epoch"], train["max_steps_per_epoch"])
        sec_step = res.get("secs_per_step_median") or 0.0
        epochs = train["max_epochs"]
        steps = min(steps_per_epoch * epochs, train["max_total_steps"])
        n_ep = max(1, min(epochs, -(-steps // max(steps_per_epoch, 1))))
        est = sec_step * steps + n_ep * res["val_batches"] * res.get("val_batch_secs", 0.0)
        if dev_total and peak > frac * dev_total:
            return {"feasible": False, "est_secs_per_seed": est,
                    "reason": f"tepe cihaz belleği {peak:.2f} GB > %{frac * 100:.0f} × {dev_total:.1f} GB"}
        total = f"{peak:.2f}/{dev_total:.1f} GB" if dev_total else f"{peak:.2f} GB (toplam bilinmiyor)"
        return {"feasible": True, "est_secs_per_seed": est,
                "reason": f"uygun ({total}); seed başı tahmini ~{est / 60:.1f} dk"}

    def decide(self, block: dict, bhash: str, cands: List[dict], epochs: int) -> None:
        bdir = self.block_dir(block)
        candidates: Dict[str, Candidate] = {}
        excluded: Dict[str, str] = {}
        hib = None
        for c in cands:
            cid = cand_id(c)
            scores, costs, peaks, bad = {}, [], [], []
            for seed in self.seeds:
                r = read_json(bdir / "runs" / cid / f"seed{seed}" / "result.json")
                hib = r["higher_is_better"] if hib is None else hib
                if r["best_score"] is None:
                    bad.append(seed)
                    continue
                scores[seed] = r["best_score"]
                costs.append(r["cost_secs_to_best"])
                peaks.append(r.get("peak_dev_gb") or 0.0)
            if bad:
                excluded[cid] = f"ilk val'den önce ıraksadı (seed {bad}) — skor yok"
                continue
            candidates[cid] = Candidate(scores=scores, cost=sum(costs) / len(costs),
                                        peak_mem=max(peaks))
        if not candidates:
            raise RuntimeError(f"{block['name']}: skor üreten hiç aday yok: {excluded}")
        dec = select_one_se(candidates, hib, excluded)
        chosen = next(c for c in cands if cand_id(c) == dec.chosen)
        selected = dict(chosen)
        warnings: List[str] = []
        out = {"status": "decided", "block": block["name"], "block_hash": bhash, "t": now_iso(),
               "decision": dec.to_dict()}
        if block.get("select_epochs"):
            curves, stops = {}, []
            for seed in self.seeds:
                r = read_json(bdir / "runs" / dec.chosen / f"seed{seed}" / "result.json")
                curves[seed] = [e["score"] for e in r["epochs"]]
                stops.append(r["stop_reason"])
            edec = select_epochs(curves, hib)
            e_sel = int(edec.chosen[1:])
            selected["epochs"] = e_sel
            out["epoch_decision"] = {**edec.to_dict(), "stop_reasons": stops}
            max_done = max(len(c) for c in curves.values())
            if e_sel >= max_done and any(s in ("max_total_steps", "max_epochs") for s in stops):
                warnings.append(
                    f"Seçilen epoch ({e_sel}) eğitim üst sınırına denk geldi — protokol §5: sınır bu "
                    "görev için genişletilip blok tekrarlanmalı (elle karar).")
        out["selected_params"] = selected
        out["warnings"] = warnings
        atomic_write_json(bdir / "decision.json", out)
        self.timeline.log("block_decided", block=block["name"], selected=selected, warnings=warnings)
        self.log.info(f"  ★ KARAR {block['name']}: {selected} (en iyi ortalama: {dec.best_by_mean}; "
                      f"eşitler: {dec.tied})")
        for w in warnings:
            self.log.warning(f"  ⚠ {w}")
        self.save_state(block_status="decided")
        self.report()

    # ---- giriş --------------------------------------------------------------
    def run(self, only_block: Optional[str] = None) -> int:
        self.log.info("=" * 78)
        self.log.info(f"PİLOT {self.dataset}/{self.task} — oturum başladı ({now_iso()})")
        env = env_snapshot(REPO_ROOT)
        self.timeline.log("session_start", env=env, config=str(self.config_path))
        if env["git"].get("dirty"):
            self.log.warning(f"git çalışma ağacı temiz değil ({len(env['git']['dirty_files'])} dosya) "
                             "— sonuçların hangi koda ait olduğu belirsizleşir; commit önerilir.")
        self.write_plan()
        self.save_state(session_started=now_iso(), status="running", current=None)
        code = EXIT_OK
        try:
            for i, block in enumerate(self.cfg["blocks"]):
                if only_block and block["name"] != only_block:
                    continue
                code = self.run_block(i, block)
                if code != EXIT_OK:
                    break
        except FrozenViolation as e:
            self.log.error(str(e))
            code = EXIT_FROZEN
        except KeyboardInterrupt:
            self.log.warning("Kullanıcı durdurdu (Ctrl+C). Yeniden başlatınca kaldığı yerden devam eder.")
            code = EXIT_INT
        except BaseException:
            tb = traceback.format_exc()
            self.log.critical("SÜRÜCÜ ÇÖKTÜ:\n" + tb)
            self.timeline.log("driver_crash", traceback=tb)
            code = EXIT_DRIVER
        finally:
            names = {EXIT_OK: "tamamlandı", EXIT_FAILED: "koşu hatası", EXIT_DEFERRED: "ertelendi",
                     EXIT_DRIVER: "sürücü çöktü", EXIT_FROZEN: "ön-kayıt ihlali", EXIT_INT: "durduruldu"}
            self.save_state(status=names.get(code, str(code)), exit_code=code, current=None,
                            session_ended=now_iso())
            self.timeline.log("session_end", exit_code=code, status=names.get(code))
            self.report(final=True)
            self.log.info(f"Oturum bitti: {names.get(code)} (çıkış kodu {code}). "
                          f"Rapor: {self.dir / 'report.md'}")
            self.timeline.close()
        return code


def main(dataset: str, task: str, argv=None, default_config: str = "pilot.yaml") -> None:
    ap = argparse.ArgumentParser(description=f"Pilot: {dataset}/{task} (docs/pilot_protocol.md)")
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / default_config))
    ap.add_argument("--only-block", default=None, help="yalnızca bu bloğu koş (öncekiler karara bağlı olmalı)")
    ap.add_argument("--report-only", action="store_true", help="koşmadan raporu yeniden üret")
    args = ap.parse_args(argv)
    cfg_path = Path(args.config).resolve()
    cfg = load_config(cfg_path)
    pilot = TaskPilot(dataset, task, cfg, cfg_path)
    if args.report_only:
        pilot.write_plan()
        pilot.report()
        print(f"Rapor: {pilot.dir / 'report.md'}")
        sys.exit(0)
    sys.exit(pilot.run(args.only_block))
