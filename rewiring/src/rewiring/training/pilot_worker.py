"""Pilot çocuk süreci: TEK (aday, seed) eğitimi ya da TEK bellek probu.

Her çağrı ayrı OS sürecidir (legacy dersi: aynı süreçte art arda seed → bellek birikimi).
Sürücü (`pilot_driver.py`) bu modülü `python -u -m rewiring.training.pilot_worker
--spec <run_dir>/spec.json` ile başlatır; stdout/stderr'i doğrudan dosyaya yönlendirir.

Çıktılar (`run_dir` altında):
- `events.jsonl`  — her aşama, heartbeat, epoch; satır satır fsync'li (çökmede bile okunur)
- `fault.log`     — faulthandler: yerel çökme (segfault/access violation) ve askıda kalma
                    durumunda tüm thread'lerin Python yığın izi
- `status.json`   — done | error (+ tür, mesaj, traceback); atomik
- `result.json`   — yalnızca başarıda; epoch-başı tüm metrikler

TEST SPLIT'İ BU MODÜLDE HİÇ YÜKLENMEZ (protokol §3): yalnızca train ve val loader kurulur.

Çıkış kodları: 0 başarı · 10 Python hatası · 11 cihaz OOM · 12 RAM bekçisi.
Kod yoksa/negatifse (yerel çökme) sürücü bunu status.json yokluğundan anlar.
"""

from __future__ import annotations

import argparse
import faulthandler
import math
import sys
import time
import traceback
from pathlib import Path

from rewiring.training.runlog import (
    EventLog,
    atomic_write_json,
    device_total_gb,
    env_snapshot,
    memory_snapshot,
    now_iso,
)

EXIT_OK, EXIT_PY, EXIT_OOM, EXIT_RAM = 0, 10, 11, 12
# İlk koşuda graf/metin cache'i üretilirken uzun süre olay yazılmaz; bu aşamalarda askı eşiği ayrı.
SETUP_STAGES = {"init", "device", "load_dataset", "get_db", "make_graph", "loaders", "model"}


class RamGuardError(MemoryError):
    pass


class Worker:
    def __init__(self, spec: dict):
        self.spec = spec
        self.run_dir = Path(spec["run_dir"])
        self.ev = EventLog(self.run_dir / "events.jsonl")
        self.rt = spec["runtime"]
        self.hang_s = int(self.rt["hang_minutes"] * 60 * 0.9)
        self.hang_setup_s = int(self.rt["hang_minutes_setup"] * 60 * 0.9)
        self._fault_f = open(self.run_dir / "fault.log", "a", encoding="utf-8")
        faulthandler.enable(file=self._fault_f, all_threads=True)
        self.device = None
        self.stage = "init"
        self._last_bad_grads: list = []

    # ---- yardımcılar -------------------------------------------------------
    def arm_watchdog(self) -> None:
        """Askıda kalma algılayıcısı: `hang_s` içinde yeniden kurulmazsa tüm yığınları
        fault.log'a döker (sürücü süreci öldürmeden ÖNCE, nerede takıldığını görürüz)."""
        limit = self.hang_setup_s if self.stage in SETUP_STAGES else self.hang_s
        faulthandler.dump_traceback_later(limit, repeat=True, file=self._fault_f)

    def set_stage(self, stage: str, **fields) -> None:
        self.stage = stage
        self.arm_watchdog()
        self.ev.log("stage", stage=stage, **fields, **memory_snapshot(self.device))

    def check_ram(self, where: str) -> None:
        min_gb = self.rt.get("min_free_ram_gb")
        if not min_gb:
            return
        snap = memory_snapshot(self.device)
        avail = snap.get("sys_avail_gb", math.inf) + snap.get("swap_free_gb", 0.0)
        if avail < float(min_gb):
            raise RamGuardError(
                f"[ram-guard] {where}: boş RAM+swap {avail:.2f} GB < {min_gb} GB — "
                "süreç kendini durduruyor (OS donmasın diye)."
            )

    # ---- veri / model ------------------------------------------------------
    def build(self):
        import numpy as np
        import torch
        from torch_frame.config.text_embedder import TextEmbedderConfig

        from relbench import load_dataset
        from relbench.base import TaskType
        from relbench.modeling.graph import get_node_train_table_input
        from relbench.modeling.utils import get_stype_proposal

        from rewiring.data.missing import make_graph
        from rewiring.data.text_embedder import GloveTextEmbedding
        from rewiring.training.device import get_device

        sp, p, data_cfg = self.spec, self.spec["params"], self.spec["data"]

        self.set_stage("device")
        self.device = get_device()
        self.ev.log("env", **env_snapshot(Path(sp["repo_dir"]), self.device))

        t = time.perf_counter()
        self.set_stage("load_dataset")
        dataset = load_dataset(sp["dataset"])
        task = dataset.load_task(sp["task"])
        if task.task_type not in (TaskType.BINARY_CLASSIFICATION, TaskType.REGRESSION):
            raise NotImplementedError(
                f"{sp['dataset']}/{sp['task']} görev tipi {task.task_type} — pilot yalnızca "
                "entity sınıflandırma/regresyon destekliyor (link görevleri ayrı hat ister)."
            )
        self.task = task
        self.set_stage("get_db", secs_load_dataset=time.perf_counter() - t)

        t = time.perf_counter()
        db = dataset.get_db()
        self.check_ram("get_db sonrası")
        if data_cfg.get("max_text_len"):
            from rewiring.data.text_utils import trim_large_text_columns

            trim_large_text_columns(db, int(data_cfg["max_text_len"]))
            self.check_ram("metin kırpma sonrası")
        self.set_stage("make_graph", secs_get_db=time.perf_counter() - t,
                       tables={k: len(v.df) for k, v in db.table_dict.items()})

        t = time.perf_counter()
        text_dim = data_cfg.get("text_dim")
        suffix = f"_txt{text_dim}" if text_dim else ""
        data, col_stats_dict, missing_plan = make_graph(
            db,
            col_to_stype_dict=get_stype_proposal(db),
            text_embedder_cfg=TextEmbedderConfig(
                text_embedder=GloveTextEmbedding(device="cpu", out_dim=text_dim), batch_size=256
            ),
            cache_root=Path(data_cfg["cache_dir"]) / f"{sp['dataset']}{suffix}",
            remove_columns=task.hidden_columns(),
            train_cutoff=dataset.val_timestamp,
            strategy=data_cfg["missing"]["strategy"],
        )
        self.ev.log("missing_plan", strategy=data_cfg["missing"]["strategy"],
                    plan=missing_plan.summary() if missing_plan else None)
        del db
        self.check_ram("graf kurulumu sonrası")
        self.set_stage(
            "loaders",
            secs_make_graph=time.perf_counter() - t,
            graph_nodes={nt: int(data[nt].num_nodes) for nt in data.node_types},
            graph_edges={"__".join(et): int(data[et].edge_index.size(1)) for et in data.edge_types},
        )

        from rewiring.data.temporal_sampler import TemporalHeteroLoader

        num_layers = sp["model"]["num_layers"]
        loaders, entity_table = {}, None
        for split in ("train", "val"):  # test bilinçli olarak YOK
            table = task.get_table(split)
            ti = get_node_train_table_input(table=table, task=task)
            entity_table = ti.nodes[0]
            loaders[split] = TemporalHeteroLoader(
                data,
                num_neighbors=[int(p["num_neighbors"] / 2**i) for i in range(num_layers)],
                time_attr="time",
                input_nodes=ti.nodes,
                input_time=ti.time,
                transform=ti.transform,
                batch_size=int(p["batch_size"]),
                temporal_strategy=p["temporal_strategy"],
                shuffle=(split == "train"),
                num_workers=0,
            )
        self.loaders, self.entity_table = loaders, entity_table
        self.val_table = task.get_table("val")

        if task.task_type == TaskType.BINARY_CLASSIFICATION:
            self.loss_fn = torch.nn.BCEWithLogitsLoss()
            self.tune_metric, self.higher_is_better = "roc_auc", True
            self.clamp = None
        else:  # RelBench gnn_entity.py ile aynı: L1, nmae, train hedefinin %2–%98 aralığına kırpma
            self.loss_fn = torch.nn.L1Loss()
            self.tune_metric, self.higher_is_better = "nmae", False
            y = task.get_table("train").df[task.target_col].to_numpy()
            self.clamp = tuple(float(v) for v in np.percentile(y, [2, 98]))

        from rewiring.backbones.model import Model

        self.set_stage("model", n_train=len(loaders["train"].seed_nodes),
                       n_val=len(loaders["val"].seed_nodes),
                       train_batches_per_epoch=len(loaders["train"]))
        torch.manual_seed(int(sp["seed"]))  # model init seed_everything sonrası; açıkça tekrar
        self.model = Model(
            data=data,
            col_stats_dict=col_stats_dict,
            num_layers=num_layers,
            channels=int(p["channels"]),
            out_channels=1,
            aggr=p["aggr"],
            norm=sp["model"]["norm"],
            gnn=sp["model"]["gnn"],
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=float(p["lr"]))
        self.ev.log("model_built",
                    n_params=sum(x.numel() for x in self.model.parameters()),
                    task_type=str(task.task_type), tune_metric=self.tune_metric,
                    higher_is_better=self.higher_is_better, clamp=self.clamp)

    # ---- adımlar -----------------------------------------------------------
    def _sync(self):
        import torch

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def to_device(self, batch):
        # MPS float64 desteklemez (yalnızca geliştirme makinesi); ROCm/CUDA'da dokunulmaz.
        if self.device.type == "mps":
            import torch

            batch = batch.apply(lambda x: x.float() if x.dtype == torch.float64 else x)
        return batch.to(self.device)

    def train_step(self, batch):
        import torch

        batch = self.to_device(batch)
        self.optimizer.zero_grad()
        pred = self.model(batch, self.task.entity_table)
        pred = pred.view(-1) if pred.size(1) == 1 else pred
        loss = self.loss_fn(pred.float(), batch[self.entity_table].y.float())
        loss.backward()
        # Gradyan normu yalnızca ölçüm içindir (kırpma yok). Sonlu olmayan gradyanlı parametreler
        # ayrıca sayılır: RelBench encoder'ı (LinearEncoder, na_strategy=None) eksik sayısal
        # değerleri ileri yönde nan_to_num ile 0'a çevirir ama ağırlık gradyanı NaN olur
        # (docs/week1_notes.md §4). Bu, kayıp sonlu kaldığı sürece ıraksama SAYILMAZ, kaydedilir.
        sq, bad = 0.0, []
        for name, prm in self.model.named_parameters():
            if prm.grad is None:
                continue
            n = float(prm.grad.detach().norm())
            if math.isfinite(n):
                sq += n * n
            else:
                bad.append(name)
        if bad and bad != self._last_bad_grads:
            self.ev.log("nonfinite_grads", params=bad, count=len(bad))
            self._last_bad_grads = bad
        self.optimizer.step()
        n_nodes = sum(int(batch[nt].num_nodes) for nt in batch.node_types)
        return float(loss.detach().item()), math.sqrt(sq), int(pred.size(0)), n_nodes

    def predict_val(self):
        import numpy as np
        import torch

        self.model.eval()
        preds = []
        with torch.no_grad():
            for batch in self.loaders["val"]:
                batch = self.to_device(batch)
                pred = self.model(batch, self.task.entity_table)
                pred = pred.view(-1) if pred.size(1) == 1 else pred
                if self.clamp is None:
                    pred = torch.sigmoid(pred)
                else:
                    pred = torch.clamp(pred, *self.clamp)
                preds.append(pred.detach().cpu())
        self.model.train()
        out = torch.cat(preds).numpy()
        if not np.all(np.isfinite(out)):
            raise FloatingPointError("val tahminlerinde NaN/inf")
        return out

    # ---- modlar ------------------------------------------------------------
    def run_probe(self) -> dict:
        import torch

        n = int(self.rt["probe_batches"])
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        self.set_stage("probe_train", batches=n)
        self.model.train()
        times, nodes, peak_rss, peak_mps = [], [], 0.0, 0.0
        it = iter(self.loaders["train"])
        for i in range(n):
            try:
                batch = next(it)
            except StopIteration:
                break
            t = time.perf_counter()
            loss, gn, bs, n_nodes = self.train_step(batch)
            self._sync()
            times.append(time.perf_counter() - t)
            nodes.append(n_nodes)
            snap = memory_snapshot(self.device)
            peak_rss = max(peak_rss, snap.get("rss_gb", 0.0))
            peak_mps = max(peak_mps, snap.get("dev_driver_gb", 0.0))
            self.ev.log("probe_step", i=i, loss=loss, grad_norm=gn, batch_size=bs,
                        sampled_nodes=n_nodes, secs=times[-1], **snap)
        self.set_stage("probe_val")
        t = time.perf_counter()
        with torch.no_grad():
            self.model.eval()
            vb = self.to_device(next(iter(self.loaders["val"])))
            self.model(vb, self.task.entity_table)
            self._sync()
        val_batch_secs = time.perf_counter() - t
        snap = memory_snapshot(self.device)
        dev_peak = snap.get("dev_peak_gb", peak_mps)
        return {
            "mode": "probe",
            "tune_metric": self.tune_metric,
            "higher_is_better": self.higher_is_better,
            "batches": len(times),
            "secs_per_step_median": sorted(times)[len(times) // 2] if times else None,
            "secs_per_step_first": times[0] if times else None,
            "val_batch_secs": val_batch_secs,
            "sampled_nodes_max": max(nodes) if nodes else None,
            "peak_dev_gb": dev_peak,
            "device_total_gb": device_total_gb(self.device),
            "peak_rss_gb": max(peak_rss, snap.get("rss_gb", 0.0)),
            "sys_avail_gb_after": snap.get("sys_avail_gb"),
            "train_batches_per_epoch": len(self.loaders["train"]),
            "val_batches": len(self.loaders["val"]),
        }

    def run_train(self) -> dict:
        import torch

        p = self.spec["params"]
        max_epochs = int(p["epochs"])
        per_epoch = int(p["max_steps_per_epoch"])
        total_cap = int(p["max_total_steps"])
        hb = int(self.rt["heartbeat_every_steps"])

        epochs, cum_steps, cum_train = [], 0, 0.0
        best, best_epoch, diverged, stop_reason = None, None, False, "max_epochs"
        sign = 1.0 if self.higher_is_better else -1.0
        global_peak = 0.0

        for epoch in range(1, max_epochs + 1):
            self.set_stage("train_epoch", epoch=epoch)
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            self.model.train()
            budget = min(per_epoch, total_cap - cum_steps)
            losses, gnorms, nodes, steps = [], [], [], 0
            loss_sum = count = 0
            t_ep = time.perf_counter()
            for batch in self.loaders["train"]:
                loss, gn, bs, n_nodes = self.train_step(batch)
                steps += 1
                if not math.isfinite(loss):
                    diverged = True
                    self.ev.log("diverged", epoch=epoch, step_in_epoch=steps, loss=loss,
                                grad_norm=gn, **memory_snapshot(self.device))
                    break
                loss_sum += loss * bs
                count += bs
                gnorms.append(gn)
                nodes.append(n_nodes)
                if steps % hb == 0:
                    self.arm_watchdog()
                    self.ev.log("heartbeat", epoch=epoch, step_in_epoch=steps,
                                cum_steps=cum_steps + steps, loss_running=loss_sum / count,
                                grad_norm=gn, sampled_nodes=n_nodes,
                                secs_per_step=(time.perf_counter() - t_ep) / steps,
                                **memory_snapshot(self.device))
                    self.check_ram(f"epoch {epoch} adım {steps}")
                if steps >= budget:
                    break
            self._sync()
            train_secs = time.perf_counter() - t_ep
            cum_train += train_secs
            cum_steps += steps
            if diverged:
                stop_reason = "diverged"
                break

            self.set_stage("val_epoch", epoch=epoch)
            t_v = time.perf_counter()
            try:
                val_pred = self.predict_val()
            except FloatingPointError as e:  # kayıp sonlu ama ağırlıklar bozulmuş: ıraksama sayılır
                diverged, stop_reason = True, "diverged"
                self.ev.log("diverged", epoch=epoch, where="val", message=str(e))
                break
            metrics = self.task.evaluate(val_pred, self.val_table)
            val_secs = time.perf_counter() - t_v
            score = float(metrics[self.tune_metric])
            if best is None or sign * score > sign * best:  # eşitlikte ilk görülen kalır
                best, best_epoch = score, epoch
            snap = memory_snapshot(self.device)
            global_peak = max(global_peak, snap.get("dev_peak_gb", snap.get("dev_driver_gb", 0.0)))
            rec = {
                "epoch": epoch,
                "train_loss": loss_sum / max(count, 1),
                "val": {k: float(v) for k, v in metrics.items()},
                "score": score,
                "steps": steps,
                "cum_steps": cum_steps,
                "train_secs": train_secs,
                "val_secs": val_secs,
                "cum_train_secs": cum_train,
                "grad_norm_mean": sum(gnorms) / len(gnorms) if gnorms else None,
                "grad_norm_max": max(gnorms) if gnorms else None,
                "sampled_nodes_mean": sum(nodes) / len(nodes) if nodes else None,
                "sampled_nodes_max": max(nodes) if nodes else None,
                **snap,
            }
            epochs.append(rec)
            self.ev.log("epoch", **rec)
            print(f"[{now_iso()}] epoch {epoch:03d} loss={rec['train_loss']:.4f} "
                  f"val_{self.tune_metric}={score:.4f} steps={cum_steps} "
                  f"({train_secs:.1f}s+{val_secs:.1f}s)", flush=True)
            self.check_ram(f"epoch {epoch} sonu")
            if cum_steps >= total_cap:
                stop_reason = "max_total_steps"
                break

        return {
            "mode": "train",
            "tune_metric": self.tune_metric,
            "higher_is_better": self.higher_is_better,
            "epochs": epochs,
            "best_score": best,
            "best_epoch": best_epoch,
            "cost_secs_to_best": (epochs[best_epoch - 1]["cum_train_secs"] if best_epoch else None),
            "total_train_secs": cum_train,
            "total_steps": cum_steps,
            "diverged": diverged,
            "stop_reason": stop_reason,
            "epochs_completed": len(epochs),
            "peak_dev_gb": global_peak,
        }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    args = ap.parse_args(argv)

    import json

    with open(args.spec, encoding="utf-8") as f:
        spec = json.load(f)
    w = Worker(spec)
    w.ev.log("start", mode=spec["mode"], seed=spec.get("seed"), params=spec["params"],
             dataset=spec["dataset"], task=spec["task"], argv=sys.argv)
    status_path = w.run_dir / "status.json"
    t0 = time.perf_counter()
    try:
        from torch_geometric.seed import seed_everything

        seed_everything(int(spec["seed"]))
        w.build()
        result = w.run_probe() if spec["mode"] == "probe" else w.run_train()
        result["wall_secs"] = time.perf_counter() - t0
        atomic_write_json(w.run_dir / "result.json", result)
        atomic_write_json(status_path, {"status": "done", "t": now_iso(),
                                        "wall_secs": result["wall_secs"]})
        w.ev.log("end", status="done", wall_secs=result["wall_secs"])
        return EXIT_OK
    except BaseException as e:  # KeyboardInterrupt dahil — kaydedip yeniden fırlatmadan çık
        import torch

        tb = traceback.format_exc()
        if isinstance(e, RamGuardError):
            kind, code = "ram_guard", EXIT_RAM
        elif isinstance(e, torch.OutOfMemoryError) or (
            isinstance(e, RuntimeError) and "out of memory" in str(e).lower()
        ):
            kind, code = "oom_device", EXIT_OOM
        elif isinstance(e, MemoryError):
            kind, code = "oom_host", EXIT_OOM
        elif isinstance(e, KeyboardInterrupt):
            kind, code = "interrupted", EXIT_PY
        else:
            kind, code = "python_exception", EXIT_PY
        info = {
            "status": "error",
            "kind": kind,
            "stage": w.stage,
            "exc_type": type(e).__name__,
            "message": str(e)[:4000],
            "traceback": tb,
            "t": now_iso(),
            "wall_secs": time.perf_counter() - t0,
            "memory_at_error": memory_snapshot(w.device),
        }
        try:
            w.ev.log("error", **{k: v for k, v in info.items() if k != "status"})
        finally:
            atomic_write_json(status_path, info)
        print(tb, file=sys.stderr, flush=True)
        return code
    finally:
        faulthandler.cancel_dump_traceback_later()
        w.ev.close()


if __name__ == "__main__":
    sys.exit(main())
