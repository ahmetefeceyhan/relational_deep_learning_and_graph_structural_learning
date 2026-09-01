"""Task 1.1 — RelBench resmi GNN baseline'ı (shortcut YOK).

driver-top3 üzerinde, snap-stanford/relbench'in resmi örneği
(examples/gnn_entity.py) minimal uyarlamayla çalıştırılır: tek script
içinde 5 sabit seed döngüsü + results/baseline.json çıktısı (Karar D6).
Model/metin-gömme kodu (model.py, text_embedder.py) birebir kopyalandı
(Karar D1 — kendi baseline'ımızı yazmıyoruz, hakemin adil kabul edeceği
resmi referansı kullanıyoruz).

Kaynak: https://github.com/snap-stanford/relbench/blob/main/examples/gnn_entity.py
Yayınlanmış referans skor: RelBench makalesi (Robinson et al. 2024, arXiv:2407.20060), RDL/GNN,
rel-f1/driver-top3 = 0.7554 ± 0.0063 (çoklu-seed ortalaması; Wydmuch et al. 2024,
arXiv:2411.11829 Tablo 1'de bağımsız olarak teyit edildi). NOT: canlı leaderboard'daki
(leaderboard.json "GNN" girdisi) 0.6801 rakamı KULLANILMADI — indirilen tahmin CSV'sinin tek bir
koşunun (seed/config bilgisi yok) çıktısı olduğu doğrulandı, makale rakamı asıl otoriter referans.

Not: `torch_geometric.loader.NeighborLoader` yerine `temporal_sampler.TemporalHeteroLoader`
kullanılıyor — ROCm Windows torch derlemesi, resmi loader'ın gerektirdiği `pyg-lib`/
`torch-sparse` uzantılarını yükleyemiyor (bkz. temporal_sampler.py docstring'i). Model ve
eğitim/değerlendirme mantığı değişmedi.
"""

import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import BCEWithLogitsLoss
from torch_frame.config.text_embedder import TextEmbedderConfig
from torch_geometric.seed import seed_everything
from tqdm import tqdm

from relbench import load_dataset
from relbench.base import Dataset, EntityTask, TaskType
from relbench.modeling.graph import get_node_train_table_input, make_pkey_fkey_graph
from relbench.modeling.utils import get_stype_proposal
from relbench.submit import write_prediction_table

from device import get_device
from model import Model
from temporal_sampler import TemporalHeteroLoader
from text_embedder import GloveTextEmbedding

# Faz 6 (2026-09-02): RDL_DATASET/RDL_TASK ortam değişkenleriyle parametrize edildi
# -- çoklu-veri-seti genişlemesi için (bkz. plan.md Faz 6). Değişken set edilmezse
# rel-f1/driver-top3'e (Faz 1-3.5'in orijinal görevi) düşer, geriye dönük uyumluluk
# korunur.
DATASET = os.environ.get("RDL_DATASET", "rel-f1")
TASK = os.environ.get("RDL_TASK", "driver-top3")
SEEDS = [1, 2, 3, 4, 5]

LR = 0.005
EPOCHS = 10
BATCH_SIZE = 512
CHANNELS = 128
AGGR = "sum"
NUM_LAYERS = 2
NUM_NEIGHBORS = 128
TEMPORAL_STRATEGY = "uniform"
MAX_STEPS_PER_EPOCH = 2000

# rel-f1/driver-top3'e özgü -- yalnızca o görev için anlamlı, diğer veri
# setlerinde raporlanmaz (bkz. main()).
PUBLISHED_AUROC = 0.7554
PUBLISHED_SOURCE = (
    "RelBench makalesi (Robinson et al. 2024, arXiv:2407.20060), RDL/GNN, "
    "rel-f1/driver-top3, çoklu-seed ortalaması = 0.7554±0.0063. "
    "Bağımsız teyit: Wydmuch et al. 2024 (arXiv:2411.11829) Tablo 1."
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / ".cache" / "relbench_examples" / DATASET / "materialized"
PRED_DIR = REPO_ROOT / "results" / "_preds"
RESULTS_PATH = REPO_ROOT / "results" / "baseline.json"

device = get_device()

dataset: Dataset = load_dataset(DATASET)
task: EntityTask = dataset.load_task(TASK)
assert task.task_type == TaskType.BINARY_CLASSIFICATION, (
    f"{DATASET}/{TASK} BINARY_CLASSIFICATION değil ({task.task_type}) -- "
    "pipeline yalnızca ikili sınıflandırma görevlerini destekliyor (AUROC metriği,"
    " D7'nin korelasyon tanımı)."
)
db = dataset.get_db()

col_to_stype_dict = get_stype_proposal(db)

data, col_stats_dict = make_pkey_fkey_graph(
    db,
    col_to_stype_dict=col_to_stype_dict,
    text_embedder_cfg=TextEmbedderConfig(
        text_embedder=GloveTextEmbedding(device="cpu"), batch_size=256
    ),
    cache_dir=str(CACHE_DIR),
    remove_columns=task.hidden_columns(),
)

loss_fn = BCEWithLogitsLoss()
tune_metric = "roc_auc"


def make_loaders():
    loader_dict = {}
    entity_table = None
    for split in ["train", "val", "test"]:
        table = task.get_table(split)
        table_input = get_node_train_table_input(table=table, task=task)
        entity_table = table_input.nodes[0]
        loader_dict[split] = TemporalHeteroLoader(
            data,
            num_neighbors=[int(NUM_NEIGHBORS / 2**i) for i in range(NUM_LAYERS)],
            time_attr="time",
            input_nodes=table_input.nodes,
            input_time=table_input.time,
            transform=table_input.transform,
            batch_size=BATCH_SIZE,
            temporal_strategy=TEMPORAL_STRATEGY,
            shuffle=(split == "train"),
            num_workers=0,
        )
    return loader_dict, entity_table


def train_one_epoch(model, optimizer, loader_dict, entity_table) -> float:
    model.train()
    loss_accum = count_accum = 0
    total_steps = min(len(loader_dict["train"]), MAX_STEPS_PER_EPOCH)
    steps = 0
    for batch in tqdm(loader_dict["train"], total=total_steps, leave=False):
        batch = batch.to(device)
        optimizer.zero_grad()
        pred = model(batch, task.entity_table)
        pred = pred.view(-1) if pred.size(1) == 1 else pred
        loss = loss_fn(pred.float(), batch[entity_table].y.float())
        loss.backward()
        optimizer.step()
        loss_accum += loss.detach().item() * pred.size(0)
        count_accum += pred.size(0)
        steps += 1
        if steps >= MAX_STEPS_PER_EPOCH:
            break
    return loss_accum / count_accum


@torch.no_grad()
def predict(model, loader) -> np.ndarray:
    model.eval()
    preds = []
    for batch in tqdm(loader, leave=False):
        batch = batch.to(device)
        pred = model(batch, task.entity_table)
        pred = pred.view(-1) if pred.size(1) == 1 else pred
        preds.append(torch.sigmoid(pred).detach().cpu())
    return torch.cat(preds, dim=0).numpy()


def run_seed(seed: int) -> dict:
    seed_everything(seed)
    loader_dict, entity_table = make_loaders()
    model = Model(
        data=data,
        col_stats_dict=col_stats_dict,
        num_layers=NUM_LAYERS,
        channels=CHANNELS,
        out_channels=1,
        aggr=AGGR,
        norm="batch_norm",
        gnn="sage",
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    val_table = task.get_table("val")
    best_val_auroc = -math.inf
    best_state = None

    t0 = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, optimizer, loader_dict, entity_table)
        val_pred = predict(model, loader_dict["val"])
        val_metrics = task.evaluate(val_pred, val_table)
        print(
            f"[seed {seed}] epoch {epoch:02d} "
            f"loss={train_loss:.4f} val_auroc={val_metrics['roc_auc']:.4f}"
        )
        if val_metrics[tune_metric] >= best_val_auroc:
            best_val_auroc = val_metrics[tune_metric]
            best_state = copy.deepcopy(model.state_dict())
    train_seconds = time.perf_counter() - t0

    model.load_state_dict(best_state)
    test_pred = predict(model, loader_dict["test"])
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    pred_path = PRED_DIR / f"{DATASET}__{TASK}__seed{seed}.csv"
    write_prediction_table(task, test_pred, str(pred_path))
    # `relbench.submit.evaluate_task` her cagrida barindirilan (HF Hub) test
    # setini agdan yeniden dogruluyor -- Faz 3.5'te (2026-09-01) tekrar tekrar
    # (ayni noktada, 5. seed'de) askida kaldigi tespit edildi, HF_HUB_OFFLINE=1
    # bile engellemedi. Yerine `val_metrics` icin zaten kullanilan ayni yerel
    # yontem: `task.evaluate(pred, target_table)` -- ayni `db`'den, ag
    # gerektirmez. mask_input_cols=False ile test tablosunun gercek etiketleri
    # aliniyor (yalnizca burada, sizinti riski yok -- ayni sekilde
    # evaluate_task de bunu yapardi, sadece Hub'dan barindirilan bir kopya
    # uzerinden).
    test_table = task.get_table("test", mask_input_cols=False)
    test_metrics = task.evaluate(test_pred, test_table)

    print(f"[seed {seed}] best_val_auroc={best_val_auroc:.4f} test_auroc={test_metrics['roc_auc']:.4f} "
          f"({train_seconds:.1f}s)")

    return {
        "seed": seed,
        "best_val_auroc": best_val_auroc,
        "test_auroc": test_metrics["roc_auc"],
        "train_seconds": train_seconds,
    }


def main():
    results = [run_seed(seed) for seed in SEEDS]

    test_aurocs = np.array([r["test_auroc"] for r in results])
    mean_auroc = float(test_aurocs.mean())
    summary = {
        "dataset": DATASET,
        "task": TASK,
        "device": str(device),
        "seeds": SEEDS,
        "epochs": EPOCHS,
        "hyperparams": {
            "lr": LR,
            "batch_size": BATCH_SIZE,
            "channels": CHANNELS,
            "aggr": AGGR,
            "num_layers": NUM_LAYERS,
            "num_neighbors": NUM_NEIGHBORS,
            "gnn": "sage",
        },
        "runs": results,
        "test_auroc_mean": mean_auroc,
        "test_auroc_std": float(test_aurocs.std()),
        "published_gnn_auroc": PUBLISHED_AUROC,
        "published_source": PUBLISHED_SOURCE,
        "deviation_from_published": mean_auroc - PUBLISHED_AUROC,
        "mean_train_seconds_per_seed": float(np.mean([r["train_seconds"] for r in results])),
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
