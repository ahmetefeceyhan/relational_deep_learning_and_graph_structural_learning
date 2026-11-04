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

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import BCEWithLogitsLoss
from torch_frame.config.text_embedder import TextEmbedderConfig
from torch_geometric.seed import seed_everything
from tqdm import tqdm

from relbench import load_dataset
from relbench.base import Dataset, EntityTask, TaskType
from relbench.modeling.graph import get_node_train_table_input
from relbench.modeling.utils import get_stype_proposal
from relbench.submit import write_prediction_table

from rewiring.backbones.model import Model
from rewiring.data.missing import make_graph
from rewiring.data.temporal_sampler import TemporalHeteroLoader
from rewiring.data.text_embedder import GloveTextEmbedding
from rewiring.training.device import get_device

def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


_ap = argparse.ArgumentParser()
_ap.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "configs" / "baseline.yaml"))
CFG = load_config(Path(_ap.parse_args().config))

DATASET = CFG["dataset"]
TASK = CFG["task"]
SEEDS = CFG["seeds"]

LR = CFG["train"]["lr"]
EPOCHS = CFG["train"]["epochs"]
BATCH_SIZE = CFG["train"]["batch_size"]
MAX_STEPS_PER_EPOCH = CFG["train"]["max_steps_per_epoch"]
CHANNELS = CFG["model"]["channels"]
AGGR = CFG["model"]["aggr"]
NUM_LAYERS = CFG["model"]["num_layers"]
GNN = CFG["model"]["gnn"]
NORM = CFG["model"]["norm"]
NUM_NEIGHBORS = CFG["sampler"]["num_neighbors"]
TEMPORAL_STRATEGY = CFG["sampler"]["temporal_strategy"]
TEXT_DIM = CFG["data"]["text_dim"]
MAX_TEXT_LEN = CFG["data"]["max_text_len"]
MIN_FREE_RAM_GB = CFG["runtime"]["min_free_ram_gb"]

# rel-f1/driver-top3'e özgü -- yalnızca o görev için anlamlı, diğer veri
# setlerinde raporlanmaz (bkz. main()).
PUBLISHED_AUROC = 0.7554
PUBLISHED_SOURCE = (
    "RelBench makalesi (Robinson et al. 2024, arXiv:2407.20060), RDL/GNN, "
    "rel-f1/driver-top3, çoklu-seed ortalaması = 0.7554±0.0063. "
    "Bağımsız teyit: Wydmuch et al. 2024 (arXiv:2411.11829) Tablo 1."
)

REPO_ROOT = Path(__file__).resolve().parent.parent  # rewiring/
_cache_suffix = f"_txt{TEXT_DIM}" if TEXT_DIM else ""
CACHE_ROOT = (REPO_ROOT / CFG["data"]["cache_dir"]).resolve() / f"{DATASET}{_cache_suffix}"
MISSING_STRATEGY = CFG["data"]["missing"]["strategy"]
PRED_DIR = REPO_ROOT / CFG["output"]["pred_dir"]
RESULTS_PATH = REPO_ROOT / CFG["output"]["results_path"]


def trim_large_text_columns(db, max_len: int) -> None:
    """`db`'nin TÜM metin (object-dtype) sütunlarını `max_len` karaktere kırpar
    -- YERİNDE değiştirir. Faz 6 (2026-09-02): kullanıcının makinesi rel-stack'te
    RAM'den kilitlendi; adım-adım ölçüm `dataset.get_db()`'nin (metin gömme
    BAŞLAMADAN ÖNCE, salt ham tabloları RAM'e yüklemek) TEK BAŞINA ~4.17 GB
    tuttuğunu gösterdi -- kök neden GloVe boyutu değil, bazı tabloların çok uzun
    serbest-metin sütunları (`postHistory.Text`: 1.17M satır × ort. 814 karakter,
    `posts.Body`: 334K satır × ort. 1286 karakter). Pandas'ın object-dtype
    sütunlarında her Python string kendi başına bellek nesnesi -- uzun metinler
    doğrudan orantılı bellek tüketir.

    Kırpma (silme değil) tercih edildi -- her sütun/görev hâlâ MEVCUT, yalnızca
    ilk `max_len` karakterle sınırlı (NLP'de yaygın bir pratik, `max_seq_length`
    kesmesine benzer) -- D7'nin kosinüs/korelasyon skorlaması ve GNN'in metin
    özniteliği hâlâ anlamlı sinyal alıyor, yalnızca en uzun kuyruklar kesiliyor.

    Tablo tablo işlenir, her sütun sonrası eski (kırpılmamış) Seri açıkça
    silinip `gc.collect()` çağrılır -- transient bellek ikiye katlanmasını
    tek bir sütunla sınırlamak için (tüm tabloyu ikiye katlamak yerine).
    """
    import gc as _gc

    for name, table in db.table_dict.items():
        df = table.df
        text_cols = [c for c in df.columns if df[c].dtype == object]
        for c in text_cols:
            old = df[c]
            df[c] = old.map(lambda s: s[:max_len] if isinstance(s, str) and len(s) > max_len else s)
            del old
            _gc.collect()


def check_ram_or_raise(stage: str) -> None:
    """Faz 6 (2026-09-02, ikinci tur): kullanıcı gözlemi -- rescoped koşuda bile
    ilk 1 dakikada boş RAM 1.0-1.7 GB bandına indi (`trim_large_text_columns`
    ile ölçülen izole teşhisteki ~4.4 GB'lık `get_db()` zirvesinden daha büyük
    bir düşüş -- canlı koşuda ek yükler var: ana süreçlerin kendi ayak izi,
    `subprocess.run(capture_output=True)`'ın çocuk çıktısını arabelleğe alması
    vb.). `wait_for_ram` (run_multi_dataset.py) yalnızca YENİ bir alt süreç
    BAŞLATILMADAN ÖNCE kontrol ediyor -- zaten çalışan bir sürecin İÇİNDEKİ bir
    sıçramayı yakalayamaz. Bu fonksiyon, riskli adımlardan HEMEN SONRA (transient
    zirveyi engelleyemez ama devam etmenin güvenli olup olmadığını kontrol eder)
    çağrılır; güvenli değilse TEMİZ bir `MemoryError` fırlatır -- bu,
    `run_multi_dataset.run_seed_isolated`'ın zaten sahip olduğu başarısızlık/
    yeniden deneme sözleşmesiyle yakalanır (sessiz bir işletim sistemi donması
    yerine loglanmış, kurtarılabilir bir hata).
    """
    import psutil

    if not MIN_FREE_RAM_GB:
        return
    min_gb = float(MIN_FREE_RAM_GB)
    # Faz 6 (2026-09-03): sabit 32 GB pagefile + otomatik yönetim kapatıldıktan
    # sonra kullanıcı bilinçli olarak disk tabanlı takasa (swap) izin verilmesini
    # istedi -- salt fiziksel RAM'e bakan eski kontrol, pagefile'ı hiç
    # kullanmadan (Windows daha takasa gitmeden) süreci durduruyordu. Artık
    # fiziksel + boş swap toplamına (yani gerçekten tükenen kapasiteye) bakıyoruz.
    avail_gb = (psutil.virtual_memory().available + psutil.swap_memory().free) / 1e9
    if avail_gb < min_gb:
        raise MemoryError(
            f"[ram-guard] {stage}: boş RAM+swap {avail_gb:.2f} GB < {min_gb} GB -- "
            "güvenli devam edilemiyor, süreç kendini durduruyor (OS donmasın diye)."
        )


device = get_device()

dataset: Dataset = load_dataset(DATASET)
task: EntityTask = dataset.load_task(TASK)
assert task.task_type == TaskType.BINARY_CLASSIFICATION, (
    f"{DATASET}/{TASK} BINARY_CLASSIFICATION değil ({task.task_type}) -- "
    "pipeline yalnızca ikili sınıflandırma görevlerini destekliyor (AUROC metriği,"
    " D7'nin korelasyon tanımı)."
)
db = dataset.get_db()
check_ram_or_raise("get_db() sonrasi")

if MAX_TEXT_LEN:
    trim_large_text_columns(db, int(MAX_TEXT_LEN))
check_ram_or_raise("trim_large_text_columns sonrasi")

col_to_stype_dict = get_stype_proposal(db)

data, col_stats_dict, missing_plan = make_graph(
    db,
    col_to_stype_dict=col_to_stype_dict,
    text_embedder_cfg=TextEmbedderConfig(
        text_embedder=GloveTextEmbedding(device="cpu", out_dim=TEXT_DIM), batch_size=256
    ),
    cache_root=CACHE_ROOT,
    remove_columns=task.hidden_columns(),
    train_cutoff=dataset.val_timestamp,
    strategy=MISSING_STRATEGY,
)
check_ram_or_raise("make_pkey_fkey_graph sonrasi")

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
        if steps % 50 == 0:
            check_ram_or_raise(f"batch {steps} sonrasi")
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
    check_ram_or_raise(f"make_loaders() sonrasi (seed={seed})")
    model = Model(
        data=data,
        col_stats_dict=col_stats_dict,
        num_layers=NUM_LAYERS,
        channels=CHANNELS,
        out_channels=1,
        aggr=AGGR,
        norm=NORM,
        gnn=GNN,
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
        check_ram_or_raise(f"epoch {epoch} sonrasi (seed={seed})")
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
            "gnn": GNN,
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
