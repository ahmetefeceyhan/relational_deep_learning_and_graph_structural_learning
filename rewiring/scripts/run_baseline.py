"""Task 1.1 — RelBench resmi GNN baseline'ı (shortcut YOK).

snap-stanford/relbench'in resmi örneği (examples/gnn_entity.py) minimal uyarlamayla
çalıştırılır. Her seed ayrı bir OS sürecinde koşar (`--seed` ile kendini çağırır); seed başı
sonuç `<results_path gövdesi>/seed<N>.json`, özet `results_path`. Kesilen koşu aynı komutla
kaldığı yerden devam eder (biten seed'ler atlanır).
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
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import BCEWithLogitsLoss, L1Loss
from torch_frame.config.text_embedder import TextEmbedderConfig
from torch_geometric.seed import seed_everything
from tqdm import tqdm

from relbench import load_dataset
from relbench.base import Dataset, EntityTask, TaskType
from relbench.modeling.graph import get_node_train_table_input
from relbench.submit import write_prediction_table

from rewiring.backbones.model import Model
from rewiring.data.missing import make_graph, stable_stype_proposal
from rewiring.data.temporal_sampler import TemporalHeteroLoader
from rewiring.data.text_embedder import GloveTextEmbedding
from rewiring.training.device import get_device

def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


_ap = argparse.ArgumentParser()
_ap.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "configs" / "baseline.yaml"))
_ap.add_argument("--seed", type=int, default=None,
                 help="Yalnızca bu seed'i koş (iç kullanım). Verilmezse her seed ayrı süreçte koşulur.")
ARGS = _ap.parse_args()
CONFIG_PATH = Path(ARGS.config).resolve()
CFG = load_config(CONFIG_PATH)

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

# Yayınlanmış referanslar (yalnızca doğrulanmış olanlar; diğer görevlerde raporlanmaz).
PUBLISHED = {
    ("rel-f1", "driver-top3"): {
        "metric": "roc_auc",
        "value": 0.7554,
        "source": "RelBench makalesi (Robinson et al. 2024, arXiv:2407.20060), RDL/GNN, "
        "rel-f1/driver-top3, çoklu-seed ortalaması = 0.7554±0.0063. "
        "Bağımsız teyit: Wydmuch et al. 2024 (arXiv:2411.11829) Tablo 1.",
    },
}

REPO_ROOT = Path(__file__).resolve().parent.parent  # rewiring/
_cache_suffix = f"_txt{TEXT_DIM}" if TEXT_DIM else ""
CACHE_ROOT = (REPO_ROOT / CFG["data"]["cache_dir"]).resolve() / f"{DATASET}{_cache_suffix}"
MISSING_STRATEGY = CFG["data"]["missing"]["strategy"]
PRED_DIR = REPO_ROOT / CFG["output"]["pred_dir"]
RESULTS_PATH = REPO_ROOT / CFG["output"]["results_path"]
# Seed başı sonuçlar: results/v0/rel-f1/driver-top3.json -> results/v0/rel-f1/driver-top3/seed<N>.json
SEED_DIR = RESULTS_PATH.with_suffix("")


def git_state() -> dict:
    import subprocess

    def _git(*args):
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()

    # İzlenmeyen dosyalar sayılmaz: koşu sırasında oluşan results/ klasörü kodu "kirli" göstermesin
    # (pilotta bütün koşular bu yüzden dirty=true görünmüştü).
    return {"commit": _git("rev-parse", "HEAD"),
            "dirty": bool(_git("status", "--porcelain", "--untracked-files=no"))}


def seed_path(seed: int) -> Path:
    return SEED_DIR / f"seed{seed}.json"


def write_json_atomic(path: Path, obj) -> None:
    """Önce geçici dosyaya yazar, sonra yerine koyar: dosya varsa tamdır (devam etme buna dayanır)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def orchestrate() -> int:
    """Her seed'i ayrı bir OS sürecinde koşar (legacy dersi: bellek birikimi; çökme izolasyonu).

    Seed JSON'u zaten varsa o seed atlanır: kesilen bir koşu aynı komutla kaldığı yerden sürer.
    Python istisnası veya çökme yeniden denenmez; eksik seed varsa özet yazılmaz, çıkış kodu 1.
    """
    import subprocess
    import sys

    failed = []
    for seed in SEEDS:
        out = seed_path(seed)
        if out.exists():
            print(f"[orkestra] seed {seed}: zaten bitmiş, atlanıyor ({out.relative_to(REPO_ROOT)})", flush=True)
            continue
        print(f"[orkestra] seed {seed}: ayrı süreçte başlıyor", flush=True)
        t0 = time.perf_counter()
        rc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--config", str(CONFIG_PATH), "--seed", str(seed)]
        ).returncode
        ok = rc == 0 and out.exists()
        print(f"[orkestra] seed {seed}: çıkış kodu {rc}, {'tamam' if ok else 'BAŞARISIZ'} "
              f"({time.perf_counter() - t0:.0f} sn)", flush=True)
        if not ok:
            failed.append(seed)
    if failed:
        print(f"[orkestra] eksik seed'ler: {failed} -- özet yazılmadı. Aynı komutla devam edilebilir.", flush=True)
        return 1
    aggregate()
    return 0


def aggregate() -> None:
    runs = []
    for seed in SEEDS:
        with open(seed_path(seed), encoding="utf-8") as f:
            runs.append(json.load(f))
    metas = [r.pop("meta") for r in runs]
    for m in metas:
        if m["config"] != CFG:
            raise RuntimeError("seed JSON'larından biri farklı bir config ile üretilmiş -- karıştırılamaz")
    commits = sorted({m["git"]["commit"] for m in metas})
    meta = metas[0]
    tests = np.array([r["test"] for r in runs])
    summary = {
        "dataset": DATASET,
        "task": TASK,
        "task_type": meta["task_type"],
        "tune_metric": meta["tune_metric"],
        "higher_is_better": meta["higher_is_better"],
        "clamp": meta["clamp"],
        "device": meta["device"],
        "git": {
            "commit": commits[0] if len(commits) == 1 else commits,
            "dirty": any(m["git"]["dirty"] for m in metas),
            "consistent": len(commits) == 1,
        },
        "seed_isolation": "ayrı OS süreci",
        "config": CFG,
        "seeds": SEEDS,
        "epochs": EPOCHS,
        "hyperparams": {
            "lr": LR,
            "batch_size": BATCH_SIZE,
            "channels": CHANNELS,
            "aggr": AGGR,
            "num_layers": NUM_LAYERS,
            "num_neighbors": NUM_NEIGHBORS,
            "temporal_strategy": TEMPORAL_STRATEGY,
            "gnn": GNN,
        },
        "runs": runs,
        "test_mean": float(tests.mean()),
        "test_std_ddof1": float(tests.std(ddof=1)) if len(tests) > 1 else None,
        "mean_train_seconds_per_seed": float(np.mean([r["train_seconds"] for r in runs])),
    }
    published = PUBLISHED.get((DATASET, TASK))
    if published is not None:
        summary["published"] = published
        summary["deviation_from_published"] = summary["test_mean"] - published["value"]
    write_json_atomic(RESULTS_PATH, summary)
    print(json.dumps({k: summary[k] for k in ("dataset", "task", "tune_metric", "test_mean", "test_std_ddof1")},
                     indent=2), flush=True)


if ARGS.seed is None:
    raise SystemExit(orchestrate())
if ARGS.seed not in SEEDS:
    raise SystemExit(f"--seed {ARGS.seed} config'teki seed'ler arasında değil: {SEEDS}")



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
assert task.task_type in (TaskType.BINARY_CLASSIFICATION, TaskType.REGRESSION), (
    f"{DATASET}/{TASK} desteklenmeyen görev tipi ({task.task_type}) -- "
    "yalnızca BINARY_CLASSIFICATION ve REGRESSION."
)
db = dataset.get_db()
check_ram_or_raise("get_db() sonrasi")

if MAX_TEXT_LEN:
    trim_large_text_columns(db, int(MAX_TEXT_LEN))
check_ram_or_raise("trim_large_text_columns sonrasi")

col_to_stype_dict = stable_stype_proposal(db)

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

# Görev tipine göre kayıp/metrik/çıktı dönüşümü -- pilot_worker.py ve RelBench gnn_entity.py ile aynı:
# sınıflandırma: BCE, roc_auc (yüksek iyi), sigmoid; regresyon: L1, nmae (düşük iyi), tahminler
# train hedefinin %2–%98 yüzdelik aralığına kırpılır.
if task.task_type == TaskType.BINARY_CLASSIFICATION:
    loss_fn = BCEWithLogitsLoss()
    tune_metric, higher_is_better = "roc_auc", True
    CLAMP = None
else:
    loss_fn = L1Loss()
    tune_metric, higher_is_better = "nmae", False
    _y_train = task.get_table("train").df[task.target_col].to_numpy()
    CLAMP = tuple(float(v) for v in np.percentile(_y_train, [2, 98]))


def is_better(score: float, best) -> bool:
    """Eşitlikte ilk görülen epoch kalır (pilot_worker.py ile aynı)."""
    if best is None:
        return True
    return score > best if higher_is_better else score < best


def to_device(batch):
    """MPS float64 desteklemez (yalnızca geliştirme makinesi); ROCm/CUDA'da dokunulmaz.
    pilot_worker.py::to_device ile aynı."""
    if device.type == "mps":
        batch = batch.apply(lambda x: x.float() if x.dtype == torch.float64 else x)
    return batch.to(device)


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
        batch = to_device(batch)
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
        batch = to_device(batch)
        pred = model(batch, task.entity_table)
        pred = pred.view(-1) if pred.size(1) == 1 else pred
        pred = torch.sigmoid(pred) if CLAMP is None else torch.clamp(pred, *CLAMP)
        preds.append(pred.detach().cpu())
    return torch.cat(preds, dim=0).numpy()


def _floats(metrics: dict) -> dict:
    return {k: float(v) for k, v in metrics.items()}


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
    best_val, best_epoch, best_state = None, None, None
    val_curve = []

    t0 = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, optimizer, loader_dict, entity_table)
        val_pred = predict(model, loader_dict["val"])
        val_metrics = task.evaluate(val_pred, val_table)
        score = float(val_metrics[tune_metric])
        val_curve.append(score)
        print(f"[seed {seed}] epoch {epoch:02d} loss={train_loss:.4f} val_{tune_metric}={score:.4f}")
        if is_better(score, best_val):
            best_val, best_epoch = score, epoch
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
    test_metrics = _floats(task.evaluate(test_pred, test_table))

    print(f"[seed {seed}] best_val_{tune_metric}={best_val:.4f} (epoch {best_epoch}) "
          f"test_{tune_metric}={test_metrics[tune_metric]:.4f} ({train_seconds:.1f}s)")

    return {
        "seed": seed,
        "best_val": best_val,
        "best_epoch": best_epoch,
        "val_curve": val_curve,
        "test": test_metrics[tune_metric],
        "test_metrics": test_metrics,
        "train_seconds": train_seconds,
    }


def main():
    seed = ARGS.seed
    run = run_seed(seed)
    run["meta"] = {
        "task_type": str(task.task_type),
        "tune_metric": tune_metric,
        "higher_is_better": higher_is_better,
        "clamp": CLAMP,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "git": git_state(),
        "config": CFG,
    }
    write_json_atomic(seed_path(seed), run)


if __name__ == "__main__":
    main()
