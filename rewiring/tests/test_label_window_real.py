"""rel-f1 görev etiketlerinin zaman penceresi: etiket yalnızca (t, t+δ] olaylarından mı geliyor?

Sampler `time <= seed_time` olan satırları görür (`test_leakage_real.py`, `test_sampler_last.py`).
`temporal_strategy="last"` tam da t anındaki olayları öne çıkardığı için, etiketin t anındaki olayları
İÇERMEDİĞİ (pencerenin solda açık olduğu) ayrıca doğrulanmalı. Bu RelBench sürümünde görev tanımı
kod olarak değil HF tablosu olarak geliyor; bu yüzden etiketi ham tablolardan yeniden üretip
karşılaştırıyoruz. Test split'i kullanılmaz (pilot protokolü §3).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from relbench import load_dataset

CACHE_ROOT = Path(__file__).resolve().parents[2] / ".cache" / "relbench_examples" / "rel-f1"

pytestmark = pytest.mark.skipif(not CACHE_ROOT.exists(), reason="rel-f1 cache'i yok")

# görev -> (olay tablosu, pencere içindeki olaylardan etiketi üreten fonksiyon)
LABELS = {
    "driver-top3": ("qualifying", lambda g: int((g["position"] <= 3).any())),
    "driver-dnf": ("results", lambda g: int((g["statusId"] != 1).any())),
    "driver-position": ("results", lambda g: float(g["positionOrder"].mean())),
}


@pytest.fixture(scope="module")
def dataset_db():
    dataset = load_dataset("rel-f1")
    return dataset, dataset.get_db()


def _recompute(task_name, task, table: pd.DataFrame, events: pd.DataFrame, left_closed: bool) -> pd.Series:
    _, fn = LABELS[task_name]
    seeds = table[[task.time_col, task.entity_col]].rename(columns={task.time_col: "_t"})
    m = seeds.reset_index().merge(events, on=task.entity_col)
    after = m["date"] >= m["_t"] if left_closed else m["date"] > m["_t"]
    w = m[after & (m["date"] <= m["_t"] + task.timedelta)]
    return w.groupby("index").apply(fn).reindex(table.index)


def _match(a: pd.Series, b: pd.Series) -> float:
    return float(np.isclose(a.astype(float), b.astype(float), equal_nan=True).mean())


@pytest.mark.parametrize("task_name", list(LABELS))
@pytest.mark.parametrize("split", ["train", "val"])
def test_label_uses_only_events_strictly_after_seed_time(dataset_db, task_name, split):
    dataset, db = dataset_db
    task = dataset.load_task(task_name)
    table = task.get_table(split, mask_input_cols=False).df
    events = db.table_dict[LABELS[task_name][0]].df
    got = _recompute(task_name, task, table, events, left_closed=False)
    assert _match(got, table[task.target_col]) == 1.0, f"{task_name}/{split}: (t, t+δ] etiketi üretmiyor"


@pytest.mark.parametrize("task_name", list(LABELS))
def test_boundary_events_exist_and_are_excluded(dataset_db, task_name):
    """Test boş geçmesin: train'de seed zamanına eşit olay var ve [t, t+δ] etiketi BOZUYOR.

    Yani t anındaki olaylar etiketin parçası değil; sampler'ın onları görmesi sızıntı değildir.
    """
    dataset, db = dataset_db
    task = dataset.load_task(task_name)
    table = task.get_table("train", mask_input_cols=False).df
    events = db.table_dict[LABELS[task_name][0]].df
    at_seed = table[[task.time_col, task.entity_col]].merge(
        events[["date", task.entity_col]], left_on=[task.time_col, task.entity_col],
        right_on=["date", task.entity_col])
    assert len(at_seed) > 0
    closed = _recompute(task_name, task, table, events, left_closed=True)
    assert _match(closed, table[task.target_col]) < 1.0
