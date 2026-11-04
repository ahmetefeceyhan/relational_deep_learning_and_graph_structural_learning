"""Eksik değer işleme: medyan/mod doldurma + eksiklik göstergesi, graf kurulumu için tek giriş.

Neden: RelBench varsayılanı NaN'lı sayısal sütunları ilk adımda sessizce öldürüyor
(`docs/bug_nan_gradient.md`). Yöntem kararı ve gerekçeler: `docs/missing_values.md`.

Kurallar:
- Doldurma değerleri ve TÜM sayısal sütunların istatistikleri yalnızca train dönemindeki satırlardan
  (`time_col < train_cutoff`) hesaplanır. `time_col`'u olmayan statik tablolarda bütün satırlar kullanılır.
- Sayısal sütunun mean/std'si DOLDURMADAN ÖNCEKİ gözlenmiş değerlerden gelir; doldurulmuş sütundan
  hesaplansa std büzülür ve dolu değerlerin z-skorları şişer.
- Train döneminde sabit olan sayısal sütun çıkarılır (varsa göstergesi kalır): std=0 iken
  `LinearEncoder`'ın `std + 1e-6` bölmesi val/test'te 1e6 mertebesinde girdi üretir.
- Gösterge encoder'a düz 0/1 girer (mean=0, std=1). z-skorlansa seyrek göstergeler aşırı büyür
  (rel-f1 `number__isna`: 6/18469 satır → z≈55).
- Gösterge yalnızca train döneminde eksiklik varsa eklenir; train'de sabit 0 olan bir göstergenin
  ağırlığı öğrenilemez ve val/test'te gürültü üretir.
- Train döneminde hiç gözlenen değeri olmayan sütun özellik kümesinden çıkarılır.
- Girdi `db` değiştirilmez: `shortcut_injection` ham NaN'lı değerleri okumaya devam eder.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch_frame
from torch_frame.data.stats import StatType, compute_col_stats

from relbench.modeling.graph import make_pkey_fkey_graph
from relbench.modeling.utils import get_stype_proposal

STRATEGY_RELBENCH_DEFAULT = "relbench_default"  # hatalı davranış; yalnızca RelBench köprü koşuları için
STRATEGY_MEDIAN_MODE_MASK = "median_mode_mask"
STRATEGIES = (STRATEGY_RELBENCH_DEFAULT, STRATEGY_MEDIAN_MODE_MASK)

INDICATOR_SUFFIX = "__isna"
# Doldurma mantığı değişirse artırılır: eski materialize cache'leri bu sayede kullanılmaz.
PLAN_VERSION = 2
STYPE_SAMPLE_SEED = 0


def stable_stype_proposal(db):
    """`get_stype_proposal`'ı seed'den bağımsız çalıştırır; global NumPy RNG durumunu korur.

    RelBench her tablodan 1000 satırı global RNG ile örneklediği için sütun tipleri seed'e göre
    değişiyor (rel-f1 `constructor_standings.position`: seed 1'de categorical, seed 2'de numerical).
    Bu, seed'ler arasında gizli bir fark yaratırdı.
    """
    state = np.random.get_state()
    np.random.seed(STYPE_SAMPLE_SEED)
    try:
        return get_stype_proposal(db)
    finally:
        np.random.set_state(state)


def indicator_name(col: str) -> str:
    return f"{col}{INDICATOR_SUFFIX}"


@dataclass
class MissingPlan:
    train_cutoff: str
    fills: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    indicators: Dict[str, List[str]] = field(default_factory=dict)
    dropped: Dict[str, List[str]] = field(default_factory=dict)
    post_cutoff_only: Dict[str, List[str]] = field(default_factory=dict)
    uncovered: Dict[str, List[str]] = field(default_factory=dict)  # bu yöntemin kapsamadığı stype'lar
    numerical_stats: Dict[str, Dict[str, Dict]] = field(default_factory=dict)
    stypes: Dict[str, Dict[str, str]] = field(default_factory=dict)  # cache tensörleri tipe bağlı

    def fingerprint(self) -> str:
        blob = json.dumps(
            {
                "version": PLAN_VERSION,
                "train_cutoff": self.train_cutoff,
                "fills": self.fills,
                "indicators": self.indicators,
                "dropped": self.dropped,
                "stypes": self.stypes,
            },
            sort_keys=True,
            default=str,
        ).encode()
        return hashlib.sha256(blob).hexdigest()[:12]

    def summary(self) -> Dict[str, Any]:
        """Koşu günlüğüne yazılacak özet."""
        return {
            "fingerprint": self.fingerprint(),
            "train_cutoff": self.train_cutoff,
            "fills": self.fills,
            "indicators": self.indicators,
            "dropped": self.dropped,
            "post_cutoff_only": self.post_cutoff_only,
            "uncovered": self.uncovered,
        }


def _numeric_values(ser: pd.Series) -> pd.Series:
    """±inf eksik sayılır; torch_frame istatistikleri de inf'i eksik sayar."""
    values = ser.to_numpy(dtype="float64", na_value=np.nan)
    values = np.where(np.isfinite(values), values, np.nan)
    return pd.Series(values, index=ser.index)


def _mode(observed: pd.Series) -> Any:
    """En sık değer; eşitlikte metin sırasına göre ilki (çalıştırmalar arasında deterministik)."""
    counts = observed.value_counts()
    tied = counts[counts == counts.max()].index
    return min(tied, key=str)


def _json_safe(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def build_plan(db, col_to_stype_dict, train_cutoff) -> MissingPlan:
    plan = MissingPlan(train_cutoff=str(train_cutoff))
    plan.stypes = {
        table: {col: str(col_stype) for col, col_stype in stypes.items()}
        for table, stypes in col_to_stype_dict.items()
    }
    for table_name, table in db.table_dict.items():
        df = table.df
        keys = set(table.fkey_col_to_pkey_table) | {table.pkey_col}
        train_mask = df[table.time_col] < train_cutoff if table.time_col else pd.Series(True, index=df.index)
        for col, col_stype in col_to_stype_dict[table_name].items():
            if col in keys:
                continue
            is_num = col_stype == torch_frame.numerical
            is_cat = col_stype == torch_frame.categorical
            ser = _numeric_values(df[col]) if is_num else df[col]
            has_missing = ser.isna().any()
            if not (is_num or is_cat):
                if has_missing:
                    plan.uncovered.setdefault(table_name, []).append(col)
                continue
            if is_cat and not has_missing:
                continue
            observed = ser[train_mask].dropna()
            if observed.empty:
                plan.dropped.setdefault(table_name, []).append(col)
                continue
            stats = plan.numerical_stats.setdefault(table_name, {})
            if is_num and observed.nunique() == 1:
                plan.dropped.setdefault(table_name, []).append(col)
            elif is_num:
                stats[col] = compute_col_stats(observed, torch_frame.numerical)
            if not has_missing:
                continue
            fill = float(observed.median()) if is_num else _json_safe(_mode(observed))
            plan.fills.setdefault(table_name, {})[col] = fill
            train_isna = ser[train_mask].isna()
            if train_isna.any():
                plan.indicators.setdefault(table_name, []).append(col)
            else:
                plan.post_cutoff_only.setdefault(table_name, []).append(col)
            if train_isna.any():
                stats[indicator_name(col)] = {
                    **compute_col_stats(train_isna.astype("float32"), torch_frame.numerical),
                    StatType.MEAN: 0.0,
                    StatType.STD: 1.0,
                }
    return plan


def apply_plan(db, col_to_stype_dict, plan: MissingPlan):
    """Planı uygular; yeni (db, col_to_stype_dict) döner, girdilere dokunmaz."""
    new_db = copy.copy(db)
    new_db.table_dict = dict(db.table_dict)
    new_stypes = {name: dict(stypes) for name, stypes in col_to_stype_dict.items()}
    for table_name, fills in plan.fills.items():
        table = copy.copy(db.table_dict[table_name])
        df = table.df.copy(deep=False)
        stypes = new_stypes[table_name]
        for col, fill in fills.items():
            is_num = stypes[col] == torch_frame.numerical
            ser = _numeric_values(df[col]) if is_num else df[col]
            isna = ser.isna()
            df[col] = ser.fillna(fill) if is_num else ser.where(~isna, fill)
            if col in plan.indicators.get(table_name, []):
                name = indicator_name(col)
                if name in df.columns:
                    raise ValueError(f"{table_name}.{name} zaten var; gösterge adı çakışıyor.")
                df[name] = isna.astype("float32")
                stypes[name] = torch_frame.numerical
        table.df = df
        new_db.table_dict[table_name] = table
    for table_name, cols in plan.dropped.items():
        for col in cols:
            del new_stypes[table_name][col]
    return new_db, new_stypes


def _assert_no_missing_numericals(data) -> None:
    for node_type in data.node_types:
        tf = data[node_type].tf
        if torch_frame.numerical not in tf.feat_dict:
            continue
        feat = tf.feat_dict[torch_frame.numerical]
        bad = ~torch.isfinite(feat).all(dim=0)
        if bad.any():
            names = [n for n, b in zip(tf.col_names_dict[torch_frame.numerical], bad.tolist()) if b]
            raise ValueError(
                f"{node_type} tablosunda doldurmadan sonra sonlu olmayan sayısal sütun: {names}. "
                "Materialize cache'i eski olabilir."
            )


def make_graph(
    db,
    *,
    col_to_stype_dict,
    text_embedder_cfg,
    cache_root,
    remove_columns: Iterable[Tuple[str, str]],
    train_cutoff,
    strategy: str,
) -> Tuple[Any, Dict, Optional[MissingPlan]]:
    """`make_pkey_fkey_graph` sarmalayıcısı: (data, col_stats_dict, plan) döner.

    `cache_root`: veri setinin cache kökü. `relbench_default` eski `materialized/` dizinini kullanır;
    diğer strateji plan parmak iziyle ayrı bir dizine yazar, çünkü `materialize` var olan dosyayı
    içeriğine bakmadan yükler ve doldurulmamış tensörleri sessizce geri getirirdi.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Bilinmeyen eksik değer stratejisi {strategy!r}; seçenekler: {STRATEGIES}")
    cache_root = Path(cache_root)
    remove_columns = [tuple(pair) for pair in remove_columns]

    if strategy == STRATEGY_RELBENCH_DEFAULT:
        data, col_stats_dict = make_pkey_fkey_graph(
            db,
            col_to_stype_dict=col_to_stype_dict,
            text_embedder_cfg=text_embedder_cfg,
            cache_dir=str(cache_root / "materialized"),
            remove_columns=remove_columns,
        )
        return data, col_stats_dict, None

    plan = build_plan(db, col_to_stype_dict, train_cutoff)
    filled_db, filled_stypes = apply_plan(db, col_to_stype_dict, plan)
    hidden_indicators = [
        (table, indicator_name(col))
        for table, col in remove_columns
        if col in plan.indicators.get(table, [])
    ]
    data, col_stats_dict = make_pkey_fkey_graph(
        filled_db,
        col_to_stype_dict=filled_stypes,
        text_embedder_cfg=text_embedder_cfg,
        cache_dir=str(cache_root / f"materialized_{strategy}_{plan.fingerprint()}"),
        remove_columns=remove_columns + hidden_indicators,
    )
    for table_name, stats in plan.numerical_stats.items():
        for col, col_stats in stats.items():
            if col in col_stats_dict[table_name]:  # görevin gizlediği sütunlar burada yoktur
                col_stats_dict[table_name][col] = col_stats
    _assert_no_missing_numericals(data)
    return data, col_stats_dict, plan
