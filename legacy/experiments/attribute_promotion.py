"""Görev 1 (`tasks/reification_plan.md`) — attribute promotion (reification)
mekanizması: auGraph (arXiv 2506.02243) §3.1'in RelBench `HeteroData` uyarlaması.

Kolon `A`, tablo `T_i` için:
  - `T_A := π_A(T_i)` — kolonun tekil değerleri
  - Her tekil değer bir düğüm; yeni node type `attr_{tablo}_{kolon}`
  - Her satır kendi değer düğümüne ÇİFT YÖNLÜ bağlanır:
        ('attr_{tablo}_{kolon}', 'value_of',     '{tablo}')
        ('{tablo}',              'rev_value_of', 'attr_{tablo}_{kolon}')
    İsimlendirme `make_pkey_fkey_graph`'ın `f2p_`/`rev_f2p_` kuralını izler:
    ters kenar `rev_` önekiyle işaretlenir (PyG loader'ları ve
    `graph_with_shortcuts.py` bu kurala dayanır).

**Orijinal kolon `T_i`'de KALIR.** Promotion ekler, çıkarmaz (auGraph §3.1).
`data[table].tf` hiç dokunulmaz — yani promote edilen kolon hem tablo
feature'ı olarak hem de ayrı bir düğüm tipi olarak modele girer. Bu bilinçlidir:
çalışmanın ayırt etmek istediği soru "reification YENİ bilgi mi getiriyor, yoksa
var olan bilgiyi YENİDEN DÜZENLİYOR mu?" — kolon çıkarılırsa bu iki etki
karışır ve ölçüm anlamsızlaşır.

`graph_with_shortcuts.py` MEVCUT node type'lar arasına kenar ekliyordu; burada
YENİ BİR NODE TYPE yaratılıyor. Bunun getirdiği dört ek karar:

**(Q1) `data[nt].tf` — feature'sız node type.** Reify düğümlerinin özniteliği
YOKTUR (4DBInfer ve auGraph ikisi de öğrenilebilir embedding kullanır). Ama
`model.py`'nin `HeteroEncoder`'ı `data.node_types`'ı gezip HER node type için
bir `torch_frame` ResNet kurar (`model.py` satır 44-51) — `tf`'si olmayan bir
node type'ta `AttributeError` ile patlar. Çözüm `model.py`'yi değiştirmek DEĞİL
(Karar D1), RelBench'in KENDİ konvansiyonunu kullanmaktır: `make_pkey_fkey_graph`
feature'sız tablolara sabit `__const__` kolonu verir (bkz.
`relbench/modeling/graph.py` satır 100 ve `drop_tensor_frame_columns` satır 39-46).
Burada aynısı yapılır: tek numerical `__const__` kolonu (hepsi 1.0) + eşleşen
`col_stats`. Böylece encoder kurulur, çıktısı tüm reify düğümleri için AYNI
sabit vektördür — yani gerçek "feature yok" semantiği korunur. Düğüm kimliği
öğrenilebilir embedding'den gelir: `Model(..., shallow_list=[attr_type])`
(`model.py`'nin ZATEN var olan parametresi — değişiklik gerekmez).

**(Q2) `num_nodes` açıkça set edilir.** Feature'ı olmayan (ve `num_nodes`
verilmemiş) bir node type'ta PyG sayıyı `edge_index`'ten çıkarmaya çalışır ve
İZOLE düğümleri kaçırır: bir milliyet değeri hiçbir satırda geçmiyorsa (ör.
tekil değer listesi harici bir sözlükten geliyorsa) o düğüm sessizce kaybolur ve
`Embedding(num_nodes, ...)` yanlış boyutta kurulur. `num_nodes = len(uniques)`
açıkça yazılır.

**(Q3) `time` ATANMAZ.** Görev 0 bulgusu (`reification_plan.md`): reify düğümüne
zaman damgası atamak örnekleme davranışını DEĞİŞTİRMEZ (`dst_time <= cutoff`
zaten hep doğru olurdu) ama `batch[nt].time` modele anlamsız bir feature olarak
akar (`HeteroTemporalEncoder`, `model.py` satır 52-57, "time" içeren her node
type için pozisyonel kodlama kurar). Bir değer düğümü 857 satırı temsil eder;
tek bir doğru zaman değeri yoktur.

**(Q6) Çift çağrı koruması.** `graph_with_shortcuts.py`'nin deseni: aynı node/edge
type ikinci kez eklenirse SESSİZ veri kaybı yerine açık hata. Her varyant için
taze `data` inşa edilmelidir.

NaN/None kararı (belgelenmiştir): eksik değerler AYRI BİR DÜĞÜM'e (`__NA__`)
toplanmaz ve kenarları da kurulmaz — eksik değerli satır hiçbir değer düğümüne
BAĞLANMAZ. Gerekçe: "eksik" bir kategori değildir; `__NA__` düğümü kurulursa
"milliyeti bilinmeyen sürücüler" arası mesaj geçişi yolu açılır ve bu, veri
setinin kayıt tutma artefaktını yapısal sinyal gibi gösterir (Cheng & Luo'nun
"operational artifacts that are statistically active but causally irrelevant"
uyarısı). Sonuç: `kenar sayısı = NaN olmayan satır sayısı`, `düğüm sayısı =
nunique(dropna=True)`. Bu davranış `include_na=True` ile değiştirilebilir
(keşifsel; varsayılan DEĞİL).
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

NA_VALUE = "__NA__"


def attr_node_type(table: str, column: str) -> str:
    """Reify edilmiş node type'ın adı — tek kaynak (test ve skorlama kodu bunu
    kullanır, string'i elle kurmaz)."""
    return f"attr_{table}_{column}"


def _const_tensor_frame(num_rows: int):
    """Feature'sız node type için RelBench'in `__const__` konvansiyonu.

    Döner: (TensorFrame, col_stats) — `make_pkey_fkey_graph`'ın feature'sız
    tablolar için ürettiğiyle aynı yapı (bkz. modül docstring'i, Q1)."""
    # torch_frame import'u fonksiyon içinde: `promote_attribute`'un saf graf
    # mantığı torch_frame KURULU OLMADAN da test edilebilsin diye (Görev 0'ın
    # test kurgusu `tf` yerine dummy tensor kullanıyor).
    from torch_frame import TensorFrame, stype
    from torch_frame.data.stats import compute_col_stats

    tf = TensorFrame(
        feat_dict={stype.numerical: torch.ones(num_rows, 1)},
        col_names_dict={stype.numerical: ["__const__"]},
    )
    col_stats = {
        "__const__": compute_col_stats(pd.Series(np.ones(num_rows)), stype.numerical)
    }
    return tf, col_stats


def promote_attribute(
    data: HeteroData,
    db,
    table: str,
    column: str,
    col_stats_dict: Optional[dict[str, Any]] = None,
    include_na: bool = False,
    dummy_tf: bool = False,
) -> HeteroData:
    """`db.table_dict[table]`'ın `column` kolonunu düğüme promote eder (auGraph §3.1).

    `data` YERİNDE değiştirilir ve döndürülür (`graph_with_shortcuts.add_shortcuts_to_data`
    deseni).

    Parametreler:
      `col_stats_dict`: `make_pkey_fkey_graph`'ın ikinci dönüş değeri. Verilirse
        yeni node type için `__const__` istatistikleri EKLENİR (yerinde) — `Model`
        bunu `node_to_col_stats` olarak alır, eksikse `KeyError` verir.
      `include_na`: `True` ise eksik değerler `__NA__` adlı AYRI bir düğüme
        toplanır ve kenarları kurulur. Varsayılan `False` (modül docstring'indeki
        NaN kararı). Keşifsel amaçlıdır.
      `dummy_tf`: `True` ise `tf` yerine indekslenebilir bir dummy tensor konur
        (`torch.zeros(n, 1)`) — `torch_frame` gerektirmez. YALNIZCA örnekleme
        mantığını test eden kurgular için (bkz. `tests/test_reification.py`);
        `Model` bu grafla kurulamaz.

    Döner: `data` (aynı nesne).
    """
    attr_type = attr_node_type(table, column)

    # Q6: çift çağrı koruması — sessiz veri kaybı yerine açık hata.
    if attr_type in data.node_types:
        raise ValueError(
            f"{attr_type!r} node type'ı `data`'da zaten mevcut — aynı kolon ikinci "
            f"kez promote ediliyor. Her varyant için TAZE bir `data` inşa edin "
            f"(bkz. graph_with_shortcuts.add_shortcuts_to_data'daki aynı desen)."
        )
    fwd_et = (attr_type, "value_of", table)
    rev_et = (table, "rev_value_of", attr_type)
    if fwd_et in data.edge_types or rev_et in data.edge_types:
        raise ValueError(f"{fwd_et} / {rev_et} zaten mevcut — taze `data` kullanın.")

    if table not in data.node_types:
        raise KeyError(
            f"{table!r} `data`'da bir node type değil. Mevcut: {sorted(data.node_types)}"
        )
    if table not in db.table_dict:
        raise KeyError(f"{table!r} `db.table_dict`'te yok.")

    df = db.table_dict[table].df
    if column not in df.columns:
        raise KeyError(
            f"{table}.{column} yok. Mevcut kolonlar: {sorted(map(str, df.columns))}"
        )

    n_rows = len(df)
    if data[table].num_nodes != n_rows:
        # `data` ve `db` tutarsızsa satır indeksleri kayar; sessizce yanlış
        # kenar kurmak yerine dur.
        raise ValueError(
            f"data[{table!r}].num_nodes={data[table].num_nodes} != len(db.{table})="
            f"{n_rows}. `data` ve `db` aynı veri setinden gelmiyor."
        )

    raw = df[column]
    # `astype("string")` kategori/sayı/karışık dtype'ları tek tipe indirger;
    # pd.NA eksikliği tek bir bayrakla temsil eder.
    values = raw.astype("string")
    na_mask = values.isna().to_numpy()

    if include_na:
        values = values.fillna(NA_VALUE)
        na_mask = np.zeros(n_rows, dtype=bool)

    # Tekil değerler: `sorted` ile deterministik id ataması (seed'ler arası ve
    # koşular arası kararlı — Karar D6'nın seed-eşleşmeli karşılaştırması bunu
    # gerektirir; pandas `unique()` görülme sırasına bağlıdır).
    present = values[~pd.isna(values)].unique().tolist()
    uniques = sorted(present)
    val_to_idx = {v: i for i, v in enumerate(uniques)}
    n_attr = len(uniques)
    if n_attr == 0:
        raise ValueError(
            f"{table}.{column} tümü eksik — promote edilecek tekil değer yok."
        )

    # Q2: `num_nodes` AÇIKÇA set edilir. İzole düğüm (hiçbir satırda geçmeyen
    # tekil değer) olsa bile doğru kalır; edge_index'ten çıkarım bunu kaçırırdı.
    data[attr_type].num_nodes = n_attr

    # Q1: feature'sız node type -> RelBench'in `__const__` konvansiyonu.
    if dummy_tf:
        data[attr_type].tf = torch.zeros(n_attr, 1)
    else:
        tf, attr_col_stats = _const_tensor_frame(n_attr)
        data[attr_type].tf = tf
        if col_stats_dict is not None:
            col_stats_dict[attr_type] = attr_col_stats

    # Q3: `time` BİLEREK ATANMAZ (Görev 0 bulgusu, bkz. modül docstring'i).

    keep = ~na_mask
    row_idx = torch.tensor(np.nonzero(keep)[0], dtype=torch.long)
    attr_idx = torch.tensor(
        [val_to_idx[v] for v in values.to_numpy()[keep]], dtype=torch.long
    )
    ei = torch.stack([attr_idx, row_idx])  # attr -> table
    data[fwd_et].edge_index = ei
    data[rev_et].edge_index = ei.flip(0)

    return data


def promote_attributes(
    data: HeteroData,
    db,
    columns: list[tuple[str, str]],
    col_stats_dict: Optional[dict[str, Any]] = None,
    include_na: bool = False,
    dummy_tf: bool = False,
) -> HeteroData:
    """Çok-kolonlu promotion (Görev 4 — auGraph §3.3'ün iteratif greedy'si için
    mekanizma tarafı). `columns`: `(tablo, kolon)` çiftleri listesi.

    Her kolon KENDİ node type'ını alır (auGraph §3.1: kolon başına bir dummy
    tablo — kolonlar tek bir "attribute" tipinde birleştirilmez). `data` yerinde
    değiştirilir. Aynı çift iki kez verilirse `promote_attribute`'un çift-çağrı
    koruması (Q6) devreye girer.
    """
    for table, column in columns:
        promote_attribute(
            data,
            db,
            table,
            column,
            col_stats_dict=col_stats_dict,
            include_na=include_na,
            dummy_tf=dummy_tf,
        )
    return data


def promotion_summary(data: HeteroData, table: str, column: str) -> dict:
    """Promote edilmiş grafın istatistikleri — rapor/log için (`results/*.md`
    tabloları bu sözlükten üretilir)."""
    attr_type = attr_node_type(table, column)
    fwd_et = (attr_type, "value_of", table)
    return {
        "attr_node_type": attr_type,
        "num_attr_nodes": int(data[attr_type].num_nodes),
        "num_table_rows": int(data[table].num_nodes),
        "num_value_of_edges": int(data[fwd_et].edge_index.size(1)),
        "has_time": "time" in data[attr_type],
    }
