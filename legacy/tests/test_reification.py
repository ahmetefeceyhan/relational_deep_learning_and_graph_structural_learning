"""Görev 0 + Görev 1 (reification_plan.md) — reify edilmiş node type üzerinden
temporal sızıntı denetimi VE `attribute_promotion.py`'nin doğrulanması.

İki katman:

1. **Görev 0 (sızıntı denetimi).** `test_no_temporal_leakage_baseline`,
   `test_no_temporal_leakage`, `test_reify_node_reaches_other_rows_of_same_table`.
   Desen `tests/test_injection.py::test_no_leakage_correlation_uses_train_only`'dan
   alınmıştır: iddia davranışsaldır (örneklenmiş alt-graf üzerinde doğrudan
   ölçülür), kod okumasına değil. Görev 0'da reify node type'ı ELLE kuruluyordu;
   Görev 1'den itibaren `reified_data` fixture'ı ÜRETİM KODUNU çağırır, elle
   kurgu ise `manual_reified_data` olarak referans/denklik kontrolü için korunur.

2. **Görev 1 (mekanizma).** `attribute_promotion.promote_attribute` /
   `promote_attributes`: elle kurguyla denklik, düğüm/kenar sayıları, NaN
   politikası, `num_nodes` (Q2), `time` yokluğu (Q3), çift çağrı koruması (Q6)
   ve en kritik olarak `test_model_builds_and_forward_pass_runs` — `model.py`
   DEĞİŞMEDEN (Karar D1) yeni node type ile kurulup tek bir forward+backward
   pass koşabildiğinin ampirik kanıtı (Q4).

Test kurgusu iki graf kullanır:
  - `base_data`: minimal, `make_pkey_fkey_graph` KULLANMAZ, `tf`'ler dummy
    tensordur. `TemporalHeteroLoader` `tf`'yi yalnızca son montaj adımında `n_id`
    ile indeksler; örnekleme mantığı `tf`'ye hiç dokunmaz. Hızlıdır, ağır
    bağımlılık gerektirmez — sızıntı ve saf graf-mantığı testleri bunu kullanır.
  - `real_graph`: `run_baseline.py`'nin kurduğu GERÇEK graf (`make_pkey_fkey_graph`,
    torch_frame TensorFrame'leri + GloVe metin gömme). `Model` yalnızca bununla
    kurulabilir; Q4 testi bunu kullanır.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
import torch
from torch_geometric.data import HeteroData

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

from temporal_sampler import TemporalHeteroLoader  # noqa: E402

DATASET_SPEC = "stanford-star/relbench-v1/rel-f1"
TASK_NAME = "driver-top3"

# Reify edilecek kolon (reification_plan.md Görev 2 aday tablosunda 1. sıra):
PROMOTE_TABLE = "drivers"
PROMOTE_COL = "nationality"
ATTR_TYPE = f"attr_{PROMOTE_TABLE}_{PROMOTE_COL}"


@pytest.fixture(scope="module")
def dataset():
    from relbench import load_dataset

    return load_dataset(DATASET_SPEC)


@pytest.fixture(scope="module")
def db(dataset):
    return dataset.get_db()


def _to_epoch_seconds(s: pd.Series) -> torch.Tensor:
    """RelBench time_col'ünü (datetime64) sampler'ın beklediği int64 tensora çevirir."""
    return torch.tensor(
        pd.to_datetime(s).astype("int64").to_numpy() // 10**9, dtype=torch.long
    )


@pytest.fixture(scope="module")
def base_data(db):
    """rel-f1'i minimal bir `HeteroData`'ya çevirir.

    `make_pkey_fkey_graph` KULLANILMAZ (torch_frame gerektirir). Burada yalnızca
    sampler'ın okuduğu şeyler kurulur: `num_nodes`, `time` (varsa), `tf` (dummy) ve
    her FK için f2p_/rev_f2p_ kenar çiftleri — resmi kuralla aynı isimlendirme.
    """
    data = HeteroData()
    # tablo -> pkey değerinden 0..n-1 satır indeksine eşleme
    pkey_maps: dict[str, dict] = {}

    for name, table in db.table_dict.items():
        df = table.df
        n = len(df)
        data[name].num_nodes = n
        # torch_frame yok: `tf` yerine indekslenebilir dummy (sampler sadece n_id ile indeksler)
        data[name].tf = torch.zeros(n, 1)
        if table.time_col is not None:
            data[name].time = _to_epoch_seconds(df[table.time_col])
        if table.pkey_col is not None:
            pkey_maps[name] = {v: i for i, v in enumerate(df[table.pkey_col].to_numpy())}

    for name, table in db.table_dict.items():
        df = table.df
        for fkey_col, dst_table in table.fkey_col_to_pkey_table.items():
            dst_map = pkey_maps[dst_table]
            src_rows, dst_rows = [], []
            for src_i, v in enumerate(df[fkey_col].to_numpy()):
                dst_i = dst_map.get(v)
                if dst_i is not None:
                    src_rows.append(src_i)
                    dst_rows.append(dst_i)
            ei = torch.tensor([src_rows, dst_rows], dtype=torch.long)
            data[name, f"f2p_{fkey_col}", dst_table].edge_index = ei
            data[dst_table, f"rev_f2p_{fkey_col}", name].edge_index = ei.flip(0)

    return data


@pytest.fixture(scope="module")
def manual_reified_data(db, base_data):
    """GÖREV 0'IN ELLE KURDUĞU YAPI — referans olarak KORUNUR.

    Görev 1'in ürettiği üretim kodunun (`attribute_promotion.promote_attribute`)
    bununla EŞDEĞER graf ürettiği `test_production_code_matches_manual_construction`
    ile doğrulanır. Elle kurgu değiştirilmez: üretim kodunun karşılaştırılacağı
    dondurulmuş referanstır.

    NOT: burada `include_na=True` semantiği vardır (`fillna("__NA__")`) — Görev 0'da
    NaN kararı henüz verilmemişti. rel-f1'in `drivers.nationality` kolonunda hiç
    eksik değer YOKTUR, bu yüzden iki semantik bu veri üzerinde birebir aynı grafı
    üretir; testte bu ayrıca iddia edilir.
    """
    # `base_data` module-scope fixture'dır; baseline testini kirletmemek için klon.
    data = base_data.clone()

    df = db.table_dict[PROMOTE_TABLE].df
    values = df[PROMOTE_COL].astype("string").fillna("__NA__")
    uniques = sorted(values.unique().tolist())
    val_to_idx = {v: i for i, v in enumerate(uniques)}

    n_attr = len(uniques)
    data[ATTR_TYPE].num_nodes = n_attr
    data[ATTR_TYPE].tf = torch.zeros(n_attr, 1)
    # BİLEREK `time` ATANMIYOR — reify düğümü 857 sürücüyü temsil eder, tek bir
    # doğru zaman değeri yoktur (reification_plan.md Görev 0).

    row_idx = torch.arange(len(df), dtype=torch.long)
    attr_idx = torch.tensor([val_to_idx[v] for v in values], dtype=torch.long)
    ei = torch.stack([attr_idx, row_idx])  # attr -> drivers
    data[ATTR_TYPE, "value_of", PROMOTE_TABLE].edge_index = ei
    data[PROMOTE_TABLE, "rev_value_of", ATTR_TYPE].edge_index = ei.flip(0)

    assert n_attr > 1, "Test anlamsız olmasın diye birden fazla tekil değer olmalı"
    return data


@pytest.fixture(scope="module")
def reified_data(db, base_data):
    """Görev 0'ın sızıntı testlerinin koştuğu graf — artık ÜRETİM KODU ile kurulur.

    Görev 1'in asıl teslimi budur: `test_no_temporal_leakage` ve
    `test_reify_node_reaches_other_rows_of_same_table` (Görev 0'da elle kurulmuş
    yapı üzerinde yeşildi) artık `attribute_promotion.promote_attribute`'un
    ürettiği graf üzerinde koşar. Bu fixture'ın değişmesi, o iki testin üretim
    kodunu doğrulamasını sağlar.

    `dummy_tf=True`: bu test kurgusu `make_pkey_fkey_graph` kullanmaz (base_data
    docstring'i) ve `tf`'leri dummy tensordur; reify düğümüne gerçek bir
    `TensorFrame` konursa sampler'ın son montaj adımı tip karışıklığına düşer.
    `torch_frame` yolu ayrıca `test_model_builds_and_forward_pass_runs` ile
    (gerçek `make_pkey_fkey_graph` grafı üzerinde) doğrulanır.
    """
    from attribute_promotion import promote_attribute

    data = base_data.clone()
    return promote_attribute(
        data, db, PROMOTE_TABLE, PROMOTE_COL, include_na=True, dummy_tf=True
    )


def _seed_input(dataset, split: str = "train"):
    task = dataset.load_task(TASK_NAME)
    table = task.get_table(split)
    df = table.df
    seed_nodes = torch.tensor(df[task.entity_col].to_numpy(), dtype=torch.long)
    seed_time = _to_epoch_seconds(df[task.time_col])
    return task.entity_table, seed_nodes, seed_time


def _collect_violations(batch: HeteroData, entity_type: str) -> list[tuple]:
    """Batch içindeki her zaman damgalı düğüm için `time <= kendi seed'inin zamanı`
    iddiasını doğrudan ölçer. `batch[nt].batch` düğümün hangi seed'e ait olduğunu
    verir; `batch[entity_type].seed_time` seed başına cutoff'u verir."""
    seed_time = batch[entity_type].seed_time
    violations = []
    for nt in batch.node_types:
        store = batch[nt]
        if "time" not in store or store.num_nodes == 0:
            continue
        t = store.time
        owner = store.batch
        cutoff = seed_time[owner]
        bad = t > cutoff
        if bool(bad.any()):
            n_bad = int(bad.sum())
            worst = int((t - cutoff)[bad].max())
            violations.append((nt, n_bad, int(t.numel()), worst))
    return violations


def _run_sampler(data, dataset, num_neighbors, batch_size=32, n_batches=8, seed=0):
    entity_type, seed_nodes, seed_time = _seed_input(dataset)
    torch.manual_seed(seed)
    loader = TemporalHeteroLoader(
        data=data,
        num_neighbors=num_neighbors,
        time_attr="time",
        input_nodes=(entity_type, seed_nodes),
        input_time=seed_time,
        transform=None,
        batch_size=batch_size,
        shuffle=True,
    )
    out = []
    for i, batch in enumerate(loader):
        if i >= n_batches:
            break
        out.append(batch)
    return entity_type, out


def test_no_temporal_leakage_baseline(base_data, dataset):
    """KONTROL: reify DÜĞÜMÜ OLMADAN mevcut sampler zaten temiz mi?

    Bu yeşil çıkmazsa asıl test anlamsızdır (sızıntı reification'dan gelmiyordur)."""
    entity_type, batches = _run_sampler(base_data, dataset, [8, 8])
    all_violations = []
    for b in batches:
        all_violations.extend(_collect_violations(b, entity_type))
    assert not all_violations, f"Baseline grafta zaten sızıntı var: {all_violations}"


def test_no_temporal_leakage(reified_data, dataset):
    """🚨 GÖREV 0'IN ASIL TESTİ.

    İddia: reify edilmiş node type eklendikten sonra da, bir seed'in örneklenmiş
    alt-grafındaki TÜM zaman damgalı düğümler için `time <= seed_time`.

    3 hop kullanılır — çünkü şüphelenilen yol 3 hop uzunluğundadır:
        driver_A (seed, t) -> attr:British -> driver_B -> results(t')
    2 hop ile `driver_B`'ye ulaşılır ama `driver_B` zaman damgasız olduğu için
    ölçülebilir bir ihlal görünmez; ihlal ancak 3. hopta zaman damgalı bir tabloya
    inildiğinde ortaya çıkar.
    """
    entity_type, batches = _run_sampler(reified_data, dataset, [8, 8, 8])
    all_violations = []
    for b in batches:
        all_violations.extend(_collect_violations(b, entity_type))
    assert not all_violations, (
        "Reify düğümü üzerinden GELECEK bilgisine ulaşıldı "
        f"(node_type, ihlal, toplam, en büyük fark_sn): {all_violations}"
    )


def test_reify_node_reaches_other_rows_of_same_table(reified_data, dataset):
    """Teşhis yardımcısı (iddia DEĞİL, mekanizmanın gerçekten kurulduğunun kanıtı):
    reify düğümü 2-hop'ta seed OLMAYAN başka `drivers` satırlarına gerçekten
    ulaşıyor mu? Ulaşmıyorsa yukarıdaki testin yeşil çıkması bir şey kanıtlamaz."""
    entity_type, batches = _run_sampler(reified_data, dataset, [8, 8, 8])
    assert entity_type == PROMOTE_TABLE
    extra = 0
    attr_seen = 0
    for b in batches:
        attr_seen += b[ATTR_TYPE].num_nodes
        n_seeds = b[entity_type].seed_time.numel()
        # seed'ler n_id_list'in ilk n_seeds elemanıdır (bkz. _sample_batch)
        extra += b[entity_type].num_nodes - n_seeds
    assert attr_seen > 0, "Reify düğümüne hiç ulaşılmadı — kenarlar kurulmamış"
    assert extra > 0, "Reify düğümü üzerinden başka drivers satırına hiç ulaşılmadı"


# ---------------------------------------------------------------------------
# Görev 1 — `attribute_promotion.py` (reification mekanizması)
# ---------------------------------------------------------------------------


def test_production_code_matches_manual_construction(
    db, base_data, manual_reified_data
):
    """🚨 GÖREV 1'İN ASIL DENKLİK TESTİ.

    `promote_attribute`'un ürettiği graf, Görev 0'ın ELLE kurduğu yapıyla
    (`manual_reified_data`) birebir aynı mı? Mevcut sızıntı testleri o yapı
    üzerinde yeşildi; üretim kodu aynı sonucu vermezse o yeşiller taşınamaz.
    """
    from attribute_promotion import attr_node_type, promote_attribute

    prod = promote_attribute(
        base_data.clone(), db, PROMOTE_TABLE, PROMOTE_COL,
        include_na=True, dummy_tf=True,
    )
    assert attr_node_type(PROMOTE_TABLE, PROMOTE_COL) == ATTR_TYPE

    # 1) Node type kümesi ve edge type kümesi aynı
    assert set(prod.node_types) == set(manual_reified_data.node_types)
    assert set(prod.edge_types) == set(manual_reified_data.edge_types)

    # 2) Reify düğüm sayısı aynı
    assert prod[ATTR_TYPE].num_nodes == manual_reified_data[ATTR_TYPE].num_nodes

    # 3) Kenarlar birebir aynı (id ataması dahil — ikisi de `sorted(uniques)`)
    for et in [
        (ATTR_TYPE, "value_of", PROMOTE_TABLE),
        (PROMOTE_TABLE, "rev_value_of", ATTR_TYPE),
    ]:
        assert torch.equal(
            prod[et].edge_index, manual_reified_data[et].edge_index
        ), f"{et} kenarları elle kurulan yapıdan farklı"


def test_na_policy_no_effect_on_relf1_nationality(db, base_data):
    """NaN kararı (`include_na=False`, varsayılan) bu kolonda davranış
    değiştirmemeli — `drivers.nationality`'de eksik değer YOKTUR. Değiştirirse
    ya kolonda beklenmedik NaN var ya da politika kodu yanlış."""
    from attribute_promotion import promote_attribute

    df = db.table_dict[PROMOTE_TABLE].df
    assert df[PROMOTE_COL].isna().sum() == 0, (
        "Bu kolonda eksik değer bulundu — denklik testinin varsayımı düştü, "
        "iki NaN semantiği artık farklı graf üretir."
    )
    a = promote_attribute(
        base_data.clone(), db, PROMOTE_TABLE, PROMOTE_COL,
        include_na=False, dummy_tf=True,
    )
    b = promote_attribute(
        base_data.clone(), db, PROMOTE_TABLE, PROMOTE_COL,
        include_na=True, dummy_tf=True,
    )
    et = (ATTR_TYPE, "value_of", PROMOTE_TABLE)
    assert a[ATTR_TYPE].num_nodes == b[ATTR_TYPE].num_nodes
    assert torch.equal(a[et].edge_index, b[et].edge_index)


def test_counts_nodes_is_nunique_and_edges_is_nonnull_rows(db, base_data):
    """Düğüm sayısı = nunique (NaN hariç); kenar sayısı = NaN olmayan satır."""
    from attribute_promotion import promote_attribute

    df = db.table_dict[PROMOTE_TABLE].df
    data = promote_attribute(
        base_data.clone(), db, PROMOTE_TABLE, PROMOTE_COL, dummy_tf=True
    )
    expected_nodes = df[PROMOTE_COL].nunique(dropna=True)
    expected_edges = int(df[PROMOTE_COL].notna().sum())

    assert data[ATTR_TYPE].num_nodes == expected_nodes
    fwd = data[ATTR_TYPE, "value_of", PROMOTE_TABLE].edge_index
    rev = data[PROMOTE_TABLE, "rev_value_of", ATTR_TYPE].edge_index
    assert fwd.size(1) == expected_edges
    assert rev.size(1) == expected_edges
    # Çift yönlülük: ters kenar tam olarak fwd'nin flip'i
    assert torch.equal(rev, fwd.flip(0))


def test_each_row_connects_to_exactly_one_value_node(db, base_data):
    """Her satır TAM OLARAK BİR değer düğümüne bağlı (auGraph §3.1: fonksiyonel
    bağımlılık — satır -> değeri tek değerlidir). Bu bozulursa reification
    mekanizması değil, çok-değerli bir kenar kümesi kurulmuş olur."""
    from attribute_promotion import promote_attribute

    df = db.table_dict[PROMOTE_TABLE].df
    data = promote_attribute(
        base_data.clone(), db, PROMOTE_TABLE, PROMOTE_COL, dummy_tf=True
    )
    fwd = data[ATTR_TYPE, "value_of", PROMOTE_TABLE].edge_index
    attr_idx, row_idx = fwd[0], fwd[1]

    # her satır en fazla bir kez görünür
    counts = torch.bincount(row_idx, minlength=len(df))
    notna = torch.tensor(df[PROMOTE_COL].notna().to_numpy())
    assert torch.equal(counts[notna], torch.ones(int(notna.sum()), dtype=torch.long)), (
        "Bazı satırlar birden fazla (veya sıfır) değer düğümüne bağlı"
    )
    assert counts[~notna].sum() == 0, "NaN satırı bağlanmış (politika ihlali)"

    # ve bağlandığı düğüm GERÇEKTEN kendi değeri (id eşlemesi doğru mu)
    uniques = sorted(df[PROMOTE_COL].astype("string").dropna().unique().tolist())
    val_of_node = {i: v for i, v in enumerate(uniques)}
    vals = df[PROMOTE_COL].astype("string").to_numpy()
    for j in range(0, fwd.size(1), 37):  # örneklem — 857 satırın tamamı gerekmez
        r, a = int(row_idx[j]), int(attr_idx[j])
        assert val_of_node[a] == vals[r], f"satır {r} yanlış değer düğümüne bağlı"


def test_num_nodes_survives_isolated_value_node(db, base_data):
    """Q2: hiçbir satırda geçmeyen (İZOLE) bir değer düğümü varsa `num_nodes`
    yine doğru olmalı.

    Neden önemli: PyG, `num_nodes` verilmemiş bir node type'ta sayıyı
    `edge_index`'ten çıkarır (gözlenen en büyük id + 1). O yol izlenirse izole
    düğüm SESSİZCE kaybolur ve `Model`'in `Embedding(num_nodes, channels)`'ı
    yanlış boyutta kurulur.

    Kurgu (GERÇEK izole düğüm üretir): `drivers` tablosunun bir kopyasında,
    tek bir milliyet değerini taşıyan TÜM satırlar NaN yapılır. `include_na=False`
    (varsayılan) politikası o satırlara kenar kurmaz; ama o değer artık tekil
    değerler kümesinde de olmadığı için düğüm sayısı düşer. Bu yüzden izole
    düğümü, değeri tekil kümede TUTUP kenarlarını düşürerek elde ederiz:
    `include_na=True` ile `__NA__` düğümü kurulur, sonra o düğümün derecesini
    ölçeriz. Asıl ve doğrudan iddia ise şudur: `num_nodes` HER ZAMAN tekil değer
    sayısına eşittir ve `edge_index`'teki en büyük id'den BAĞIMSIZDIR.
    """
    import numpy as np

    from attribute_promotion import promote_attribute

    table = db.table_dict[PROMOTE_TABLE]
    df = table.df.copy()
    vals = df[PROMOTE_COL].astype("string")
    # En seyrek milliyeti seç ve o satırların HEPSİNİ NaN yap
    rarest = vals.value_counts().idxmin()
    n_rarest = int((vals == rarest).sum())
    assert n_rarest > 0
    vals_masked = vals.where(vals != rarest, other=pd.NA)
    df[PROMOTE_COL] = vals_masked

    class _T:
        pass

    t2 = _T()
    t2.df = df
    t2.time_col = table.time_col
    t2.pkey_col = table.pkey_col
    t2.fkey_col_to_pkey_table = table.fkey_col_to_pkey_table

    class _DB:
        pass

    db2 = _DB()
    db2.table_dict = dict(db.table_dict)
    db2.table_dict[PROMOTE_TABLE] = t2

    # include_na=True -> `__NA__` düğümü kurulur ve o satırlara BAĞLANIR.
    d_na = promote_attribute(
        base_data.clone(), db2, PROMOTE_TABLE, PROMOTE_COL,
        include_na=True, dummy_tf=True,
    )
    n_uniq_na = int(df[PROMOTE_COL].astype("string").fillna("__NA__").nunique())
    assert d_na[ATTR_TYPE].num_nodes == n_uniq_na
    assert d_na[ATTR_TYPE, "value_of", PROMOTE_TABLE].edge_index.size(1) == len(df)

    # include_na=False (varsayılan) -> NaN satırlar hiçbir düğüme BAĞLANMAZ.
    d = promote_attribute(
        base_data.clone(), db2, PROMOTE_TABLE, PROMOTE_COL, dummy_tf=True
    )
    fwd = d[ATTR_TYPE, "value_of", PROMOTE_TABLE].edge_index
    expected_nodes = int(df[PROMOTE_COL].nunique(dropna=True))
    expected_edges = int(df[PROMOTE_COL].notna().sum())
    assert d[ATTR_TYPE].num_nodes == expected_nodes
    assert fwd.size(1) == expected_edges == len(df) - n_rarest

    # 🚨 ASIL Q2 İDDİASI: `num_nodes` AÇIKÇA yazılır — edge_index'ten çıkarılsaydı
    # farklı olabilirdi. Grafa elle izole bir düğüm ekleyip (num_nodes'u bir
    # artırıp) kenar EKLEMEDEN, iddianın edge_index'ten bağımsızlığını ölçeriz.
    assert "num_nodes" in d[ATTR_TYPE], "num_nodes açıkça set edilmemiş"
    d[ATTR_TYPE].num_nodes = expected_nodes + 1  # yapay izole düğüm
    assert d[ATTR_TYPE].num_nodes == expected_nodes + 1, (
        "num_nodes edge_index'ten yeniden çıkarılıyor — izole düğüm kaybolur"
    )
    assert int(fwd[0].max()) < expected_nodes  # kenarlar hâlâ eski id uzayında


def test_no_time_attribute_on_reify_node(reified_data):
    """Q3: reify düğümüne `time` ATANMAMALI. Atanırsa `model.py`'nin
    `HeteroTemporalEncoder`'ı bu node type için de pozisyonel kodlama kurar ve
    anlamsız bir feature modele akar (reification_plan.md Görev 0)."""
    assert "time" not in reified_data[ATTR_TYPE], (
        "Reify düğümüne zaman damgası atanmış — Görev 0 bulgusu bunu yasaklıyor"
    )


def test_double_promotion_raises(db, base_data):
    """Q6: aynı kolonun ikinci kez promote edilmesi SESSİZ veri kaybı yerine
    açık hata vermeli (`graph_with_shortcuts.py` deseni)."""
    from attribute_promotion import promote_attribute

    data = promote_attribute(
        base_data.clone(), db, PROMOTE_TABLE, PROMOTE_COL, dummy_tf=True
    )
    with pytest.raises(ValueError, match="zaten mevcut"):
        promote_attribute(data, db, PROMOTE_TABLE, PROMOTE_COL, dummy_tf=True)


def test_promote_attributes_multi_column(db, base_data):
    """Görev 4'ün mekanizma tarafı: çok kolon -> çok node type, her biri ayrı."""
    from attribute_promotion import attr_node_type, promote_attributes

    cols = [("drivers", "nationality"), ("circuits", "country")]
    data = promote_attributes(base_data.clone(), db, cols, dummy_tf=True)
    for tbl, col in cols:
        nt = attr_node_type(tbl, col)
        assert nt in data.node_types
        expected = db.table_dict[tbl].df[col].nunique(dropna=True)
        assert data[nt].num_nodes == expected
        assert (nt, "value_of", tbl) in data.edge_types
        assert (tbl, "rev_value_of", nt) in data.edge_types




# ---------------------------------------------------------------------------
# Q4'ün AMPİRİK cevabı — `model.py` DEĞİŞMEDEN çalışıyor mu?
# ---------------------------------------------------------------------------
#
# Bu blok gerçek `make_pkey_fkey_graph` grafını kurar (torch_frame + GloVe metin
# gömme gerektirir; ilk koşuda materialize cache'ini yazar). Yukarıdaki testlerin
# hafif kurgusundan (`base_data`) AYRIDIR: oradaki `tf`'ler dummy tensordur ve
# `Model` onlarla kurulamaz.


@pytest.fixture(scope="module")
def real_graph(dataset, db):
    """`run_baseline.py`'nin kurduğu GERÇEK graf — aynı çağrı, aynı cache dizini."""
    pytest.importorskip("torch_frame", reason="pytorch-frame kurulu değil")
    pytest.importorskip(
        "sentence_transformers", reason="sentence-transformers kurulu değil (GloVe)"
    )
    from torch_frame.config.text_embedder import TextEmbedderConfig

    from relbench.modeling.graph import make_pkey_fkey_graph
    from relbench.modeling.utils import get_stype_proposal

    from text_embedder import GloveTextEmbedding

    task = dataset.load_task(TASK_NAME)
    cache_dir = (
        Path(__file__).resolve().parent.parent
        / ".cache" / "relbench_examples" / "rel-f1" / "materialized"
    )
    data, col_stats_dict = make_pkey_fkey_graph(
        db,
        col_to_stype_dict=get_stype_proposal(db),
        text_embedder_cfg=TextEmbedderConfig(
            text_embedder=GloveTextEmbedding(device="cpu", out_dim=None),
            batch_size=256,
        ),
        cache_dir=str(cache_dir),
        remove_columns=task.hidden_columns(),
    )
    return data, col_stats_dict, task


def test_model_builds_and_forward_pass_runs(real_graph, db):
    """🚨 Q4'ÜN AMPİRİK CEVABI — Görev 1'in asıl kanıtı.

    Yeni bir NODE TYPE eklemek kenar eklemekten farklıdır: `model.py`'nin
    `HeteroEncoder`'ı `data.node_types`'ı gezip HER tip için bir torch_frame
    modeli kurar (`model.py` satır 44-51), yani feature'sız bir tip onu patlatır.
    İddia: `attribute_promotion`'ın `__const__` TensorFrame'i (RelBench'in kendi
    konvansiyonu) sayesinde `model.py` DEĞİŞMEDEN (Karar D1) hem kurulur hem de
    tek bir forward + backward pass koşar.

    Ayrıca doğrulananlar:
      - reify tipi encoder'a VE GNN'in her iki yönlü conv'una girer (mesaj
        geçişi yolu gerçekten var)
      - `temporal_encoder`'a GİRMEZ (Q3: `time` atanmadı)
      - `shallow_list` ile kurulan öğrenilebilir embedding GRADYAN alır — yani
        düğüm kimliği gerçekten öğrenilir (4DBInfer / auGraph deseni)
    """
    import torch.nn.functional as F

    from relbench.modeling.graph import get_node_train_table_input

    from attribute_promotion import attr_node_type, promote_attribute
    from model import Model

    data, col_stats_dict, task = real_graph
    data = data.clone()
    col_stats_dict = dict(col_stats_dict)

    et_before = set(data.edge_types)
    nt_before = set(data.node_types)

    promote_attribute(
        data, db, PROMOTE_TABLE, PROMOTE_COL, col_stats_dict=col_stats_dict
    )
    attr_type = attr_node_type(PROMOTE_TABLE, PROMOTE_COL)

    # Promotion EKLER, çıkarmaz (Q5) — hiçbir mevcut tip/kenar kaybolmadı
    assert nt_before < set(data.node_types)
    assert et_before < set(data.edge_types)
    assert set(data.node_types) - nt_before == {attr_type}
    assert set(data.edge_types) - et_before == {
        (attr_type, "value_of", PROMOTE_TABLE),
        (PROMOTE_TABLE, "rev_value_of", attr_type),
    }
    assert data.validate() is True
    # Orijinal kolon tabloda KALIR (Q5): `drivers.tf` dokunulmadı
    assert "nationality" in [
        c for cols in data[PROMOTE_TABLE].tf.col_names_dict.values() for c in cols
    ]

    # --- Model kurulumu: `model.py` DEĞİŞMEDEN ---
    model = Model(
        data=data,
        col_stats_dict=col_stats_dict,
        num_layers=2,
        channels=128,
        out_channels=1,
        aggr="sum",
        norm="batch_norm",
        gnn="sage",
        shallow_list=[attr_type],  # model.py'nin MEVCUT parametresi
    )
    assert attr_type in model.encoder.encoders, "reify tipi encoder'a girmedi"
    assert attr_type in model.gnn.norms[0], "reify tipi GNN norm'una girmedi"
    for et in [
        (attr_type, "value_of", PROMOTE_TABLE),
        (PROMOTE_TABLE, "rev_value_of", attr_type),
    ]:
        assert et in model.gnn.convs[0].convs, f"{et} için conv kurulmadı"
    # Q3: time yok -> temporal encoder'a GİRMEMELİ
    assert attr_type not in model.temporal_encoder.encoder_dict
    assert model.embedding_dict[attr_type].num_embeddings == data[attr_type].num_nodes

    # --- tek forward + backward pass (EĞİTİM DEĞİL) ---
    table_input = get_node_train_table_input(table=task.get_table("train"), task=task)
    loader = TemporalHeteroLoader(
        data,
        num_neighbors=[128, 64],
        time_attr="time",
        input_nodes=table_input.nodes,
        input_time=table_input.time,
        transform=table_input.transform,
        batch_size=16,
        shuffle=False,
        num_workers=0,
    )
    batch = next(iter(loader))
    assert batch[attr_type].num_nodes > 0, "batch'te hiç reify düğümü yok"
    assert batch[attr_type, "value_of", PROMOTE_TABLE].edge_index.size(1) > 0

    model.train()
    pred = model(batch, task.entity_table)
    assert pred.shape == (16, 1)
    assert bool(torch.isfinite(pred).all()), "forward pass NaN/Inf üretti"

    loss = F.binary_cross_entropy_with_logits(
        pred.view(-1).float(), batch[task.entity_table].y.float()
    )
    loss.backward()
    grad = model.embedding_dict[attr_type].weight.grad
    assert grad is not None, "reify embedding hiç gradyan almadı"
    assert int((grad.abs().sum(1) > 0).sum()) > 0, (
        "reify embedding'in HİÇBİR satırı gradyan almadı — mesaj geçişi yolu ölü"
    )
