import numpy as np
import pandas as pd
import pytest
import torch
import torch_frame
from relbench.base import Database, Table
from relbench.modeling.nn import HeteroEncoder
from torch_frame.data.stats import StatType

from rewiring.data.missing import (
    STRATEGY_MEDIAN_MODE_MASK,
    STRATEGY_RELBENCH_DEFAULT,
    apply_plan,
    build_plan,
    indicator_name,
    make_graph,
    stable_stype_proposal,
)

CUTOFF = pd.Timestamp("2005-01-01")
NUM, CAT = torch_frame.numerical, torch_frame.categorical


def _db():
    """İlk 4 satır train dönemi, son 2 satır sonrası. x'in global medyanı 2.5, train medyanı 2."""
    events = pd.DataFrame(
        {
            "id": range(6),
            "site_id": [0, 0, 1, 1, 0, 1],
            "t": pd.to_datetime(
                ["2001-01-01", "2002-01-01", "2003-01-01", "2004-01-01", "2006-01-01", "2007-01-01"]
            ),
            "x": [1.0, 2.0, 3.0, np.nan, 1000.0, np.nan],
            "complete": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "future_gap": [1.0, 2.0, 3.0, 4.0, np.nan, 6.0],
            "future_only": [np.nan, np.nan, np.nan, np.nan, 5.0, 6.0],
            "with_inf": [1.0, np.inf, 3.0, 5.0, 6.0, 7.0],
            "cat": ["a", "b", "b", None, "a", None],
        }
    )
    sites = pd.DataFrame({"id": [0, 1], "alt": [10.0, np.nan], "alt2": [1.0, 3.0]})
    return Database(
        {
            "events": Table(events, {"site_id": "sites"}, pkey_col="id", time_col="t"),
            "sites": Table(sites, {}, pkey_col="id"),
        }
    )


def _stypes():
    return {
        "events": {
            "id": NUM, "site_id": NUM, "t": torch_frame.timestamp, "x": NUM, "complete": NUM,
            "future_gap": NUM, "future_only": NUM, "with_inf": NUM, "cat": CAT,
        },
        "sites": {"id": NUM, "alt": NUM, "alt2": NUM},
    }


def _graph(db, tmp_path, strategy=STRATEGY_MEDIAN_MODE_MASK, remove=()):
    return make_graph(
        db, col_to_stype_dict=_stypes(), text_embedder_cfg=None, cache_root=tmp_path,
        remove_columns=remove, train_cutoff=CUTOFF, strategy=strategy,
    )


def _col(data, table, name):
    tf = data[table].tf
    return tf.feat_dict[NUM][:, tf.col_names_dict[NUM].index(name)]


def test_fill_values_come_only_from_train_rows():
    plan = build_plan(_db(), _stypes(), CUTOFF)
    assert plan.fills["events"]["x"] == 2.0  # 1000 gelecekte; global medyan olsaydı 2.5
    assert plan.fills["events"]["cat"] == "b"  # train'de b iki kez, a bir kez


def test_plan_ignores_post_cutoff_values():
    db = _db()
    df = db.table_dict["events"].df
    after = df["t"] >= CUTOFF
    df.loc[after, ["x", "complete", "with_inf"]] = [-1e9, -1e9, -1e9]
    df.loc[after, "cat"] = "z"
    changed, base = build_plan(db, _stypes(), CUTOFF), build_plan(_db(), _stypes(), CUTOFF)
    assert changed.fills["events"]["x"] == base.fills["events"]["x"]
    assert changed.fills["events"]["cat"] == base.fills["events"]["cat"]
    for col in ("x", "complete", "with_inf"):
        assert changed.numerical_stats["events"][col] == base.numerical_stats["events"][col]


def test_static_table_uses_all_rows():
    assert build_plan(_db(), _stypes(), CUTOFF).fills["sites"]["alt"] == 10.0


def test_keys_are_never_touched():
    db = _db()
    db.table_dict["events"].df.loc[0, "site_id"] = np.nan
    plan = build_plan(db, _stypes(), CUTOFF)
    assert "site_id" not in plan.fills["events"]


def test_input_db_and_stypes_are_not_mutated():
    db, stypes = _db(), _stypes()
    new_db, new_stypes = apply_plan(db, stypes, build_plan(db, stypes, CUTOFF))
    assert db.table_dict["events"].df["x"].isna().sum() == 2
    assert indicator_name("x") not in db.table_dict["events"].df.columns
    assert indicator_name("x") not in stypes["events"]
    assert new_db.table_dict["events"].df["x"].isna().sum() == 0
    assert new_stypes["events"][indicator_name("x")] == NUM


def test_values_and_indicator_including_post_cutoff_rows(tmp_path):
    data, _, _ = _graph(_db(), tmp_path)
    assert _col(data, "events", "x").tolist() == [1, 2, 3, 2, 1000, 2]
    assert _col(data, "events", "x__isna").tolist() == [0, 0, 0, 1, 0, 1]
    assert _col(data, "events", "cat__isna").tolist() == [0, 0, 0, 1, 0, 1]
    assert (data["events"].tf.feat_dict[CAT] >= 0).all()  # kategorik NaN (-1) kalmadı


def test_numerical_stats_use_observed_train_values(tmp_path):
    _, stats, _ = _graph(_db(), tmp_path)
    x = stats["events"]["x"]
    assert x[StatType.MEAN] == pytest.approx(2.0)
    assert x[StatType.STD] == pytest.approx(np.std([1.0, 2.0, 3.0]))
    flag = stats["events"]["x__isna"]
    assert (flag[StatType.MEAN], flag[StatType.STD]) == (0.0, 1.0)  # gösterge düz 0/1 girer


def test_complete_numerical_column_also_uses_train_stats(tmp_path):
    _, stats, _ = _graph(_db(), tmp_path)
    complete = stats["events"]["complete"]
    assert complete[StatType.MEAN] == pytest.approx(2.5)  # global olsaydı 3.5
    assert complete[StatType.STD] == pytest.approx(np.std([1.0, 2.0, 3.0, 4.0]))


def test_static_table_stats_use_all_rows(tmp_path):
    _, stats, _ = _graph(_db(), tmp_path)
    assert stats["sites"]["alt2"][StatType.MEAN] == pytest.approx(2.0)


def _db_with(col, values):
    db = _db()
    db.table_dict["events"].df[col] = values
    stypes = _stypes()
    stypes["events"][col] = NUM
    return db, stypes


def test_column_constant_in_train_is_dropped(tmp_path):
    db, stypes = _db_with("flat", [7.0, 7.0, 7.0, 7.0, 500.0, 900.0])
    data, stats, plan = make_graph(
        db, col_to_stype_dict=stypes, text_embedder_cfg=None, cache_root=tmp_path,
        remove_columns=(), train_cutoff=CUTOFF, strategy=STRATEGY_MEDIAN_MODE_MASK,
    )
    assert "flat" in plan.dropped["events"]
    assert "flat" not in data["events"].tf.col_names_dict[NUM]
    assert "flat" not in stats["events"]


def test_constant_in_train_with_gaps_keeps_only_indicator(tmp_path):
    db, stypes = _db_with("flat", [7.0, np.nan, 7.0, 7.0, 500.0, np.nan])
    data, stats, _ = make_graph(
        db, col_to_stype_dict=stypes, text_embedder_cfg=None, cache_root=tmp_path,
        remove_columns=(), train_cutoff=CUTOFF, strategy=STRATEGY_MEDIAN_MODE_MASK,
    )
    names = data["events"].tf.col_names_dict[NUM]
    assert "flat" not in names
    assert _col(data, "events", "flat__isna").tolist() == [0, 1, 0, 0, 0, 1]


def test_gap_only_after_cutoff_is_filled_without_constant_indicator(tmp_path):
    data, _, plan = _graph(_db(), tmp_path)
    assert "future_gap" in plan.post_cutoff_only["events"]
    assert "future_gap__isna" not in data["events"].tf.col_names_dict[NUM]
    assert _col(data, "events", "future_gap").tolist() == [1, 2, 3, 4, 2.5, 6]


def test_column_without_train_values_is_dropped(tmp_path):
    data, stats, plan = _graph(_db(), tmp_path)
    assert plan.dropped["events"] == ["future_only"]
    names = data["events"].tf.col_names_dict[NUM]
    assert "future_only" not in names and "future_only__isna" not in names
    assert "future_only" not in stats["events"]


def test_inf_is_treated_as_missing(tmp_path):
    data, stats, plan = _graph(_db(), tmp_path)
    assert plan.fills["events"]["with_inf"] == 3.0
    assert _col(data, "events", "with_inf__isna").tolist() == [0, 1, 0, 0, 0, 0]
    assert np.isfinite(stats["events"]["with_inf"][StatType.STD])


def test_hidden_column_takes_its_indicator_with_it(tmp_path):
    data, stats, _ = _graph(_db(), tmp_path, remove=[("events", "x")])
    names = data["events"].tf.col_names_dict[NUM]
    assert "x" not in names and "x__isna" not in names
    assert "x" not in stats["events"] and "x__isna" not in stats["events"]


def test_cache_is_not_shared_with_default_or_changed_plan(tmp_path):
    _graph(_db(), tmp_path, strategy=STRATEGY_RELBENCH_DEFAULT)
    assert (tmp_path / "materialized" / "events.pt").exists()
    # Varsayılanın bıraktığı NaN'lı cache yöntemi etkilememeli.
    data, _, plan = _graph(_db(), tmp_path)
    assert (tmp_path / f"materialized_{STRATEGY_MEDIAN_MODE_MASK}_{plan.fingerprint()}").is_dir()
    assert torch.isfinite(data["events"].tf.feat_dict[NUM]).all()
    # Eksik satırlar değişince parmak izi de değişir.
    db = _db()
    db.table_dict["events"].df.loc[0, "x"] = 50.0
    assert build_plan(db, _stypes(), CUTOFF).fingerprint() != plan.fingerprint()


def test_cached_rebuild_keeps_train_stats(tmp_path):
    _, first, _ = _graph(_db(), tmp_path)
    _, second, _ = _graph(_db(), tmp_path)
    assert second["events"]["x"][StatType.STD] == first["events"]["x"][StatType.STD]


def test_unknown_strategy_raises(tmp_path):
    with pytest.raises(ValueError, match="Bilinmeyen"):
        _graph(_db(), tmp_path, strategy="mean")


def _numeric_weight_after_step(data, stats):
    torch.manual_seed(0)
    encoder = HeteroEncoder(
        channels=8,
        node_to_col_names_dict={nt: data[nt].tf.col_names_dict for nt in data.node_types},
        node_to_col_stats=stats,
    )
    optimizer = torch.optim.Adam(encoder.parameters(), lr=0.01)
    sum(x.sum() for x in encoder(data.tf_dict).values()).backward()
    optimizer.step()
    return encoder.encoders["events"].encoder.encoder_dict["numerical"].weight


def test_regression_nan_bug_present_in_default_and_gone_with_fix(tmp_path):
    db = _db()
    db.table_dict["events"].df = db.table_dict["events"].df.drop(columns=["future_only"])
    stypes = _stypes()
    del stypes["events"]["future_only"]
    kw = dict(col_to_stype_dict=stypes, text_embedder_cfg=None, remove_columns=(), train_cutoff=CUTOFF)

    data, stats, _ = make_graph(db, cache_root=tmp_path / "d", strategy=STRATEGY_RELBENCH_DEFAULT, **kw)
    assert not torch.isfinite(_numeric_weight_after_step(data, stats)).all()

    data, stats, _ = make_graph(db, cache_root=tmp_path / "f", strategy=STRATEGY_MEDIAN_MODE_MASK, **kw)
    assert torch.isfinite(_numeric_weight_after_step(data, stats)).all()


def _varied_db():
    """1000'den çok satır, tipi örnekleme bağlı olabilecek düşük kardinaliteli sütunlarla."""
    rng = np.random.default_rng(0)
    n = 5000
    df = pd.DataFrame({"id": range(n), **{f"c{i}": rng.integers(0, 15 + i, n) for i in range(40)}})
    return Database({"t": Table(df, {}, pkey_col="id")})


def test_stype_proposal_is_seed_independent_and_keeps_rng_state():
    db = _varied_db()
    np.random.seed(1)
    first = stable_stype_proposal(db)
    after_first = np.random.random()
    np.random.seed(1)
    expected_next = np.random.random()
    np.random.seed(2)
    assert stable_stype_proposal(db) == first
    assert after_first == expected_next  # global RNG akışı bozulmadı


def test_stype_change_gets_own_cache_instead_of_crashing_encoder(tmp_path):
    """Regresyon: önbellek bir sütunu categorical tutarken plan numeric istatistik yazıyordu."""
    def build(col_stype):
        df = pd.DataFrame({"id": range(6), "pos": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0]})
        db = Database({"t": Table(df, {}, pkey_col="id")})
        data, stats, _ = make_graph(
            db, col_to_stype_dict={"t": {"id": NUM, "pos": col_stype}}, text_embedder_cfg=None,
            cache_root=tmp_path, remove_columns=(), train_cutoff=CUTOFF,
            strategy=STRATEGY_MEDIAN_MODE_MASK,
        )
        HeteroEncoder(
            channels=8,
            node_to_col_names_dict={nt: data[nt].tf.col_names_dict for nt in data.node_types},
            node_to_col_stats=stats,
        )
        return data["t"].tf.col_names_dict
    assert CAT in build(CAT)
    assert NUM in build(NUM)
