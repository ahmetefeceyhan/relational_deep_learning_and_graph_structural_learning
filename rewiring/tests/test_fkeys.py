"""Nullable/dangling FK düzeltmesi (S1, `docs/nullable_fk_literature.md`).

Karar: RelBench `make_pkey_fkey_graph` ile aynı davranış — NULL FK'nin kenarı kurulmaz, satır
düğüm olarak kalır; aralık dışı FK hata verir. ER/shortcut grafı GNN grafıyla aynı kenar
kümesine sahip olmalı (confound koruması).
"""

import numpy as np
import pandas as pd
import pytest
from relbench.base import Database, Table
from relbench.modeling.graph import make_pkey_fkey_graph

from rewiring.data.fkeys import valid_fkey_pairs
from rewiring.rewiring.shortcut_injection import build_typed_adjacency
from rewiring.solvers.effective_resistance import (
    build_homogeneous_graph,
    largest_connected_component,
)


def _db(fk_dtype="Int64"):
    """rel-stack desenlerinin küçük kopyası: tek uçlu NULL, tamamen NULL satır (izole düğüm),
    NULL'lu öz-referans (posts.ParentId). votes[4] dışında graf bağlıdır."""
    users = pd.DataFrame({"Id": range(3), "x": [1.0, 2.0, 3.0]})
    posts = pd.DataFrame(
        {
            "Id": range(4),
            "OwnerUserId": pd.array([1, None, 2, 1], dtype=fk_dtype),
            "ParentId": pd.array([None, 0, None, 2], dtype=fk_dtype),
            "PostTypeId": [1, 2, 1, 2],
        }
    )
    votes = pd.DataFrame(
        {
            "Id": range(5),
            "PostId": pd.array([0, 1, 2, 3, None], dtype=fk_dtype),
            "UserId": pd.array([None, None, 0, None, None], dtype=fk_dtype),  # satır 4 izole
            "VoteTypeId": [2, 2, 8, 3, 10],
        }
    )
    return Database(
        {
            "users": Table(users, {}, pkey_col="Id"),
            "posts": Table(posts, {"OwnerUserId": "users", "ParentId": "posts"}, pkey_col="Id"),
            "votes": Table(votes, {"PostId": "posts", "UserId": "users"}, pkey_col="Id"),
        }
    )


@pytest.mark.parametrize("dtype", ["Int64", "float64", "object"])
def test_valid_pairs_drop_nulls_for_any_dtype(dtype):
    ser = pd.Series([3, None, 0, None, 1]).astype(dtype)
    child, parent = valid_fkey_pairs(ser, num_parent_rows=4)
    assert child.dtype == np.int64 and parent.dtype == np.int64
    np.testing.assert_array_equal(child, [0, 2, 4])
    np.testing.assert_array_equal(parent, [3, 0, 1])


def test_valid_pairs_all_null_gives_empty():
    child, parent = valid_fkey_pairs(pd.Series([None, None], dtype="Int64"), num_parent_rows=2)
    assert len(child) == 0 and len(parent) == 0


@pytest.mark.parametrize("bad", [[0, 5], [0, -1]])
def test_valid_pairs_out_of_range_raises(bad):
    with pytest.raises(ValueError, match="aralık dışı"):
        valid_fkey_pairs(pd.Series(bad, dtype="Int64"), num_parent_rows=5)


def test_valid_pairs_non_integral_float_raises():
    with pytest.raises(ValueError, match="tam sayı"):
        valid_fkey_pairs(pd.Series([0.0, 1.5]), num_parent_rows=3)


def _relbench_edge_set(db, offsets):
    """RelBench'in kurduğu f2p kenarlarını homojen global id uzayında (yönsüz) döndürür."""
    data, _ = make_pkey_fkey_graph(db, {t: {} for t in db.table_dict})
    edges = set()
    for (src_t, rel, dst_t), store in data.edge_items():
        if rel.startswith("rev_"):
            continue
        s, d = store.edge_index.numpy()
        for a, b in zip(s + offsets[src_t], d + offsets[dst_t]):
            edges.add((int(a), int(b)))
            edges.add((int(b), int(a)))
    return edges


@pytest.mark.parametrize("dtype", ["Int64", "float64"])
def test_homogeneous_graph_matches_relbench_edges(dtype):
    db = _db(dtype)
    g = build_homogeneous_graph(db)
    ours = list(zip(g.edge_index[0].tolist(), g.edge_index[1].tolist()))
    assert len(ours) == len(set(ours))  # çoklu kenar yok
    # her dolu FK hücresi için iki yönlü tek kenar
    n_valid = sum(int(db.table_dict[t].df[c].notna().sum())
                  for t in db.table_dict for c in db.table_dict[t].fkey_col_to_pkey_table)
    assert len(ours) == 2 * n_valid
    assert set(ours) == _relbench_edge_set(_db(dtype), g.offsets)


def test_null_rows_stay_as_nodes_and_isolated_row_leaves_lcc():
    db = _db()
    g = build_homogeneous_graph(db)
    assert g.n == 3 + 4 + 5  # NULL FK'li satırlar düğüm olarak kalır
    _, node_ids, stats = largest_connected_component(g)
    isolated = g.offsets["votes"] + 4
    assert isolated not in set(node_ids.tolist())
    assert stats["excluded_by_table"] == {"votes": 1}


def test_typed_adjacency_matches_homogeneous_edges():
    db = _db()
    g = build_homogeneous_graph(db)
    adj = build_typed_adjacency(db, g.table_order, g.offsets)
    typed = sorted((u, v) for u, nbrs in adj.items() for v, _ in nbrs)
    homo = sorted(zip(g.edge_index[0].tolist(), g.edge_index[1].tolist()))
    assert typed == homo
    assert g.offsets["votes"] + 4 not in adj  # izole satırın komşuluğu yok


def test_relbench_dangling_none_from_validate_is_handled():
    """`validate_and_correct_db` aralık dışı FK'yi None yapar → kenar kurulmaz, hata yok."""
    db = _db()
    db.table_dict["votes"].df.loc[0, "PostId"] = None
    g = build_homogeneous_graph(db)
    v0 = g.offsets["votes"] + 0
    assert v0 not in set(g.edge_index.ravel().tolist())
