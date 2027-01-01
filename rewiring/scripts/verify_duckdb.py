"""DuckDB ile iki denetim (rapor §Implementation): (1) görev etiketleri RelBench'in SQL sorgusuyla DuckDB'de yeniden
üretilir ve dağıtılan etiketlerle karşılaştırılır; (2) grafın kenar sayısı (NULL olmayan FK'ler) DuckDB'deki
PK–FK join'lerinin satır sayısıyla karşılaştırılır. Sonuç: results/diagnostic/duckdb/<veri seti>.json

    python scripts/verify_duckdb.py --dataset rel-f1 --tasks driver-top3 driver-dnf driver-position
    python scripts/verify_duckdb.py --dataset rel-trial --tasks study-outcome study-adverse
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import pandas as pd
from relbench import load_dataset

REPO_DIR = Path(__file__).resolve().parent.parent


def compare_labels(ds, name: str) -> dict:
    shipped, redo = ds.load_task(name), ds.load_task(name, regenerate=True)
    out = {}
    for split in ("train", "val", "test"):
        a = shipped.get_table(split, mask_input_cols=False).df
        b = redo.get_table(split, mask_input_cols=False).df[list(a.columns)]
        keys = [c for c in a.columns if c != shipped.target_col]
        a, b = (x.sort_values(keys).reset_index(drop=True) for x in (a, b))
        same = len(a) == len(b)
        if same:
            try:
                pd.testing.assert_frame_equal(a, b, check_dtype=False, rtol=1e-9)
            except AssertionError:
                same = False
        out[split] = {"shipped": len(a), "duckdb": len(b), "identical": same}
    return out


def join_edges(db) -> dict:
    """FK başına DuckDB join satırı. Graf kurucusu (`make_pkey_fkey_graph`) NULL olmayan her FK için bir kenar açar; eşitlik
    her FK'nin tam bir satırla eşleştiğini gösterir."""
    con = duckdb.connect()
    for n, t in db.table_dict.items():
        con.register(n, t.df)
    out = {}
    for n, t in db.table_dict.items():
        for fk, parent in t.fkey_col_to_pkey_table.items():
            pk = db.table_dict[parent].pkey_col
            sql = f'SELECT count(*) FROM "{n}" c JOIN "{parent}" p ON c."{fk}" = p."{pk}"'
            out[f"{n}.{fk}->{parent}"] = int(con.sql(sql).fetchone()[0])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--tasks", nargs="+", required=True)
    a = ap.parse_args()
    ds = load_dataset(a.dataset)
    db = ds.get_db()
    joins = join_edges(db)
    nonnull = {f"{n}.{fk}->{p}": int(t.df[fk].notna().sum()) for n, t in db.table_dict.items()
               for fk, p in t.fkey_col_to_pkey_table.items()}
    res = {"dataset": a.dataset, "duckdb_version": duckdb.__version__, "labels": {t: compare_labels(ds, t) for t in a.tasks},
           "fk_join_rows": joins, "fk_edges": nonnull, "edges_equal": joins == nonnull}
    out = REPO_DIR / "results/diagnostic/duckdb" / f"{a.dataset}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1))
    ok = res["edges_equal"] and all(s["identical"] for t in res["labels"].values() for s in t.values())
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
