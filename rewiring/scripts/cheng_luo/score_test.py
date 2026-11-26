"""Cheng & Luo tahminlerini (CSV) resmi RelBench test etiketleriyle skorlar (yalnızca değerlendirme).

Kullanım: python scripts/cheng_luo/score_test.py <output_root> rel-f1 driver-top3 [driver-dnf ...]
Ayrıca: Cheng & Luo'nun indirdiği HF snapshot'ındaki test etiketleriyle bizim RelBench kurulumumuzun etiketlerini
karşılaştırır (veri snapshot eşleşmesi).
"""
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

EXT = Path(__file__).resolve().parents[3] / "external" / "Structural_Optimizer_RDL"


def main() -> int:
    root, dataset, tasks = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    from relbench import load_dataset

    out = {}
    for t in tasks:
        task = load_dataset(dataset).load_task(t)
        test = task.get_table("test", mask_input_cols=False).df
        keys, y = [task.entity_col, task.time_col], task.target_col
        pred = pd.read_csv(root / "predictions" / f"{dataset}__{t}.csv", parse_dates=[task.time_col])
        m = test.merge(pred, on=keys, suffixes=("", "_pred"), how="inner")
        hf = pd.read_parquet(EXT / "data" / "raw" / dataset / "tasks" / t / "test.parquet")
        h = test.merge(hf, on=keys, suffixes=("", "_hf"), how="outer", indicator=True)
        same = bool((h["_merge"] == "both").all() and (h[y] == h[y + "_hf"]).all())
        out[t] = {"auroc": float(roc_auc_score(m[y], m[y + "_pred"])), "n_test": len(test), "n_scored": len(m),
                  "hf_labels_identical_to_ours": same}
        print(t, json.dumps(out[t]))
    (root / "test_scores.json").write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
