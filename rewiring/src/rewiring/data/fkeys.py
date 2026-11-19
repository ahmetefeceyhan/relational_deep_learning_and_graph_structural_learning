"""Foreign key → kenar dönüşümü (nullable FK düzeltmesi, `docs/nullable_fk_literature.md`).

RelBench `make_pkey_fkey_graph` sözleşmesinin birebir karşılığı (strateji S1):
- NULL FK (pandas `Int64` NA, `float64` NaN, `None`) → o FK için kenar kurulmaz, satır düğüm
  olarak kalır. RelBench `validate_and_correct_db` zamansal kesmeden sonra dangling FK'leri de
  `None` yapar; onlar da burada atlanır.
- Dolu FK `[0, num_parent_rows)` aralığında olmalı; değilse hata (RelBench'teki `assert`'in
  karşılığı). Sessizce kenar atlanmaz, çünkü bu RelBench'in kurmayacağı bir grafa yol açar.

ER/shortcut grafı ile GNN grafının aynı kenar kümesini kullanması bu fonksiyona bağlıdır.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def valid_fkey_pairs(fkey: pd.Series, num_parent_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Dolu FK hücreleri için `(child_pos, parent_idx)` döndürür (ikisi de `int64`).

    `child_pos` satırın tablodaki konumudur (RelBench sözleşmesinde pkey == konum).
    """
    mask = fkey.notna().to_numpy()
    child_pos = np.flatnonzero(mask).astype(np.int64)
    values = pd.to_numeric(fkey[mask]).to_numpy()

    if values.dtype.kind == "f":
        if not np.all(values == np.floor(values)):
            raise ValueError(f"FK '{fkey.name}' tam sayı olmayan değer içeriyor")
    parent_idx = values.astype(np.int64)

    bad = (parent_idx < 0) | (parent_idx >= num_parent_rows)
    if bad.any():
        raise ValueError(
            f"FK '{fkey.name}' aralık dışı değer içeriyor ({int(bad.sum())} satır; "
            f"ebeveyn satır sayısı {num_parent_rows}): {parent_idx[bad][:5].tolist()}"
        )
    return child_pos, parent_idx
