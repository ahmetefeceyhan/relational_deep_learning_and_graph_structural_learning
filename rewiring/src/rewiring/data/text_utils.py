"""Metin sütunu yardımcıları (scripts/run_baseline.py'deki fonksiyonun paket içi kopyası;
gerekçe ve ölçümler orada)."""

import gc


def trim_large_text_columns(db, max_len: int) -> None:
    """`db`'nin tüm object-dtype sütunlarını `max_len` karaktere kırpar (yerinde).
    Uzun serbest-metin sütunları (ör. rel-stack `posts.Body`) `get_db()` aşamasında
    tek başına GB'larca RAM tutuyordu; silme değil kırpma — sütunlar korunur."""
    for table in db.table_dict.values():
        df = table.df
        for c in [c for c in df.columns if df[c].dtype == object]:
            old = df[c]
            df[c] = old.map(lambda s: s[:max_len] if isinstance(s, str) and len(s) > max_len else s)
            del old
            gc.collect()
