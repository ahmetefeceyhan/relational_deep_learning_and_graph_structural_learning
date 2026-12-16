# Geçersiz Aşama B sonuçları (karantina)

Buradaki dosyalar ne orkestra ne analiz tarafından okunur (`scripts/stage_b.py`, `Setup.invalid_out`).
Bir dosya buraya iki yoldan gelir: elle karantina ya da sürücünün akıl sağlığı denetiminden düşmesi
(`rewiring.eval.run_sanity`, çıkış kodu 3). Dosyalar olduğu gibi korunur, düzeltilmez.

| Dosya | Tarih | Neden |
|---|---|---|
| `driver-position/rest+joint/seed1.json` | 2026-12-16, elle | Windows (RX 9060 XT 8 GB, ROCm 7.2.1): GPU belleği taştı (+8,1 GB paylaşılan bellek), ekran kartı bozuk hesap döndürdü. val epoch 11–24 bit bit aynı, test nmae 9,35e27 (kırpılmış tahminle imkânsız), 40 491 sn. Süreç çıkış 0 verdi. Ayrıntı: `docs/windows_stage_b_v0_report.md`. Koşu yeniden yapılacak. |
