# Effective Resistance — Doğrulama ve Zamanlama (Task 2.1)

- Tam graf (9 tablo birleştirilmiş): **74063 düğüm**, 338842 yönlü kenar
- Bağlı bileşen sayısı: **75** — 1 dev bileşen (73989 düğüm, %99.90) + 74 izole (derece-0) düğüm: {'circuits': 11, 'constructors': 12, 'drivers': 51}
  - İzole düğümler (hiçbir FK ile referanslanmamış/referans vermeyen satırlar, ör. hiç yarışmamış kayıtlı sürücüler) ER hesabından dışlandı — zaten GNN'in hiçbir k-hop ego-grafında görünmüyorlar, shortcut adayı olamazlar.
- ER, **en büyük bağlı bileşen üzerinde** hesaplandı (73989 düğüm)
- Faktörizasyon süresi: **0.41 sn** (kabul kriteri: <30 dk) ✅
- Bellek (RSS): 0.16 GB -> 0.25 GB (kabul kriteri: <8 GB) ✅
- Sorgu hızı: 2.068 ms/sorgu (200 rastgele çift üzerinde ortalama)
- Örneklenen R_uv dağılımı: min=0.3390, max=1.1725, ortalama=0.8904

Birim test sonucu (naif referansla karşılaştırma, 500 düğümlük bağlı alt-graf, rtol<1e-6, `tests/test_er.py`): **4/4 test geçti** — `test_sparse_matches_naive_exact`, `test_subgraph_is_connected`, `test_resistance_is_nonnegative_and_symmetric`, `test_direct_edge_has_smaller_resistance_than_two_hop_path`.

> Not: `naive_dense_resistance` referans fonksiyonu ilk denemede `np.linalg.pinv` (SVD-tabanlı) kullanıyordu; bu, ağaç-benzeri alt-graf yapısında yüksek koşul sayısından dolayı ~1e-3 mertebesinde hassasiyet kaybediyordu (sparse çözücü temiz tam sayı hop-mesafeleri veriyordu, SVD tarafı sapıyordu — sparse çözücü doğruydu). Referans, aynı matematiksel olarak kesin grounded-Laplacian indirgemesini yoğun `numpy.linalg.solve` ile hesaplayacak şekilde düzeltildi.

> **Fill-in düzeltmesi:** `splu`'nun varsayılan COLAMD sıralaması bu grafta (birkaç çok-yüksek-dereceli hub düğüm: races/drivers/constructors) feci fill-in üretiyordu — `L_g.nnz`=412.802 iken LU çarpanları `nnz`≈**95 milyon** (460× fill-in), faktörizasyon **317 sn**, sorgu başına **392 ms**. `permc_spec="MMD_AT_PLUS_A"` ile: fill nnz 860.698 (~110× daha az), faktörizasyon **0.41 sn** (773× hızlanma), sorgu başına **2.07 ms** (187× hızlanma) — R_uv sonuçları birebir aynı kaldı (doğruluk korunarak yalnızca performans düzeldi). Bu, D3'ün "sorgu başına ucuz çözüm" hedefini gerçek anlamda karşılıyor; Task 2.2'de binlerce aday çift skorlanacağı için bu düzeltme olmadan pratikte kullanılamazdı.

## Ek doğrulama — Foster'ın Teoremi (tam graf, tüm kenarlar)

Faktörizasyonun bu kadar hızlı sonuçlanması ("çok az kaynak kullandı, emin miyiz?" sorusu üzerine)
kod tabanından tamamen bağımsız, kesin bir matematiksel kimlikle test edildi: **bağlı bir grafta
tüm kenarların effective resistance toplamı tam olarak `n - 1`'e eşittir** (spanning tree sayısıyla
ilişkili spektral graf teorisi sonucu — sparse çözücünün doğru/yanlışlığından habersiz, tamamen
ayrı bir kontrol).

En büyük bağlı bileşendeki **169.421 benzersiz kenarın tamamı** için `R_uv` hesaplanıp toplandı:

| | Değer |
|---|---|
| Düğüm sayısı (n) | 73.989 |
| Beklenen toplam (n−1) | **73.988** |
| Hesaplanan toplam (169.421 kenar) | **73.988,000000** |
| Bağıl hata | **1.38 × 10⁻¹⁵** (float64 makine hassasiyeti) |
| Hesap süresi | 348.9 sn (169K sorgu, ~2 ms/sorgu ile tutarlı) |

Sonuç makine hassasiyetinde tutuyor — sparse çözücüde bir Laplacian/indeks/işaret hatası olsaydı bu
toplam kesinlikle tutmazdı. Hızın "az kaynak kullanılması"ndan kaynaklı bir şüphe kaynağı değil,
seyrek graf + doğru fill-azaltıcı sıralamanın **beklenen sonucu** olduğunun kanıtı.
