# Windows raporu: V0 ana koşuları + Aşama B (rel-f1)

Talimat: `docs/windows_stage_b_v0_runbook.md`. Bu rapor yalnızca olguları kaydeder; skor yorumu yoktur.

## Hazırlık (§3) — 2026-12-15

- **Makine:** DESKTOP-BCQ0BV0, Windows 11 Pro, AMD Ryzen 5 2600X; GPU AMD Radeon RX 9060 XT
  (torch 2.9.1+rocm7.2.1, `torch.cuda` backend).
- **Commit:** `5b155c7` (Hafta 3: Windows talimatı — GPU kontrol koşusu + V0 (rel-f1, rel-trial) ve Aşama B (ara + son)
  tek zincir). Çalışma ağacı temiz; yalnızca izlenmeyen iki eski `results/_smoke_memprobe_rel-trial_*.log` var.
- **Kurulum:** `pip install -e .` rc=0.
- **Testler:** **141 geçti**, 18 uyarı (652 sn).
- `results/v0/` yoktu; `results/stage_b/rel-f1/` altında yalnızca `selections/` vardı.

## Kontrol koşusu (§4) — 2026-12-15

Komut: `scripts/stage_b.py --task driver-position --arm rest+own --seed 1` (log: `results/stage_b_check.log`).

| # | Ölçüt | Sonuç |
|---|---|---|
| 1 | rc = 0 | ✅ |
| 2 | `results/stage_b/rel-f1/driver-position/rest+own/seed1.json` var | ✅ |
| 3 | `meta.device` GPU | ✅ `cuda` |
| 4 | `val_curve` uzunluğu 24, tüm değerler sonlu | ✅ |
| 5 | `injected` train/val/test; `edges_per_example` > 0, `max_per_example` ≤ 10 | ✅ 9,36 / 9,52 / 5,70; max 10 / 10 / 10 |
| 6 | `meta.git.dirty == false` | ✅ (commit `5b155c7`) |

- Süre: `train_seconds` = 937 sn, duvar saati 965 sn. Dosya ana koşunun parçası olarak kaldı.

## Zincir başlatma ve yeniden başlatmalar

- İlk deneme 2026-12-15 23:26:52'de başladı. driver-top3 seed 1 süreci 23:27:34'te ilk epoch'ta `KeyboardInterrupt` ile
  kesildi (pencereye Ctrl+C gitti), ardından süreç takılı kaldı. Pencere kapatıldı, geride süreç kalmadı. Yarım log
  `results/v0/rel-f1/driver-top3.log.1` olarak saklandı. Sonuç dosyası yazılmamıştı.
- Zincir 2026-12-15 23:31:51'de aynı blokla yeniden başlatıldı. Zincir log'unda ilk denemenin END'siz `START` satırı
  duruyor.

## Adım 1 — rel-f1 V0

| Görev | Başlangıç | Bitiş | rc |
|---|---|---|---|
| driver-top3 | 2026-12-15 23:31:51 | 23:35:24 | 0 |
| driver-dnf | 23:35:24 | 23:50:01 | 0 |
| driver-position | 23:50:01 | 2026-12-16 00:07:43 | 0 |

Kabul ölçütleri (`results/v0/rel-f1/<görev>.json`):

| # | Ölçüt | top3 | dnf | position |
|---|---|---|---|---|
| 1 | `runs` 5 eleman (seed 1–5), `seed_isolation` dolu | ✅ | ✅ | ✅ |
| 2 | `git.dirty == false`, `git.consistent == true` | ✅ | ✅ | ✅ |
| 3 | `hyperparams` ve `epochs` config ile aynı | ✅ (4) | ✅ (13) | ✅ (24) |
| 4 | her seed'de `val_curve` uzunluğu = `epochs`, değerler sonlu | ✅ | ✅ | ✅ |
| 5 | `device` GPU | ✅ `cuda` | ✅ `cuda` | ✅ `cuda` |
| 6 | driver-position `clamp == [2.0, 31.0]` | — | — | ✅ |

| Görev | `test_mean` | `test_std_ddof1` | seed başına `best_epoch` (1–5) | seed başına eğitim süresi |
|---|---|---|---|---|
| driver-top3 | 0.792099 | 0.009788 | 4, 4, 2, 3, 3 | ~16 sn |
| driver-dnf | 0.728131 | 0.013891 | 13, 11, 13, 13, 11 | ~149 sn |
| driver-position | 0.577139 | 0.014421 | 16, 23, 24, 20, 20 | ~181 sn |

- `.pt` veya 50 MB üstü dosya yok. Tahminler `results/_preds/rel-f1/<görev>/` altında (312 KB).

## Adım 2 — Aşama B ara aşama (EKSİK, durduruldu)

- Başlangıç 2026-12-16 00:07:43. Zincir 2026-12-16 ~19:22'de kullanıcı tarafından durduruldu (pencere kapatıldı);
  END satırı yok, rc yok. Log `results/stage_b/rel-f1/run_interim.log.1` olarak yeniden adlandırıldı.
- Yarıda kalan koşu: driver-position rest+own_b seed 1 (JSON yazılmadı).
- `report.md` / `summary.json` yazılmadı (adım bitmedi).

| Görev | Biten koşu (JSON) | Ortalama süre (orkestra, sn/koşu) |
|---|---|---|
| driver-top3 | 40 / 40 | 57 |
| driver-dnf | 40 / 40 | 633 |
| driver-position | 5 / 40 (seed 1: full, rest, rest+own [§4 kontrol], rest+joint, rest+random) | full 187, rest 150, rest+random 774, rest+joint 40 520 |

- `BAŞARISIZ` satırı ve Traceback yok. 85 JSON'un hepsinde `meta.device == cuda`, `meta.git.dirty == false`,
  `val_curve` sonlu. Rastgele 3 örnek: `driver-top3/full/seed5`, `driver-top3/rest+joint/seed4`,
  `driver-dnf/rest+joint/seed1` → cuda, dirty=false.
- `meta.git.commit` iki değer alıyor: `5b155c7` ve `1fa1ab7`. `1fa1ab7` zincir sürerken atılan rel-f1 V0 sonuç
  commit'i (yalnızca `results/`, `docs/`, `progress.md`); kod aynı.
- `selections/` değişmedi. `.pt` veya 50 MB üstü dosya yok.

### Sorun: driver-position rest+joint seed 1 — GPU belleği taştı, sonuç geçersiz

- Koşu 07:54'te başladı; epoch 10'a 08:02:48'de ulaştı, sonra ~11 saat log'a satır yazmadı. Toplam 40 491 sn eğitim
  (aynı görevde rest+own 937 sn), sürücüye göre "çıkış 0, tamam".
- 08:52'deki ölçüm (Windows performans sayaçları): süreç GPU'nun 7,2 GB ayrılmış belleğini doldurmuş, ayrıca
  **8,1 GB paylaşılan (sistem RAM'i) GPU belleği** kullanıyordu. Boş RAM ~1 GB, boş commit ~1 GB; sistem çok
  yavaşlamıştı. GPU: AMD Radeon RX 9060 XT (8 GB), ROCm 7.2.1.
- `val_curve`: epoch 1–10 normal azalıyor (1,039 → 0,5544); **epoch 11–24 bit düzeyinde aynı** (0,5544136919925513).
  `best_epoch` = 10. **`test_metrics.nmae` = 9,35 × 10²⁷.** Aynı seed'de rest+own test nmae 0,547.
- Dosya `results/stage_b/rel-f1/driver-position/rest+joint/seed1.json` olarak yazıldı ve sürücü onu "tamam" sayar;
  yeniden başlatmada atlanır. **Dokunulmadı**; ne yapılacağına MacBook'ta karar verilecek.
- driver-position'da kalan joint / joint_b koşuları (9 adet) aynı belleği aşma riskini taşıyor. Bu yüzden zincir
  durduruldu; joint kolları için çözüm (ayar ya da başka bir makine) MacBook'ta belirlenecek.
- Not: `injected` istatistikleri rest+own ile aynı (örnek başına ~9,4 kenar, max 10); bellek farkının kaynağı bu
  raporda ölçülmedi.

## Mac incelemesi (2026-12-16)

- **Karantina:** `driver-position/rest+joint/seed1.json` → `results/stage_b/rel-f1/_invalid/` (README'de neden).
  Orkestra yeniden başlatılınca bu koşuyu baştan yapar.
- **Koruma:** sürücü artık sonucu yazmadan önce denetliyor (`rewiring.eval.run_sanity`): sonlu olmayan veya çıkış
  aralığı (sigmoid [0,1] / regresyon clamp) dışındaki tahmin, sonlu olmayan metrik ya da art arda >2 epoch bit bit
  aynı val skoru → sonuç `_invalid/` altına, çıkış kodu 3, orkestra BAŞARISIZ sayar. Bu koşu iki ölçütten de düşerdi.
- **Geriye dönük tarama:** pilot (615 koşu), eski sampler'lı pilot (541), V0 ve Aşama B'nin diğer 84 sonucunda aynı
  iz yok: plato, sonlu olmayan değer, yavaş epoch (>5× medyan) yok. Pilotun GPU tepe belleği en çok 3,86 GB
  (enjeksiyonsuz). Zincir boyunca koşu sürelerinde birikme yok; bozulma bu koşuda epoch 10'dan sonra aniden başladı.
- **Bellek sondası (Mac CPU, driver-position seed 1, 1 epoch, karara girmez):**

| Kol | Train batch düğüm ort / max | Train batch kenar ort / max | Eval batch düğüm max | Tepe RSS (GB) |
|---|---|---|---|---|
| rest | 32 671 / 36 587 | 70 090 / 78 416 | 51 630 | 3,53 |
| rest+own | 251 321 / 266 919 | 292 468 / 311 396 | 312 205 | 7,64 |
| rest+joint | 246 881 / 261 538 | 288 642 / 306 606 | 317 140 | 7,32 |
| rest+random | 178 622 / 192 083 | 219 786 / 236 323 | 243 977 | 7,21 |
| rest+own_b | 234 093 / 249 307 | 281 898 / 300 695 | 267 524 | 6,92 |
| rest+joint_b | 232 113 / 245 142 | 277 555 / 295 277 | 302 151 | 7,34 |

  Joint, own'dan büyük alt graf örneklemiyor; own Windows'ta iki kez (kontrol + ara aşama) sorunsuz bitti. Enjeksiyon
  her kolda batch alt grafını ~7,5× büyütüyor: eklenen `races`/`constructors` düğümleri 1. adım frontier'ına katılıp
  kendi komşuluklarını getiriyor. Yani tüm enjeksiyonlu kollar 8 GB kartta aynı sınıra yakın; joint'e özgü bir neden
  görünmüyor. GPU tepe belleği ölçülmedi (Mac'te MPS boş kenar tiplerinde çalışmıyor).

## Hatalar

- Python hatası yok.
- Kesintiler: (1) ilk zincir denemesi Ctrl+C (yukarıda); (2) Aşama B ara aşama, driver-position rest+joint bellek
  taşması sonrası kullanıcı tarafından durduruldu.
