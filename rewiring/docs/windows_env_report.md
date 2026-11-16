# Windows/ROCm ortam doğrulaması ve duman testi raporu

`docs/windows_agent_runbook.md` adımlarına göre hazırlandı. Duman testi çıktısının kopyası: `docs/windows_smoke/`.

## Tarih, commit, makine

- **Tarih:** 2026-11-16
- **Commit (duman testi):** `2819b22` (Hafta 1: Windows ajanı için ortam ve duman testi görev notları), `git.dirty = false`
- **Makine:** `DESKTOP-BCQ0BV0`, Windows 11 Pro 10.0.26200, Ryzen 5 2600X (12 mantıksal çekirdek), 17.1 GB RAM,
  AMD Radeon RX 9060 XT (gfx1200), sürücü 32.0.32015.7029, Python 3.12.9 (`.venv`)

> **Donanım farkı:** Runbook bu GPU'yu 16 GB olarak tanımlıyor. Bu makinedeki kart **8 GB'lık sürüm**:
> torch `total_memory = 8.54 GB`, Windows kayıt defteri `qwMemorySize = 7.95 GiB`. Sürücü bütçeyi bu değere göre
> hesapladı (`uygun (1.09/8.5 GB)`). Bütçe `probe_max_device_mem_frac × cihaz toplamı` olarak tanımlandığı için
> config değişikliği gerekmiyor, ancak pilotta büyük batch ve büyük veri setleri için tepe bellek sınırı yarıya iniyor.

## Paket sürümleri

| Paket | Beklenen | Gözlenen |
|---|---|---|
| torch | 2.9.1+rocm7.2.1 | 2.9.1+rocm7.2.1 |
| torch.cuda.is_available() | True, RX 9060 XT | True, AMD Radeon RX 9060 XT |
| pytorch-frame | 0.3.0 | 0.3.0 (`import torch_frame` çalışıyor) |
| relbench | 3.0.1 | 3.0.1 |
| torch_geometric | 2.8.0.post1 | 2.8.0.post1 |

Diğerleri: torchvision 0.24.1+rocm7.2.1, torchaudio 2.9.1+rocm7.2.1, numpy 2.5.2, pandas 3.0.5.

**`torch_frame` tuzağı:** `pip list` içinde yalnızca `pytorch-frame 0.3.0` var; `torch-frame`/`torch_frame` adıyla
ayrı bir paket **yok**. Paket kaldırılmadı veya değiştirilmedi. (`legacy/results/env_setup.md`'deki `1.7.5` kaydının
kaynağı bu venv'de görünmüyor.)

## Ortamda yapılan değişiklikler

| Değişiklik | Eski → yeni | Neden |
|---|---|---|
| `pip install -e rewiring/` | → `rewiring 0.0.1` (editable) | Runbook §3 |
| `pip install "matplotlib>=3.9"` (yalnızca `.venv`) | yok → `matplotlib 3.11.2` (+ contourpy 1.4.0, cycler 0.12.1, fonttools 4.68.0, kiwisolver 1.5.1) | `requirements.txt:34`'te tanımlı ama venv'de kurulu değildi; `pilot_report.py` içe aktaramıyordu, rapor üretilemiyordu |

`requirements.txt` değiştirilmedi. Torch ailesi kurulum sonrası değişmeden kaldı. Sistem ayarı ve global Python'a
dokunulmadı.

## pytest sonucu

| Deneme | Sonuç |
|---|---|
| 1 (matplotlib yok) | 47 geçti, 2 kaldı: `ModuleNotFoundError: No module named 'matplotlib'` (ortam) |
| 2 (matplotlib kurulduktan sonra) | **47 geçti, 2 kaldı** (aşağıda) |
| Teşhis: aynı koşu `PYTHONUTF8=1` ile (yalnızca o süreç) | 49 geçti |

`.cache/relbench_examples/rel-f1` zaten vardı, yani hiçbir test atlanmadı.

**Kalan 2 hata, test kodunda Windows'a özgü bir kodlama hatası (düzeltilmedi):**

- `tests/test_pilot_driver.py::test_end_to_end_decision_report_and_frozen_guard`: `assert "b1" in report and "★" in report`
- `tests/test_pilot_driver.py::test_probe_infeasible_defers_block`: `assert "ERTELENDİ" in (p.dir / "report.md").read_text()`

Kök neden: `pilot_report.py:368` raporu `encoding="utf-8"` ile yazıyor, test ise `tests/test_pilot_driver.py:125`
ve `:144`'te `read_text()` ile kodlama vermeden okuyor. Windows'ta varsayılan kodlama cp1254 olduğu için içerik
bozuluyor (`— → â€”`) ve `★`/`İ` aranırken bulunamıyor. Aynı dosyada `:19`, `:23`, `:58`, `:74`, `:106` de kodlama
vermiyor (şu an ASCII olduğu için sorun çıkarmıyor). **Üretim kodu etkilenmiyor**: `src/` altındaki bütün dosya
yazma/okuma çağrıları `encoding="utf-8"` kullanıyor ve duman testi raporu doğru üretildi.
Önerilen düzeltme (Mac oturumuna bırakıldı): bu `read_text()`/`write_text()`/`open()` çağrılarına `encoding="utf-8"` eklemek.

Not: `scripts/run_baseline.py:345` de sonuç dosyasını kodlama vermeden açıyor; içerik ASCII dışıysa Windows'ta aynı
sorun çıkabilir (bu iş kapsamında denenmedi).

## §5.3 kabul ölçütleri

Komut: `..\.venv\Scripts\python.exe scripts/pilot/rel-f1/driver_top3.py --config configs/pilot_smoke.yaml`
(`PYTHONUTF8` ayarlanmadan, runbook'taki haliyle).

| # | Ölçüt | Beklenen | Gözlenen | Sonuç |
|---|---|---|---|---|
| 1 | Çıkış kodu 0, iki blok `decided` | 0, 2/2 | 0; `b1_bs_lr` ve `b5_temporal` `decided` | geçti |
| 2 | Tüm koşular `done`, `diverged` yok | 12/12 | 12/12 `done` (4 prob + 8 eğitim), `diverged=false` (8/8 eğitim) | geçti |
| 3 | `nonfinite_grads` yok | 0 | 0 (12 koşunun `events.jsonl`'ü) | geçti |
| 4 | `env.device` = `cuda` | cuda | 12/12 `cuda`, `AMD Radeon RX 9060 XT` | geçti |
| 5 | `missing_plan.plan.fingerprint` | `9b56e5a226bb` | `9b56e5a226bb` (12 koşuda tek plan) | geçti |
| 6 | Doldurma değerleri | aşağıda | birebir aynı | geçti |
| 7 | `env.git.dirty` | false | 12/12 false | geçti |

Ölçüt 6 ayrıntısı: `circuits.alt=129.5`; `results`: `number=16`, `position=7`, `milliseconds=6032864`,
`fastestLap=28`, `rank=10`. `dropped={}`, `post_cutoff_only={}`, `uncovered={}`. `train_cutoff = 2005-01-01`,
`strategy = median_mode_mask`. İki makine aynı öznitelikleri üretiyor.

## Süre, bellek, GPU kullanımı

- **Toplam süre:** 506 sn (~8,4 dk), Mac'te ~5 dk. Veri ve cache zaten vardı; indirme olmadı.
- **Koşu başı duvar süresi:** eğitim seed'leri 26,5–33,7 sn; problar 30–38 sn, ilk prob 107 sn.
- **Adım başı süre:** ısınmış adım ~0,21 sn (prob 2. adım). Her seed ayrı süreçte koştuğu için ilk adım her
  seferinde ısınma içeriyor: eğitimde ilk epoch'un 3 adımı için `train_secs` 4,3–5,1 sn. **İlk prob, ilk adımda 48,5 sn/adım**
  ölçtü (soğuk ROCm çekirdek derleme cache'i); sonraki problar 4,1–6,3 sn. Bu yüzden sürücü ilk aday için seed başı
  ~7,3 dk tahmin etti (gerçekte ~0,5 dk). Pilotun ilk süre tahmini abartılı çıkabilir; karar mantığını etkilemiyor.
- **Tepe GPU belleği (`dev_peak_gb`):** 1,11 GB (8,54 GB'ın %13'ü).
- **Tepe RSS:** 2,05 GB. Sistemde koşu sırasında boş RAM ~4,8–6,2 GB / 17,1 GB, boş swap ~34 GB.
- **GPU kullanımı:** `\GPU Engine(*engtype_Compute*)` sayacı prob aşamasında (veri hazırlığı, ısınma) 0 gösterdi.
  Eğitim sırasında worker sürecinin `engtype_compute 0` motorunda %4–21 kullanım görüldü. Isınmış adımın 0,21 sn olması
  ve `dev_alloc` değerleri GPU'nun gerçekten kullanıldığını doğruluyor. Kullanım oranının düşük olması küçük graf ve CPU
  tarafındaki komşu örneklemesinin baskın olmasıyla tutarlı. CPU'ya sessiz düşüş yok.

## Blok başına val skorları (yalnızca kayıt için, protokol sonucu değil)

Val ROC-AUC, 2 seed, epoch başına 3 optimizer adımı. `b1_bs_lr` 3 epoch, `b5_temporal` 1 epoch koştu.

**b1_bs_lr** (epoch başına skor; aday skoru = seed başına en iyi epoch, `decision.json` `stats`):

| Aday | seed | E1 | E2 | E3 | aday skoru |
|---|---|---|---|---|---|
| bs512_lr0.005 (seçildi) | 1 | 0,8081 | 0,7729 | 0,7640 | 0,8081 |
| | 2 | 0,6800 | 0,7598 | 0,7699 | 0,7699 |
| bs512_lr0.001 | 1 | 0,7255 | 0,7402 | 0,7748 | 0,7748 |
| | 2 | 0,5856 | 0,7069 | 0,7320 | 0,7320 |

Ortalama ± std: lr0.005 0,7890 ± 0,0270; lr0.001 0,7534 ± 0,0303. Karar: `bs512_lr0.005`, 1-SE kuralıyla
eşit aday yok. Epoch kararı: E1, E2 ve E3 1-SE içinde eşit, en ucuzu E1 seçildi → `epochs: 1`.

**b5_temporal** (1 epoch, taban bs512/lr0.005):

| Aday | seed1 | seed2 | ortalama ± std |
|---|---|---|---|
| templast (seçildi) | 0,8700 | 0,7960 | 0,8330 ± 0,0523 |
| tempuniform | 0,8081 | 0,6800 | 0,7441 ± 0,0906 |

Mac referansı (`bs512_lr0.005`, ilk epoch): seed1 0,7796, seed2 0,7064. Windows: 0,8081 / 0,6800.

İşaretler:
- 0,5 civarında kalan veya 0,95'i geçen skor yok.
- İlk epoch'ta seed'ler arası fark Mac'tekinden büyük: `bs512_lr0.005` için 0,128 (Mac'te 0,073), `bs512_lr0.001` için
  0,140. E3'te fark 0,006'ya iniyor. Yalnızca birkaç optimizer adımı olduğu için hata sayılmadı, inceleme için not edildi.
- Tekrarlanabilirlik: `tempuniform` adayı, `b1` kazananının ilk epoch'uyla aynı yapılandırma. seed1 bit bit aynı
  (0,8081202630), seed2'de 1e-5 mertebesinde fark var (0,6799824 / 0,6799914). GPU'da küçük bir determinizm eksikliği var, çoğaltma
  doğru çalışıyor.

## Hatalar ve yapılanlar

1. **`matplotlib` venv'de eksikti** (ortam): `.venv`'e kuruldu; testler yeniden koşuldu. Çözüldü.
2. **Testlerde UTF-8 kodlama hatası** (kod, yalnızca testler): düzeltilmedi (runbook §1/§6.3). `PYTHONUTF8=1` ile
   49/49 geçtiği gösterildi. **Çözülmedi, Mac oturumunda düzeltilecek.**
3. **GPU 8 GB, 16 GB değil** (donanım/belge farkı): kod değişikliği gerekmiyor; runbook ve pilot planındaki bellek
   varsayımları gözden geçirilmeli.

Duman testinde hata, yeniden deneme veya yerel çökme olmadı; `results/_smoke_failed_*` oluşturulmadı.

## Sonuç

**Pilota hazır.** Ortam, cihaz ve öznitelik üretimi (parmak izi + doldurmalar) Mac ile birebir aynı; duman testi
7/7 ölçütten geçti. Pilottan önce kullanıcının karar vermesi gerekenler:
(a) `tests/test_pilot_driver.py` kodlama düzeltmesi (pytest Windows'ta şu an 47/49);
(b) GPU'nun 8 GB olmasının pilot planına etkisi.
