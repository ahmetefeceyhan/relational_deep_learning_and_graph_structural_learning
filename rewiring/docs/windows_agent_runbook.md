# Windows ajanı için görev notları: ortam doğrulama ve duman testi

> **Tamamlandı (2026-11-16, `docs/windows_env_report.md`).** Sıradaki iş: `docs/windows_pilot_runbook.md`.

Bu belge tek başına yeterli olacak şekilde yazıldı. Sırayla uygula, bitince §7'deki raporu yaz ve dur.

## 1. Bağlam ve görevin

Repo iki bölümden oluşur: `legacy/` dondurulmuş arşivdir, dokunma. Aktif çalışma `rewiring/` altındadır:
ilişkisel veritabanı grafları üzerinde GNN için görev-güdümlü rewiring.

Geliştirme bir MacBook'ta yapıldı. Hiperparametre pilotu ise bu makinede koşacak (Windows 11, Ryzen 5 2600X,
RX 9060 XT **8 GB**, native Windows ROCm 7.2.1). Hat bu makinede hiç denenmedi.

**Görevin:** ortamı doğrulamak, testleri ve pilot duman testini bu makinede koşmak, sonucu raporlamak.

**Kapsam dışı:**
- Gerçek pilotu koşma (`configs/pilot.yaml` kullanılmayacak). Sonuçları bir kez yazılınca dondurulur ve
  kullanıcı önce incelemek istiyor.
- `rewiring/src`, `rewiring/scripts`, `rewiring/configs`, `rewiring/tests` ve `legacy/` altındaki hiçbir
  dosyayı değiştirme. Kod hatası bulursan düzeltme; §6'ya göre raporla ve dur.
- Duman testi skorlarından hiperparametre çıkarımı yapma. Bu skorlar protokol sonucu değildir.

## 2. Bilmen gereken son değişiklikler

Eski kodda sayısal sütundaki NaN, ilk eğitim adımında sütunun ağırlığını kalıcı olarak NaN yapıyor ve sütun
sessizce modelden düşüyordu. Şimdi `rewiring/src/rewiring/data/missing.py` medyan/mod doldurma ve eksiklik
göstergesi uyguluyor (`strategy: median_mode_mask`). Ayrıntı: `rewiring/docs/missing_values.md`.

Materialize cache'i `.cache/relbench_examples/rel-f1/materialized_median_mode_mask_<parmak_izi>/` altına yazılır.
Eski `materialized/` dizinine dokunma; `legacy/.cache` bu işin dışında.

## 3. Hazırlık

Tüm komutlar depo kökündeki venv ile çalışır; global Python'da çelişkili torch kurulumları var, kullanma.
Git çalışma ağacı temiz olmalı, değilse kullanıcıya sor.

```powershell
git status
git pull --ff-only origin master
git log -1 --format="%h %s"     # Rapora yaz
.venv\Scripts\python.exe -m pip install -e rewiring/
```

`.venv` yoksa ya da ROCm torch kurulu değilse `requirements.txt` başındaki AMD wheel adreslerini kullan ve
kurulumu rapora yaz. Uzun yol hatasında `LongPathsEnabled` ayarı için kullanıcıya başvur (yönetici işlemi).

## 4. Ortam doğrulama

```powershell
.venv\Scripts\python.exe -m pip show pytorch-frame relbench torch_geometric torch
.venv\Scripts\python.exe -c "import torch, torch_frame, relbench; print(torch.__version__, torch_frame.__version__, relbench.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

| Kontrol | Beklenen |
|---|---|
| `torch` | `2.9.1+rocm7.2.1` |
| `torch.cuda.is_available()` | `True`, cihaz RX 9060 XT |
| `pytorch-frame` | `0.3.0`, `import torch_frame` çalışıyor |
| `relbench` | `3.0.1` |
| `torch_geometric` | `2.8.0.post1` |

**Paket tuzağı:** `legacy/results/env_setup.md` bu makinede `torch_frame 1.7.5` gösteriyor. Bu PyPI'daki
alakasız paket olabilir; doğrusu `pytorch-frame`'dir. `pip list` içinde `torch-frame`/`torch_frame` adıyla ayrı
bir paket görürsen ya da sürüm 0.3.0 değilse kaldırıp değiştirmeden önce kullanıcıya sor, çünkü legacy
koşularının hangi sürümle yapıldığı bu bilgiye bağlı. Bulduğunu olduğu gibi rapora yaz.

`pip` ile sürüm değiştirdiysen rapora eski ve yeni sürümü yaz.

## 5. Testler ve duman testi

Komutları `rewiring/` içinde çalıştır.

**5.1. Testler**
```powershell
cd rewiring
..\.venv\Scripts\python.exe -m pytest tests -q
```
Beklenen: 49 test geçer. `.cache/relbench_examples/rel-f1` henüz yoksa 37 geçer ve gerçek veri kullanan 12 test
atlanır; bu durumda 5.2'den sonra tekrar koş.

**5.2. Duman testi**
```powershell
..\.venv\Scripts\python.exe scripts/pilot/rel-f1/driver_top3.py --config configs/pilot_smoke.yaml
```
Çıktı: `rewiring/results/_smoke/rel-f1/driver-top3/` (git'e girmez). Mac'te ~5 dakika sürdü. Burada ilk koşu
veriyi ve GloVe'u indirip cache üreteceği için daha uzun sürebilir. Koşu sırasında GPU'nun gerçekten
kullanıldığını doğrula:
```powershell
Get-Counter '\GPU Engine(*engtype_Compute*)\Utilization Percentage'
```
(`rocm-smi` Windows'ta yok. Sayaç adı tutmazsa `engtype_` filtresini kaldır.)

**Çıkış kodları:** 0 tamam · 2 koşu hatası · 3 bellek nedeniyle erteleme · 4 sürücü hatası · 5 ön-kayıt
koruması · 130 kesinti. Bir koşunun logları:
`blocks/<blok>/runs/<aday>/seed<N>/{events.jsonl,status.json,stderr.log,fault.log}`.

**5.3. Kabul ölçütleri**

Şunları `results/_smoke/rel-f1/driver-top3/` altındaki dosyalardan oku, tahmin etme:

| # | Ölçüt | Mac referansı | Nereden |
|---|---|---|---|
| 1 | Çıkış kodu 0, her iki blok `decided` | aynı | süreç, `blocks/*/decision.json` |
| 2 | Tüm koşular `done`, `diverged` yok | 12/12 | `status.json`, `result.json` |
| 3 | Hiçbir koşuda `nonfinite_grads` yok | 0 | `events.jsonl` |
| 4 | `env` olayında `device` = `cuda` (CPU'ya sessiz düşüş yok) | `mps` | `events.jsonl` |
| 5 | `missing_plan.plan.fingerprint` = **`9b56e5a226bb`** | aynı | `events.jsonl` |
| 6 | Doldurma değerleri aşağıdakilerle aynı | aynı | `events.jsonl` |
| 7 | `env` olayında `git.dirty` = `false` | `false` | `events.jsonl` |

Beklenen doldurmalar: `circuits.alt=129.5`; `results`: `number=16`, `position=7`, `milliseconds=6032864`,
`fastestLap=28`, `rank=10`. `dropped`, `post_cutoff_only` ve `uncovered` boş olmalı.

Ölçüt 5 veya 6 tutmazsa iki makine aynı öznitelikleri üretmiyor demektir: bu kritik bir bulgudur, pilota
geçilemez. Farkı `plan` içeriğiyle birlikte raporla.

**Skorlar için not:** Mac'te ilk epoch val AUROC değerleri `bs512_lr0.005` için seed1 0,7796, seed2 0,7064 idi.
Farklı torch sürümü ve cihaz nedeniyle birebir tutması beklenmez. Bu değerleri yalnızca rapora yaz; 0,5
civarında kalma, 0,95 üstüne çıkma ya da seed'ler arası aşırı fark görürsen ayrıca işaretle.

## 6. Hata olursa

1. Durum kodunu, `status.json` içindeki `kind`, `stage`, `exc_type`, `message` alanlarını, `stderr.log` ve
   `fault.log`'un ilgili kısmını rapora aynen kopyala.
2. Ortam sorunuysa (eksik paket, indirme, uzun yol) düzelt, ne yaptığını rapora yaz, duman testini yeniden koş.
   Yeniden koşmadan önce başarısız çıktıyı `results/_smoke_failed_<n>/` altına taşı (git'e girmez);
   `results/_smoke/` kalırsa sürücü eski durumdan devam eder.
3. Kod veya mantık hatasıysa (`KeyError`, ROCm'e özgü tip hatası, NaN vb.) **düzeltme**. Kök nedeni araştır,
   rapora yaz ve dur. Aynı hata iki denemeden sonra sürüyorsa da dur.
4. Yerel çökmede (negatif ya da `0xC0000...` çıkış kodu) `fault.log` ve Windows olay günlüğünü rapora ekle.

Bu makinenin diğer işlerini bozacak hiçbir şey yapma: sistem ayarı değiştirme, başka süreçleri öldürme, global
Python'a paket kurma, sürücü güncelleme. Gerekiyorsa kullanıcıya sor.

## 7. Kaydedilecekler ve commit

**Commit'lenecekler (yalnızca bunlar):**

1. `rewiring/docs/windows_env_report.md`: aşağıdaki başlıklarla rapor.
2. `rewiring/docs/windows_smoke/`: `results/_smoke/rel-f1/driver-top3/` klasörünün kopyası (Mac'te ~700 KB).
   İncelemede buradan okunacak. `.pt` dosyası varsa dışarıda bırak.
3. `rewiring/progress.md`: "Kayıtlar" bölümünün en üstüne kısa bir kayıt. Tarih, yapılan iş, sonuç, açık uçlar.
   Üstteki plan şemasını değiştirme.
4. Yalnızca kurulum sırasında gerçekten gerekli olduysa `requirements.txt`; nedenini rapora yaz.

**Commit'lenmeyecekler:** `.cache/`, `.venv/`, `results/_smoke*`, başka her şey. `git add -A` kullanma, dosyaları
tek tek ekle. `git status` çıktısında başka bir değişiklik görürsen commit'lemeden kullanıcıya sor.

**Rapor başlıkları (`windows_env_report.md`):**
- Tarih, commit (duman testinin koştuğu), makine
- Paket sürümleri; `torch_frame` tuzağının sonucu
- Ortamda yapılan değişiklikler (eski → yeni)
- pytest sonucu (sayılarla)
- §5.3 tablosu: ölçüt, beklenen, gözlenen, geçti/kaldı
- Duman testi süresi, adım başı süre, tepe GPU belleği (`dev_peak_gb`), tepe RSS, GPU kullanımı gözlemi
- Blok başına val skorları (yalnızca kayıt için)
- Hatalar ve yapılanlar; çözülmeyenler
- Sonuç: **"pilota hazır"** veya **"hazır değil: <neden>"**

**Commit mesajı:**
```
Hafta 1: Windows/ROCm ortam doğrulaması ve duman testi
```
Commit `master`'a atılır. Kullanıcı açıkça söylemeden `git push` yapma; işin bitince push gerektiğini söyle.

## 8. Bitince

Kullanıcıya şunları kısaca bildir: sonuç (hazır/hazır değil), kalan ölçütler, kullanıcının yapması gereken
şey. Gerçek pilotu başlatma: inceleme MacBook'taki oturumda yapılacak.
