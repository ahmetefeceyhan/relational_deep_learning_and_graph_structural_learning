# Windows ajanı için görev notları: bellek ölçümü ve rel-f1 pilotu

> **Güncelleme 2026-11-16:** §4 bellek ölçümü yapıldı (`docs/windows_pilot_report.md`, kapı geçmedi). Sonucuna göre
> `bs=1024` aday kümesinden çıkarıldı (`docs/pilot_protocol.md` §10a); kalan tüm adaylar 8 GB'a sığıyor.
> **Şimdi yapılacak:** §3 (pull + pytest) → §4'ü ATLA → §5 pilotu doğrudan başlat → §7'ye göre commit'le.
> Raporu yeni dosyaya değil, mevcut `docs/windows_pilot_report.md`'nin sonuna "Pilot" başlığıyla ekle.
> Pilotta `plan.json`'daki `b1_bs_lr` adaylarının 12 (bs ∈ {128, 256, 512} × 4 lr) olduğunu doğrula; değilse başlatma, dur.

Bu belge tek başına yeterli olacak şekilde yazıldı. Önceki iş (`docs/windows_agent_runbook.md`) tamamlandı;
oradaki ortam bu makinede hazır (`docs/windows_env_report.md`). Sırayla uygula.

## 1. Bağlam ve görevin

`rewiring/` altında ilişkisel veritabanı grafları üzerinde GNN çalışması var. Pilot, V0 baseline için eğitim
hiperparametrelerini (bs, lr, epoch, fanout, channels, aggr, temporal) önceden yazılmış bir kuralla seçer.
Kural ve aday kümeleri `docs/pilot_protocol.md`'de ön-kayıtlıdır. Pilot sonuçları bir kez yazılınca dondurulur.

Bu makinenin GPU'su **8 GB** (belgelerde önce 16 GB yazıyordu). Bu yüzden pilottan önce en ağır adayların
belleğe sığıp sığmadığı ölçülür.

**Görevin:**
1. Güncelle, testleri koş (§3).
2. Bellek ölçümünü koş ve kapıyı uygula (§4). Kapı geçmezse **dur**.
3. Kapı geçerse rel-f1 pilotunu üç görev için sırayla başlat ve izle (§5).
4. Her görev bitince sonuçlarını commit'le (§7).

**Kapsam dışı (kesin):**
- `rewiring/src`, `rewiring/scripts`, `rewiring/configs`, `rewiring/tests`, `rewiring/docs/pilot_protocol.md` ve
  `legacy/` altındaki hiçbir dosyayı değiştirme. Config'te değer, aday ya da seed değiştirmek ön-kaydı bozar.
- `results/pilot/` altındaki hiçbir dosyayı silme, taşıma, elle düzenleme. Sürücü kesilirse aynı komutla devam eder.
- Pilot skorlarını yorumlama, "daha iyi" ayar önerme. Yalnızca raporla.
- Test split'i hiçbir şekilde yükleme veya değerlendirme.

## 2. Önemli kurallar

- Tüm komutlar `rewiring/` içinde ve depo kökündeki venv ile: `..\.venv\Scripts\python.exe`.
- Kod hatası (Python istisnası, `KeyError`, NaN, ROCm'e özgü hata) görürsen **düzeltme**: kök nedeni araştır,
  rapora yaz, o görevi durdur.
- Makinenin uyku/hazırda bekleme ayarı uzun koşuyu keser. Pilotu başlatmadan önce kullanıcıdan uykuyu kapatmasını
  iste (sistem ayarını kendin değiştirme). `powercfg /requests` ile durum gösterilebilir.
- Başka süreçleri öldürme, global Python'a ya da sisteme bir şey kurma.

## 3. Hazırlık ve testler

```powershell
git status                       # temiz olmalı; değilse kullanıcıya sor
git pull --ff-only origin master
git log -1 --format="%h %s"      # rapora yaz
cd rewiring
..\.venv\Scripts\python.exe -m pip install -e .
..\.venv\Scripts\python.exe -m pytest tests -q
```

Beklenen: **49 geçti** (`PYTHONUTF8` olmadan; UTF-8 test hatası düzeltildi). Kalırsa çıktıyı rapora yaz ve dur.

## 4. Bellek ölçümü (kapı)

```powershell
..\.venv\Scripts\python.exe scripts/pilot/rel-f1/driver_top3.py --config configs/pilot_memprobe.yaml
```

8 adayı (bs ∈ {512, 1024} × fanout ∈ {128, 256} × channels ∈ {128, 256}) seed 1 ile prob eder, sığarlarsa 2 adımlık
kısa eğitim yapar. ~10–15 dk. Çıktı: `results/_smoke_memprobe/rel-f1/driver-top3/` (git'e girmez).
Skorları anlamsızdır, kullanma.

Her aday için `blocks/m1_worst_case/probe/<aday>/result.json` ve `verdict.json` dosyalarından şu tabloyu çıkar:
aday, `peak_dev_gb`, `device_total_gb`, `sampled_nodes_max`, `secs_per_step_median`, `peak_rss_gb`, `feasible`, `reason`.

**Kapı kuralı:**
- Çıkış kodu **0** ve 8 adayın hepsi `feasible: true` → §5'e geç.
- Çıkış kodu **3** (en az bir aday sığmadı, blok "deferred") veya herhangi bir aday `feasible: false` → **pilotu
  başlatma.** Tabloyu rapora yaz, commit'le (§7), kullanıcıya bildir ve dur. Aday kümesi kararı Mac oturumunda
  verilecek.
- Diğer çıkış kodları (2, 4) → §6.

## 5. Pilot

Üç görev sırayla, `configs/pilot.yaml` ile (varsayılan; `--config` verme):
`driver_top3.py` → `driver_dnf.py` → `driver_position.py`.

Agent oturumun kapanınca koşu ölmesin diye ayrı bir PowerShell penceresinde başlat. Zincir, bir görev 0 dışında bir
kodla biterse durur:

```powershell
$py = (Resolve-Path ..\.venv\Scripts\python.exe).Path
$cmd = "Set-Location '$PWD'; " +
  "& '$py' scripts/pilot/rel-f1/driver_top3.py; `$c1=`$LASTEXITCODE; Write-Host ""top3 rc=`$c1""; " +
  "if (`$c1 -eq 0) { & '$py' scripts/pilot/rel-f1/driver_dnf.py; `$c2=`$LASTEXITCODE; Write-Host ""dnf rc=`$c2"" } " +
  "if (`$c1 -eq 0 -and `$c2 -eq 0) { & '$py' scripts/pilot/rel-f1/driver_position.py; Write-Host ""position rc=`$LASTEXITCODE"" }"
Start-Process powershell -ArgumentList '-NoExit', '-Command', $cmd
```

Görev başına çıktı: `results/pilot/rel-f1/<görev>/` (`report.md` her 4 koşuda güncellenir; `state.json` anlık durum;
`driver.log` insan-okur günlük). Görev başına ~135 koşu var; süre birkaç saatten bir güne kadar olabilir. İlk ROCm
adımı soğuk derleme yüzünden yavaştır, bu yüzden sürücünün ilk süre tahmini abartılı çıkar; normaldir.

**İzleme** (ara ara, sık değil): `state.json`, `driver.log`'un son satırları, `report.md`'deki blok tablosu.
GPU'nun kullanıldığını bir kez doğrula (`Get-Counter '\GPU Engine(*engtype_Compute*)\Utilization Percentage'`).

**Çıkış kodları:** 0 tamam · 2 koşu hatası · 3 bellek nedeniyle erteleme · 4 sürücü hatası · 5 ön-kayıt koruması ·
130 kesinti.

| Kod | Ne yap |
|---|---|
| 0 | Görevi commit'le (§7); zincir sonrakine geçer. |
| 3 | Bir blokta aday sığmadı (pilotta bellek kapısını geçen adaylar için beklenmez; RAM bekçisi de olabilir). `decision.json` içindeki `deferred` nedenini rapora yaz, commit'le, dur. Yeniden başlatma. |
| 2 | `state.json`'daki `failed` listesini ve ilgili koşuların `status.json` (`kind`, `stage`, `exc_type`, `message`), `stderr.log`, `fault.log` kısmını rapora yaz. Neden ortamsa (bellek dalgalanması, sürücü çökmesi, uyku) ortamı düzelt ve **aynı komutla bir kez** yeniden başlat. Python istisnasıysa dur. |
| 4, 5 | Hiçbir şeyi değiştirmeden dur, `driver.log` sonunu rapora yaz. |
| 130 / pencere kapandı / makine uyudu | Aynı komutla yeniden başlat; biten koşular atlanır. |

## 6. Hata olursa (genel)

Ortam sorunu (eksik paket, indirme) → düzelt, rapora yaz, yeniden koş. Kod/mantık hatası → düzeltme, rapora yaz,
dur. Aynı hata iki denemeden sonra sürüyorsa dur. Yerel çökmede (negatif ya da `0xC0000...` çıkış kodu)
`fault.log` ve Windows olay günlüğünü rapora ekle.

## 7. Kaydedilecekler ve commit

**Rapor:** `rewiring/docs/windows_pilot_report.md`. Başlıklar:
- Tarih, commit, makine
- pytest sonucu
- Bellek ölçümü tablosu (§4) ve kapı sonucu
- Görev başına: başlangıç/bitiş zamanı, çıkış kodu, blok durumları ve seçilen değerler (`report.md`'deki blok
  tablosundan aynen; yorum yok), toplam süre, tepe GPU belleği
- Hatalar, yeniden başlatmalar ve yapılanlar; çözülmeyenler

**Commit'lenecekler (yalnızca bunlar, dosyaları tek tek ekle; `git add -A` kullanma):**
1. `rewiring/docs/windows_pilot_report.md`
2. `rewiring/results/pilot/rel-f1/<görev>/` — biten (ya da durmuş) görevin tüm klasörü. `.pt` veya 50 MB üstü dosya
   varsa ekleme, rapora yaz. Klasörü olduğu gibi ekle; dosyaları düzenleme.
3. `rewiring/docs/windows_memprobe/`: `results/_smoke_memprobe/rel-f1/driver-top3/` kopyası (kapı sonucu ne olursa olsun).
4. `rewiring/progress.md`: "Kayıtlar" bölümünün en üstüne kısa bir kayıt (tarih, yapılan, sonuç, açık uçlar). Üstteki
   plan şemasını değiştirme.

Commit'leri ayır:
- Bellek ölçümü: `Hafta 1: Windows 8 GB bellek ölçümü`
- Her görev bitince: `Hafta 1: rel-f1/<görev> pilotu` (rapor ve `progress.md` güncellemesi aynı commit'te)

`master`'a commit at. **Kullanıcı açıkça söylemeden `git push` yapma**; her commit'ten sonra push gerektiğini söyle.
Koşu sürerken `results/pilot/` altındaki yarım klasörü commit'leme; yalnızca görev 0, 3 veya kalıcı 2 ile bittiyse.

## 8. Bitince

Kullanıcıya kısaca bildir: kapı sonucu, her görevin durumu (bitti/durdu ve neden), push edilmesi gereken commit'ler.
Pilot skorlarından çıkarım yapma; inceleme MacBook'taki oturumda yapılacak.
