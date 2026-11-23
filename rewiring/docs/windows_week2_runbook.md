# Windows ajanı için görev notları: Hafta 2 — skorlama profili + rel-trial bellek ölçümü

Bu belge tek başına yeterli olacak şekilde yazıldı. Ortam hazır (`docs/windows_env_report.md`), rel-f1 V0 koşusu
bitti ve commit'lendi (`docs/windows_v0_report.md`). Sırayla uygula.

## 1. Bağlam ve görevin

**A. Skorlama profili.** Legacy deneyde shortcut skorlama hattı (k=3 aday taraması + ER/semantik skorlama)
rel-trial ve rel-hm'de 4 saatte bitmedi; darboğazın hangi adımda olduğu hiç ölçülmedi. Hat `rewiring/`'e taşındı
(legacy ile eşdeğer) ve aşama aşama ölçen bir betik yazıldı. Görevin bu ölçümü koşmak. Bu bir **ölçümdür**:
zaman aşımı, bütçe aşımı ve RAM bekçisi durmaları beklenen **sonuçlardır**, hata değildir.

**B. rel-trial bellek ölçümü.** rel-trial pilotundan önce, en ağır aday köşesinin (bs {512, 1024} × fanout
{128, 256} × channels {128, 256}) 8 GB GPU'ya sığıp sığmadığı ölçülür. Skorlar anlamsızdır. Kapı kararını sen
vermezsin; yalnızca tabloyu raporla.

**Görevin:**
1. Güncelle, testleri koş (§3).
2. Profili koş (§4), ardından bellek ölçümünü koş (§5).
3. Rapor yaz, commit'le (§6–7).

**Kapsam dışı (kesin):**
- `rewiring/src`, `rewiring/scripts`, `rewiring/configs`, `rewiring/tests`, `rewiring/docs/pilot_protocol.md`,
  `results/v0/`, `results/pilot/` ve `legacy/` altındaki hiçbir dosyayı değiştirme.
- Bütçeyi/zaman aşımını/anchor sayılarını değiştirip yeniden koşma, "hızlandırma" önerme, kodu optimize etme.
  Yalnızca raporla.

## 2. Önemli kurallar

- Tüm komutlar `rewiring/` içinde, depo kökündeki venv ile: `..\.venv\Scripts\python.exe`.
- Python istisnası (traceback) görürsen **düzeltme**: kök nedeni araştır, rapora yaz, dur.
- Başlatmadan önce kullanıcıdan **uykuyu kapatmasını ve Windows Update'i duraklatmasını** iste. Sistem ayarını
  kendin değiştirme.
- Profil yüksek RAM/swap kullanabilir; makine yavaşlayabilir. Başka süreçleri öldürme, sisteme bir şey kurma.

## 3. Hazırlık ve testler

```powershell
git status                       # temiz olmalı; değilse kullanıcıya sor
git pull --ff-only origin master
git log -1 --format="%h %s"      # rapora yaz
cd rewiring
..\.venv\Scripts\python.exe -m pip install -e .
..\.venv\Scripts\python.exe -m pytest tests -q
```

Beklenen: **87 geçti** (Mac'te 87/87). rel-f1 cache'i yoksa gerçek veri testleri `skipped` görünür; sayıları rapora
yaz ve devam et. Başarısız test varsa çıktıyı rapora yaz, dur.

## 4. Skorlama profili

```powershell
$env:PYTHONUTF8 = "1"
New-Item -ItemType Directory -Force results\profile\scoring | Out-Null
cmd /c "..\.venv\Scripts\python.exe scripts\profile_scoring.py --config configs\profile\scoring.yaml > results\profile\scoring\orchestra.log 2>&1"
"profile exit=$LASTEXITCODE  $(Get-Date -Format s)"
```

Dört iş sırayla koşar: rel-trial/semantic_topm, rel-trial/er_topm, rel-hm/semantic_topm, rel-hm/er_topm. Her iş ayrı
süreçte ve en fazla 180 dk sürer, yani en kötü durumda toplam ~12 sa. İlk iş rel-trial'ın metin cache'ini üretir.
rel-hm ilk kez indirilecekse `load_db` aşaması indirme süresini de içerir. Bu normaldir.

**İzleme:**
- `Get-Content results\profile\scoring\orchestra.log`: iş başlangıçları ve bitişleri.
- `Get-Content results\profile\scoring\<veri seti>\<filtre>.jsonl -Tail 3`: son aşama, `heartbeat` (geçen süre,
  RSS, boş RAM) ve `progress` (tahmini toplam süre).

**Durum anlamları (hepsi geçerli sonuçtur; yeniden koşma):**

| Orkestra satırı / JSONL son olayı | Anlamı |
|---|---|
| `bitti` / `job_end` (`ok` ya da `stopped_at_<N>_anchors`) | İş tamamlandı; bütçe aşıldıysa büyük anchor sayıları atlandı |
| `ZAMAN AŞIMI` / `job_timeout` | 180 dk doldu; son aşama raporda "kapanmadı" diye görünür |
| `RAM bekçisi durdurdu` / `job_ram_guard` | Boş RAM+swap 1,5 GB altına düştü; süreç kendini durdurdu |
| `ÇÖKTÜ rc=...` / `job_crash` | **Hata.** `<filtre>.log`'un son 60 satırını rapora yaz. Traceback ise dur |

Çıkış kodu yalnızca `job_crash` varsa 1'dir.

**Kesinti olursa** (uyku, Update, elektrik): ortamı düzelt, hiçbir dosyayı silme ve aynı komutu bir kez yeniden
başlat. Önce `orchestra.log`'u `orchestra.log.1` olarak yeniden adlandır. Biten işler atlanır; yarım kalan işin
JSONL'ı `.jsonl.1` olarak saklanır ve iş baştan koşar.

**Kabul ölçütleri:**

| # | Ölçüt |
|---|---|
| 1 | Dört işin her birinin JSONL'ında son olay `job_end`, `job_timeout` ya da `job_ram_guard` |
| 2 | Hiçbir işte `job_crash` yok |
| 3 | `results/profile/scoring/report.md` var ve dört bölüm içeriyor |
| 4 | Her JSONL'ın ilk satırında (`job_start`) `env.git.commit` = §3'te yazdığın commit |

## 5. rel-trial bellek ölçümü (profil bittikten sonra)

```powershell
$env:PYTHONUTF8 = "1"
foreach ($s in "study_outcome", "site_success") {
  cmd /c "..\.venv\Scripts\python.exe scripts\pilot\rel-trial\$s.py --config configs\pilot_memprobe_v2.yaml > results\_smoke_memprobe_rel-trial_$s.log 2>&1"
  "$s exit=$LASTEXITCODE  $(Get-Date -Format s)"
}
```

Her görev 8 adayı seed 1 ile prob eder. Sığan adaylar 2 adımlık kısa bir eğitim yapar. Süre kabaca görev başına
15–30 dk. Çıktı `results/_smoke_memprobe/rel-trial/<görev>/` altına yazılır. Çıkış kodu 3 ("ertelendi") sığmayan
aday olduğu anlamına gelir ve geçerli bir sonuçtur.

Her aday için `blocks/m1_worst_case/probe/<aday>/result.json` ve `verdict.json` dosyalarından şu tabloyu çıkar:
aday, `peak_dev_gb`, `device_total_gb`, `sampled_nodes_max`, `secs_per_step_median`, `peak_rss_gb`, `feasible`,
`reason`. Kapı kararını verme.

## 6. Rapor

`docs/windows_week2_report.md` oluştur:
- tarih, commit, makine
- §3 test sonucu
- **Profil:** iş başına başlangıç/bitiş saati, durum, kabul ölçütleri (✅/❌) ve `results/profile/scoring/report.md`'nin
  tam içeriği. Koşu sırasında gözlediğin sistem durumunu da yaz (ör. makine yanıt vermez hale geldi mi, swap yoğun mu).
- **Bellek ölçümü:** görev başına çıkış kodu ve §5'teki tablo.

Skorları ve süreleri yorumlama; darboğaz analizi yapma. Yalnızca raporla.

`progress.md`'de "Kayıtlar"ın en üstüne her commit için kısa bir kayıt ekle: tarih, yapılan, açık uçlar. Plan
şemasını değiştirme.

## 7. Commit

Dosyaları tek tek ekle; `git add -A` kullanma. `.pt` veya 50 MB üstü dosya varsa ekleme, rapora yaz.

1. `Hafta 2: skorlama profili (Windows)`:
   - `results/profile/scoring/` içindeki tüm `.jsonl`, `.jsonl.N`, `.log`, `orchestra.log*` ve `report.md`
   - `progress.md` (profil kaydı)
2. `Hafta 2: rel-trial bellek ölçümü (Windows)`:
   - `docs/windows_memprobe_rel-trial/`: `results/_smoke_memprobe/rel-trial/` klasörünün kopyası, iki görev ve
     `results/_smoke_memprobe_rel-trial_*.log` dahil
   - `docs/windows_week2_report.md` ve `progress.md` (bellek ölçümü kaydı)

`master`'a commit at. **Kullanıcı açıkça söylemeden `git push` yapma**; commit'ten sonra push gerektiğini söyle.

## 8. Bitince

Kullanıcıya kısaca bildir: dört profil işinin durumu, bellek ölçümünde sığmayan adaylar, push edilecek commit'ler.
