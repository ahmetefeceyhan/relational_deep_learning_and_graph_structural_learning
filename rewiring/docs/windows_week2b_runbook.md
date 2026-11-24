# Windows ajanı için görev notları: Hafta 2b — rel-hm skorlama profili, ikinci koşu

Bu belge tek başına yeterli olacak şekilde yazıldı. İlk profil koşusu bitti ve commit'lendi
(`docs/windows_week2_report.md`, `results/profile/scoring/`; **bu klasöre dokunma, donmuş kayıttır**). Sırayla uygula.

## 1. Bağlam ve görevin

İlk koşuda rel-hm'deki iki iş sorunlu bitti. İkisi de Mac'te düzeltildi:
- **rel-hm/semantic_topm** embedding aşamasında OOM ile çöktü (tek bir ≈23 GB tensör isteniyordu). Embedding'ler artık
  sabit satır parçalarıyla hesaplanıyor (`embeddings.batch_rows`).
- **rel-hm/er_topm**'da `er_factorize` 3 saat boyunca hiç heartbeat yazmadı; RAM bekçisi de o süre boyunca kördü.
  Heartbeat ve RAM bekçisi artık ayrı bir **bekçi sürecinde** koşuyor ve `<filtre>.watch.jsonl`'a yazıyor.

Görevin, yalnızca rel-hm için profili `configs/profile/scoring_v2.yaml` ile yeniden koşmak ve raporlamak. Bu bir
**ölçümdür**: zaman aşımı, bütçe aşımı ve RAM bekçisi durmaları beklenen **sonuçlardır**, hata değildir.

**Kapsam dışı (kesin):** `rewiring/src`, `scripts`, `configs`, `tests`, `results/profile/scoring/` ve `legacy/`
altındaki hiçbir dosyayı değiştirme. Bütçeyi, zaman aşımını veya anchor sayılarını değiştirme, kodu optimize etme.

## 2. Önemli kurallar

- **Uzun koşuyu sen başlatma.** Komutu kullanıcı **kendi açtığı bağımsız bir PowerShell penceresinde** başlatır. İlk
  koşu Claude Code'un arka plan komutu olarak başlatılmıştı ve Claude Code'un bellek baskısı koruması koşuyu yarıda
  öldürdü (`docs/windows_week2_report.md`). Sen yalnızca hazırlık yaparsın, komutu kullanıcıya verirsin ve dosyaları
  **okuyarak** izlersin. Kendi izleme komutların öldürülürse sorun yok; koşu etkilenmez.
- Tüm komutlar `rewiring/` içinde, depo kökündeki venv ile: `..\.venv\Scripts\python.exe`.
- Python istisnası (traceback) görürsen **düzeltme**: kök nedeni araştır, rapora yaz, dur.
- Başlatmadan önce kullanıcıdan uykuyu kapatmasını ve Windows Update'i duraklatmasını iste.

## 3. Hazırlık ve testler (senin terminalinde)

```powershell
git status                       # temiz olmalı; değilse kullanıcıya sor
git pull --ff-only origin master
git log -1 --format="%h %s"      # rapora yaz
cd rewiring
..\.venv\Scripts\python.exe -m pip install -e .
..\.venv\Scripts\python.exe -m pytest tests -q
```

Beklenen: **94 geçti** (Mac'te 94/94). Başarısız test varsa çıktıyı rapora yaz, dur. Testler bittikten sonra
`Get-Process python` ile geride Python süreci kalmadığını doğrula.

## 4. Koşu (kullanıcının bağımsız PowerShell penceresinde)

Kullanıcıya şunu ilet: *"Yeni bir PowerShell penceresi aç (Claude Code'un içinden değil), aşağıdaki satırları yapıştır,
pencereyi koşu bitene kadar kapatma."* `<DEPO>` yerine deponun tam yolunu sen yaz:

```powershell
cd <DEPO>\rewiring
$env:PYTHONUTF8 = "1"
New-Item -ItemType Directory -Force results\profile\scoring_v2 | Out-Null
cmd /c "..\.venv\Scripts\python.exe scripts\profile_scoring.py --config configs\profile\scoring_v2.yaml > results\profile\scoring_v2\orchestra.log 2>&1"
"profile exit=$LASTEXITCODE  $(Get-Date -Format s)"
```

İki iş sırayla koşar: rel-hm/semantic_topm, sonra rel-hm/er_topm. Her biri en fazla 180 dk sürer, yani en kötü
durumda ~6 sa.

**İzleme (senin terminalinde, yalnızca okuma):**
- `Get-Content results\profile\scoring_v2\orchestra.log`
- `Get-Content results\profile\scoring_v2\rel-hm\<filtre>.jsonl -Tail 3`: aşamalar, `progress`
- `Get-Content results\profile\scoring_v2\rel-hm\<filtre>.watch.jsonl -Tail 2`: bekçi `heartbeat`'i (her 30 sn;
  geçen süre, RSS, boş RAM+swap, boş fiziksel RAM). Açık bir aşama varken 1 dakikadan uzun süre yeni heartbeat
  gelmiyorsa bunu saatiyle birlikte rapora yaz.

**Swap işareti:** Bir aşama sırasında boş fiziksel RAM 0,5 GB'ın altına inerse (`runtime.swap_warn_phys_gb`) rapor o
aşamaya `⚠️ swap` notu düşer. Koşu durmaz, bu da geçerli bir sonuçtur. İşaretli aşamaların sürelerini rapora olduğu
gibi aktar.

**Durum anlamları:** `docs/windows_week2_runbook.md` §4'teki tablo aynen geçerli. Tek fark: RAM bekçisi artık ayrı bir
süreç. Durum `job_ram_guard` olur, kayıt `.watch.jsonl`'daki `ram_guard_exit` satırıdır.

**Kesinti olursa:** ortamı düzelt, hiçbir dosyayı silme, `orchestra.log`'u `orchestra.log.1` olarak yeniden adlandır
ve kullanıcı aynı pencerede aynı komutu bir kez yeniden başlatsın. Biten işler atlanır. Yarım kalan işin `.jsonl` ve
`.watch.jsonl` dosyaları `.N` olarak saklanır.

**Kabul ölçütleri:**

| # | Ölçüt |
|---|---|
| 1 | İki işin JSONL'ında son olay `job_end`, `job_timeout` ya da `job_ram_guard` |
| 2 | Hiçbir işte `job_crash` yok |
| 3 | İki işin de `.watch.jsonl`'ı var. Açık aşama varken heartbeat'ler arasında 60 sn'den uzun boşluk yok |
| 4 | `results/profile/scoring_v2/report.md` var ve iki bölüm içeriyor |
| 5 | Her JSONL'ın `job_start` satırında `env.git.commit` = §3'te yazdığın commit |

Ölçüt 3'ü şu komutla kontrol et:

```powershell
..\.venv\Scripts\python.exe -c "import json,sys; [print(f, max((b-a for a,b in zip(t,t[1:])), default=0)) for f in sys.argv[1:] for t in [[r['t'] for r in map(json.loads, open(f, encoding='utf-8')) if r['event']=='heartbeat']]]" results\profile\scoring_v2\rel-hm\semantic_topm.watch.jsonl results\profile\scoring_v2\rel-hm\er_topm.watch.jsonl
```

Çıktı, iş başına heartbeat'ler arasındaki en uzun boşluktur (sn). Aşama geçişlerinde 30 sn'den biraz uzun olabilir;
bu normal.

## 5. Rapor

`docs/windows_week2b_report.md` oluştur:
- tarih, commit, makine; §3 test sonucu
- iş başına başlangıç/bitiş saati, durum, kabul ölçütleri (✅/❌), ölçüt 3 komutunun çıktısı
- `results/profile/scoring_v2/report.md`'nin tam içeriği
- `er_factorize` heartbeat'lerinden ilk, orta ve son kayıt (`elapsed_s`, `rss_gb`, `avail_gb`, `phys_avail_gb`)
- gözlediğin sistem durumu (swap, yanıt vermeme)

Skorları ve süreleri yorumlama. Yalnızca raporla. `progress.md`'de "Kayıtlar"ın en üstüne kısa bir kayıt ekle; plan
şemasını değiştirme.

## 6. Commit

Dosyaları tek tek ekle; `git add -A` kullanma. `.pt` veya 50 MB üstü dosya ekleme.

`Hafta 2: rel-hm skorlama profili, ikinci koşu (Windows)`:
- `results/profile/scoring_v2/` içindeki tüm `.jsonl`, `.watch.jsonl`, `.N` kopyaları, `.log`, `orchestra.log*`,
  `report.md`
- `docs/windows_week2b_report.md`, `progress.md`

`master`'a commit at. **Kullanıcı açıkça söylemeden `git push` yapma.**

## 7. Bitince

Kullanıcıya kısaca bildir: iki işin durumu, heartbeat boşluğu, push edilecek commit.
