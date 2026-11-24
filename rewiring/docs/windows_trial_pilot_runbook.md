# Windows ajanı için görev notları: rel-trial pilotu (study-outcome → study-adverse)

Bu belge tek başına yeterli olacak şekilde yazıldı. rel-f1 pilotu bitti (`docs/windows_pilot_report.md`); rel-trial
bellek ölçümü bitti ve kapı kararı yazıldı (`docs/pilot_protocol.md` §12a). Sırayla uygula.

## 1. Bağlam ve görevin

rel-trial'ın iki görevinde pilot koşulur. Sabitler `configs/pilot_v2.yaml` ile test tabanlı seçilir. Blok sırası:
temporal → bs×lr (+epoch) → fanout → channels → aggr (protokol §12). Seçim kurallarını sürücü uygular. **Sen karar
vermezsin, skor yorumlamazsın.**

- **study-outcome:** yaklaşık 135 koşu, seed başına ~6–15 dk; toplam **~1–1,5 gün**.
- **study-adverse:** study-outcome ile aynı varlık tablosu. Süresi ölçülmedi; benzer olması bekleniyor.
- **site-success bu talimatta YOK.** Tahmini ~8–9 gün; nasıl koşulacağına ayrıca karar verilecek (§12a). Başlatma.

**Kapsam dışı (kesin):** `rewiring/src`, `scripts`, `configs`, `tests`, `docs/pilot_protocol.md`, `results/pilot/rel-f1/`,
`results/v0/`, `results/profile/` ve `legacy/` altındaki hiçbir dosyayı değiştirme.

## 2. Önemli kurallar

- **Uzun koşuyu Claude Code'un komutu olarak başlatma.** Komutu kullanıcı **kendi açtığı bağımsız bir PowerShell
  penceresinde** başlatır (kök `CLAUDE.md`). Sen hazırlık yaparsın, komutu verirsin, dosyaları **okuyarak** izlersin.
- Tüm komutlar `rewiring/` içinde, depo kökündeki venv ile: `..\.venv\Scripts\python.exe`.
- Python istisnası görürsen **düzeltme**: kök nedeni araştır, rapora yaz, dur.
- Başlatmadan önce kullanıcıdan uykuyu kapatmasını ve Windows Update'i duraklatmasını iste. Koşu günler sürebilir.
- Koşu sürerken aynı makinede başka ağır iş (başka profil/pilot) başlatma.

## 3. Hazırlık ve testler (senin terminalinde)

```powershell
git status                       # temiz olmalı; değilse kullanıcıya sor
git pull --ff-only origin master
git log -1 --format="%h %s"      # rapora yaz
cd rewiring
..\.venv\Scripts\python.exe -m pip install -e .
..\.venv\Scripts\python.exe -m pytest tests -q
```

Beklenen: **96 geçti**. Başarısız test varsa çıktıyı rapora yaz, dur. Ardından `Get-Process python` ile geride
Python süreci kalmadığını doğrula. `results\pilot\rel-trial\` klasörü varsa içeriğini rapora yaz ve kullanıcıya sor
(var olmaması beklenir).

## 4. Koşu (kullanıcının bağımsız PowerShell penceresinde)

Kullanıcıya şunu ilet: *"Yeni bir PowerShell penceresi aç (Claude Code'un içinden değil), aşağıdaki satırları yapıştır,
pencereyi koşu bitene kadar kapatma."* `<DEPO>` yerine deponun tam yolunu sen yaz:

```powershell
cd <DEPO>\rewiring
$env:PYTHONUTF8 = "1"
..\.venv\Scripts\python.exe scripts\pilot\rel-trial\study_outcome.py
$c1 = $LASTEXITCODE; "study_outcome rc=$c1  $(Get-Date -Format s)"
if ($c1 -eq 0) {
  ..\.venv\Scripts\python.exe scripts\pilot\rel-trial\study_adverse.py
  "study_adverse rc=$LASTEXITCODE  $(Get-Date -Format s)"
}
```

Zincir: study-adverse yalnızca study-outcome 0 ile biterse başlar. Görev başına çıktı:
`results/pilot/rel-trial/<görev>/`. `report.md` her 4 koşuda güncellenir, `state.json` anlık durumu, `driver.log`
okunabilir günlüğü tutar. İlk ROCm adımı soğuk derleme yüzünden yavaştır; sürücünün ilk süre tahmini abartılı çıkar.

**İzleme** (seyrek; yalnızca okuma): `state.json`, `driver.log`'un son satırları, `report.md`'deki blok tablosu. Bir kez
GPU'nun kullanıldığını doğrula: `Get-Counter '\GPU Engine(*engtype_Compute*)\Utilization Percentage'`. Kendi izleme
komutun öldürülürse sorun yok.

**Çıkış kodları:** 0 tamam · 2 koşu hatası · 3 bellek nedeniyle erteleme · 4 sürücü hatası · 5 ön-kayıt koruması ·
130 kesinti.

| Kod | Ne yap |
|---|---|
| 0 | Görevi commit'le (§6). Zincir sonrakine geçer. |
| 3 | Bir blokta aday sığmadı. `decision.json`'daki `deferred` nedenini rapora yaz, commit'le, dur. Yeniden başlatma. |
| 2 | `state.json`'daki `failed` listesini ve ilgili koşuların `status.json` (`kind`, `stage`, `exc_type`, `message`), `stderr.log`, `fault.log` kısmını rapora yaz. Neden ortamsa (bellek dalgalanması, sürücü çökmesi, uyku) ortamı düzelt; kullanıcı aynı pencerede **aynı komutu bir kez** yeniden başlatsın. Python istisnasıysa dur. |
| 4, 5 | Hiçbir şeyi değiştirmeden dur, `driver.log` sonunu rapora yaz. |
| 130 / pencere kapandı / makine uyudu | Kullanıcı aynı komutu yeniden başlatsın. Biten koşular atlanır; study-outcome bittiyse hemen çıkar ve zincir study-adverse'e geçer. |

## 5. Rapor

`docs/windows_trial_pilot_report.md`:
- tarih, commit, makine; §3 test sonucu
- görev başına başlangıç/bitiş zamanı, çıkış kodu, blok durumları ve seçilen değerler (`report.md`'deki blok
  tablosundan aynen; yorum yok), toplam süre, tepe GPU belleği, gerçek seed başı ortalama süre
- hatalar, yeniden başlatmalar ve yapılanlar; çözülmeyenler

## 6. Commit

Dosyaları tek tek ekle; `git add -A` kullanma. `.pt` veya 50 MB üstü dosya varsa ekleme, rapora yaz. Koşu sürerken
yarım klasörü commit'leme; yalnızca görev 0, 3 ya da kalıcı 2 ile bittiyse.

Her görev bitince: `Hafta 2: rel-trial/<görev> pilotu (Windows)`. Commit şunları içerir:
- `results/pilot/rel-trial/<görev>/` (klasörün tamamı; dosyaları düzenleme)
- `docs/windows_trial_pilot_report.md` (o ana kadarki hali)
- `progress.md`: "Kayıtlar"ın en üstüne kısa bir kayıt. Plan şemasını değiştirme.

`master`'a commit at. **Kullanıcı açıkça söylemeden `git push` yapma**; her commit'ten sonra push gerektiğini söyle.

## 7. Bitince

Kullanıcıya kısaca bildir: her görevin durumu (bitti/durdu ve neden), gerçek seed başı süre, push edilecek commit'ler.
Pilot skorlarından çıkarım yapma; inceleme MacBook'taki oturumda yapılacak.
