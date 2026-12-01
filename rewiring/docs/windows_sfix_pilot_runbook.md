# Windows ajanı için görev notları: sampler düzeltmesi sonrası pilotların yeniden koşusu

Bu belge tek başına yeterli olacak şekilde yazıldı. Sırayla uygula.

## 1. Bağlam ve görevin

- **Ne oldu?** Komşu örnekleyicide (`TemporalHeteroLoader`) kenar yönü hatası bulundu. Kenarlar tohumdan dışarı
  doğru saklanıyordu, bu yüzden 2 adım ötedeki bilgi tohuma ulaşmıyordu.
  - Düzeltme commit'i `1c55e30`.
  - Düzeltilmiş örnekleyici gerçek PyG ile birebir aynı alt-grafı üretiyor:
    `results/diagnostic/sampler_fix/README.md`.
- **Neden yeniden koşu?** Eski örnekleyiciyle yapılan bütün GNN koşuları geçersiz. Kullanıcı kararıyla
  (2026-12-01) hepsi yeniden koşulacak.

**Bu talimatın kapsamı:** 5 görevin pilotu, tek zincirde. Sıra:

| # | Görev | Script | Config | Tahmini süre |
|---|---|---|---|---|
| 1 | rel-f1 / driver-top3 | `scripts/pilot/rel-f1/driver_top3.py` | `configs/pilot.yaml` | ~0,5–1 gün |
| 2 | rel-f1 / driver-dnf | `scripts/pilot/rel-f1/driver_dnf.py` | `configs/pilot.yaml` | ~1–1,5 gün |
| 3 | rel-f1 / driver-position | `scripts/pilot/rel-f1/driver_position.py` | `configs/pilot.yaml` | ~1 gün |
| 4 | rel-trial / study-outcome | `scripts/pilot/rel-trial/study_outcome.py` | `configs/pilot_v2.yaml` | ~1–1,5 gün |
| 5 | rel-trial / study-adverse | `scripts/pilot/rel-trial/study_adverse.py` | `configs/pilot_v2.yaml` | ~1–1,5 gün (ölçülmedi) |

Toplam yaklaşık **5–7 gün**. Bu sürelerin hepsi tahmin.

**Klasörler hakkında:** Config'ler eskisiyle aynı, çıktı yine `results/pilot/` altına yazılır.
- Eski geçersiz sonuçlar MacBook'ta yeniden adlandırıldı ve başına açıklama (`README.md`) eklendi:
  - `results/pilot/` → `results/pilot_failed_sampler/`;
  - `results/v0/` → `results/v0_failed_sampler/`;
  - `results/_preds/rel-f1/` → `results/_preds_failed_sampler/rel-f1/`.
- Bu klasörlere dokunma (§3'teki rel-trial taşıması dışında).

**Senin işin:** hazırlık yapmak, koşuyu kullanıcıya başlattırmak, sonra **her görev bittikçe** o görevin
sonuçlarını commit'lemek. Zincir durmaz, sonraki görev arka planda koşmaya devam eder. MacBook'taki oturum
commit'leri alıp sonuçları işler. **Sen karar vermezsin, skor yorumlamazsın.**

**Kapsam dışı:**
- V0 ana koşuları bu talimatta yok. Config'ler pilot sonucuna göre MacBook'ta sabitlenecek, sonra ayrı bir
  talimat gelecek.
- rel-trial / site-success bu talimatta yok.
- Şu dosya ve klasörlerin hiçbirini değiştirme: `rewiring/src`, `scripts`, `configs`, `tests`,
  `docs/pilot_protocol.md`, `results/*_failed_sampler/` (§3 dışında), `legacy/`.

## 2. Önemli kurallar

- **Uzun koşuyu Claude Code'un komutu olarak başlatma.** Komutu kullanıcı kendi açtığı bağımsız bir
  PowerShell penceresinde başlatır (kök `CLAUDE.md`). Sen dosyaları yalnızca **okuyarak** izlersin.
- Bütün komutlar `rewiring/` içinde, depo kökündeki venv ile çalışır: `..\.venv\Scripts\python.exe`.
- Python istisnası görürsen kodu **düzeltme**. Kök nedeni araştır, rapora yaz.
- Başlatmadan önce kullanıcıdan iki şey iste:
  - uyku modunu kapatsın;
  - Windows Update'i en az 7 gün duraklatsın.
- Koşu sürerken aynı makinede başka ağır iş başlatma.

## 3. Hazırlık (senin terminalinde)

1. **Eski koşuyu durdur.** Eski rel-trial study-adverse pilotu hâlâ koşuyorsa, kullanıcıdan o pencerede
   `Ctrl+C` yapıp pencereyi kapatmasını iste. Sonra `Get-Process python` ile geride Python süreci kalmadığını
   doğrula.
2. Depoyu güncelle (aşağıdaki ilk üç satır). `git pull` sonrası `results\pilot_failed_sampler\` ortaya çıkar.
3. **Eski rel-trial sonuçlarını taşı (ÖNEMLİ):** `results\pilot\rel-trial\` (eski örnekleyiciyle koşulmuş,
   commit'lenmemiş) pull'dan sonra yerinde kalır. Taşınmazsa yeni koşu, oradaki biten koşuları "tamamlanmış"
   sayıp **atlar**.
   - Yap: `Move-Item rewiring\results\pilot\rel-trial rewiring\results\pilot_failed_sampler\rel-trial` (depo kökünden). Silme.
   - Hangi görevlerin bulunduğunu ve `state.json` durumlarını rapora yaz.
   - `.pt` ya da 50 MB üstü dosya yoksa commit'le:
     `git add rewiring/results/pilot_failed_sampler/rel-trial` →
     `git commit -m "Hafta 3: eski (hatalı sampler) rel-trial pilot sonuçları arşive taşındı (Windows)"`.
   - Taşımadan sonra `results\pilot\` klasörü ya hiç olmamalı ya da boş olmalı. Değilse dur, kullanıcıya sor.
4. Testleri koş:

```powershell
git status                       # results\pilot\rel-trial\ (izlenmeyen) dışında temiz olmalı; değilse kullanıcıya sor
git pull --ff-only origin master
git log -1 --format="%h %s"      # rapora yaz; 1c55e30'u içermeli: git merge-base --is-ancestor 1c55e30 HEAD
cd rewiring
..\.venv\Scripts\python.exe -m pip install -e .
..\.venv\Scripts\python.exe -m pytest tests -q
```

Beklenen sonuç **130 geçti**. Özellikle `tests/test_sampler_direction.py` geçmeli. Başarısız test varsa
çıktıyı rapora yaz ve dur.


## 4. Koşu (kullanıcının bağımsız PowerShell penceresinde)

Kullanıcıya şunu ilet: *"Yeni bir PowerShell penceresi aç (Claude Code'un içinden değil), aşağıdaki satırları
yapıştır, pencereyi koşu bitene kadar kapatma."* `<DEPO>` yerine deponun tam yolunu sen yaz.

```powershell
cd <DEPO>\rewiring
$env:PYTHONUTF8 = "1"
New-Item -ItemType Directory -Force results\pilot | Out-Null
$jobs = @(
  @("rel-f1/driver-top3",        "scripts\pilot\rel-f1\driver_top3.py",          "configs\pilot.yaml"),
  @("rel-f1/driver-dnf",         "scripts\pilot\rel-f1\driver_dnf.py",           "configs\pilot.yaml"),
  @("rel-f1/driver-position",    "scripts\pilot\rel-f1\driver_position.py",      "configs\pilot.yaml"),
  @("rel-trial/study-outcome",   "scripts\pilot\rel-trial\study_outcome.py",     "configs\pilot_v2.yaml"),
  @("rel-trial/study-adverse",   "scripts\pilot\rel-trial\study_adverse.py",     "configs\pilot_v2.yaml")
)
foreach ($j in $jobs) {
  "START $($j[0])  $(Get-Date -Format s)" | Tee-Object -Append results\pilot\chain.log
  ..\.venv\Scripts\python.exe $j[1] --config $j[2]
  "END $($j[0]) rc=$LASTEXITCODE  $(Get-Date -Format s)" | Tee-Object -Append results\pilot\chain.log
}
"ALL DONE  $(Get-Date -Format s)" | Tee-Object -Append results\pilot\chain.log
```

- Zincir, bir görev hatayla bitse bile sonrakine geçer. Hepsi bitene kadar koşar.
- Görev başına çıktı klasörü: `results/pilot/<veri seti>/<görev>/`. İçinde `report.md`, `state.json`,
  `driver.log` ve `blocks/` bulunur.
- `chain.log`, her görevin başlangıcını ve bitişini çıkış koduyla birlikte tutar. **İzlemeyi bu dosya
  üzerinden yaparsın.**
- **Kesinti olursa** (pencere kapandı, makine uyudu, `rc=130`): kullanıcı aynı bloğu yeniden yapıştırır.
  - Biten görevler hemen çıkar (biten koşular atlanır).
  - `chain.log`'a o görevler için yeni START/END satırları eklenir. Bu normal.
  - O görevi daha önce commit'lediysen tekrar commit'leme. Klasör değişmediyse `git status` zaten temiz
    gösterir.

## 5. İzleme ve görev arası commit'ler

Koşu sürdüğü sürece yaklaşık **2 saatte bir** `results\pilot\chain.log` dosyasını oku. Bunun için
`/loop 2h` gibi bir tekrar kullanabilirsin. Sadece okuma yap.

Yeni bir `END <görev> rc=<kod>` satırı gördüğünde o görevi commit'le. Çıkış koduna göre şunları yap:

| rc | Anlam | Ne yap |
|---|---|---|
| 0 | tamamlandı | Commit'le (aşağıda). |
| 3 | bellek nedeniyle erteleme | `decision.json`'daki `deferred` nedenini rapora yaz, commit'le. Zincir devam eder; yeniden başlatma. |
| 2 | koşu hatası | `state.json`'daki `failed` listesini ve ilgili koşuların `status.json` (`kind`, `stage`, `exc_type`, `message`), `stderr.log`, `fault.log` kısımlarını rapora yaz. Yarım klasörü commit'le ("rc=2" notuyla). Zincir devam eder. Neden ortamsa (uyku, sürücü çökmesi), zincir bittikten sonra kullanıcıya o görevi yeniden başlatmayı öner. |
| 4, 5 | sürücü hatası / ön-kayıt koruması | Hiçbir şeyi değiştirme. `driver.log` sonunu rapora yaz, klasörü commit'le, kullanıcıya bildir. |
| 130 | kesinti | Commit'leme. Kullanıcıdan §4'teki bloğu yeniden yapıştırmasını iste. |

**Her görev için bir commit.** Görev bitmeden o görevin klasörünü commit'leme. Koşmakta olan görevin klasörüne
hiç dokunma.

```powershell
git add results/pilot/<veri seti>/<görev>/ results/pilot/chain.log docs/windows_sfix_pilot_report.md progress.md
git commit -m "Hafta 3: sampler-fix pilotu — <veri seti>/<görev> (Windows, rc=<kod>)"
```

- Dosyaları yalnızca bu yollarla ekle, `git add -A` kullanma.
- `.pt` veya 50 MB'ın üstünde bir dosya varsa ekleme, rapora yaz.
- `progress.md` için "Kayıtlar"ın en üstüne 2–4 satırlık bir kayıt ekle: görev, rc, süre, rapor yolu. Plan
  şemasını değiştirme. Bir sonraki görevde aynı kaydı güncelleyebilirsin; yeni kayıt açmana gerek yok.
- **Push:** her commit'ten sonra kullanıcıya push gerektiğini söyle. Kullanıcı açıkça izin verdiyse
  (ör. "her görevden sonra push et") `git push origin master` yap. İzin vermediyse yapma.

## 6. Rapor

Dosya: `docs/windows_sfix_pilot_report.md`. Her commit'te güncellenir. İçeriği:
- tarih, commit, makine; §3'ün sonucu (testler, eski rel-trial klasörünün durumu);
- görev başına:
  - başlangıç ve bitiş zamanı, rc;
  - blok durumları ve seçilen değerler, `report.md`'deki blok tablosundan aynen alınmış, yorum katmadan;
  - süre, tepe GPU belleği, gerçek seed başı ortalama süre;
- hatalar, yeniden başlatmalar, yapılanlar ve çözülmeyenler.

## 7. Bitince

`chain.log`'da `ALL DONE` satırı görünce:
1. Son görevi commit'le.
2. Kullanıcıya kısaca bildir: her görevin durumu, toplam süre, push edilecek commit'ler.

Pilot skorlarından çıkarım yapma. İnceleme MacBook'taki oturumda yapılacak.
