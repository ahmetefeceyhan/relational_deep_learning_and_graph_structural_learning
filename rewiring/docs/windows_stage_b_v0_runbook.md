# Windows ajanı için görev notları: V0 ana koşuları + Aşama B (rel-f1)

Bu belge tek başına yeterli olacak şekilde yazıldı. Sırayla uygula.

## 1. Bağlam ve görevin

- Sampler düzeltmesi sonrası pilotlar bitti (`docs/windows_sfix_pilot_report.md`, 5/5 rc=0).
- MacBook'ta config'ler bu pilotlarla yeniden sabitlendi:
  - `configs/rel-f1/{driver-top3,driver-dnf,driver-position}.yaml` güncellendi;
  - `configs/rel-trial/{study-outcome,study-adverse}.yaml` yeni eklendi.
  - Epoch değeri `docs/pilot_protocol.md` §11'e göre `best_by_mean`. Hepsinde `pilot_sampler: fixed` satırı var.
- Aşama B'nin kenar seçimleri MacBook'ta hazırlandı ve doğrulandı (`results/stage_b/rel-f1/selections/`,
  `meta.json` içinde `guard_ok: true`). Bu klasöre dokunma.

**Bu talimatın kapsamı:** tek zincirde dört adım. Önce kısa bir kontrol koşusu yapılır (§4).

| # | Adım | Komut | Koşu sayısı | Tahmini süre |
|---|---|---|---|---|
| 1 | rel-f1 V0 | `scripts/run_baseline.py --config configs/rel-f1/<görev>.yaml` | 3 görev × 5 seed | < 1 sa |
| 2 | Aşama B ara aşama | `scripts/stage_b.py` | 3 görev × 8 kol × 5 seed = 120 | ~3–6 sa |
| 3 | rel-trial V0 | `scripts/run_baseline.py --config configs/rel-trial/<görev>.yaml` | 2 görev × 5 seed | ~4–5 sa (çoğu study-adverse) |
| 4 | Aşama B son raporlama | `scripts/stage_b.py --final` | seed 6–20 için +360 | ~10–18 sa |

Toplam yaklaşık **1–1,5 gün**. Süreler pilot epoch sürelerinden kaba tahmin. Süreç başına kurulum süresi
ölçülmedi.

- 2 ve 4. adımlar aynı klasöre yazar. 4. adım seed 1–5'i atlar, yalnızca 6–20'yi koşar.
- 2. adım bitince sürücü ara analizi kendisi yazar (`results/stage_b/rel-f1/{summary.json,report.md}`).
  4. adım bitince son analizi yazar (`summary_final.json`, `report_final.md`).

**Senin işin:**
- hazırlık ve kontrol koşusunu yapmak;
- zinciri kullanıcıya başlattırmak;
- **her adım bittikçe** o adımın sonuçlarını commit'lemek.

**Sen karar vermezsin, skor yorumlamazsın.**

**Kapsam dışı:**
- Şunların hiçbirini değiştirme: `rewiring/src`, `scripts`, `configs`, `tests`, `docs/*_protocol.md`,
  `results/pilot/`, `results/stage_b/rel-f1/selections/`, `results/*_failed_sampler/`, `legacy/`.
  Config'te değer veya seed değiştirmek ön-kaydı bozar.
- rel-trial / site-success bu talimatta yok.
- Biten bir adımı yeniden koşma. Sonuç dosyaları bir kez yazılır.

## 2. Önemli kurallar

- **Uzun koşuyu Claude Code'un komutu olarak başlatma.** Zinciri (§5) kullanıcı kendi açtığı bağımsız bir
  PowerShell penceresinde başlatır (kök `CLAUDE.md`). Sen dosyaları yalnızca **okuyarak** izlersin.
  - İstisna: §4'teki kontrol koşusu tek bir kısa süreçtir (birkaç dakika). Onu kendi terminalinde koşabilirsin.
- Bütün komutlar `rewiring/` içinde, depo kökündeki venv ile çalışır: `..\.venv\Scripts\python.exe`.
- Python istisnası görürsen kodu **düzeltme**. Kök nedeni araştır, rapora yaz, dur.
- Başlatmadan önce kullanıcıdan iki şey iste:
  - uyku modunu kapatsın;
  - Windows Update'i en az 3 gün duraklatsın.
- Koşu sürerken aynı makinede başka ağır iş başlatma.

## 3. Hazırlık (senin terminalinde)

```powershell
git status                       # temiz olmalı (izlenmeyen eski smoke log'ları hariç); değilse kullanıcıya sor
git pull --ff-only origin master
git log -1 --format="%h %s"      # rapora yaz
cd rewiring
..\.venv\Scripts\python.exe -m pip install -e .
..\.venv\Scripts\python.exe -m pytest tests -q
```

- Beklenen sonuç: **141 geçti**.
- Başarısız test varsa çıktıyı rapora yaz ve dur.
- `results\v0\` ve `results\stage_b\rel-f1\<görev>\` klasörleri olmamalı. Varsa içeriğini rapora yaz, kullanıcıya sor.
  Oradaki dosyalar "tamamlandı" sayılır ve atlanır.

## 4. Kontrol koşusu (senin terminalinde, tek süreç)

Neden: Mac'te (MPS) boş eklenen kenar tipi `loss.backward()` sırasında iç hata verdi. GPU'da bu hatanın
olmadığı henüz gösterilmedi. driver-position'da test örneklerinin ~%43'ünün adayı yok, yani boş kenar tipi en
sık burada görülür.

```powershell
$env:PYTHONUTF8 = "1"
..\.venv\Scripts\python.exe scripts\stage_b.py --task driver-position --arm rest+own --seed 1 *> results\stage_b_check.log
"rc=$LASTEXITCODE"
```

**Kabul ölçütleri:**

| # | Ölçüt | Nereden |
|---|---|---|
| 1 | rc = 0 | komut çıktısı |
| 2 | `results/stage_b/rel-f1/driver-position/rest+own/seed1.json` var | dosya |
| 3 | `meta.device` GPU (`cuda`), cpu değil | JSON |
| 4 | `val_curve` uzunluğu 24, tüm değerler sonlu | JSON |
| 5 | `injected` içinde train/val/test var, her birinde `edges_per_example` > 0 ve `max_per_example` ≤ 10 | JSON |
| 6 | `meta.git.dirty == false` | JSON |

- Hepsi ✅ ise bu dosya ana koşunun parçası olarak kalır. Zincir onu atlar. Silme.
- Bir ölçüt ❌ ise:
  - log'un son 40 satırını rapora yaz;
  - JSON oluştuysa ilgili alanları rapora yaz;
  - **dur**, kullanıcıya bildir. Zinciri başlatma.
- Süreyi (`train_seconds` ve duvar saati) rapora yaz. §1'deki tahmini bununla güncelleyip kullanıcıya söyle.

## 5. Zincir (kullanıcının bağımsız PowerShell penceresinde)

Kullanıcıya şunu ilet: *"Yeni bir PowerShell penceresi aç (Claude Code'un içinden değil), aşağıdaki satırları
yapıştır, pencereyi koşu bitene kadar kapatma."* `<DEPO>` yerine deponun tam yolunu sen yaz.

```powershell
cd <DEPO>\rewiring
$env:PYTHONUTF8 = "1"
$py = "..\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force results\v0\rel-f1, results\v0\rel-trial, results\stage_b\rel-f1 | Out-Null
$log = "results\stage_b_v0_chain.log"
function Step($name, $cmdline, $out) {
  "START $name  $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 $log
  cmd /c "$cmdline > $out 2>&1"
  "END $name rc=$LASTEXITCODE  $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 $log
}
foreach ($t in "driver-top3", "driver-dnf", "driver-position") {
  Step "v0 rel-f1/$t" "$py scripts\run_baseline.py --config configs\rel-f1\$t.yaml" "results\v0\rel-f1\$t.log"
}
Step "stage_b interim" "$py scripts\stage_b.py" "results\stage_b\rel-f1\run_interim.log"
foreach ($t in "study-outcome", "study-adverse") {
  Step "v0 rel-trial/$t" "$py scripts\run_baseline.py --config configs\rel-trial\$t.yaml" "results\v0\rel-trial\$t.log"
}
Step "stage_b final" "$py scripts\stage_b.py --final" "results\stage_b\rel-f1\run_final.log"
"ALL DONE  $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 $log
```

- Zincir, bir adım hatayla bitse bile sonrakine geçer.
- İki sürücü de her koşuyu ayrı OS sürecinde yapar. Biten koşular atlanır:
  - V0: `results/v0/<veri seti>/<görev>/seed<N>.json`;
  - Aşama B: `results/stage_b/rel-f1/<görev>/<kol>/seed<N>.json`.
- **Kesinti olursa** (pencere kapandı, makine uyudu, elektrik kesildi):
  - Önce yarıda kalan adımın log'unu `<ad>.log.1`, `.log.2` … olarak yeniden adlandır. Zincir log'u üzerine yazar.
  - Kullanıcı aynı bloğu yeniden yapıştırır. Biten adımlar hızla geçer.
  - Zincir log'una yeni START/END satırları eklenir. Bu normal.
  - Commit'lenmiş adımı tekrar commit'leme.

## 6. İzleme ve adım arası commit'ler

Koşu sürdüğü sürece yaklaşık **1 saatte bir** şunları oku (yalnızca oku):
- `results\stage_b_v0_chain.log`;
- koşan adımın log'unun son satırları.

Bunun için `/loop 1h` gibi bir tekrar kullanabilirsin.

Yeni bir `END <adım> rc=<kod>` satırı görünce o adımın kabul ölçütlerini kontrol et ve commit'le.

**V0 adımları (görev başına)** — `rc` 0 olmalı. `results/v0/<veri seti>/<görev>.json` içinde:

| # | Ölçüt |
|---|---|
| 1 | `runs` 5 eleman (seed 1–5), `seed_isolation` dolu |
| 2 | `git.dirty == false`, `git.consistent == true` |
| 3 | `hyperparams` ve `epochs` config ile aynı |
| 4 | her seed'de `val_curve` uzunluğu = `epochs`, tüm değerler sonlu |
| 5 | `device` GPU (cpu değil) |
| 6 | driver-position'da `clamp == [2.0, 31.0]` |

**Aşama B adımları** — sürücünün çıkış kodu:

| rc | Anlam | Ne yap |
|---|---|---|
| 0 | bütün koşular tamam, analiz yazıldı | Commit'le. |
| 1 | eksik koşu var | Log'daki `BAŞARISIZ` satırlarını ve ilk başarısız koşunun hata çıktısını rapora yaz. Biten koşuları commit'le ("eksik" notuyla). Zincir devam eder. Neden ortamsa, zincir bitince kullanıcıya aynı adımı yeniden başlatmayı öner. |
| 5 | ön-kayıt koruması | Hiçbir şeyi değiştirme. Log'u rapora yaz, kullanıcıya bildir. |

Ek kontrol: rastgele 3 seed JSON'unda `meta.device` GPU ve `meta.git.dirty == false` olmalı. Bunu rapora yaz.

**Her adım için bir commit.** Koşmakta olan adımın klasörüne dokunma.

```powershell
# V0 (bir veri setinin bütün görevleri bitince):
git add results/v0/<veri seti>/ results/_preds/<veri seti>/ results/stage_b_v0_chain.log docs/windows_stage_b_v0_report.md progress.md
git commit -m "Hafta 3: <veri seti> V0 ana koşusu (Windows, rc=<kodlar>)"

# Aşama B:
git add results/stage_b/rel-f1/driver-top3 results/stage_b/rel-f1/driver-dnf results/stage_b/rel-f1/driver-position results/stage_b/rel-f1/*.json results/stage_b/rel-f1/*.md results/stage_b/rel-f1/*.log results/stage_b_check.log results/stage_b_v0_chain.log docs/windows_stage_b_v0_report.md progress.md
git commit -m "Hafta 3: Aşama B <ara aşama | son raporlama> (Windows, rc=<kod>)"
```

- Dosyaları yalnızca bu yollarla ekle, `git add -A` kullanma.
  - `results/stage_b/rel-f1/selections/` değişmemiş olmalı. `git status` orada değişiklik gösterirse dur, kullanıcıya sor.
- `.pt` veya 50 MB'ın üstünde bir dosya varsa ekleme, rapora yaz.
- `progress.md`: "Kayıtlar"ın en üstüne 2–4 satırlık **tek** bir kayıt aç, her adımda onu güncelle.
  Plan şemasını değiştirme.
- **Push:** her commit'ten sonra kullanıcıya push gerektiğini söyle. Kullanıcı açıkça izin verdiyse
  (ör. "her adımdan sonra push et") `git push origin master` yap. İzin vermediyse yapma.

## 7. Rapor

Dosya: `docs/windows_stage_b_v0_report.md`. Her commit'te güncellenir. İçeriği:
- tarih, commit, makine; §3 (testler) ve §4 (kontrol koşusu, kabul tablosu, süre);
- adım başına:
  - başlangıç ve bitiş zamanı, rc;
  - kabul ölçütleri tablosu (✅/❌);
  - V0 için JSON'daki `test_mean`, `test_std_ddof1` ve seed başına `best_epoch`;
  - Aşama B için koşu sayısı, ortalama süre, başarısız koşular. Analiz raporunun (`report.md`) yolunu yaz,
    tablosunu kopyalama;
- hatalar, yeniden başlatmalar.

**Skorları yorumlama**, kararları ("anlamlı", "işe yaradı") özetleme. İnceleme MacBook'ta yapılacak.

## 8. Bitince

`ALL DONE` satırı görünce:
1. Son adımı commit'le.
2. Kullanıcıya kısaca bildir: her adımın durumu, toplam süre, push edilecek commit'ler.

## 8. Yeniden başlatma — 2026-12-16 (karantina sonrası)

Durum: rel-f1 V0 tamam; Aşama B ara aşamada top3 40/40, dnf 40/40, position 4/40 (rest+joint seed 1 karantinada,
`results/stage_b/rel-f1/_invalid/`). Kalan: position 36 koşu → rel-trial V0 (2 görev) → Aşama B son raporlama.
Neden ve ölçümler: `docs/windows_stage_b_v0_report.md` "Mac incelemesi".

Yeni sürücü davranışı (`fd5357e`, `1aab553`):
- Epoch satırının sonunda `gpu_peak=<allocated>/<reserved>GB`; sonuç JSON'unda `gpu_mem`.
- val skoru art arda 3 epoch bit bit aynıysa eğitim hemen kesilir. Bozuk sonuç (bu durum, sonlu olmayan ya da
  aralık dışı tahmin) asıl yola yazılmaz, `_invalid/` altına gider; çıkış 3, orkestra `BAŞARISIZ` yazar ve sonraki
  koşuya geçer.

**Ön hazırlık (kullanıcı):**
1. Makineyi yeniden başlat. GPU kullanan uygulamaları (tarayıcı, oyun, video) kapalı tut; makinenin uykuya geçmesini
   kapat.
2. Ajan şunları doğrular (yalnızca okuma/çekme):
   ```powershell
   cd C:\relational_deep_learning_and_graph_structural_learning\relational_deep_learning_and_graph_structural_learning
   git pull --ff-only
   git log --oneline -1          # fd5357e veya sonrası
   git status --short            # boş olmalı (meta.git.dirty == false)
   cd rewiring
   ..\.venv\Scripts\python.exe -m pytest tests\test_stage_b.py -q   # 19 passed
   ```
   `git status` boş değilse dur, kullanıcıya bildir.

**Zincir (kullanıcının bağımsız PowerShell penceresinde; pencere kapatılmaz):**

```powershell
cd C:\relational_deep_learning_and_graph_structural_learning\relational_deep_learning_and_graph_structural_learning\rewiring
$env:PYTHONUTF8 = "1"
$py = "..\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force results\v0\rel-trial, results\stage_b\rel-f1 | Out-Null
$log = "results\stage_b_v0_chain.log"
function Step($name, $cmdline, $out) {
  "START $name  $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 $log
  cmd /c "$cmdline > $out 2>&1"
  "END $name rc=$LASTEXITCODE  $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 $log
}
Step "stage_b interim (resume)" "$py scripts\stage_b.py" "results\stage_b\rel-f1\run_interim.log"
foreach ($t in "study-outcome", "study-adverse") {
  Step "v0 rel-trial/$t" "$py scripts\run_baseline.py --config configs\rel-trial\$t.yaml" "results\v0\rel-trial\$t.log"
}
Step "stage_b final" "$py scripts\stage_b.py --final" "results\stage_b\rel-f1\run_final.log"
"ALL DONE  $(Get-Date -Format s)" | Out-File -Append -Encoding utf8 $log
```

**İzleme (ajan, ~1 saatte bir, yalnızca okuma):**
- `run_interim.log`'da ilk `rest+own_b` ve ilk `rest+joint` koşusunun `gpu_peak` değerleri rapora yazılır.
  reserved 7,5 GB'ı geçerse ya da bir epoch ilk epoch'lardan 5 kat yavaşsa kullanıcıya bildir (kart taşıyor olabilir).
- `BAŞARISIZ` ya da `[akıl sağlığı]` satırı görülürse: ilgili `_invalid/` dosyasının `sanity_errors`, `val_curve`,
  `gpu_mem` alanlarını ve log'un son 40 satırını rapora yaz, kullanıcıya bildir. Zinciri durdurma; orkestra sonraki
  koşuya geçer. Aynı koşu bir sonraki başlatmada yeniden denenir.
- Interim adımı `rc=1` ile biterse (eksik koşu var) analiz yazılmamıştır; final adımı da aynı nedenle eksik kalabilir.
  Bu durumda karar MacBook'ta.
- Adım sonu commit'leri §6'daki gibi.

## 9. Bellek düzeltmesiyle yeniden başlatma — 2026-12-17

Neden: §8 zinciri makineyi dondurdu. Kenar eklenen kollar 8 GB kartta ~8 GB istiyordu, taşan kısım sistem RAM'ine
gidiyordu. Düzeltme hesabı değiştirmeden belleği düşürür (`docs/memory_efficient_forward.md`): saklanan aktivasyon
7,86 → 0,24 GB, tavan kartın %85'i (aşılırsa koşu düşer, makine donmaz). Ara dönemde Colab'da (A100) 31 driver-position
koşusu bitti ve depoya alındı.

Durum: top3 40/40, dnf 40/40, position 35/40. Kalan: position seed 5'in 5 kolu (rest+joint, rest+random, rest+own_b,
rest+joint_b, rest+random_b) → rel-trial V0 (2 görev) → Aşama B son raporlama (seed 6–20).

**Ön hazırlık (kullanıcı):** makineyi yeniden başlat, GPU kullanan uygulamaları kapat, uykuyu kapat.

**Ajan doğrular (yalnızca okuma/çekme):**
```powershell
cd C:\relational_deep_learning_and_graph_structural_learning\relational_deep_learning_and_graph_structural_learning
git pull --ff-only
git status --short            # boş olmalı; değilse dur, kullanıcıya bildir
cd rewiring
..\.venv\Scripts\python.exe -m pytest tests\test_memory_efficient.py tests\test_stage_b.py -q
# beklenen: hepsi geçer. GPU görünüyorsa test_memory_efficient GPU'da da koşar (cuda parametreli 13 test);
# "skipped"/eksik cuda testi varsa GPU görünmüyor demektir: dur, bildir.
..\.venv\Scripts\python.exe -c "import torch; torch.cuda.set_per_process_memory_fraction(0.85); n=int(torch.cuda.mem_get_info()[1]*0.9); x=None
try:
    x=torch.empty(n, dtype=torch.uint8, device='cuda'); print('TAVAN ÇALIŞMIYOR')
except torch.OutOfMemoryError:
    print('tavan çalışıyor')"
```
`TAVAN ÇALIŞMIYOR` yazarsa zinciri başlatma, kullanıcıya bildir (ROCm bu çağrıyı desteklemiyor olabilir).

**Zincir:** §8'deki PowerShell bloğunun aynısı (kullanıcının bağımsız penceresinde). Biten koşular atlanır.

**İzleme (ajan, yalnızca okuma):**
- İlk koşu `driver-position rest+joint seed 5`: epoch satırlarındaki `gpu_peak` ayrılan değeri ~5 GB'ın altında
  beklenir. 6,5 GB'ı geçerse ya da `OutOfMemoryError` görülürse kullanıcıya bildir.
- Süre: aynı kolun Windows'taki eski süresi ~15–18 dk. Checkpoint encoder'ı bir kez daha hesapladığı için %10–30 uzun
  sürebilir; ilk iki koşunun süresi rapora yazılır.
- Diğer ölçütler §8 ile aynı (`BAŞARISIZ`, `[akıl sağlığı]`).
