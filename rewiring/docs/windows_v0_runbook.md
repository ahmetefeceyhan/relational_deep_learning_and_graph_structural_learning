# Windows ajanı için görev notları: rel-f1 V0 ana koşusu

Bu belge tek başına yeterli olacak şekilde yazıldı. Ortam bu makinede hazır (`docs/windows_env_report.md`),
rel-f1 pilotu bitti (`docs/windows_pilot_report.md`). Sırayla uygula.

## 1. Bağlam ve görevin

V0, rewiring içermeyen baseline'dır. Hiperparametreleri rel-f1 pilotuyla seçildi ve görev başına
`configs/rel-f1/<görev>.yaml`'da sabitlendi (`docs/pilot_protocol.md` §11). Bu koşu, ana deneyin V0 satırını
üretir: üç görev × 5 seed (1–5), her seed sonunda best-val checkpoint'i ile **test** değerlendirilir.
Pilotun aksine burada test split'i kullanılır; bu beklenen davranış.

**Görevin:**
1. Güncelle, testleri koş (§3).
2. Üç görevi sırayla koş ve izle (§4).
3. Rapor yaz, sonuçları commit'le (§5–6).

**Kapsam dışı (kesin):**
- `rewiring/src`, `rewiring/scripts`, `rewiring/configs`, `rewiring/tests`, `rewiring/docs/pilot_protocol.md`,
  `results/pilot/` ve `legacy/` altındaki hiçbir dosyayı değiştirme. Config'te değer veya seed değiştirmek
  ön-kaydı bozar.
- Skorları yorumlama, "daha iyi" ayar önerme, koşuyu farklı ayarla tekrarlama. Yalnızca raporla.
- Bir görev bittikten sonra onu yeniden koşma (sonuç dosyası bir kez yazılır, dondurulur).

## 2. Önemli kurallar

- Tüm komutlar `rewiring/` içinde, depo kökündeki venv ile: `..\.venv\Scripts\python.exe`.
- Kod hatası (Python istisnası, NaN, ROCm'e özgü hata) görürsen **düzeltme**: kök nedeni araştır, rapora yaz, dur.
- Başlatmadan önce kullanıcıdan **uykuyu kapatmasını ve Windows Update'i duraklatmasını** iste (2026-11-17'de
  pilot, planlı Update yeniden başlatmasıyla kesildi). Sistem ayarını kendin değiştirme.
- Başka süreçleri öldürme, sisteme bir şey kurma.

## 3. Hazırlık ve testler

```powershell
git status                       # temiz olmalı; değilse kullanıcıya sor
git pull --ff-only origin master
git log -1 --format="%h %s"      # rapora yaz
cd rewiring
..\.venv\Scripts\python.exe -m pip install -e .
..\.venv\Scripts\python.exe -m pytest tests -q
```

Beklenen: **73 geçti** (Mac'te 73/73). rel-f1 cache'i (`..\.cache\relbench_examples\rel-f1`) yoksa gerçek veri
testleri `skipped` görünür; bu durumda sayıları rapora yaz ve devam et. Başarısız test varsa çıktıyı rapora yaz, dur.

## 4. Koşu

```powershell
$env:PYTHONUTF8 = "1"
New-Item -ItemType Directory -Force results\v0\rel-f1 | Out-Null
foreach ($t in "driver-top3", "driver-dnf", "driver-position") {
  cmd /c "..\.venv\Scripts\python.exe scripts\run_baseline.py --config configs\rel-f1\$t.yaml > results\v0\rel-f1\$t.log 2>&1"
  "$t exit=$LASTEXITCODE  $(Get-Date -Format s)"
}
```

Beklenen süre: kabaca 1 saatin altında (pilot süre ölçümlerinden tahmin; ölçülmedi). İlk görevde graf/metin
cache'i hazırsa kurulum kısa sürer.

Her seed ayrı bir OS sürecinde koşar; seed sonucu `results/v0/rel-f1/<görev>/seed<N>.json`, beş seed bitince
özet `results/v0/rel-f1/<görev>.json` yazılır. Log'da `[orkestra] seed N: ...` satırları seed geçişlerini gösterir.

İzleme: `Get-Content results\v0\rel-f1\<görev>.log -Tail 5`. Her epoch'ta `[seed N] epoch EE loss=... val_<metrik>=...`
satırı, her seed sonunda `best_val_... test_...` satırı görünür.

**Kabul ölçütleri (her görev için):**

| # | Ölçüt | Nereden |
|---|---|---|
| 1 | Çıkış kodu 0 | döngü çıktısı |
| 2 | `results/v0/rel-f1/<görev>.json` var, `runs` 5 eleman (seed 1–5), `seed_isolation` dolu | JSON |
| 3 | `git.dirty == false`, `git.consistent == true`, `git.commit` = §3'te yazdığın commit | JSON |
| 4 | `hyperparams` ve `epochs` config ile aynı | JSON ↔ `configs/rel-f1/<görev>.yaml` |
| 5 | Her seed'de `val_curve` uzunluğu = `epochs`, tüm değerler sonlu | JSON |
| 6 | `device` ROCm/GPU (cpu değil) | JSON |
| 7 | driver-position'da `clamp == [2.0, 31.0]` | JSON |

Bir görev çıkış kodu ≠ 0 ile biterse: log'un son 40 satırını rapora yaz. Neden ortamsa (uyku, sürücü çökmesi, Update)
ortamı düzelt, hiçbir dosyayı silme, yalnızca **o görevi aynı komutla bir kez** yeniden başlat: biten seed'ler
(`seed<N>.json` olanlar) atlanır, yalnızca eksikler koşar. Log dosyası üzerine yazılacağı için önce eskisini
`<görev>.log.1` olarak yeniden adlandır. Python istisnasıysa dur.

## 5. Rapor

`docs/windows_v0_report.md` oluştur: tarih, commit, makine; görev başına başlangıç/bitiş saati, süre, çıkış kodu,
kabul ölçütleri tablosu (✅/❌) ve JSON'daki `test_mean`, `test_std_ddof1`, seed başı `best_epoch`.
Skorları yorumlama.

`progress.md`'ye "Kayıtlar"ın en üstüne kısa bir kayıt ekle (tarih, yapılan, açık uçlar).

## 6. Commit

**Commit'lenecekler (dosyaları tek tek ekle; `git add -A` kullanma):**
- `results/v0/rel-f1/<görev>.json`, `results/v0/rel-f1/<görev>/seed*.json` ve `.log` (üç görev; varsa `.log.1`)
- `results/_preds/rel-f1/<görev>/*.csv`
- `docs/windows_v0_report.md`, `progress.md`

Mesaj: `Hafta 1: rel-f1 V0 ana koşusu` (rapor ve `progress.md` aynı commit'te). `master`'a commit at.
**Kullanıcı açıkça söylemeden `git push` yapma**; commit'ten sonra push gerektiğini söyle.

## 7. Bitince

Kullanıcıya kısaca bildir: her görevin durumu (bitti/durdu ve neden), kabul ölçütleri, push edilecek commit.
