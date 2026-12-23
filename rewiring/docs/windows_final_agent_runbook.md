# Windows ajanı için görev notları: yapı deneyi zinciri

Bu belge tek başına yeterlidir. Önceki Windows talimatlarının yerine geçer; onları uygulama. Sırayla ilerle.

## 1. Görevin

Projenin ana hipotezi bu makinede ilk kez test edilecek. Bütün koşuları tek bir zincir yürütür
(`windows_run_all.bat` → `scripts/run_chain.py`, adımlar `configs/chain/final.yaml`). Zinciri **kullanıcı** başlatır.

Sen:
1. ortamı hazırlayıp ön kontrolü yaparsın (§3);
2. kullanıcıya başlatma komutunu verirsin (§4);
3. ilk ölçümü kontrol eder (§5), sonra saatte bir izlersin (§6);
4. ana adımlar bitince raporu yazarsın (§8).

Karar vermezsin, skor yorumlamazsın.

## 2. Kurallar

- **Zinciri kendin başlatma**, arka planda da başlatma. Claude Code'un bellek koruması kendi süreçlerini öldürebiliyor.
- **`.bat` dosyasını çalıştırma.** Sonunda `pause` var, terminalin takılır. Ön kontrol için §3'teki Python komutunu kullan.
- **Hiçbir kodu ya da ayarı değiştirme:** `src/`, `scripts/`, `configs/`, `tests/`, `docs/*_protocol.md`, `legacy/`,
  `results/` altındaki mevcut dosyalar. Seed ya da hiperparametre değiştirmek ön-kaydı bozar. Hata görürsen nedenini
  araştır, bildir, düzeltme.
- **Zincir sürerken** `git pull`, `checkout`, `stash`, `rebase`, `reset` yapma: her koşu ayrı süreçtir ve kodu diskten
  yeniden okur. GPU'yu ya da işlemciyi meşgul edecek iş (test dahil) başlatma.
- Süreç öldürme, dosya silme, push yapma. Gerekirse kullanıcıya sor.
- Python her zaman `..\.venv\Scripts\python.exe`, klasör `rewiring\`.

## 3. Hazırlık ve ön kontrol (senin terminalinde)

Eski zincirden kalan süreç var mı? Çıktı boş olmalı; değilse kullanıcıya göster ve kapatmasını iste.

```powershell
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object CommandLine -match 'run_|stage_b' | Select-Object ProcessId, CommandLine
```

Kodu al:

```powershell
cd C:\relational_deep_learning_and_graph_structural_learning\relational_deep_learning_and_graph_structural_learning
git status --short
git pull --ff-only origin master
git log -1 --format="%h %s"
cd rewiring
..\.venv\Scripts\python.exe -m pip install -e .
```

- `src/`, `scripts/` ya da `configs/` altında `M` satırı varsa ya da `git pull` durursa: çıktıyı kullanıcıya göster, dur.
- İzlenmeyen (`??`) eski log'lar ve `results/` altındaki eski zincir log'ları sorun değildir.

Ön kontrolü koş (disk, GPU, bellek tavanı, testler; 10 dakikayı aşabilir, zaman aşımını en az 30 dakika ver):

```powershell
$env:PYTHONUTF8 = "1"
..\.venv\Scripts\python.exe scripts\run_chain.py --check
```

Son satır `ön kontrol tamam` olmalı. `HATA` satırı varsa zinciri başlattırma; satırı olduğu gibi kullanıcıya ilet.

## 4. Başlatma (kullanıcının penceresinde)

Ön kontrol bitmeden verme: ikisi aynı kilidi kullanır. Kullanıcıya şunu ilet:

> 1. Tarayıcı ve oyun gibi GPU kullanan uygulamaları kapat. Windows Update'i en az bir hafta duraklat.
> 2. Claude Code'un dışında yeni bir PowerShell penceresi aç ve yapıştır:
>    ```powershell
>    cd C:\relational_deep_learning_and_graph_structural_learning\relational_deep_learning_and_graph_structural_learning
>    .\rewiring\windows_run_all.bat
>    ```
>    Sonuçlar her adımdan sonra GitHub'a da gitsin istersen ikinci satırın sonuna ` --push` ekle.
> 3. Pencereyi kapatma ve **içine tıklama**. Tıklamak metin seçimini açar ve zinciri dondurabilir; başlıkta "Seç" ya da
>    "Select" görünürse Esc'ye bas.

Zincir ön kontrolü kendisi de tekrarlar, sonra ölçüme geçer.

## 5. İlk ölçüm (başlangıçtan ~30–60 dakika sonra)

Yeni kod GPU'da ve rel-trial verisinde ilk kez burada çalışır. En önemli kontrol budur.

```powershell
Select-String -Path results\chain\olcum-*.log -Pattern '\[ölçüm\]' -Encoding utf8 | ForEach-Object Line
Get-Content results\chain\chain.log -Tail 15 -Encoding utf8
```

Beklenen: 5 görevin her birinde `v0` ve `full` satırı, `BAŞARISIZ` yok, üç `olcum-*` adımı `rc=0`.

`[ölçüm]` satırlarını **olduğu gibi** kullanıcıya ilet ve şu durumları belirt:

| Durum | Anlamı |
|---|---|
| `BAŞARISIZ` ya da `OutOfMemoryError` | O kol bu makinede koşmuyor. Log'un son 40 satırını ekle. |
| GPU tepe değerlerinden biri > 6,5 GB | Tavana (6,8 GB) yakın, koşular düşebilir. |
| Görev toplamları tahmini (§7) iki kattan fazla aşıyor | Takvim yetişmeyebilir. |
| `koşu ~X sa` değeri rel-f1 ve outcome'da 3, adverse'te 8 saate yakın | Koşu süre sınırında öldürülür. |

Zinciri durdurma; karar kullanıcınındır. Kullanıcı durdurmak isterse kendi penceresinde Ctrl+C yapar.

## 6. İzleme (saatte bir, örneğin `/loop 1h`)

```powershell
..\.venv\Scripts\python.exe scripts\chain_status.py
```

Salt okunurdur: adım durumu, biten koşu sayıları, kalan süre, uyarılar. Skor göstermez.

| Görürsen | Yap |
|---|---|
| Uyarı yok | Bir şey yapma. Yeni bir adım bittiyse kullanıcıya tek satır yaz. |
| `END <adım> rc=1` | Eksik koşu var. `results\chain\<adım>.log` içinde ilk `BAŞARISIZ`'dan önceki 40 satırı bildir. Zincir devam eder, düşen adımı sonda bir kez daha dener. |
| `çıkış 124` | Koşu süre sınırında öldürüldü. Bildir. |
| `geçersiz sonuç` | Dosyadaki `sanity_errors` ve `val_curve` alanlarını bildir. Dosyayı silme. |
| `rc=5` | Ön-kayıt koruması. Log satırını bildir, hiçbir şeyi değiştirme. |
| `GPU'da koşmamış` ya da `commit'lenmemiş değişiklikle` | Hemen bildir: sonuçlar kullanılamayabilir. |
| `log yazılmadı` uyarısı | Kullanıcıdan pencerede Esc'ye basmasını iste (§4). 10 dakika sonra yeniden bak, sürerse bildir. |
| `commit: OLMADI` | Zinciri etkilemez. Aynı klasör sonraki adımda yeniden commit'lenir. Sonda kontrol et (§8). |
| `push: OLMADI` | Sonuçlar yerelde duruyor. Bildir, zincir bitmeden pull ya da rebase yapma. |

**Zincir kesildiyse** (elektrik, yeniden başlatma, kapanan pencere): §3'teki süreç kontrolünü yap, sonra kullanıcı aynı
`.bat`'ı yeniden çalıştırır. Biten koşular atlanır, yalnızca yarıda kalan koşu baştan başlar. Dosya temizleme.

## 7. Adımlar ve beklenen çıktılar

| # | Adım | Beklenen | Tahmin |
|---|---|---|---|
| 1–3 | `olcum-rel-f1`, `olcum-outcome`, `olcum-adverse` | `[ölçüm]` satırları | ~0,5 sa |
| 4 | `yapi-rel-f1` | 150 koşu (3 görev × 5 kol × 10 seed) | ~11 sa |
| 5 | `yapi-outcome` | 50 koşu | ~3,5 sa |
| 6 | `asama-b-eksik` | Aşama B 120/120, `results/stage_b/rel-f1/report.md` | ~1,5 sa |
| 7 | `yapi-adverse` | 25 koşu | ~32 sa |
| 8 | `analiz` | `results/structure/report.md` | dakikalar |
| 9 | `asama-b-20-seed` (ek) | Aşama B 480/480, `report_final.md` | ~2 gün |

Süreler eski V0 koşularından tahmindir; §5'teki ölçüm onların yerine geçer. 1–8 bitince `chain.log`'a
`ANA ADIMLAR BİTTİ` yazılır. Dönem raporu için bu yeterlidir; 9. adım kendiliğinden başlar. Bir adım iki denemede de
düşerse bunun yerine `ana adımlardan düşen: {...}` yazılır (0 olmayanlar düşenlerdir).

## 8. Rapor (ana adımlar bitince)

Zincir sonuçları adım bittikçe kendisi commit'ler; onları ayrıca commit'leme. Sen yalnızca
`docs/windows_final_report.md` dosyasını yazarsın:

- commit, makine, ön kontrol sonucu;
- `[ölçüm]` satırları;
- adım başına başlangıç, bitiş, rc (`chain.log`'dan) ve `chain_status.py`'nin son çıktısı;
- hatalar, geçersiz sonuçlar, yeniden başlatmalar ve zamanları;
- analiz raporlarının yolu. Tablolarını kopyalama, sonucu özetleme; inceleme MacBook'ta yapılacak.

`progress.md`'de "Kayıtlar"ın en üstüne 2–4 satırlık bir kayıt ekle. Plan şemasını değiştirme. Sonra ikisini hemen
commit'le (9. adım, commit'lenmemiş değişikliği sonuçlara `dirty` olarak yazar):

```powershell
git status --short
git add docs/windows_final_report.md progress.md
git commit -m "Hafta 4: Windows zincir raporu" -- docs/windows_final_report.md progress.md
```

- `git status` `results/structure` ya da `results/stage_b/rel-f1` altında commit'lenmemiş sonuç gösteriyorsa ve o adım
  bitmişse, yalnızca o klasörü ayrı bir commit'le ekle. `git add -A` kullanma.
- Kullanıcıya bildir: her adımın durumu, eksik koşular, 9. adımın kalan süresi. Push için izin iste.
- `ALL DONE` görünce raporu 9. adımla güncelle, yeniden commit'le ve bitir.
