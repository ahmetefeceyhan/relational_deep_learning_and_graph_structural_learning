# Windows: kalan bütün koşular tek komutla

Zincir: `scripts/run_chain.py`, adımlar `configs/chain/final.yaml`. Önceki Windows talimatlarının (§8, §9) yerine geçer.
Windows'taki ajan için: `docs/windows_final_agent_runbook.md`.

## Başlatma

1. Makineyi yeniden başlat. Tarayıcı, oyun gibi GPU kullanan uygulamaları kapat. Windows Update'i duraklat.
2. Kendi açtığın bir PowerShell penceresinde (Claude Code içinden değil):
   ```powershell
   cd C:\relational_deep_learning_and_graph_structural_learning\relational_deep_learning_and_graph_structural_learning
   git pull --ff-only
   .\rewiring\windows_run_all.bat
   ```
3. Pencereyi kapatma. `ön kontrol tamam` satırını görünce başından ayrılabilirsin (testler birkaç dakika sürer).

Sonuçların uzaktan görülmesi için: `.\rewiring\windows_run_all.bat --push` (her adımdan sonra GitHub'a gönderir).
Yalnızca kontrol: `.\rewiring\windows_run_all.bat --check`.

**Kesilirse** (elektrik, yeniden başlatma, pencere kapandı): aynı `.bat`'ı yeniden çalıştır. Biten koşular atlanır.

`git pull` yerel değişiklik yüzünden durursa: `git status --short` çıktısını gönder, dosya silme.

## Sıra ve tahmini süre

| # | Adım | İçerik | Tahmin |
|---|---|---|---|
| 1–3 | ölçüm | her görevde `v0` ve `full` için 8 adım: süre, GPU belleği | ~0,5 sa |
| 4 | yapi-rel-f1 | 3 görev × 5 kol × 10 seed | ~11 sa |
| 5 | yapi-outcome | 5 kol × 10 seed | ~3,5 sa |
| 6 | asama-b-eksik | Aşama B'nin eksik 5 koşusu + ara analiz | ~1,5 sa |
| 7 | yapi-adverse | 5 kol × 5 seed | ~32 sa |
| 8 | analiz | `results/structure/report.md` | dakikalar |
| 9 | asama-b-20-seed | Aşama B son raporlama, seed 6–20 | ~2 gün |

Tahminler Windows'taki V0 sürelerinden. Şablonlu kolların ~3 kat maliyeti yalnızca Mac CPU'da ölçüldü. Gerçek tahmin
ilk yarım saatte `[ölçüm] ... saat` satırlarında çıkar (`results/chain/olcum-*.log`).

Rapor için 1–8 yeterli. 9. adım yetişmezse pencere kapatılabilir.

## İzleme

- `results/chain/chain.log`: adımların başlangıç ve bitişi. Ayrıntı: `results/chain/<adım>.log`.
- `BAŞARISIZ`, `[akıl sağlığı]` ya da `OutOfMemoryError`: zincir durmaz, düşen adım sonda bir kez daha denenir.
- Epoch satırındaki `gpu_peak`: 6,8 GB tavandır; aşan koşu düşer, makine donmaz.
- Takılan koşu 3 saatte (study-adverse'te 8) öldürülür. Bu sınır Aşama B adımlarında yoktur.
- Kod ve config dosyalarına zincir sürerken dokunma. Zincir her adımın sonuçlarını yerel commit'ler.
