#!/usr/bin/env bash
# Aşama B + rel-trial V0 zinciri — Colab sürümü (Windows runbook §8 zincirinin birebir karşılığı).
# Defterden çağrılır: bash colab/run_chain.sh <DRIVE_DIR>
# Biten koşular atlanır (stage_b.py ve run_baseline.py sonuç dosyası varsa geçer); oturum düşerse aynı komutla devam.
# Arka planda her 2 dakikada results/ Drive'a kopyalanır; Colab çalışma zamanı silinse de sonuçlar kalır.
set -u
DRIVE_DIR="$1"
cd "$(dirname "$0")/.."            # rewiring/
export PYTHONUTF8=1 PYTHONUNBUFFERED=1
PY=python
mkdir -p results/v0/rel-trial results/stage_b/rel-f1 "$DRIVE_DIR/results"
LOG=results/stage_b_v0_chain.log

sync_results() {
  rsync -a results/stage_b results/v0 $( [ -d results/_preds ] && echo results/_preds ) "$DRIVE_DIR/results/" 2>/dev/null
  cp -f "$LOG" "$DRIVE_DIR/results/" 2>/dev/null
}
( while true; do sleep 120; sync_results; done ) &
SYNC_PID=$!
trap 'sync_results; kill $SYNC_PID 2>/dev/null' EXIT

step() {   # step <ad> <log> <komut...>
  local name="$1" out="$2"; shift 2
  echo "START $name  $(date -Is)" | tee -a "$LOG"
  "$@" > "$out" 2>&1
  local rc=$?
  echo "END $name rc=$rc  $(date -Is)" | tee -a "$LOG"
  sync_results
}

step "stage_b interim (resume)" results/stage_b/rel-f1/run_interim.log $PY scripts/stage_b.py
for t in study-outcome study-adverse; do
  if [ -f "results/v0/rel-trial/$t.json" ]; then echo "SKIP v0 rel-trial/$t (var)" | tee -a "$LOG"; continue; fi
  step "v0 rel-trial/$t" "results/v0/rel-trial/$t.log" $PY scripts/run_baseline.py --config "configs/rel-trial/$t.yaml"
done
step "stage_b final" results/stage_b/rel-f1/run_final.log $PY scripts/stage_b.py --final
echo "ALL DONE  $(date -Is)" | tee -a "$LOG"
