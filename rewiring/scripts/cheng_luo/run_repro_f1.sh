#!/bin/sh
# Cheng & Luo (ICML 2026) — rel-f1 sadık yeniden üretim (yayınlanan varsayılan ayarlar, seed 42, CPU).
# (a) bizim eğitimimiz -> outputs_ours ; (b) yayınlanan ağırlıklarla tahmin -> outputs_released.
# Kod: external/Structural_Optimizer_RDL (commit 030b07c, gitignore'da). Test skoru: score_test.py.
set -u
R=$(cd "$(dirname "$0")/../../.." && pwd)/external/Structural_Optimizer_RDL
cd "$R" || exit 1
P=.venv/bin/python
mkdir -p logs
for T in driver-top3 driver-dnf; do
  $P main.py --mode prepare --dataset rel-f1 --task $T --gpu cpu > logs/prepare_$T.log 2>&1 || echo "PREPARE FAIL $T" >> logs/status.txt
done
echo "prepare bitti $(date)" >> logs/status.txt
# (a) eğitim: iki görev paralel (her biri tek thread, main.py zorluyor)
for T in driver-top3 driver-dnf; do
  ( $P main.py --mode train --dataset rel-f1 --task $T --gpu cpu --output_root outputs_ours > logs/train_$T.log 2>&1 \
      && $P main.py --mode predict --dataset rel-f1 --task $T --gpu cpu --output_root outputs_ours > logs/predict_ours_$T.log 2>&1 \
      || echo "TRAIN/PREDICT FAIL $T" >> logs/status.txt ) &
done
# (b) yayınlanan ağırlıklar
if [ ! -d outputs_released/best_model ]; then
  curl -sL -o weights.zip https://github.com/cy623/Structural_Optimizer_RDL/releases/download/model_weight/structural_optimizer_rdl_weights.zip \
    && mkdir -p outputs_released && unzip -q -o weights.zip -d outputs_released || echo "WEIGHTS FAIL" >> logs/status.txt
fi
echo "weights: $(ls outputs_released 2>/dev/null | tr '\n' ' ')" >> logs/status.txt
wait
echo "eğitim bitti $(date)" >> logs/status.txt
