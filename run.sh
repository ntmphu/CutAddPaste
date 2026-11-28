#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

variants=(trend cut_paste_same cut_paste_other same_trend)

for variant in "${variants[@]}"; do
  log_dir="logs/aiops/$variant"
  mkdir -p "$log_dir"

  for seed in {0..9}; do
    echo "Running IOpsCompetition: variant=$variant, seed=$seed"
    python -u cutAddPaste.py \
      --selected_dataset IOpsCompetition \
      --device cuda \
      --variant "$variant" \
      --seed "$seed" 2>&1 | tee "$log_dir/seed_${seed}.log"
  done
done
