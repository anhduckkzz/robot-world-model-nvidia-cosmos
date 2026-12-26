#!/usr/bin/env bash
# Download GR1-100 (train) and EVAL-175 gr1_object (test) into ./data/gr1_dataset.
set -euo pipefail

COMMIT=13cfbb039abfb4680bf1ba5269c93e1b6cab5dea
ROOT="$(cd "$(dirname "$0")/.." && pwd)/data"
mkdir -p "$ROOT"
cd "$ROOT"

if [ ! -d diffusers ]; then
  git clone -q https://github.com/terarachang/diffusers.git diffusers
  git -C diffusers checkout -q "$COMMIT"
fi
cp diffusers/examples/cosmos/create_prompts_for_gr1_dataset.py .
bash diffusers/examples/cosmos/download_and_preprocess_datasets.sh
