#!/usr/bin/env bash
set -euo pipefail

echo "SETUP_STAGE=requirements_start"
python -m pip install --quiet --disable-pip-version-check --no-cache-dir -r requirements.txt
echo "SETUP_STAGE=requirements_done"
python -m pip install --quiet --disable-pip-version-check --no-cache-dir --no-deps \
  "git+https://github.com/google-research/kubric.git@e140e24e078d5e641c4ac10bf25743059bd059ce"
echo "SETUP_STAGE=kubric_done"

export PYTHONUNBUFFERED=1
export TORCH_HOME=/tmp/torch-cache
export OMP_NUM_THREADS=4

echo "SETUP_STAGE=torchrun_start"
torchrun --standalone --nproc_per_node=4 src/reproduce.py --config config.json
