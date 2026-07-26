#!/usr/bin/env bash
set -euo pipefail

python -m pip install --quiet --disable-pip-version-check --no-cache-dir -r requirements.txt
python -m pip install --quiet --disable-pip-version-check --no-cache-dir --no-deps \
  "git+https://github.com/google-research/kubric.git@e140e24e078d5e641c4ac10bf25743059bd059ce"

export PYTHONUNBUFFERED=1
export TORCH_HOME=/tmp/torch-cache
export OMP_NUM_THREADS=4

torchrun --standalone --nproc_per_node=4 src/reproduce.py --config config.json
