#!/usr/bin/env bash
# Convenience wrapper. Mirrors the README quick-start.
set -euo pipefail
DATA="${1:-./data}"
python train.py --data "$DATA"
python eval.py  --data "$DATA" --model model.npz
