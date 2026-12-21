#!/usr/bin/env bash
set -euo pipefail

mkdir -p /logs/verifier
python3 /tests/grade.py \
  --candidate /workspace/kernel.py \
  --baseline /opt/baseline/kernel.py \
  --target "${TSIM_TARGET:-nvidia/b200_sxm}" \
  --reward-out /logs/verifier/reward.txt \
  --json-out /logs/verifier/grade.json
