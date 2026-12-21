#!/usr/bin/env bash
set -euo pipefail

mkdir -p /logs/verifier
python3 /tests/grade.py \
  --candidate /workspace/kernel.cu \
  --baseline /opt/baseline/kernel.cu \
  --target "${TSIM_TARGET:-nvidia/b200_sxm}" \
  --reward-out /logs/verifier/reward.txt \
  --json-out /logs/verifier/grade.json
