#!/usr/bin/env bash
set -e

DIR="$(cd -- "$(dirname -- "$BASH_SOURCE")/.." && pwd)"
cd "$DIR"

echo "=== STARTING FULLY AUTONOMOUS RPS-NCM DISTILLATION PIPELINE ==="
date

mkdir -p artifacts/rps-ncm/logs artifacts/rps-ncm/teacher artifacts/rps-ncm/mix artifacts/rps-ncm/models

# Run the master multi-stage orchestrator
exec uv run --extra vulkan python scripts/multi_stage_distill.py \
  --stage1-cycles 5 \
  --stage2-cycles 15 \
  --steps-per-cycle 1000 \
  --batch-size 4 \
  --seed 2040
