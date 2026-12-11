#!/usr/bin/env bash
# Reproduces the trace in this folder: gate test of the fused expert kernel against the production expert path (one layer, 2 expert chips).
# Needs: gcloud logged in, TPU v6e-4 quota, and the team's tpu-bench-kit (set KIT_DIR; .env needs NETID and HF_TOKEN).
# The gate (afd/ffn_fused_gate.py and presets/afd_ffn_fused_gate.env) is on branch km/fused-ffn-gate of the team repo.
set -euo pipefail
: "${KIT_DIR:?set KIT_DIR to the tpu-bench-kit folder}"
cd "$KIT_DIR"
FFN_BATCH_TOKENS=256,512,1024,2048 ./launch.sh --preset afd_ffn_fused_gate --wait
RUN_ID=$(ls -t results | head -1)
./fetch.sh "$RUN_ID"
echo "trace: $KIT_DIR/results/$RUN_ID/results/ffn-fused-artifacts/tokens-2048/production_experts/plugins/profile/"
