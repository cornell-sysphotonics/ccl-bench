#!/usr/bin/env bash
# Reproduces the trace in this folder (afd-eaas-1p3, decode, 256 requests). One run of one build captures
# the prefill window and decode at 64, 128 and 256.
# Needs: gcloud logged in, TPU v6e-4 quota, and the tpu-bench-kit (set KIT_DIR to its folder; .env needs NETID and HF_TOKEN).
# This build also needs the expert-server code (branch mai/afd_eaas) merged into the kit.
set -euo pipefail
: "${KIT_DIR:?set KIT_DIR to the tpu-bench-kit folder}"
cd "$KIT_DIR"
VALIDATE_VARIANTS="afd-eaas-1p3" ./launch.sh --preset afd_traces_b --wait
RUN_ID=$(ls -t results | head -1)
./fetch.sh "$RUN_ID"
echo "trace: $KIT_DIR/results/$RUN_ID/results/trace_afd-eaas-1p3/plugins/profile/"
