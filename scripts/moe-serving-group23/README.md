# Team 23: Expert-Parallel MoE Serving on A100 GPUs

CS 5470 Final Project

Contributors: Isha Patil, Tanisha Rajgor, Tab Hajamaideen,
Anishka Raina.

Project repository:
https://github.com/tanisharajgor/cs5470-ep

## Overview

We characterize Qwen3-30B-A3B inference on Perlmutter NVIDIA
A100 GPUs using vLLM.

Workloads:
- ShareGPT: short conversational requests.
- TraceLab: reconstructed long-context coding-agent requests.

Configurations:
- C1: TP4, expert parallelism disabled.
- C2: EP4 with data-parallel attention.
- C3: EP4 with tensor-parallel attention.
- C4: TP4 x DP2, EP8 across two nodes.
- C5: Two independent C3 replicas behind a least-loaded proxy.

The contribution covers the original GPU baseline sweeps.
Additional optimized GPU and communication experiments are
available in the project repository. TPU results are separate.

## Metrics

System TPS is total successful output tokens divided by
benchmark wall-clock duration.

User TPS is mean per-request decode throughput:
(output tokens - 1) / (end-to-end latency - TTFT).

One-token outputs have no user decode rate.

Measurements are aggregated across repetitions using the median.
Both Pareto axes are maximized.

These are client-measured serving metrics, not profiler metrics.

## Reproduce the Pareto plots

From this directory:

    python3.12 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements-analysis.txt
    python reproduce_pareto.py

No GPU access is needed to regenerate plots from the summaries.

## Benchmark reproduction

Benchmark scripts and GPU kernel configurations are included.

See the original project repository's GPU setup and workload
documentation for dataset preparation, Perlmutter allocation,
environment setup, and network configuration.

Example command on an appropriately configured compute node:

    python scripts/run_workload.py \
        --config C1 \
        --workload sharegpt \
        --concurrency 1 2 4 8 16 32 64 128 256 \
        --num-prompts 500 \
        --reps 1

C4 and C5 require two four-GPU nodes. Multi-node GPU serving
uses NCCL over the OFI/libfabric Slingshot transport.

## Data and provenance

All ten submitted GPU sweeps passed strict validation,
with zero benchmark points excluded.

SOURCE_COMMIT.txt identifies the original project revision.
Each result retains its original source path and SHA-256 hash.
Representative detailed client benchmark results are included
under examples/.

The workload_cards directory contains serving export templates,
not completed profiler trace cards.

## Limitations

Baseline measurements generally use one repetition per point.
TraceLab reconstructs prompts from recorded token lengths.
Prefix caching is disabled.

GPU C6 and incomplete DBO experiments are outside this
contribution's scope. Profiler workload cards and TPU
measurements are submitted separately.
