# Team 23: TPU Expert-Parallel MoE Profiling

## Overview

This contribution characterizes expert-parallel MoE inference
on Cloud TPU v6e using Qwen3-30B-A3B with vLLM,
tpu-inference, and JAX/XLA.

We profile configuration C3, which uses tensor-parallel
attention and expert-parallel MoE layers across four TPU chips.

## Hardware and Model

- Hardware: 4 Cloud TPU v6e chips
- Model: Qwen/Qwen3-30B-A3B
- Precision: BF16
- Tensor parallelism: 4
- Expert parallelism: 4
- Profiler: XProf

## Profiling Workloads

| Parameter | Prefill | Decode |
|---|---:|---:|
| Concurrency | 16 | 64 |
| Input tokens per request | 512 | 8 |
| Observed output tokens per request | 1 | 14 |
| Completed requests | 16 | 64 |
| Failed requests | 0 | 0 |
| Mean TTFT (ms) | 174.59 | 192.44 |
| Mean TPOT (ms) | N/A | 15.96 |

The prefill workload uses longer prompts and generates one
output token to emphasize prefill computation.

The decode workload uses short prompts and multiple output
tokens to emphasize autoregressive decoding.

These are synthetic profiling workloads rather than the
ShareGPT and TraceLab serving workloads.

## Profiling Artifacts

The workload cards reference XProf trace JSON files stored
in Google Cloud Storage. Raw XPlane protobuf files are
also retained for further analysis.

Large profiling artifacts are stored externally rather
than committed to GitHub.

Each workload directory contains:

- Workload card
- Client benchmark results
- Client and warmup logs
- Links to the full XProf and XPlane traces

## Analysis Objectives

The profiles support investigation of:

- Expert-parallel communication overhead
- Collective operations
- XLA custom calls and fused kernels
- Differences between prefill and decode execution
- Communication and computation overlap

Custom calls may contain multiple operations and should
not automatically be classified as expert computation.

## Limitations

These profiles cover one parallelism configuration on four
TPU chips. They are not intended to establish performance
differences across all six serving configurations.

The workloads emphasize prefill or decode but do not
completely isolate either phase.

External trace downloads require appropriate storage access.

## Source

https://github.com/tanisharajgor/cs5470-ep

Cornell University, CS 5470, Team 23.

## Recorded Software Environment

| Component | Version |
|---|---|
| vLLM | 0.35.0 |
| PyTorch | 2.12.1+cu130 |
| JAX | 0.11.2 |

## Server Configuration

- Tensor parallel size: 4
- Expert parallelism: enabled
- Maximum model length: 4096
- Maximum number of sequences: 256
- Prefix caching: disabled
- TPU topology: 2x2
- Profiling configuration: Torch profiler
- Device-level profiling artifacts: XProf and XPlane

The original profiling run metadata is included in
run_meta.json. General runner arguments reference ShareGPT,
but the actual profiling windows use synthetic requests
with the shapes specified in the metadata.

Exact TPU driver and libtpu versions are not recorded
in the original run metadata.

## Accessing Existing Profiles

The TRACE_URLS.txt files in each workload directory
contain the original XProf and XPlane artifact locations.

To retrieve an artifact, authenticate with Google Cloud
and run:

    gcloud storage cp <trace-uri> <local-directory>

The XProf trace JSON can be inspected using a compatible
trace viewer. The original XPlane files are retained
for device-level analysis using XProf.

Access to the original storage bucket may require
authorization from the project team.

## Included Scripts

- setup_tpu.sh: TPU environment setup.
- profile_tpu.py: TPU profiling driver.
- run_workload_profile.py: Profiling-enabled benchmark runner.
- lb_proxy_profile.py: Profiling-aware request proxy.
- xplane_to_trace.py: XPlane trace conversion utility.

The original server arguments and profiling shapes
are recorded in run_meta.json.

## Repository-hosted Traces

The compressed XProf traces are included in
trace_collection/Team23-TPU-Profiling/.

The prefill trace is provided as a single compressed file.
The decode trace is split into two parts to comply with
GitHub's file size limit.

To reconstruct the decode trace from the repository root:

    cat trace_collection/Team23-TPU-Profiling/decode-bs64/decode.json.gz.part-* > /tmp/decode.json.gz

To verify the reconstructed trace:

    gzip -t /tmp/decode.json.gz

The original raw XPlane files remain in Google Cloud Storage.
