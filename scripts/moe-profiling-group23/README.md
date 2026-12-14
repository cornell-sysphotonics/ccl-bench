# Team 23: GPU Expert-Parallel Profiling

Qwen3-30B-A3B on Perlmutter A100 GPUs with vLLM.

## Trace artifacts

Four representative ShareGPT profiles at client concurrency 64
are provided through external Google Drive storage.

- C1: TP4 baseline.
- C3: EP4 with TP attention.
- C4: Cross-node EP8.
- C5: Two independent node-local EP4 replicas.

C4 and C5 each include reports from both GPU nodes.

See trace_manifest.json for download links, filenames, sizes,
SHA-256 hashes and experimental settings.

## Export Nsight reports

Use a compatible installation of NVIDIA Nsight Systems:

    nsys export --type=sqlite \
        --output=server.1.sqlite server.1.nsys-rep

Repeat for every report, including server_node1.nsys-rep
for multi-node configurations.

## Analysis input layout

The analysis scripts expect the following structure:

    results/gpu/<original-run-name>/run_meta.json
    results/gpu/<original-run-name>/nsys/*.sqlite

Original run names are listed in trace_manifest.json.
Use the matching metadata from run_metadata/.

For the single-node profiles, server.1 corresponds to
the concurrency-64 profiling window.

For the multi-node profiles, organize both reports under
the same run directory and identify them as window 1,
for example server.1.sqlite and server_node1.1.sqlite.

## Analysis

Install requirements-analysis.txt in Python 3.12.

The nsys_breakdown.py script accepts run directories
and an output directory.

The measure_overlap_full.py script uses the original
project's results/gpu directory structure and measures
same-device interval intersections.

See the original project for GPU setup, full profiling
launch instructions and the complete experiment collection:

https://github.com/tanisharajgor/cs5470-ep

## Findings

Cross-node EP spends approximately 49-50% of aggregate
GPU kernel duration on communication, compared with
approximately 14-16% for node-local replicas.

Measured communication-computation overlap is below
0.32% in the conventional serving profiles.

Summed GPU kernel durations are not critical-path
wall-clock execution time. GPU imbalance metrics are
not direct measurements of per-expert routing imbalance.

## Scope

The shared reports are representative concurrency-64
profiles. The example CSVs also contain derived results
from additional higher-concurrency profiles retained
by the original project.

These workload cards provide metadata for externally
stored Nsight traces. They do not register unvalidated
metrics in the existing CCL-Bench dashboard.
