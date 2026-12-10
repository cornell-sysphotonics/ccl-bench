# Qwen3-30B-A3B-vllm-afdcmp-afd-mpmd-tpu-v6e4-decode-bs256

Qwen/Qwen3-30B-A3B (MoE, 30.5B parameters) on one GCP ct6e-standard-4t VM (4 TPU v6e chips), vLLM TPU (JAX).
Build: AFD, attention and expert chips run separate programs, 2 attention + 2 expert chips, exchanging tokens with ppermute programs, router on the expert chips, JAX-native Qwen3 MoE model (our overlay).
Window: decode, 256 requests, 8-token prompts, 14 generated tokens (one short prefill step, then full-batch decode steps).

Part of one set of traces made with one method (same image, prompts, batch sizes and engine limits for every build),
for comparing colocated serving with attention-FFN disaggregation. Run `20261205-004930-km936-afd_traces_b`.

## Reading the trace

- `*.trace.json.gz` is a Chrome trace; gunzip it first (CCL-Bench metrics read `*.trace.json`). Link: `trace_url` in the card.
- Device events are on the `/device:TPU:<n>` processes. Timestamps are microseconds.
- A step is split over many XLA modules. It starts with `jit_embed*` and ends with `jit_final_norm*` on the same chip; that span includes the gaps between the programs of one step.
- In this trace, attention programs run on `/device:TPU:` [0, 2] and expert programs on [1, 3].
- Overlap between groups (measured from this trace): attention and expert chips compute at the same time for 0.9% of the time either group is computing.
- `profile_manifest.json`: workload shape and wall-clock latency of the profiled call.
- `avg_step_time` and `compute_comm_overlap` need our TPU metric fixes for these traces.

## Read before comparing

- **Not a throughput measurement.** Profiling slows the run. These traces show where device time goes.
- **Model code differs.** AFD builds run a JAX-native model; the colocated builds run the stock vLLM TPU model. The
  `jaxtp` trace (colocated, JAX-native) separates that difference from the effect of AFD.
- **Decode prompts are 8 tokens** (to stay under the profiler's event limit), so attention costs less than with long prompts.
- **Compare per step, not per trace.** Builds fit different numbers of steps into a window.
- **Chips are not interchangeable** under AFD: attention and expert chips do different work, so a 4-chip average can mislead.
- **One boot per build.** Colocated TP was traced on both VMs used; step module time at decode 64 and 128 agreed within 0.5%.
- **`compute_comm_overlap` = 0 does not mean AFD cannot overlap.** It compares compute and communication ops on one
  chip. It cannot show attention chips and expert chips working at the same time, which is where AFD can overlap (see
  the card description of each AFD build). It also compares recorded ops only, not a transfer in flight.
- SPMD AFD `all-to-all` time probably includes waiting for the other chip pair (inferred, not measured directly).
