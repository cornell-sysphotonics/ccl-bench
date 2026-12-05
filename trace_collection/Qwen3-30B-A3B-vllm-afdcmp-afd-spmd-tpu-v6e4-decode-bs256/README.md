# Qwen3-30B-A3B-vllm-afdcmp-afd-spmd-tpu-v6e4-decode-bs256

Qwen/Qwen3-30B-A3B (MoE, 30.5B parameters) on one GCP ct6e-standard-4t VM (4 TPU v6e chips), vLLM TPU (JAX).
Build: attention-FFN disaggregation (AFD), attention on devices 0-1 (tensor parallel), experts on devices 2-3 (expert parallel), one SPMD program, bf16 expert partial sums, JAX-native Qwen3 MoE model (our overlay).
Window: decode, 256 requests, 8-token prompts, 14 generated tokens (one short prefill step, then full-batch decode steps).

Part of one set of traces made with one method (same image, prompts, batch sizes and engine limits for every build),
for comparing colocated serving with attention-FFN disaggregation. Run `20261205-004636-km936-afd_traces_a`.

## Reading the trace

- `*.trace.json.gz` is a Chrome trace; gunzip it first (CCL-Bench metrics read `*.trace.json`). Link: `trace_url` in the card.
- Device events are on the `/device:TPU:<n>` processes. Timestamps are microseconds.
- A step is one `jit_run_model_impl*` module on each chip.
- All four chips run the same program; which pair acts as attention or experts is set by the JAX device index, which is not the `/device:TPU:<n>` number (in our MPMD traces devices 0-1 show up as TPU:0 and TPU:2).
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
- **`compute_comm_overlap` counts only overlapping recorded ops.** An async collective's transfer between its `-start`
  and `-done` ops is not a recorded event, so 0 does not show that nothing overlapped.
- SPMD AFD `all-to-all` time probably includes waiting for the other chip pair (inferred, not measured directly).
