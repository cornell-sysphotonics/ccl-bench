# Qwen3-30B-A3B-vllm-ffn-ep2-fusedv2-tpu-v6e4-layer-tokens2048

One Qwen3-30B-A3B MoE layer with random bf16 weights, expert parallelism over 2 TPU v6e chips (chips 2 and 3 of one ct6e-standard-4t VM).
Implementation: the tokamax fused_ep_moe_v2 kernel (top-k selection, routing plan and expert matmuls in one kernel), tokens copied to both chips as in MPMD.
Window: 8 calls of 2048 tokens each, after warm-up. Run `20261209-162101-km936-afd_ffn_fused_gate`.

Part of a set of six cards: production (GMM) and fused_ep_moe_v2 at 256, 1024 and 2048 tokens. Median host-observed time per call, from the same run (ms):

| Tokens | Production (GMM) | Fused ep_moe_v2 | Fused is faster by |
|---|---|---|---|
| 256 | 0.664 | 0.643 | 3% |
| 1024 | 1.074 | 0.748 | 30% |
| 2048 | 1.534 | 0.966 | 37% |

## Reading the trace

- `*.trace.json.gz` is a Chrome trace; gunzip it first (CCL-Bench metrics read `*.trace.json`). Link: `trace_url` in the card.
- Device events are on `/device:TPU:2` and `/device:TPU:3` (the two expert chips); chips 0 and 1 are idle.
- There is no model step module in this trace (one layer, not a serving step), so step-based metrics such as `avg_step_time` are empty.
- `profile_manifest.json`: the timing record for this window.

## Read before comparing

- **Not serving throughput.** One layer, random weights, fixed routes, no attention, no exchange with attention chips, no scheduler.
- **Host-observed time includes dispatch**; the trace shows device time.
- **The fused kernel also does top-k selection and builds its routing plan**; the production path is given its routes for free. This favours production, so the fused speed-up shown is if anything conservative.
- **Neither implementation includes the router matmul or RMS norm.**
- **One boot per token count**, except 256 tokens, which was measured on two boots and agrees within 1%.
- The fused kernel's advantage appears from about 512 tokens per call; at 256 tokens or fewer the two are within noise.
