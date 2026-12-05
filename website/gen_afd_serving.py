#!/usr/bin/env python3
"""Rebuild the AFD serving section of leaderboard.html from website/afd_serving.json.
Run from the repository root:  python website/gen_afd_serving.py
Serving numbers are measured with a load generator (not derived from profiler traces), so they live apart from data.js."""
import html, io, json, re

PAGE, DATA = "leaderboard.html", "website/afd_serving.json"
PLATFORM, SYSTEM = "TPU v6e-4 (4 chips)", "vLLM TPU (JAX)"
BEGIN, END = "<!-- afd-serving:begin -->", "<!-- afd-serving:end -->"

rows = json.load(open(DATA, encoding="utf-8"))
configs = list(dict.fromkeys(r["config"] for r in rows))
conc = sorted({r["concurrency"] for r in rows})
by = {(r["config"], r["concurrency"]): r for r in rows}


def cell(r):
    queued = "&dagger;" if r["config"] == "AFD SPMD (bf16)" and r["concurrency"] > 32 else ""
    text = (f'<b>{r["output_tokens_per_s"]}</b> tok/s{queued}<br>{r["tpot_ms_p50"]} ms &middot; {r["ttft_ms_p50"]} ms')
    style = ' style="background:#dcfce7"' if r["on_pareto_frontier"] else ""
    return f'<td class="td-metric"{style}>{text}</td>'


head = "".join(f'<th class="th-metric">concurrency {c}</th>' for c in conc)
body = "".join(
    f'<tr><td class="wl-name-cell">{html.escape(k)}</td><td>{PLATFORM}</td><td>{SYSTEM}</td>'
    + "".join(cell(by[k, c]) for c in conc) + "</tr>" for k in configs)
section = f"""{BEGIN}
<template id="afd-serving">
<div class="wl-section" id="wl-section-afd">
  <div class="wl-section-hd">
    <span class="wl-title">AFD serving performance &middot; Qwen3-30B-A3B &middot; 512 in / 128 out</span>
    <span class="badge b-inference">Inference</span>
    <span class="wl-count">{len(configs)} configurations</span>
  </div>
  <p>Colocated serving against attention-FFN disaggregation (AFD) on the same four chips. Each cell: output tokens/s,
  then median time per output token &middot; median time to first token. Green cells are on the throughput / time-per-token
  Pareto frontier.</p>
  <img src="assets/afd_qwen3_30b_v6e4_pareto.png" alt="Throughput against time per output token for the {len(configs)} configurations"
       style="max-width:min(100%,980px);height:auto;margin:8px 0 14px">
  <div class="lb-table-wrap">
    <table class="lb-table">
      <thead><tr><th>Configuration</th><th>Hardware</th><th>Serving system</th>{head}</tr></thead>
      <tbody>{body}</tbody>
    </table>
  </div>
  <p style="color:var(--muted);font-size:12px">Request rate 128/s, prefix caching off, max model length 1024, max 512 requests,
  random prompts. Colocated TP=4 and AFD: mean of two boots. The other colocated configurations: earlier boots on the same load
  (fused EP v2 and GMM EP have one boot at concurrency 32, the old fused kernel one boot throughout);
  colocated TP agrees within 0.1% between the two sets. AFD builds run a JAX-native
  model; the colocated builds run the stock vLLM TPU model. &dagger; SPMD bf16 holds only about 41 requests (KV memory):
  the others wait, so its time per token is for a small batch.</p>
</div>
</template>
{END}"""

s = io.open(PAGE, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in s else "\n"
s = s.replace("\r\n", "\n")
if BEGIN in s:
    s = re.sub(re.escape(BEGIN) + ".*?" + re.escape(END), lambda m: section, s, flags=re.S)
else:
    assert s.count("<footer>") == 1
    s = s.replace("<footer>", section + "\n\n<footer>")
hook = "  const afd = document.getElementById('afd-serving');\n  if (afd) document.getElementById('lb-content').appendChild(afd.content.cloneNode(true));\n"
if hook not in s:
    mark = "  document.getElementById('lb-content').innerHTML = html;\n"
    assert s.count(mark) == 1
    s = s.replace(mark, mark + hook)
io.open(PAGE, "w", encoding="utf-8", newline=nl).write(s)
print("updated", PAGE, len(configs), "configurations")
