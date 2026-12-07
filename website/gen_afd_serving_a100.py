#!/usr/bin/env python3
"""Rebuild the "AFD serving performance, DeepSeek-V2-Lite on A100" section of leaderboard.html
from website/afd_serving_a100.json.

Run from the repository root:  python website/gen_afd_serving_a100.py

The numbers are measured by a load generator (`vllm bench serve`), not derived from profiler
traces, so they live apart from data.js. generate_data.py and the other sections are untouched;
this section is appended after them. The JSON holds one entry per (configuration, load level).
Runs with vLLM prefix caching off are the headline tables; earlier runs with caching on follow.
"""
import html
import io
import json
import re

PAGE, DATA = "leaderboard.html", "website/afd_serving_a100.json"
BEGIN, END = "<!-- afd-serving-a100:begin -->", "<!-- afd-serving-a100:end -->"
TEMPLATE_ID = "afd-serving-a100"

# Reruns of a configuration already shown (their spread is given in the footnote), and two
# shorter November runs that were superseded.
OMIT = {"afd-2a2f-g256-run2", "afd-2a2f-open-run2", "afd-2a2f-open-run3", "coloc-tp4-open-run2",
        "afd-2a2f-sched-run2", "afd-2a2f-open-nov", "afd-2a2f-wait5-nov"}
# The same configuration measured at more rates in a second job: shown on one row.
MERGE = {"afd-2a2f-open-hi": "afd-2a2f-open", "afd-2a2f-sched-hi": "afd-2a2f-sched"}
CACHED_BG = "#fffbeb"

entries = [e for e in json.load(open(DATA, encoding="utf-8"))["entries"] if e["id"] not in OMIT]
for e in entries:
    e["row"] = MERGE.get(e["id"], e["id"])


def num(x, digits=0):
    return f"{x:,.{digits}f}"


def config_label(e):
    parts = [e["layout"]]
    if e["microbatch_overlap"]:
        parts.append("overlap on")
    if e["batch_caps_tokens_seqs"] != "2048 / 256":
        parts.append("batch caps " + e["batch_caps_tokens_seqs"])
    if e["cudagraph_up_to"] == "256":
        parts.append("graphs to 256")
    return html.escape(", ".join(parts))


def hardware(e):
    return f'{e["gpus"]} &times; A100 40 GB, {e["nodes"]} node{"s" if e["nodes"] > 1 else ""}'


def cell(e, lead):
    if e is None:
        return '<td class="td-metric" style="color:var(--muted)">&ndash;</td>'
    m = e["metrics"]
    tput = num(m["serving_output_throughput"])
    tpot = num(m["serving_tpot_p50_ms"], 1)
    ttft = num(m["serving_ttft_p50_ms"])
    if lead == "throughput":
        text = f"<b>{tput}</b> tok/s<br>{tpot} ms &middot; {ttft} ms"
    else:
        text = f"<b>{tpot}</b> ms<br>{ttft} ms &middot; {tput} tok/s"
    style = f' style="background:{CACHED_BG}"' if e["prompt_tokens"] == "cached" else ""
    return f'<td class="td-metric"{style}>{text}</td>'


def build_table(caching, kind, lead, level_name, extra_head, extra_cell, sort_key):
    rows = {}
    for e in entries:
        if e["load_kind"] == kind and e["prefix_caching"] == caching:
            rows.setdefault(e["row"], {})[e["load"]] = e
    levels = sorted({load for cells in rows.values() for load in cells})
    first = {row: next(e for e in entries if e["id"] == row) for row in rows}
    order = sorted(rows, key=lambda row: sort_key(first[row], rows[row]))
    head = "".join(f'<th class="th-metric">{level_name(level)}</th>' for level in levels)
    body = "".join(
        f'<tr><td class="wl-name-cell">{config_label(first[row])}</td>{extra_cell(first[row])}'
        + "".join(cell(rows[row].get(level), lead) for level in levels) + "</tr>"
        for row in order)
    table = (f'<div class="lb-table-wrap">\n    <table class="lb-table">\n'
             f'      <thead><tr><th>Configuration</th>{extra_head}{head}</tr></thead>\n'
             f'      <tbody>{body}</tbody>\n    </table>\n  </div>')
    return table, len(order)


def tput_at(cells, load):
    return cells[load]["metrics"]["serving_output_throughput"] if load in cells else 0.0


CLOSED = ("closed_loop_in_flight", "throughput", lambda c: f"{c:g} in flight",
          "<th>Hardware</th><th>Serving system</th>",
          lambda e: f'<td>{hardware(e)}</td><td>{html.escape(e["system"])}</td>',
          lambda e, cells: (e["gpus"], e["system"] != "vLLM colocated", -tput_at(cells, 64.0)))
OPEN = ("open_loop_req_per_s", "latency", lambda r: f"{r:g} req/s",
        "<th>Serving system</th><th>Batch-wait scheduler</th>",
        lambda e: f'<td>{html.escape(e["system"])}</td><td>{html.escape(e["batch_wait_scheduler"])}</td>',
        lambda e, cells: (e["system"] != "vLLM colocated", e["cudagraph_up_to"] != "256",
                          e["layout"], cells.get(16.0, {}).get("metrics", {}).get("serving_tpot_p50_ms", 1e9)))
# Headline tables: prefix caching off. Earlier runs (caching on) are listed after them.
closed, n_closed = build_table("off", *CLOSED)
opened, n_open = build_table("off", *OPEN)
old_closed, n_old_closed = build_table("on", *CLOSED)
old_opened, n_old_open = build_table("on", *OPEN)

NOTE = 'style="color:var(--muted);font-size:12px;max-width:1100px;margin:8px 0 14px"'
section = f"""{BEGIN}
<template id="{TEMPLATE_ID}">
<div class="wl-section" id="wl-section-afd-a100">
  <div class="wl-section-hd">
    <span class="wl-title">AFD serving performance &middot; DeepSeek-V2-Lite &middot; 512 in / 128 out &middot; A100</span>
    <span class="badge b-inference">Inference</span>
    <span class="wl-count">{n_closed + n_open + n_old_closed + n_old_open} configurations</span>
  </div>
  <p style="max-width:1100px">Colocated serving against attention-FFN disaggregation (AFD) on 4, 8 and 16 A100 GPUs
  (Perlmutter, 4 GPUs per node). vLLM 0.32.0, alone or with the vLLM AFD plugin (P2pNcclAFDConnector), random weights.
  Layouts read xA:yF = x attention GPUs, y FFN GPUs; DP = data-parallel replicas, TP = tensor parallelism.</p>
  <p {NOTE}>The benchmark's seeded prompts repeat at every load level, so with vLLM's prefix cache on a server computes
  them only once. The first two tables were measured with prefix caching off (--no-enable-prefix-caching): every request
  computes its full 512-token prompt, and all rows share one set of batch caps and CUDA graph sizes.</p>
  <p style="margin:14px 0 6px"><b>Closed loop, prefix caching off.</b> Each cell: output tokens/s, then median time
  per output token &middot; median time to first token.</p>
  {closed}
  <p style="margin:18px 0 6px"><b>Open loop, 4 &times; A100 on 1 node, prefix caching off.</b> Poisson arrivals. Each
  cell: median time per output token, then median time to first token &middot; output tokens/s. The batch-wait scheduler
  holds newly arrived requests so they are admitted together.</p>
  {opened}
  <p style="margin:26px 0 6px"><b>Earlier runs, prefix caching on.</b></p>
  <p {NOTE}><span style="background:{CACHED_BG};padding:1px 6px;border:1px solid var(--border)">Shaded cells</span>
  are load levels that ran after an earlier level on the same server, so almost no prompt tokens are computed and the
  level is close to decode only. Unshaded cells computed the full prompts. Compare shaded cells only with shaded cells,
  and neither with the tables above.</p>
  <p style="margin:14px 0 6px"><b>Closed loop, prefix caching on.</b></p>
  {old_closed}
  <p style="margin:18px 0 6px"><b>Open loop, 4 &times; A100 on 1 node, prefix caching on.</b></p>
  {old_opened}
  <p {NOTE}>Measured with vllm bench serve (random prompts, seed 0, 128 output tokens forced). Each cell is a single
  run; four of the earlier configurations that were run again at the same place in a sweep differed by 0.4 to 3.7% in
  throughput. Batch caps are 2048 tokens and 256 sequences per step unless stated. Decode CUDA graphs are captured up to
  batch 64, or up to 256 where stated. The multi-node colocated rows are independent TP4 servers, one per node, with
  the load split evenly: throughput is summed and median latencies are averaged over the servers.
  Contributed by Cornell CS 5470 Team 20.</p>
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
hook = (f"  const afdA100 = document.getElementById('{TEMPLATE_ID}');\n"
        "  if (afdA100) document.getElementById('lb-content').appendChild(afdA100.content.cloneNode(true));\n")
if hook not in s:
    mark = "  document.getElementById('lb-content').innerHTML = html;\n"
    assert s.count(mark) == 1
    s = s.replace(mark, mark + hook)
io.open(PAGE, "w", encoding="utf-8", newline="").write(s.replace("\n", nl))
print("updated", PAGE, n_closed + n_old_closed, "closed-loop and", n_open + n_old_open, "open-loop configurations")
