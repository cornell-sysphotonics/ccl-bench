#!/usr/bin/env python3
"""Generate Team 23's TPU serving leaderboard."""

import html
import json
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
page = root / "leaderboard.html"

rows = json.loads(
    (root / "website/moe_serving_group23_tpu.json").read_text()
)

assert len(rows) == 108

BEGIN = "<!-- moe-serving-group23-tpu:begin -->"
END = "<!-- moe-serving-group23-tpu:end -->"

parts = [
    BEGIN,
    '<template id="moe-serving-group23-tpu">',
    '<div class="wl-section">',
    '<div class="wl-section-hd">',
    '<span class="wl-title">'
    'Team 23: Expert-Parallel MoE Serving on Cloud TPU v6e'
    '</span>',
    '</div>',
    '<p>Qwen3-30B-A3B on Cloud TPU v6e using vLLM '
    'and tpu-inference (JAX/XLA). ShareGPT and TraceLab '
    'benchmarks compare four- and eight-chip configurations.</p>',
    '<p><a href="https://github.com/tanisharajgor/cs5470-ep">'
    'Project repository and experimental results</a></p>'
]

for workload in ["sharegpt", "tracelab"]:
    for devices in [4, 8]:

        parts.append(
            f"<h3>{workload} — {devices} TPU v6e chips</h3>"
        )

        parts.append(
            f'<img src="assets/group23_{workload}-{devices}tpu_pareto.png" '
            'style="max-width:min(100%,980px);height:auto;" '
            'alt="User TPS versus system TPS Pareto frontier">'
        )

        subset = [
            r for r in rows
            if r["devices"] == devices
            and r["comparison"]["dataset"] == workload
        ]

        assert len(subset) == 27

        parts.append(
            '<div class="lb-table-wrap">'
            '<table class="lb-table">'
            '<thead><tr>'
            '<th>Config</th><th>Concurrency</th><th>Repeat</th>'
            '<th>User TPS</th><th>System TPS</th>'
            '<th>Mean TTFT (ms)</th><th>Mean TPOT (ms)</th>'
            '</tr></thead><tbody>'
        )

        for r in sorted(
            subset,
            key=lambda x: (
                x["config"], x["concurrency"], x["repeat"]
            )
        ):
            m = r["metrics"]

            def fmt(v):
                return "N/A" if v is None else f"{v:.2f}"

            values = [
                r["config"],
                r["concurrency"],
                r["repeat"],
                fmt(m["client_user_tps"]),
                fmt(m["client_system_tps"]),
                fmt(m["client_ttft_ms"]),
                fmt(m["client_tpot_ms"]),
            ]

            parts.append(
                "<tr>" + "".join(
                    f"<td>{html.escape(str(v))}</td>"
                    for v in values
                ) + "</tr>"
            )

        parts.append("</tbody></table></div>")

parts.extend([
    '<p>Baseline measurements use one repetition per point. '
    'ShareGPT is decode-heavy and TraceLab is prefill-heavy. '
    'User TPS is mean per-request decode throughput. '
    'Results are client-measured, not profiler-derived.</p>',
    '</div>',
    '</template>',
    END
])

section = "\n".join(parts)
s = page.read_text()

if BEGIN in s:
    s = re.sub(
        re.escape(BEGIN) + ".*?" + re.escape(END),
        lambda _: section,
        s,
        flags=re.S
    )
else:
    assert s.count("<footer>") == 1
    s = s.replace("<footer>", section + "\n\n<footer>")

hook = (
    "  const group23tpu = document.getElementById('moe-serving-group23-tpu');\n"
    "  if (group23tpu) document.getElementById('lb-content')"
    ".appendChild(group23tpu.content.cloneNode(true));\n"
)

if hook not in s:
    mark = "  document.getElementById('lb-content').innerHTML = html;\n"
    assert s.count(mark) == 1
    s = s.replace(mark, mark + hook)

page.write_text(s)

print("Updated TPU leaderboard with", len(rows), "serving measurements")
