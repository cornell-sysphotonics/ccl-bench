#!/usr/bin/env python3
"""Generate Team 23's client-measured serving leaderboard."""

import html
import json
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
page = root / "leaderboard.html"

rows = json.loads(
    (root / "website/moe_serving_group23.json").read_text()
)

BEGIN = "<!-- moe-serving-group23:begin -->"
END = "<!-- moe-serving-group23:end -->"

parts = [
    BEGIN,
    '<template id="moe-serving-group23">',
    '<div class="wl-section">',
    '<div class="wl-section-hd">',
    '<span class="wl-title">'
    'Team 23: Expert-Parallel MoE Serving on A100 GPUs'
    '</span>',
    '</div>',
    '<p>Qwen3-30B-A3B on Perlmutter with vLLM. '
    'ShareGPT and TraceLab serving benchmarks, '
    'with four- and eight-GPU configurations compared separately.</p>',
    '<p><a href="https://github.com/tanisharajgor/cs5470-ep">'
    'Project repository and full experimental results</a></p>'
]

for workload in ["sharegpt", "tracelab"]:
    for devices in [4, 8]:

        parts.append(
            f"<h3>{workload} — {devices} A100 GPUs</h3>"
        )

        parts.append(
            f'<img src="assets/group23_{workload}-{devices}gpu_pareto.png" '
            'style="max-width:min(100%,980px);height:auto;" '
            'alt="User TPS versus system TPS Pareto frontier">'
        )

        subset = [
            r for r in rows
            if r["devices"] == devices
            and r["comparison"]["dataset"] == workload
        ]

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
    '<p>Baseline measurements generally use one repetition per point. '
    'TraceLab uses synthetic prompts matching recorded lengths. '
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
    "  const group23 = document.getElementById('moe-serving-group23');\n"
    "  if (group23) document.getElementById('lb-content')"
    ".appendChild(group23.content.cloneNode(true));\n"
)

if hook not in s:
    mark = "  document.getElementById('lb-content').innerHTML = html;\n"
    assert s.count(mark) == 1
    s = s.replace(mark, mark + hook)

page.write_text(s)

print("Updated leaderboard with", len(rows), "serving measurements")
