"""GPU time breakdown from `run_workload.py --profile nsys` runs, plus CCL-Bench's nsys metrics.

Reads results/gpu/<run>-nsys/{run_meta.json, nsys/<role>.<n>.sqlite}. Each <n> is one profiled
window, in the order of run_meta's --concurrency list; C4 has one report per node per window.

For every report it classifies GPU kernels (CUPTI_ACTIVITY_KIND_KERNEL) into categories and sums
their time per GPU. Shares are of total kernel time, not wall time: kernels on different streams
can overlap. Which collective carries EP dispatch/combine depends on vLLM's all-to-all backend
(an all-to-all/SendRecv, or AllGather + ReduceScatter); check top_kernels.csv to confirm before
labelling a category as EP. TP attention uses AllReduce (NCCL or vLLM's custom all-reduce).

Writes <out>/breakdown.csv (per GPU), <out>/summary.csv (per run and window),
<out>/top_kernels.csv (the 25 most expensive kernels per run, with their category), <out>/breakdown.png.
With --ccl, also packages each report as a CCL-Bench trace folder (card + sqlite) and runs the
upstream nsys metrics on it (needs pandas and a ../ccl-bench checkout); results go to <out>/ccl.csv.

    python analysis/nsys_breakdown.py results/gpu/C3-sharegpt-qwen3-30b-a3b-4gpu-nsys \
        results/gpu/C4-sharegpt-qwen3-30b-a3b-8gpu-nsys --out figures/nsys-C3-C4 --ccl
"""
import argparse
import copy
import csv
import json
import re
import shutil
import sqlite3
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import yaml

from export_ccl import plan_layout

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CARD = ROOT / "trace_collection/qwen3-30b-a3b-vllm-gpu-tp4-ep1-sharegpt-perlmutter-group_23/qwen3-30b-a3b-vllm-gpu-tp4-ep1-sharegpt-perlmutter-group_23.yaml"
CCL_METRICS = ["communication_fraction", "moe_fraction", "load_imbalance_ratio", "communication_ratio"]

# First match wins, so the communication patterns come before the generic ones.
CATEGORIES = [
    # Not bare "combine": flash attention has flash_fwd_splitkv_combine_kernel.
    ("alltoall", r"alltoall|all_to_all|sendrecv|pplx|deepep|(?<!splitkv_)(dispatch|combine)_?kernel"),
    ("allgather", r"allgather|all_gather"),
    ("reducescatter", r"reducescatter|reduce_scatter"),
    ("allreduce", r"allreduce|cross_device_reduce|custom_?all_?reduce|all_reduce"),
    ("nccl_other", r"nccl"),
    ("moe", r"moe|expert|topk|gating|\bgate\b|routing"),
    ("attention", r"flash|fmha|attn|attention|paged"),
    ("gemm", r"gemm|cutlass|xmma|cublas|matmul|s16816|sm80_"),
]
ORDER = [name for name, _ in CATEGORIES] + ["other"]
COMM = {"alltoall", "allgather", "reducescatter", "allreduce", "nccl_other"}
COLORS = {"alltoall": "#b2182b", "allgather": "#d6604d", "reducescatter": "#f4a582",
          "allreduce": "#92c5de", "nccl_other": "#bababa", "moe": "#4393c3", "attention": "#2166ac",
          "gemm": "#5aae61", "other": "#e0e0e0"}


def classify(name):
    low = name.lower()
    for category, pattern in CATEGORIES:
        if re.search(pattern, low):
            return category
    return "other"


def read_kernels(sqlite_path, by_name=None):
    """{deviceId: {category: ns}}, {deviceId: (first start, last end)} from one nsys SQLite export.
    If by_name is a dict, also add each kernel name's total ns to it."""
    conn = sqlite3.connect(sqlite_path)
    try:
        names = dict(conn.execute("SELECT id, value FROM StringIds"))
        rows = conn.execute("SELECT deviceId, start, end, shortName, demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL")
        busy, span = defaultdict(lambda: defaultdict(int)), {}
        for device, start, end, short, demangled in rows:
            name = names.get(short) or names.get(demangled) or ""
            busy[device][classify(name)] += end - start
            if by_name is not None:
                by_name[name] = by_name.get(name, 0) + end - start
            lo, hi = span.get(device, (start, end))
            span[device] = (min(lo, start), max(hi, end))
    except sqlite3.OperationalError as e:
        raise SystemExit(f"{sqlite_path}: not an nsys SQLite export with CUDA kernels ({e})")
    finally:
        conn.close()
    return busy, span


def reports(run_dir):
    """[(window index, role, sqlite path)] sorted by window then role."""
    out = []
    for path in (run_dir / "nsys").glob("*.sqlite"):
        match = re.fullmatch(r"(.+?)\.(\d+)\.sqlite", path.name) or re.fullmatch(r"(.+)\.sqlite", path.name)
        role, index = match.group(1), int(match.group(2)) if match.lastindex == 2 else 1
        out.append((index, role, path))
    return sorted(out)


def window_concurrency(meta, index):
    order = meta.get("args", {}).get("concurrency") or []
    return order[index - 1] if 0 < index <= len(order) else None


def analyze(run_dirs):
    per_gpu, summary, top = [], [], []
    for run_dir in run_dirs:
        meta = json.loads((run_dir / "run_meta.json").read_text()) if (run_dir / "run_meta.json").exists() else {}
        found = reports(run_dir)
        if not found:
            raise SystemExit(f"{run_dir}/nsys: no .sqlite reports (run `nsys export --type sqlite` on the .nsys-rep files)")
        windows, by_name = defaultdict(list), {}
        for index, role, path in found:
            busy, span = read_kernels(path, by_name)
            for device in sorted(busy):
                total = sum(busy[device].values())
                row = {"run": run_dir.name, "window": index, "concurrency": window_concurrency(meta, index),
                       "report": path.name, "role": role, "gpu": f"{role}:{device}", "kernel_ms": total / 1e6,
                       "span_ms": (span[device][1] - span[device][0]) / 1e6}
                row.update({c: busy[device].get(c, 0) / 1e6 for c in ORDER})
                per_gpu.append(row)
                windows[index].append(row)
        run_total = sum(by_name.values()) or 1
        for name, ns in sorted(by_name.items(), key=lambda kv: -kv[1])[:25]:
            top.append({"run": run_dir.name, "category": classify(name), "share": ns / run_total,
                        "ms": ns / 1e6, "kernel": name[:200]})
        for index, rows in sorted(windows.items()):
            totals = {c: sum(r[c] for r in rows) for c in ORDER}
            kernel = sum(totals.values()) or 1
            busiest, idlest = max(r["kernel_ms"] for r in rows), min(r["kernel_ms"] for r in rows)
            summary.append({"run": run_dir.name, "config": meta.get("args", {}).get("config"), "window": index,
                            "concurrency": rows[0]["concurrency"], "gpus": len(rows),
                            "comm_share": sum(totals[c] for c in COMM) / kernel,
                            "moe_share": totals["moe"] / kernel,
                            "gpu_imbalance": busiest / idlest if idlest else None,
                            **{f"{c}_share": totals[c] / kernel for c in ORDER}})
    return per_gpu, summary, top


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [f"{s['config'] or s['run']}\nc={s['concurrency']}" for s in summary]
    fig, ax = plt.subplots(figsize=(max(5, 1.3 * len(summary) + 2), 4.5))
    bottom = [0.0] * len(summary)
    for c in ORDER:
        values = [100 * s[f"{c}_share"] for s in summary]
        if any(values):
            ax.bar(labels, values, bottom=bottom, label=c, color=COLORS[c], edgecolor="white", linewidth=0.5)
            bottom = [b + v for b, v in zip(bottom, values)]
    ax.set_ylabel("Share of GPU kernel time (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Where GPU time goes, per profiled window (Nsight Systems)")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def ccl_card(card, meta, role, index):
    args = meta.get("args", {})
    config, devices = args.get("config"), args.get("devices")
    out = copy.deepcopy(card)
    out["description"] = (f"{config}, gpu, {args.get('model')}; Nsight Systems window {index} "
                          f"(c={window_concurrency(meta, index)}), report {role}. Sampled profile, separate from the serving sweep.")
    out["trace_url"] = None
    layout = plan_layout(config, devices, "gpu", args)
    out["workload"]["hardware"]["xpu_spec"].update(total_count=devices, count_per_node=layout.pop("per_node"))
    out["Model-executor"]["model_plan_parallelization"].update(dp_shard=1, pp=1, cp=1, **layout)
    out["workload"]["model"].update(iteration=1, phase="serving")
    out["metric_source"] = {"traces": ["nsys"]}
    return out


def run_ccl(run_dirs, out, card_path, ccl_repo):
    main = ccl_repo / "tools" / "main.py"
    if not main.exists():
        raise SystemExit(f"--ccl needs a CCL-Bench checkout at {ccl_repo} (see docs/analysis/ccl-bench.md)")
    card = yaml.safe_load(card_path.read_text())
    rows = []
    for run_dir in run_dirs:
        meta = json.loads((run_dir / "run_meta.json").read_text())
        for index, role, sqlite in reports(run_dir):
            trace = out / "ccl" / run_dir.name / f"{role}.{index}"
            trace.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sqlite, trace / sqlite.name)
            (trace / "workload.yaml").write_text(yaml.safe_dump(ccl_card(card, meta, role, index), sort_keys=False))
            row = {"run": run_dir.name, "window": index, "concurrency": window_concurrency(meta, index), "report": role}
            for metric in CCL_METRICS:
                result = subprocess.run([sys.executable, str(main), "--trace", str(trace), "--metric", metric],
                                        capture_output=True, text=True, cwd=ccl_repo / "tools")
                lines = result.stdout.strip().splitlines()
                row[metric] = lines[-1] if result.returncode == 0 and lines else f"error: {(result.stderr or result.stdout).strip()[-200:]}"
            rows.append(row)
    write_csv(out / "ccl.csv", rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path, help="results/gpu/<run>-nsys folders")
    p.add_argument("--out", type=Path, default=ROOT / "figures" / "nsys")
    p.add_argument("--ccl", action="store_true", help="also run CCL-Bench's nsys metrics (needs pandas)")
    p.add_argument("--card", type=Path, default=DEFAULT_CARD)
    p.add_argument("--ccl-repo", type=Path, default=ROOT.parent / "ccl-bench")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    per_gpu, summary, top = analyze(args.runs)
    write_csv(args.out / "breakdown.csv", per_gpu)
    write_csv(args.out / "summary.csv", summary)
    write_csv(args.out / "top_kernels.csv", top)
    for s in summary:
        print(f"{s['run']} window {s['window']} (c={s['concurrency']}, {s['gpus']} GPUs): "
              f"comm {100 * s['comm_share']:.1f}% (" + ", ".join(
                  f"{c} {100 * s[c + '_share']:.1f}%" for c in ORDER if c in COMM and s[c + '_share']) + "), "
              f"MoE {100 * s['moe_share']:.1f}%, GPU imbalance {s['gpu_imbalance'] or float('nan'):.2f}")
    try:
        plot(summary, args.out / "breakdown.png")
        wrote = "breakdown.csv, summary.csv, top_kernels.csv, breakdown.png"
    except ImportError:  # e.g. Perlmutter's GPU env: the CSVs are enough there; plot on the laptop
        wrote = "breakdown.csv, summary.csv, top_kernels.csv (no breakdown.png: matplotlib not installed)"
    if args.ccl:
        for row in run_ccl(args.runs, args.out, args.card, args.ccl_repo):
            print("CCL-Bench", row)
    print(f"wrote {args.out}/{wrote}" + (", ccl.csv" if args.ccl else ""))


if __name__ == "__main__":
    main()
