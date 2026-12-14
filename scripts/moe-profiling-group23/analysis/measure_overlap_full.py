import csv
import sqlite3
from pathlib import Path
from collections import defaultdict

from nsys_breakdown import classify, COMM

def merge(intervals):
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out

def duration(intervals):
    return sum(e-s for s,e in intervals)

def intersection(a,b):
    i = j = total = 0
    while i < len(a) and j < len(b):
        total += max(
            0,
            min(a[i][1], b[j][1]) -
            max(a[i][0], b[j][0])
        )
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total

rows = []

runs = ['C1-sharegpt-optimized-profile', 'C3-sharegpt-optimized-profile', 'C4-full-profile-c64-63130071', 'C4-full-profile-c256-63130071', 'C5-full-profile-c64-63130071', 'C5-full-profile-c256-63130071']

for run in runs:
    root = Path("results/gpu") / run / "nsys"

    for p in sorted(root.glob("*.sqlite")):
        print("Analyzing", run, p.name, flush=True)

        groups = defaultdict(
            lambda: {"comm": [], "compute": []}
        )

        with sqlite3.connect(p) as conn:
            names = dict(conn.execute(
                "SELECT id,value FROM StringIds"
            ))

            for gpu,s,e,short,demangled in conn.execute(
                "SELECT deviceId,start,end,shortName,"
                "demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL"
            ):
                name = (
                    names.get(short)
                    or names.get(demangled)
                    or ""
                )
                category = classify(name)
                kind = (
                    "comm" if category in COMM
                    else "compute"
                )
                groups[gpu][kind].append((s,e))

        for gpu,g in sorted(groups.items()):
            comm = merge(g["comm"])
            comp = merge(g["compute"])
            all_busy = merge(comm + comp)

            ct = duration(comm)
            kt = duration(comp)
            overlap = intersection(comm,comp)
            active = duration(all_busy)
            span = all_busy[-1][1]-all_busy[0][0]

            rows.append({
                "run":run,
                "report":p.name,
                "gpu":gpu,
                "comm_ms":ct/1e6,
                "compute_ms":kt/1e6,
                "overlap_ms":overlap/1e6,
                "comm_only_ms":(ct-overlap)/1e6,
                "comm_overlap_pct":
                    100*overlap/ct if ct else 0,
                "gpu_active_pct":
                    100*active/span if span else 0
            })

out = Path("figures/nsys-full-two-node/overlap.csv")
out.parent.mkdir(parents=True,exist_ok=True)

with out.open("w",newline="") as f:
    w = csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

print("\nSaved",out)
