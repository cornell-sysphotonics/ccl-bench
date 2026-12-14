import sys
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent

for workload in ["sharegpt", "tracelab"]:
    for devices, configs in [
        (4, ["C1", "C2", "C3"]),
        (8, ["C4", "C5"])
    ]:
        sources = [
            root / "results" /
            f"{c}-{workload}-qwen3-30b-a3b-{devices}gpu"
            for c in configs
        ]

        subprocess.run([
            sys.executable,
            str(root / "analysis/plot_pareto.py"),
            *map(str, sources),
            "--out", str(root / "figures" / f"{workload}-{devices}gpu")
        ], check=True)
