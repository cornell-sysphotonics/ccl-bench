"""Convert a JAX/XLA profiler .xplane.pb into a gzipped Chrome trace (.trace.json.gz) for CCL-Bench.

The CCL-Bench TPU tools (json_tpu traces) read the Chrome-trace JSON that the xprof trace viewer
shows: '/device:TPU:<n>' processes with 'XLA Modules' / 'XLA Ops' threads. jax.profiler writes only
the binary .xplane.pb, so convert it with xprof (pip install xprof; older installs ship the same
converter as tensorboard-plugin-profile). CPU only; run it on the VM or on a laptop.

    python scripts/xplane_to_trace.py <host>.xplane.pb out.trace.json.gz

gunzip the output before running the CCL-Bench tools, and apply ccl-bench PR #59 first: without it
total_trace_time is 1000x too small and most TPU collectives are not counted as communication.
"""
import gzip
import json
import re
import sys
from pathlib import Path


def load_converter():
    try:
        from xprof.convert import raw_to_tool_data
    except ImportError:
        try:
            from tensorboard_plugin_profile.convert import raw_to_tool_data
        except ImportError:
            sys.exit("neither xprof nor tensorboard-plugin-profile is installed: pip install xprof")
    return raw_to_tool_data


def convert(xplane, out):
    raw = load_converter().xspace_to_tool_data([str(xplane)], "trace_viewer", {})
    data = raw[0] if isinstance(raw, tuple) else raw
    if isinstance(data, str):
        data = data.encode()
    if not data:
        sys.exit(f"{xplane}: the converter returned no trace data")
    trace = json.loads(data)   # validate before writing
    events = trace.get("traceEvents", []) if isinstance(trace, dict) else []
    devices = sorted({e["args"]["name"] for e in events if e.get("ph") == "M" and e.get("name") == "process_name"
                      and re.fullmatch(r"/device:TPU:\d+", str(e.get("args", {}).get("name", "")))})
    with gzip.open(out, "wb") as f:
        f.write(data)
    print(f"{out}: {len(events)} events, {len(devices)} TPU device tracks")
    if not devices:
        print("WARNING: no '/device:TPU:<n>' tracks; the CCL-Bench TPU tools will find nothing to measure")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
