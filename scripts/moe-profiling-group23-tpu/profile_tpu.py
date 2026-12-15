"""Capture short XLA profiler traces of one TPU config, one trace per window (fixed batch shape).

The serving sweep (run_workload.py) gives the Pareto curves; these traces give the per-op
breakdown (MoE kernel / all-to-all / attention / all-reduce) for the CCL-Bench TPU metric tools.
One server stays up for all windows. Each window is first run unprofiled at the same shape, so
XLA compilation stays out of the trace, then run again with `vllm bench serve --profile`.

Run on the TPU VM (vllm-tpu env active), in tmux, NOT while a sweep is using the chips:
    python scripts/profile_tpu.py --config C3 --dry-run
    python scripts/profile_tpu.py --config C3
    python scripts/profile_tpu.py --config C6 --windows decode-bs64 decode-bs256
    python scripts/profile_tpu.py --config C4 --c4-layout tp8          # on a v6e-8

Windows (default: all five). <N> is the batch, at most 256 (--max-num-seqs):
    prefill-bs<N>   N requests x 512 random input tokens, 1 output token
    decode-bs<N>    N requests x 8 random input tokens, 14 output tokens (one short prefill, then decode)
    sharegpt-c<N>   N ShareGPT requests at concurrency N (the real length mix; ragged batches)
The prefill/decode shapes match the other team's v6e-4 cards (ccl-bench PRs #60/#61), so the
two sets of traces can be compared kernel for kernel.

Output (traces/ is git-ignored; upload the folders to the team Drive and put the link in trace_url):
    traces/tpu/<run>/run_meta.json, logs/server.log
    traces/tpu/<run>/<window>/bench.json, warmup.log, client.log
    traces/tpu/<run>/<window>/profile/...xplane.pb   raw profiler output
    traces/tpu/<run>/<window>/*.trace.json.gz        converted for CCL-Bench (scripts/xplane_to_trace.py)
Every other run_workload.py option (--model, --devices, --server-env, --extra-server-args, --port,
--startup-timeout, --dataset-path) works here too. C5 is not supported: the proxy would send the
profiler start/stop call to only one replica, and each replica is just C3, so profile C3.
"""
import argparse
import json
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_workload as rw  # noqa: E402

DEFAULT_WINDOWS = ["prefill-bs16", "decode-bs64", "decode-bs128", "decode-bs256", "sharegpt-c64"]
PREFILL_SHAPE = (512, 1)   # (input, output) tokens
DECODE_SHAPE = (8, 14)
MAX_BATCH = 256            # SERVER_FLAGS --max-num-seqs


def parse_window(name):
    m = re.fullmatch(r"(prefill|decode)-bs(\d+)|sharegpt-c(\d+)", name)
    if not m:
        raise argparse.ArgumentTypeError(f"bad window {name!r}: use prefill-bs<N>, decode-bs<N> or sharegpt-c<N>")
    batch = int(m[2] or m[3])
    if not 1 <= batch <= MAX_BATCH:
        raise argparse.ArgumentTypeError(f"{name}: batch must be 1..{MAX_BATCH} (--max-num-seqs)")
    return name


def window_bench_flags(window, args):
    """Dataset flags and batch for one window."""
    kind, batch = re.match(r"(prefill|decode|sharegpt)-\D*(\d+)", window).groups()
    batch = int(batch)
    if kind == "sharegpt":
        return ["--dataset-name", "sharegpt", "--dataset-path", args.dataset_path], batch
    inp, out = PREFILL_SHAPE if kind == "prefill" else DECODE_SHAPE
    return ["--dataset-name", "random", "--random-input-len", str(inp), "--random-output-len", str(out)], batch


def window_cmd(window, args, profile, out_dir=None):
    flags, batch = window_bench_flags(window, args)
    cmd = (["vllm", "bench", "serve", "--backend", "vllm", "--model", args.model,
            "--endpoint", "/v1/completions", "--port", str(args.port)] + flags
           + ["--num-prompts", str(batch), "--seed", "0", "--ignore-eos",
              "--request-rate", "inf", "--max-concurrency", str(batch)])
    if profile:
        cmd += ["--profile"]
    if out_dir:
        cmd += ["--save-result", "--save-detailed", "--result-dir", str(out_dir), "--result-filename", "bench.json"]
    return cmd


# Runs in a child process, like run_workload's version probe: importing vLLM must not claim the TPU.
PROFILER_PROBE = "import vllm.config as c; print('config' if hasattr(c, 'ProfilerConfig') else 'env')"


def profiler_mode(requested):
    """How this vLLM turns on the profiler: --profiler-config (newer) or VLLM_TORCH_PROFILER_DIR (older)."""
    if requested != "auto":
        return requested
    out = subprocess.run([sys.executable, "-c", PROFILER_PROBE], capture_output=True, text=True).stdout.strip()
    return out if out in ("config", "env") else "env"


def profiler_server_args(mode, profile_dir):
    """(extra serve flags, extra env) that point the server's profiler at profile_dir.

    tpu-inference's worker maps vLLM's profiler start/stop calls to jax.profiler, which writes
    <dir>/plugins/profile/<timestamp>/<host>.xplane.pb."""
    if mode == "config":
        return ["--profiler-config", json.dumps({"profiler": "torch", "torch_profiler_dir": str(profile_dir)})], {}
    return [], {"VLLM_TORCH_PROFILER_DIR": str(profile_dir)}


def snapshot(root):
    return {p: p.stat().st_size for p in root.rglob("*") if p.is_file()}


def wait_for_new_files(root, before, timeout=600, quiet=20, give_up=180):
    """Wait until the profiler has written new files and they stopped growing for `quiet` seconds.

    Returns [] if nothing at all appeared within `give_up` seconds (profiler not enabled)."""
    start, last, last_change = time.time(), None, time.time()
    while time.time() - start < timeout:
        now = {p: s for p, s in snapshot(root).items() if before.get(p) != s}
        if not now and time.time() - start >= give_up:
            return []
        if now != last:
            last, last_change = now, time.time()
        elif now and time.time() - last_change >= quiet:
            return sorted(now)
        time.sleep(5)
    return sorted(last or [])


def convert(window_dir):
    """Convert each .xplane.pb to a gzipped Chrome trace next to the window; best effort."""
    for xplane in sorted(window_dir.rglob("*.xplane.pb")):
        out = window_dir / (xplane.name.removesuffix(".xplane.pb") + ".trace.json.gz")
        proc = subprocess.run([sys.executable, str(rw.ROOT / "scripts" / "xplane_to_trace.py"), str(xplane), str(out)],
                              capture_output=True, text=True)
        print(proc.stdout.strip() or proc.stderr.strip()[-500:])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, add_help=False)
    p.add_argument("-h", "--help", action="help")
    p.add_argument("--windows", nargs="+", type=parse_window, default=DEFAULT_WINDOWS)
    p.add_argument("--profiler", choices=["auto", "config", "env"], default="auto",
                   help="how to enable vLLM's profiler (auto: detect from the installed vLLM)")
    p.add_argument("--no-convert", action="store_true", help="keep only the raw .xplane.pb files")
    ours, rest = p.parse_known_args()
    args = rw.parse_args(rest + ["--platform", "tpu"])
    if args.config == "C5":
        sys.exit("C5 is two C3 replicas behind a proxy; profile C3 instead (see this script's --help)")
    if any(w.startswith("sharegpt") for w in ours.windows) and not args.dry_run and not Path(args.dataset_path).exists():
        sys.exit(f"dataset not found: {args.dataset_path} (see docs/tpu/setup.md), or drop the sharegpt window")
    if args.startup_timeout is None:
        args.startup_timeout = 3600

    model_slug = args.model.split("/")[-1].lower()
    layout_tag = f"-{args.c4_layout}" if args.c4_layout not in (None, "tp8") else ""
    name = args.name or f"{args.config}{layout_tag}-profile-{model_slug}-{args.devices}tpu"
    out_dir = rw.ROOT / "traces" / "tpu" / name
    profile_dir = out_dir / "_profiler"   # where the server writes; moved into each window afterwards

    mode = "config" if args.dry_run and ours.profiler == "auto" else profiler_mode(ours.profiler)
    prof_flags, prof_env = profiler_server_args(mode, profile_dir)
    args.extra_server_args = shlex.join(shlex.split(args.extra_server_args) + prof_flags)
    args.server_env = {**prof_env, **args.server_env}
    plan, health_urls = rw.server_plan(args, [])

    if args.dry_run:
        print(f"profiler mode: {mode}" + (" (auto: detected on the VM; 'env' sets VLLM_TORCH_PROFILER_DIR instead)"
                                          if ours.profiler == "auto" else ""))
        for node, role, cmd, env in plan:
            print(f"{role}: {''.join(f'{k}={v} ' for k, v in env.items())}{shlex.join(cmd)}")
        for w in ours.windows:
            print(f"{w} warm-up: {shlex.join(window_cmd(w, args, False))}")
            print(f"{w} profile: {shlex.join(window_cmd(w, args, True, out_dir / w))}")
        return

    logs = out_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    profile_dir.mkdir(exist_ok=True)
    sys.stdout = rw.Tee(sys.stdout, logs / "driver.log")
    meta = {"args": vars(args), "windows": ours.windows, "profiler_mode": mode,
            "shapes": {"prefill": PREFILL_SHAPE, "decode": DECODE_SHAPE},
            "server_cmd": plan[0][2], "server_env": plan[0][3], **rw.versions("tpu")}
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))

    procs = []
    try:
        for node, role, cmd, env in plan:
            log_path = logs / f"{role}.log"
            print(f"starting {role} (log: {log_path}):\n  {shlex.join(cmd)}")
            procs.append((role, rw.launch(node, cmd, log_path, env), log_path))
        rw.wait_for_servers(procs, health_urls, args.startup_timeout)
        for w in ours.windows:
            wdir = out_dir / w
            if (wdir / "bench.json").exists():
                print(f"skip {w} (bench.json exists)")
                continue
            wdir.mkdir(exist_ok=True)
            print(f"=== {w}: warm-up at the same shape (compiles; not profiled)")
            rw.run_logged(window_cmd(w, args, False), wdir / "warmup.log")
            before = snapshot(profile_dir)
            print(f"=== {w}: profiled run")
            rw.run_logged(window_cmd(w, args, True, wdir), wdir / "client.log")
            new = wait_for_new_files(profile_dir, before)
            if not new:
                # Same server for every window: if the profiler is off for one, it's off for all of them.
                sys.exit(f"{w}: the profiler wrote nothing under {profile_dir}. Check {logs / 'server.log'} for "
                         f"profiler errors, then re-run with --profiler {'env' if mode == 'config' else 'config'}.")
            for f in new:
                dest = wdir / "profile" / f.relative_to(profile_dir)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(f), str(dest))
            print(f"{w}: {len(new)} profiler file(s) -> {wdir / 'profile'}")
            if not ours.no_convert:
                convert(wdir)
    finally:
        for _, proc, _ in reversed(procs):
            rw.stop_server(proc)
    print(f"done; traces in {out_dir}. Copy them off before the VM expires (docs/tpu/profiling.md).")


if __name__ == "__main__":
    main()
