"""Run one workload end to end on GPU (Perlmutter) or TPU (Cloud TPU VM): start vLLM, wait for it, warm up, sweep concurrency, shut down.

Run on a Perlmutter compute node (after `salloc`, with the cs5470-ep env active), from any directory.

Examples:
    python scripts/run_workload.py --config C1                                   # GPU, defaults below
    python scripts/run_workload.py --platform tpu --config C1                    # same run on TPU
    python scripts/run_workload.py --config C2 --concurrency 256 128 64 32 16
    python scripts/run_workload.py --config C3 --workload decode --reps 3
    python scripts/run_workload.py --config C1 --dry-run                         # print commands only
    python scripts/run_workload.py --config C4                                   # 8 GPUs: inside `salloc -N 2`
    python scripts/run_workload.py --platform tpu --config C6                    # TPU: C3 + fused EP kernel

On GPU, run on a Perlmutter compute node (after `salloc`, cs5470-ep env active). On TPU, run on
the TPU VM with the vllm-tpu env active. Either way, from any directory.

C4 and C5 use 8 devices. On GPU that is 2 Perlmutter nodes: run inside a 2-node `salloc` from the
first node; the script starts the second node's part with `srun`. On TPU it is one v6e-8 VM
(ct6e-standard-8t, a single host with 8 chips), so everything runs locally.
    C4  GPU: one server across both nodes, TP=4 inside each node x DP=2, EP over all 8 GPUs
        TPU: one server over all 8 chips, EP=8; --c4-layout tp8 (default) or tp4dp2 (same as GPU)
    C5  two independent C3 servers (GPU: one per node; TPU: chips 0-3 and 4-7) behind
        scripts/lb_proxy.py on the usual port
    C6  TPU: C3 plus the fused EP MoE kernel (USE_FUSED_EP_MOE_V2=1), on 4 or 8 chips.
        GPU: run C4/C5 with --extra-server-args="--all2all-backend naive" (or ="--enable-dbo") and --name C6-...
        Values that start with "--" must be attached with "=", or argparse reads them as a new option.

Each run writes one folder, results/<platform>/<run-name>/:
    run_meta.json        exact commands, args, versions, hostname, devices
    c<C>_r<R>.json       vllm bench serve results (what the plots read)
    logs/server.log      vllm serve output (GPU C4/C5 also write server_node1.log, TPU C5 server_replica1.log;
                         C5 also proxy.log)
    logs/warmup.log      warm-up client output
    logs/c<C>_r<R>.log   client output for each point (the summary table you see in the terminal)
    logs/driver.log      everything this script printed
Plot them with `python analysis/plot_throughput.py`.
"""
import argparse
import json
import os
import glob
import shlex
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# Parallel layout per config (see the proposal's experiment table). Each maps the
# device count to vLLM serve flags; C4/C5 use multi-node or multi-replica plans.
CONFIGS = {
    "C1": lambda n: ["--tensor-parallel-size", str(n)],                                   # TP only, no EP
    "C2": lambda n: ["--data-parallel-size", str(n), "--enable-expert-parallel"],         # EP, DP attention
    "C3": lambda n: ["--tensor-parallel-size", str(n), "--enable-expert-parallel"],       # EP + TP attention
    "C4": lambda n: ["--tensor-parallel-size", str(n), "--enable-expert-parallel"],       # EP=8 across 2 nodes
}
# 8-device configs (see server_plan). On GPU they span 2 nodes x 4 GPUs; on TPU, one v6e-8 host.
MULTI_NODE = {"C4", "C5"}
GPUS_PER_NODE = 4
DP_RPC_PORT = 13345     # C4: head node's data-parallel RPC port
REPLICA_PORT = 8100     # C5: each replica's own port (TPU: 8100 and 8101); the proxy listens on --port

# GPU C4: NCCL over Slingshot (docs/gpu/c4.md). The env's pip NCCL has no libfabric plugin and
# silently falls back to TCP sockets (~3.4x slower C4), so borrow NERSC's aws-ofi-nccl plugin.
# It links libcudart.so.12 (the env is CUDA 13), hence the CUDA 12 runtime dir. Graph/local buffer
# registration must be off, or CUDA graph capture fails (cudaErrorStreamCaptureInvalidated).
# NCCL_NET makes a missing plugin fail at startup instead of falling back. C5 never crosses nodes.
# Override any of these with --server-env (e.g. NCCL_NET=Socket reproduces the TCP baseline).
NERSC_OFI_PLUGIN = "/global/common/software/nersc9/nccl/2.24.3/plugin/lib"
NERSC_CUDA12_RT = "/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/cuda/12.9/targets/x86_64-linux/lib"
GPU_C4_NCCL_ENV = {
    "NCCL_NET": "AWS Libfabric", "NCCL_SOCKET_IFNAME": "hsn", "NCCL_NET_GDR_LEVEL": "PHB",
    "FI_CXI_DISABLE_HOST_REGISTER": "1", "FI_CXI_RDZV_THRESHOLD": "0",
    "NCCL_GRAPH_REGISTER": "0", "NCCL_LOCAL_REGISTER": "0",
}


# --profile nsys: Nsight Systems around each vllm serve (docs/gpu/profiling.md). Flags from vLLM's
# profiling guide: follow the spawned workers, trace kernels inside CUDA graphs, and record only
# between cudaProfilerStart/Stop, which `--profiler-config.profiler cuda` calls when
# `vllm bench serve --profile` hits /start_profile and /stop_profile (one report per window).
NSYS_FLAGS = ["--trace=cuda,nvtx,osrt", "--trace-fork-before-exec=true", "--cuda-graph-trace=node",
              "--capture-range=cudaProfilerApi", "--capture-range-end=stop-shutdown", "--kill=none", "--force-overwrite=true"]
NSYS_ENV = {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"}
NSYS_HPC_SDK_GLOB = "/opt/nvidia/hpc_sdk/Linux_x86_64/*/profilers/Nsight_Systems/bin/nsys"
NSYS_STOP_TIMEOUT = 900  # nsys writes the report after the server exits; large windows take minutes


def gpu_c4_env():
    ld = os.environ.get("LD_LIBRARY_PATH", "")
    return {"LD_LIBRARY_PATH": f"{NERSC_OFI_PLUGIN}:{NERSC_CUDA12_RT}" + (f":{ld}" if ld else ""), **GPU_C4_NCCL_ENV}

# TPU C6: the alternate all-to-all path on TPU is tpu-inference's fused EP MoE kernel instead of
# the default GMM EP kernel. Layout is C3 (TP attention + EP experts) on 4 or 8 chips.
FUSED_EP_ENV = {"USE_FUSED_EP_MOE_V2": "1"}
# TPU C4 layouts on one v6e-8. tp8 needs only the TP+EP path that C3 uses; tp4dp2 matches GPU C4
# exactly but needs data-parallel attention (the C2 path), which tpu-inference may not support.
TPU_C4_LAYOUTS = {
    "tp8": ["--tensor-parallel-size", "8", "--enable-expert-parallel"],
    "tp4dp2": ["--tensor-parallel-size", "4", "--data-parallel-size", "2", "--enable-expert-parallel"],
}
# TPU C5: two 4-chip processes on one v6e-8 host. Each process sees only its chips and forms
# its own 2x2 slice (libtpu multi-process env vars). Verify the split on the first run (see
# docs/tpu/c5.md): each server log should list 4 devices.
TPU_C5_CHIPS = ["0,1,2,3", "4,5,6,7"]
TPU_C5_ENV = {"TPU_CHIPS_PER_PROCESS_BOUNDS": "2,2,1", "TPU_PROCESS_BOUNDS": "1,1,1"}

# Workloads and phases from workloads/sharegpt/README.md, as `vllm bench serve` flags.
SHAREGPT = ["--dataset-name", "sharegpt", "--dataset-path", "{dataset_path}"]
WORKLOADS = {
    "sharegpt": SHAREGPT,                                                  # prefill + decode co-located
    "prefill": SHAREGPT + ["--sharegpt-output-len", "1"],                  # prefill-only
    "decode": ["--dataset-name", "random", "--random-input-len", "128",    # decode-only
               "--random-output-len", "1024"],
    # TraceLab coding-agent rounds (workloads/tracelab/README.md): full-context prompts up to 32k
    # tokens from scripts/prepare_tracelab.py, each with its real output length (prefill-heavy).
    "tracelab": ["--dataset-name", "custom", "--dataset-path", "{dataset_path}",
                 "--custom-output-len", "-1", "--skip-chat-template"],
}
# Per-workload changes to SERVER_FLAGS and to the default sweep. TraceLab prompts reach 32k tokens;
# each request holds ~2 GB of KV cache on average, so 4x A100-40GB serves only ~40 at once and
# throughput is flat from c16 up (C1 data): sweep 64..4 instead of 256..1 (c1 alone takes ~25 min).
WORKLOAD_SERVER = {"tracelab": {"--max-model-len": "32768"}}
WORKLOAD_CONCURRENCY = {"tracelab": [64, 32, 16, 8, 4]}

# Server settings shared by every run (workloads/sharegpt/README.md section 6).
SERVER_FLAGS = ["--max-model-len", "4096", "--max-num-seqs", "256",
                "--no-enable-prefix-caching", "--generation-config", "vllm"]

ROOT = Path(__file__).resolve().parents[1]  # repo root; results always land in ROOT/results

# Perlmutter keeps data on $PSCRATCH; the TPU VM has no scratch, so default to ~/data there.
DATA_DIR = os.path.join(os.environ.get("PSCRATCH", os.path.expanduser("~")), "data")
DEFAULT_DATASET = os.path.join(DATA_DIR, "ShareGPT_V3_unfiltered_cleaned_split.json")
DEFAULT_DATASETS = {"tracelab": os.path.join(DATA_DIR, "tracelab_500.jsonl")}  # else ShareGPT


def server_flags(workload):
    """SERVER_FLAGS with this workload's overrides (e.g. tracelab's --max-model-len 32768)."""
    flags = list(SERVER_FLAGS)
    for flag, value in WORKLOAD_SERVER.get(workload, {}).items():
        flags[flags.index(flag) + 1] = value
    return flags


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, choices=sorted(set(CONFIGS) | MULTI_NODE | {"C6"}))
    p.add_argument("--platform", default="gpu", choices=["gpu", "tpu"])
    p.add_argument("--devices", type=int, help="GPUs / TPU chips to use (default 4; C4/C5: 8)")
    p.add_argument("--model", default="Qwen/Qwen3-30B-A3B")
    p.add_argument("--workload", default="sharegpt", choices=sorted(WORKLOADS))
    p.add_argument("--dataset-path", help="default: $PSCRATCH/data/ShareGPT_V3_unfiltered_cleaned_split.json "
                                         "(tracelab: $PSCRATCH/data/tracelab_500.jsonl)")
    p.add_argument("--concurrency", type=int, nargs="+",
                   help="sweep points, run in this order (default: 256 128 ... 1, high to low; with --profile: 64)")
    p.add_argument("--num-prompts", type=int, default=500)
    p.add_argument("--reps", type=int, default=1, help="repeats per concurrency (final runs: 3)")
    p.add_argument("--name", help="results folder name (default: <config>-<workload>-<model>-<devices><platform>)")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--startup-timeout", type=int,
                   help="seconds to wait for the server (default 1200 on GPU, 3600 on TPU: XLA compiles every batch shape)")
    p.add_argument("--skip-existing", action="store_true", help="skip points whose result file exists")
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--extra-server-args", default="", help='extra vllm serve flags; attach with "=" because they start with "--", '
                        'e.g. --extra-server-args="--all2all-backend naive"')
    p.add_argument("--server-env", nargs="*", default=[], metavar="KEY=VALUE",
                   help="extra environment variables for the vllm serve process(es), recorded in run_meta.json")
    p.add_argument("--c4-layout", choices=sorted(TPU_C4_LAYOUTS),
                   help="TPU C4 only: tp8 = TP8 + EP8 (default), tp4dp2 = TP4 x DP2 + EP8 like GPU C4")
    p.add_argument("--profile", choices=["nsys"],
                   help="GPU: wrap each vllm serve in Nsight Systems and record one short window per "
                        "concurrency instead of a sweep (results folder gets a -nsys suffix)")
    p.add_argument("--profile-prompts", type=int,
                   help="prompts per profiled window (default: the window's concurrency, at least 16)")
    p.add_argument("--dry-run", action="store_true", help="print the commands without running anything")
    args = p.parse_args(argv)
    if args.dataset_path is None:
        args.dataset_path = DEFAULT_DATASETS.get(args.workload, DEFAULT_DATASET)
    if args.concurrency is None:
        args.concurrency = ([64] if args.profile else
                            WORKLOAD_CONCURRENCY.get(args.workload, [256, 128, 64, 32, 16, 8, 4, 2, 1]))
    if args.profile:
        if args.platform != "gpu":
            p.error("--profile nsys is GPU only; on TPU use scripts/profile_tpu.py")
        if args.config not in {"C4", "C5"}:
            p.error("Experimental runner requires C4 or C5")
        if len(args.concurrency) != 1:
            p.error("Use one capture window per launch")
    elif args.profile_prompts:
        p.error("--profile-prompts needs --profile")
    if args.devices is None:
        args.devices = 8 if args.config in MULTI_NODE else 4
    if args.config in MULTI_NODE and args.devices != 8:
        where = f"2 nodes x {GPUS_PER_NODE} GPUs" if args.platform == "gpu" else "one v6e-8 VM"
        p.error(f"{args.config} is defined for {where} = 8 devices")
    if args.config == "C6":
        if args.platform != "tpu":
            p.error('C6 on GPU: run C4 or C5 with --extra-server-args="--all2all-backend naive" and --name C6-...')
        if args.devices not in (4, 8):
            p.error("TPU C6 runs on 4 chips (v6e-4) or 8 chips (v6e-8)")
    tpu_c4 = args.config == "C4" and args.platform == "tpu"
    if args.c4_layout and not tpu_c4:
        p.error("--c4-layout only applies to --config C4 --platform tpu")
    if tpu_c4 and not args.c4_layout:
        args.c4_layout = "tp8"
    try:
        args.server_env = dict(kv.split("=", 1) for kv in args.server_env)
    except ValueError:
        p.error("--server-env takes KEY=VALUE pairs")
    return args


def multi_node(args):
    """True when the run spans two Slurm nodes (GPU C4/C5); TPU runs are always one host."""
    return args.platform == "gpu" and args.config in MULTI_NODE


def server_cmd(args):
    layout = CONFIGS["C3" if args.config == "C6" else args.config](args.devices)
    return (["vllm", "serve", args.model] + layout + server_flags(args.workload)
            + ["--port", str(args.port)] + shlex.split(args.extra_server_args))


def host_ip(name):
    try:
        return socket.gethostbyname(name)
    except OSError:
        return name  # dry run off-cluster: show the hostname instead


def job_nodes():
    """Hostnames of this Slurm allocation, current node first (it runs the API / proxy)."""
    nodelist = os.environ.get("SLURM_JOB_NODELIST")
    if not nodelist:
        return []
    names = subprocess.run(["scontrol", "show", "hostnames", nodelist],
                           capture_output=True, text=True).stdout.split()
    here = socket.gethostname().split(".")[0]
    return sorted(names, key=lambda n: n != here)


def server_plan(args, nodes):
    """[(node or None for this one, role, command, env)]; plus the URLs that must answer /health.

    env holds only the variables added on top of this process's environment."""
    extra = shlex.split(args.extra_server_args)
    base = ["vllm", "serve", args.model] + server_flags(args.workload)
    env = {**(FUSED_EP_ENV if args.config == "C6" else {}), **args.server_env}
    if args.config not in MULTI_NODE:
        return [(None, "server", server_cmd(args), env)], [f"http://localhost:{args.port}/health"]
    if args.platform == "tpu":
        return tpu_server_plan(args, base, extra, env)
    head, worker = nodes[0], nodes[1]
    if args.config == "C4":
        env = {**gpu_c4_env(), **args.server_env}
        # One server over both nodes: each DP rank is TP=4 inside a node; EP = TP x DP = 8.
        dp = ["--tensor-parallel-size", str(GPUS_PER_NODE), "--enable-expert-parallel",
              "--data-parallel-size", "2", "--data-parallel-size-local", "1",
              "--data-parallel-address", host_ip(head),
              "--data-parallel-rpc-port", str(DP_RPC_PORT)]
        return ([(None, "server", base + dp + ["--port", str(args.port)] + extra, env),
                 (worker, "server_node1", base + dp + ["--headless", "--data-parallel-start-rank", "1"] + extra, env)],
                [f"http://localhost:{args.port}/health"])
    # C5: two independent C3 replicas, one per node, behind the least-loaded proxy on --port.
    replica = base + CONFIGS["C3"](GPUS_PER_NODE) + ["--port", str(REPLICA_PORT)] + extra
    proxy = [sys.executable, str(ROOT / "scripts" / "lb_proxy_profile.py"), "--port", str(args.port),
             "--upstream", f"http://localhost:{REPLICA_PORT}", f"http://{worker}:{REPLICA_PORT}"]
    return ([(None, "server", replica, env), (worker, "server_node1", replica, env), (None, "proxy", proxy, {})],
            [f"http://localhost:{REPLICA_PORT}/health", f"http://{worker}:{REPLICA_PORT}/health",
             f"http://localhost:{args.port}/health"])


def tpu_server_plan(args, base, extra, env):
    """TPU C4/C5 on one v6e-8 host (8 chips)."""
    if args.config == "C4":
        return ([(None, "server", base + TPU_C4_LAYOUTS[args.c4_layout] + ["--port", str(args.port)] + extra, env)],
                [f"http://localhost:{args.port}/health"])
    # C5: two C3 replicas on chips 0-3 and 4-7, each its own libtpu process, behind the proxy.
    plan, urls = [], []
    for i, chips in enumerate(TPU_C5_CHIPS):
        port = REPLICA_PORT + i
        replica_env = {**TPU_C5_ENV, "TPU_VISIBLE_CHIPS": chips, "TPU_PROCESS_PORT": str(8476 + i), **env}
        plan.append((None, "server" if i == 0 else f"server_replica{i}",
                     base + CONFIGS["C3"](4) + ["--port", str(port)] + extra, replica_env))
        urls.append(f"http://localhost:{port}/health")
    proxy = [sys.executable, str(ROOT / "scripts" / "lb_proxy.py"), "--port", str(args.port),
             "--upstream", *[u.removesuffix("/health") for u in urls]]
    return plan + [(None, "proxy", proxy, {})], urls + [f"http://localhost:{args.port}/health"]


def find_nsys():
    """nsys on PATH, else the newest one in Perlmutter's NVIDIA HPC SDK (no module load needed)."""
    found = shutil.which("nsys") or sorted(glob.glob(NSYS_HPC_SDK_GLOB))
    return found if isinstance(found, str) else (found[-1] if found else None)


def profile_plan(plan, nsys_dir, nsys="nsys"):
    """Wrap every vllm serve in the plan with nsys (reports in nsys_dir/<role>.<n>.nsys-rep)."""
    out = []
    for node, role, cmd, env in plan:
        if cmd[:2] == ["vllm", "serve"]:
            cmd = ([nsys, "profile", *NSYS_FLAGS, "--output", str(nsys_dir / role)]
                   + cmd + ["--profiler-config.profiler", "cuda"])
            env = {**NSYS_ENV, **env}
            node = node or socket.gethostname().split(".")[0]
            cmd = [
                "bash", "-c",
                '"$@"; rc=$?; echo "NSIGHT_EXIT=$rc"; '
                'if [ "$rc" -eq 0 ]; then sleep infinity; fi; '
                'exit "$rc"',
                "profile-wrapper", *cmd,
            ]
        out.append((node, role, cmd, env))
    return out


def export_sqlite(nsys_dir, nsys="nsys"):
    """nsys export each report to SQLite (what CCL-Bench's nsys metrics read). Best effort."""
    reports = sorted(nsys_dir.glob("*.nsys-rep"))
    if not reports:
        print(f"WARNING: no .nsys-rep in {nsys_dir}; check logs/server*.log for nsys errors")
    for rep in reports:
        sqlite = rep.with_suffix(".sqlite")
        if sqlite.exists():
            continue
        cmd = [nsys, "export", "--type", "sqlite", "--force-overwrite", "true", "--output", str(sqlite), str(rep)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        print(f"{'exported' if result.returncode == 0 else 'EXPORT FAILED'}: {sqlite.name}"
              + ("" if result.returncode == 0 else f"\n{result.stdout[-500:]}{result.stderr[-500:]}"))


def launch(node, cmd, log_path, env=None):
    """Start cmd here, or on another node of the allocation via srun (inherits this env, plus env)."""
    if node:
        cmd = ["srun", "--nodes=1", "--ntasks=1", f"--nodelist={node}",
               f"--gpus-per-node={GPUS_PER_NODE}", "--overlap"] + cmd
    log = open(log_path, "w")
    if env:
        log.write("# env: " + " ".join(f"{k}={v}" for k, v in env.items()) + "\n")
    log.write(f"$ {shlex.join(cmd)}\n")
    log.flush()
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})})


def bench_cmd(args, concurrency, num_prompts, out_dir=None, filename=None, profile=False):
    workload = [a.format(dataset_path=args.dataset_path) for a in WORKLOADS[args.workload]]
    cmd = (["vllm", "bench", "serve", "--backend", "vllm", "--model", args.model,
            "--endpoint", "/v1/completions", "--port", str(args.port)] + workload
           + ["--num-prompts", str(num_prompts), "--seed", "0", "--ignore-eos",
              "--request-rate", "inf", "--max-concurrency", str(concurrency)])
    if out_dir:
        cmd += ["--save-result", "--save-detailed", "--result-dir", str(out_dir), "--result-filename", filename]
    if profile:
        cmd += ["--profile"]
    return cmd


def points(args, out_dir):
    """[(concurrency, num_prompts, filename, profile)] in run order. Profiled windows are saved as
    profile_c<C>.json, which the sweep plots and the CCL-Bench serving export never read."""
    if args.profile:
        return [(c, args.profile_prompts or max(c, 16), f"profile_c{c}.json", True) for c in args.concurrency]
    return [(c, args.num_prompts, f"c{c}_r{rep}.json", False) for c in args.concurrency for rep in range(args.reps)]


class Tee:
    """Write to the terminal and a log file at once."""
    def __init__(self, stream, path):
        self.stream, self.file = stream, open(path, "a")

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.stream.flush()


def run_logged(cmd, log_path):
    """Run cmd, streaming its output to the terminal and to log_path."""
    print(f"$ {shlex.join(cmd)}  (log: {log_path})")
    with open(log_path, "w") as log:
        log.write(f"$ {shlex.join(cmd)}\n")
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        if proc.wait():
            sys.exit(f"command failed with exit code {proc.returncode}; see {log_path}")


def wait_for_servers(procs, urls, timeout):
    """procs: [(role, Popen, log_path)]. Waits until every URL answers, failing fast if a process exits."""
    start, pending = time.time(), list(urls)
    while time.time() - start < timeout:
        for role, proc, log_path in procs:
            if proc.poll() is not None:
                tail = log_path.read_text(errors="replace").splitlines()[-30:]
                sys.exit(f"{role} exited with code {proc.returncode} during startup. Last lines of {log_path}:\n"
                         + "\n".join(tail))
        while pending:
            try:
                with urllib.request.urlopen(pending[0], timeout=5):
                    print(f"ready: {pending[0]} after {time.time() - start:.0f}s")
                    pending.pop(0)
            except OSError:
                break
        if not pending:
            return
        time.sleep(5)
    sys.exit(f"not ready after {timeout}s: {pending[0]}; see logs/")


def stop_server(proc, timeout=60):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


# Runs in a child process: importing torch/vLLM/JAX can claim the accelerator (only one process
# may hold a TPU), and the driver has to leave it free for vllm serve.
VERSION_PROBE = """
import json
out = {}
def probe(fn):
    try:
        out.update(fn())
    except Exception as e:
        out.setdefault("probe_errors", []).append(repr(e))
def vllm_torch():
    import torch, vllm
    return {"vllm": vllm.__version__, "torch": torch.__version__}
def cuda():
    import torch
    return {"cuda": torch.version.cuda, "nccl": ".".join(map(str, torch.cuda.nccl.version()))}
def jax_tpu():
    import jax
    return {"jax": jax.__version__, "devices": [str(d) for d in jax.devices()]}
probe(vllm_torch)
probe(cuda)
probe(jax_tpu)
print(json.dumps(out))
"""


def versions(platform):
    """Best-effort versions and devices; whatever is missing on this platform is recorded, not fatal."""
    out = {"hostname": socket.gethostname()}
    probe = subprocess.run([sys.executable, "-c", VERSION_PROBE], capture_output=True, text=True)
    try:
        out.update(json.loads(probe.stdout.strip().splitlines()[-1]))
    except (IndexError, json.JSONDecodeError):
        out["probe_errors"] = [probe.stderr.strip()[-500:]]
    if platform == "gpu":
        try:
            out["gpus"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                         capture_output=True, text=True).stdout.strip().splitlines()
        except FileNotFoundError:
            pass
    return out


def main():
    args = parse_args()
    if args.startup_timeout is None:
        args.startup_timeout = 3600 if args.platform == "tpu" else 1200
    model_slug = args.model.split("/")[-1].lower()
    layout_tag = f"-{args.c4_layout}" if args.c4_layout not in (None, "tp8") else ""
    name = args.name or (f"{args.config}{layout_tag}-{args.workload}-{model_slug}-{args.devices}{args.platform}"
                         + ("-nsys" if args.profile else ""))
    out_dir = ROOT / "results" / args.platform / name
    # Nsight reports are large: keep them on $PSCRATCH (home quota is small), linked as <run>/nsys.
    scratch = os.environ.get("PSCRATCH")
    nsys_dir = Path(scratch) / "cs5470-nsys" / name if scratch else out_dir / "nsys"
    nodes = job_nodes() if multi_node(args) else []
    if multi_node(args) and len(nodes) != 2:
        if not args.dry_run:
            sys.exit(f"{args.config} needs a 2-node allocation (found {len(nodes) or 'none'}): "
                     'salloc -N 2 -C "gpu&hbm40g" --gpus-per-node 4 ...')
        nodes = ["<node0>", "<node1>"]
    elif multi_node(args) and nodes[0] != socket.gethostname().split(".")[0] and not args.dry_run:
        sys.exit(f"run this from one of the job's nodes ({', '.join(nodes)}), not {socket.gethostname()}")
    plan, health_urls = server_plan(args, nodes)
    nsys = (find_nsys() or "nsys") if args.profile else None
    if args.profile:
        plan = profile_plan(plan, nsys_dir, nsys)
    serve = plan[0][2]

    if args.dry_run:
        for node, role, cmd, env in plan:
            env_str = "".join(f"{k}={shlex.quote(v)} " for k, v in env.items())
            print(f"{role} ({node or 'this node'}): {env_str}{shlex.join(cmd)}")
        if not args.no_warmup:
            print("warmup:", shlex.join(bench_cmd(args, 16, 50)))
        for c, n, filename, profile in points(args, out_dir):
            print(f"{filename}:", shlex.join(bench_cmd(args, c, n, out_dir, filename, profile)))
        return

    if args.platform == "gpu" and socket.gethostname().startswith("login"):
        sys.exit("this is a login node; run inside `salloc` on a compute node (nid...)")
    if args.profile and not find_nsys():
        sys.exit(f"nsys not found on PATH or at {NSYS_HPC_SDK_GLOB}; see docs/gpu/profiling.md")
    if args.workload != "decode" and not Path(args.dataset_path).exists():
        hint = ("scripts/prepare_tracelab.py (see workloads/tracelab/README.md)" if args.workload == "tracelab"
                else f"docs/{args.platform}/setup.md")
        sys.exit(f"dataset not found: {args.dataset_path} (see {hint})")

    logs = out_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    if args.profile:
        nsys_dir.mkdir(parents=True, exist_ok=True)
        link = out_dir / "nsys"
        if nsys_dir != link and not link.exists():
            link.symlink_to(nsys_dir)
    sys.stdout = Tee(sys.stdout, logs / "driver.log")
    meta = {"args": vars(args), "server_cmd": serve, "server_env": plan[0][3], **versions(args.platform)}
    if len(plan) > 1:
        if nodes:
            meta["nodes"] = nodes
        meta["server_cmds"] = {role: {"node": node or (nodes[0] if nodes else socket.gethostname()),
                                      "cmd": cmd, "env": env} for node, role, cmd, env in plan}
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))

    procs = []
    try:
        for node, role, cmd, env in plan:
            log_path = logs / f"{role}.log"
            print(f"starting {role} on {node or 'this node'} (log: {log_path}):\n  {shlex.join(cmd)}")
            procs.append((role, launch(node, cmd, log_path, env), log_path))
        wait_for_servers(procs, health_urls, args.startup_timeout)
        if not args.no_warmup:
            print("warm-up (50 prompts, c=16, not saved)")
            run_logged(bench_cmd(args, 16, 50), logs / "warmup.log")
        for c, n, filename, profile in points(args, out_dir):
            if args.skip_existing and (out_dir / filename).exists():
                print(f"skip {filename} (exists)")
                continue
            print(f"=== {filename} (c={c}, {n} prompts{', profiled' if profile else ''})")
            run_logged(bench_cmd(args, c, n, out_dir, filename, profile), logs / filename.replace(".json", ".log"))

        if args.profile:
            print("Waiting for both Nsight reports", flush=True)
            deadline = time.time() + 300
            expected = ["server", "server_node1"]

            while time.time() < deadline:
                finished = all(
                    "NSIGHT_EXIT=0" in
                    (logs / f"{role}.log").read_text(errors="replace")
                    for role in expected
                )
                if finished:
                    break
                time.sleep(5)
            else:
                print("WARNING: Nsight finalization timeout")

            for role in expected:
                reports = list(nsys_dir.glob(f"{role}.*.nsys-rep"))
                reports += list(nsys_dir.glob(f"{role}.nsys-rep"))
                print(role, "reports:", reports)

    finally:
        if args.profile:
            print(f"stopping servers; nsys writes its reports now (up to {NSYS_STOP_TIMEOUT // 60} min)")
        for _, proc, _ in reversed(procs):  # proxy first, then the servers
            stop_server(proc, NSYS_STOP_TIMEOUT if args.profile else 60)
    if args.profile:
        export_sqlite(nsys_dir, nsys)
        print(f"done; Nsight reports in {nsys_dir}. Analyze on the laptop: python analysis/nsys_breakdown.py {out_dir}")
        return
    print(f"done; results in {out_dir}. Plot: python analysis/plot_throughput.py")
    print("CCL-Bench: export this run in the separate Python 3.12 analysis environment; see docs/analysis/ccl-bench.md")


if __name__ == "__main__":
    main()
