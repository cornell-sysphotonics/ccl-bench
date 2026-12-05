"""Model steps on the TPU chips of a vLLM-JAX/TPU Chrome trace (device 'XLA Modules' threads).

Two layouts:
  * the model forward is one XLA module per step: 'jit_step_fun*' (vLLM-TPU) or 'jit_run_model_impl*' (JAX model path);
  * the step is split over many modules (attention and FFN on different chips, one program per layer): a step then
    starts with 'jit_embed*' and ends with the next 'jit_final_norm*' on the same chip. This span includes the gaps
    between the programs of one step, but not sampling or host work between steps.
"""
import re

WHOLE_STEP = ("jit_step_fun", "jit_run_model_impl")


def device_steps(events):
    """{chip number: (pid, [(start_us, duration_us), ...])} for chips that have at least one step."""
    meta = [e for e in events if isinstance(e, dict) and e.get("ph") == "M"]
    chips = {}
    for e in meta:
        if e.get("name") == "process_name":
            m = re.fullmatch(r"/device:TPU:(\d+)", e.get("args", {}).get("name", ""))
            if m:
                chips[e["pid"]] = int(m.group(1))
    tids = {(e["pid"], e.get("tid")) for e in meta
            if e.get("name") == "thread_name" and e.get("args", {}).get("name") == "XLA Modules"}
    mods = {pid: [] for pid in chips}
    for e in events:
        if (isinstance(e, dict) and e.get("ph") == "X" and e.get("pid") in chips
                and (e["pid"], e.get("tid")) in tids and e.get("dur") is not None):
            mods[e["pid"]].append((float(e["ts"]), float(e["dur"]), str(e.get("name", ""))))
    out = {}
    for pid, ms in mods.items():
        ms.sort()
        steps = [(ts, d) for ts, d, n in ms if n.startswith(WHOLE_STEP)]
        if not steps:
            start = None
            for ts, d, n in ms:
                if n.startswith("jit_embed"):
                    start = ts
                elif n.startswith("jit_final_norm") and start is not None:
                    steps.append((start, ts + d - start))
                    start = None
        if steps:
            out[chips[pid]] = (pid, steps)
    return out
