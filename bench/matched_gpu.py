"""Matched-work GPU-sharing replay: does moving the vision encoder to the GPU, and the GPU context priority, change
what reading costs a foreground XR app, when the reading work is identical?

Every reader block replays the same 24 real crops (frames on which OCR parsed a date, the crops the cross-check
reads; seeded sample) at the same arrival times (one every PERIOD_S seconds from the block start), with the same
model, task-vocabulary output head, prompt order and stop rule. Only two things vary:
  encoder placement   G = vision encoder on the GPU (tiled kernel), C = on the CPU (--no-mmproj-offload, 4 threads)
  GPU context priority  D = default, L = low (cl_qcom_priority_hint via GGML_OPENCL_CONTEXT_PRIORITY=low)
  (added 2026-12-10) S = GPU encoder with split dispatches; M / K = CPU encoder with -ub 128 / -ub 32 (see CONF)
A = app alone (server stopped). No OCR runs. Default order A GD CD GL CL CL GL CD GD A (counterbalanced).
A read that arrives while the previous one runs waits (its queueing is logged); the block ends after its last read
returns, but not before PERIOD_S * N_READS seconds, so every reader block does the same work.

Output in OUT/<name>/: blocks.tsv (block, cond, start/end on the headset clock, valid), reads.jsonl (one line per
read: scheduled and actual device times, server timings, answer), <name>_b<i>_<cond>.tsv (reader intervals in the
live loop's '#' format, so live/compositor_eval.py and live/compositor_split.py work unchanged), vrapi.log.

  SERIAL=<ip>:5555 APP=com.meta.samples.discover python3 matched_gpu.py <name> [ORDER...]
"""
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

ADBQ = os.environ.get("E2E_ADB") or str(Path.home() / "android-sdk/platform-tools/adb")
os.environ["E2E_ADB"] = ADBQ
SERIAL = os.environ["SERIAL"]
os.environ["ANDROID_SERIAL"] = SERIAL
import e2e_bench as eb            # noqa: E402
import server_bench as sb         # noqa: E402

sb.ADB = ADBQ
APP = os.environ.get("APP", "com.meta.samples.discover")
PERIOD_S = float(os.environ.get("PERIOD_S", 25))
N_READS = int(os.environ.get("N_READS", 24))
ALONE_S = int(os.environ.get("ALONE_S", 300))
GAP_S = int(os.environ.get("GAP_S", 45))
WORK = Path(os.environ.get("META_OPT_WORK", Path.home()))
LOC = WORK / "qwen/phone_bench/questcap_captures/pilot2/loc"
OUT = WORK / "qwen/phone_bench/dvfs/revision/matched"
R = sb.R
SPLIT_MS = os.environ.get("SPLIT_MS", "2.5")
CONF = {  # same model, head, prompt order and stop rule; only encoder placement and priority differ
    "G": (sb.TV, eb.BYPASS, ""),
    "C": (sb.TV, eb.BYPASS, "--no-mmproj-offload"),
    # 2026-12-10 additions (need MATCHED_BIN=llama-server-opencl-split, built with GGML_OPENCL_SPLIT_MS support):
    # S = GPU encoder, its long attention matmuls enqueued as ~SPLIT_MS ms dispatches (same kernels, same results)
    "S": (sb.TV, eb.BYPASS + " GGML_OPENCL_SPLIT_MS=" + SPLIT_MS, ""),
    # 2026-12-14 dispatch-target sweep: F / W = the same split with ~1 ms / ~5 ms dispatches
    "F": (sb.TV, eb.BYPASS + " GGML_OPENCL_SPLIT_MS=1.0", ""),
    "W": (sb.TV, eb.BYPASS + " GGML_OPENCL_SPLIT_MS=5.0", ""),
    # M / K = CPU encoder, language-model prefill in 128- / 32-token batches (bounds each LM kernel)
    "M": (sb.TV, eb.BYPASS, "--no-mmproj-offload -ub 128"),
    "K": (sb.TV, eb.BYPASS, "--no-mmproj-offload -ub 32"),
}
PRIO_BIN = os.environ.get("MATCHED_BIN", "llama-server-opencl-prio")
# optional per-block Perfetto trace (added 2026-12-10): TRACE_CFG = local text config (its duration is set here);
# the trace of block i is pulled to <out>/trace_b<i>_<cond>.pftrace
TRACE_CFG = os.environ.get("TRACE_CFG")
TDIR = "/data/misc/perfetto-traces"


def trace_start(name, i, cond, secs):
    if not TRACE_CFG:
        return None
    cfg = Path(TRACE_CFG).read_text() + f"\nduration_ms: {int(secs * 1000)}\n"
    (sb.HERE / "trace_m.cfg").write_text(cfg)
    subprocess.run([ADBQ, "push", str(sb.HERE / "trace_m.cfg"), f"{R}/trace_m.cfg"], capture_output=True)
    f = f"{TDIR}/{name}_b{i}_{cond}.pftrace"
    out = sb.sh(f"rm -f {f}; cat {R}/trace_m.cfg | perfetto --txt -c - -o {f} --background 2>&1")
    pid = re.findall(r"^(\d+)\s*$", out, re.M)
    time.sleep(2)
    return (f, pid[-1] if pid else None)


def trace_stop(t, out, i, cond):
    if not t:
        return
    f, pid = t
    if pid:
        sb.sh(f"kill -TERM {pid} 2>/dev/null")
    for _ in range(30):                        # wait for perfetto to finalise the file
        if not pid or not sb.sh(f"ps -p {pid} -o PID= 2>/dev/null").strip():
            break
        time.sleep(1)
    subprocess.run([ADBQ, "pull", f, str(out / f"trace_b{i}_{cond}.pftrace")], capture_output=True)
    sb.sh(f"rm -f {f}")


def crops():
    """24 frames with an OCR date (held-out products), seeded; same list in every block and every session."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "policies"))
    import real_eval as re_
    import reading_policy as rp
    c = []
    for p in sorted(re_.TRUTH):
        if p < "p004":
            continue
        for cl in "abdc":
            d = re_.L / f"{p}_{cl}_rot0"
            m, r = json.load(open(d / "meta.json")), json.load(open(d / "reads_cap1024.json"))
            for f in sorted(r)[:rp.BUDGET]:
                if re_.ocr_date(m[f]) != rp.NONE:
                    c.append(f"{p}_{cl}_rot0/x2/{f}")
    random.seed(20261202)
    return random.sample(c, N_READS)


def dev_ms():
    for _ in range(10):                       # Wi-Fi adb can drop a shell call; retry
        out = sb.sh('n=$(date +%s%N); echo ${n%??????}').strip()
        if out.isdigit():
            return int(out)
        time.sleep(3)
    raise RuntimeError("headset clock unavailable")


def fg_ok():
    return APP in sb.sh("dumpsys activity activities | grep -m1 topResumedActivity")


def read(img):
    """One VLM read of a crop; returns (reply json, device start ms, device end ms)."""
    import base64
    imgc = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," +
            base64.b64encode((LOC / img).read_bytes()).decode()}}
    payload = {"messages": [{"role": "user", "content": [imgc, {"type": "text", "text": sb.PROMPT}]}],
               "max_tokens": 128, "temperature": 0, "stream": False, "cache_prompt": False,
               "chat_template_kwargs": {"enable_thinking": False}, "stop": ["\n"]}
    body = json.dumps(payload).encode()
    req = (f"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"
           f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n").encode() + body
    (sb.HERE / "req_m.http").write_bytes(req)
    for attempt in range(4):
        subprocess.run([ADBQ, "push", str(sb.HERE / "req_m.http"), f"{R}/req_m.http"], capture_output=True)
        raw = sb.sh(f'n=$(date +%s%N); echo T0 ${{n%??????}}; {R}/httpc {sb.PORT} {R}/req_m.http; '
                    f'n=$(date +%s%N); echo; echo T1 ${{n%??????}}')
        t0, t1 = re.search(r"T0 (\d+)", raw), re.findall(r"T1 (\d+)", raw)
        if "{" in raw and t0 and t1:
            return json.loads(raw[raw.index("{"):raw.rindex("}") + 1]), int(t0.group(1)), int(t1[-1])
        print(f"  retry {attempt + 1} for {img}: empty reply", flush=True)
        time.sleep(3)
    raise RuntimeError(f"no reply for {img}")


def start_server(cond):
    enc, prio = cond[0], cond[1]
    model, env, extra = CONF[enc]
    os.environ["LLAMA_SERVER_BIN"] = PRIO_BIN
    os.environ["LLAMA_SERVER_ENV"] = "GGML_OPENCL_CONTEXT_PRIORITY=low" if prio == "L" else ""
    eb.start(model, env, extra)
    eb.read("0003.jpg", False, True)          # warm-up outside the crop set


def stop_server():
    sb.sh("pkill -f '[l]lama-server-opencl'")


def main(name, order):
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    imgs = crops()
    (out / "crops.txt").write_text("\n".join(imgs) + "\n")
    if not fg_ok():
        sys.exit(f"ABORT: {APP} is not in front")
    stop_server()
    first = int(os.environ.get("RESUME_AT", 1))   # resume: keep the running VrApi logger and blocks.tsv
    if first == 1:
        sb.sh(f"logcat -c; pkill -f '[l]ogcat -v epoch -s VrApi'; rm -f {R}/{name}_vrapi.log")
        subprocess.run([ADBQ, "shell", f"(nohup logcat -v epoch -s VrApi:I -f {R}/{name}_vrapi.log > /dev/null 2>&1 &)"],
                       stdin=subprocess.DEVNULL, capture_output=True)
        (out / "blocks.tsv").write_text("block\tcond\tstart_ms\tend_ms\tvalid\n")
    print(f"session {name}: {APP}, order {' '.join(order)}, {N_READS} reads every {PERIOD_S:g} s -> {out}", flush=True)
    status = 0
    for i, cond in enumerate(order, first):
        if cond != "A":
            start_server(cond)
        tr = trace_start(name, i, cond, (ALONE_S if cond == "A" else PERIOD_S * N_READS) + 60)
        t0 = dev_ms()
        h0 = time.time()
        print(f"{time.strftime('%T')} block {i} ({cond}) started", flush=True)
        valid, miss, last_fg = 1, 0, time.time()
        tsv = open(out / f"{name}_b{i}_{cond}.tsv", "w") if cond != "A" else None
        if tsv:
            tsv.write("clip\trule\tanswer\tdecision_ms\texamined\tvlm_calls\tlast_frame_idx\n")
        k = 0
        end_at = h0 + (ALONE_S if cond == "A" else PERIOD_S * N_READS)
        while True:
            now = time.time()
            if cond != "A" and k < N_READS and now >= h0 + k * PERIOD_S:
                img = imgs[k]
                js, a, b = read(img)
                t = js.get("timings", {})
                msg = js["choices"][0]["message"]["content"]
                row = dict(block=i, cond=cond, k=k, image=img, sched_dev_ms=t0 + int(k * PERIOD_S * 1000),
                           start_dev_ms=a, end_dev_ms=b, wall_s=(b - a) / 1e3, prompt_n=t.get("prompt_n"),
                           prompt_ms=t.get("prompt_ms"), decode_ms=t.get("predicted_ms"), gen=t.get("predicted_n"),
                           out=msg, date=eb.date_of(msg))
                with open(out / "reads.jsonl", "a") as fh:
                    fh.write(json.dumps(row) + "\n")
                rid = f"r{k:02d}"
                tsv.write(f"#\t{rid}\tmatched\tstart_epoch_ms\t{a}\n#\t{rid}\tmatched\t0\t{b - a}\tvlm\t{b - a}\n"
                          f"{rid}\tmatched\t{'-'.join(row['date'])}\t{b - row['sched_dev_ms']}\t1\t1\t0\n")
                tsv.flush()
                print(f"  {cond} {k:2d} {img:28s} tok {row['prompt_n']:5} prefill {row['prompt_ms'] / 1e3:5.2f} "
                      f"decode {row['decode_ms'] / 1e3:4.2f} wall {row['wall_s']:5.2f} s "
                      f"late {(a - row['sched_dev_ms']) / 1e3:5.1f} s  {row['date']}", flush=True)
                k += 1
                continue
            if time.time() - last_fg >= 30:
                last_fg = time.time()
                miss = 0 if fg_ok() else miss + 1
                if miss:
                    print(f"{time.strftime('%T')}   {APP} not in front ({miss})", flush=True)
                if miss >= 2:
                    valid = 0
                    break
            if time.time() >= end_at and (cond == "A" or k >= N_READS):
                break
            time.sleep(0.2)
        t1 = dev_ms()
        trace_stop(tr, out, i, cond)
        if tsv:
            tsv.close()
        stop_server()
        with open(out / "blocks.tsv", "a") as fh:
            fh.write(f"{i}\t{cond}\t{t0}\t{t1}\t{valid}\n")
        print(f"{time.strftime('%T')} block {i} ({cond}) done, valid={valid}, {(t1 - t0) / 1e3:.0f} s", flush=True)
        if not valid:
            print("WATCHDOG: session stopped", flush=True)
            status = 5
            break
        if i < first + len(order) - 1:
            time.sleep(GAP_S)
    sb.sh("pkill -f '[l]ogcat -v epoch -s VrApi'")
    subprocess.run([ADBQ, "pull", f"{R}/{name}_vrapi.log", str(out / "vrapi.log")], capture_output=True)
    n = sum("FPS=" in l for l in open(out / "vrapi.log", errors="ignore")) if (out / "vrapi.log").exists() else 0
    print(f"{time.strftime('%T')} SESSION_END status={status} vrapi lines={n}", flush=True)
    sys.exit(status)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or "A GD CD GL CL CL GL CD GD A".split())
