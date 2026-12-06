"""Reanalyse archived display and frame traces for the paper revision.

From the repository root:
  python live/display_revision.py > data/measurements/display_revision_2026-12-06.txt
"""
import csv
import gzip
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "policies"))
from live_eval import act_times, re_, tri
from replay_time import VLM, clip_frames

COMPOSITOR = ROOT / "data/compositor"
LIVE = ROOT / "data/real/live2"
CONDITIONS = ("GD", "GL", "CD", "CL")
TEAR_LINE = re.compile(r"^\s*(\d+\.\d+).*?Tear=(\d+),")
TELEMETRY = re.compile(
    r"CPU\d+/GPU=(\d+)/(\d+),(\d+)/(\d+)MHz,.*?PLS=(\d+),Temp=([\d.]+)C/([\d.]+)C"
)


def read_blocks(directory):
    with (directory / "blocks.tsv").open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def read_log(directory):
    filename = directory / "vrapi.log"
    if filename.exists():
        return filename.open(errors="replace")
    return gzip.open(filename.with_suffix(".log.gz"), "rt", errors="replace")


def overlap_samples(start, end):
    """Integer endpoints of one-second buckets with positive interval overlap."""
    return range(math.floor(start) + 1, math.ceil(end) + 1)


def whole_samples(start, end):
    """Use the same whole-second convention as matched_stage_tears.py."""
    return range(math.ceil(start) + 1, math.floor(end) + 1)


def matched_read_cost(directory):
    with read_log(directory) as stream:
        observed = {
            int(float(match[1])): int(match[2])
            for line in stream
            if (match := TEAR_LINE.match(line))
        }
    with (directory / "reads.jsonl").open() as stream:
        reads = [json.loads(line) for line in stream]
    by_block = defaultdict(list)
    by_crop = defaultdict(list)
    for read in reads:
        start = read["start_dev_ms"] / 1000
        end = read["end_dev_ms"] / 1000
        prompt_end = start + read["prompt_ms"] / 1000
        assert start < prompt_end <= end
        running = set(overlap_samples(start, end)).intersection(observed)
        whole = set(whole_samples(start, prompt_end)).intersection(observed)
        boundary = set(overlap_samples(start, prompt_end)).intersection(observed)
        by_block[read["block"]].append((read, running))
        by_crop[read["cond"], read["image"]].append((whole, boundary))

    print(f"== {directory.name}: full-read overlapping buckets; no baseline subtraction")
    exposure = defaultdict(lambda: [0, 0])
    for block in read_blocks(directory):
        if block["cond"] == "A" or block["valid"] != "1":
            continue
        selected = by_block[int(block["block"])]
        first = (int(block["start_ms"]) + 3000) / 1000
        last = int(block["end_ms"]) / 1000
        block_samples = {t for t in observed if first <= t <= last}
        running = set.union(*(samples for _, samples in selected)) & block_samples
        count = sum(observed[t] for t in running)
        exposure[block["cond"]][0] += count
        exposure[block["cond"]][1] += len(running)
        queue = [(r["start_dev_ms"] - r["sched_dev_ms"]) / 1000 for r, _ in selected]
        print(
            f"  {block['block']:>2} {block['cond']}  n={len(selected)}  "
            f"{count}/{len(running)} tears/samples = {count / len(running):.3f}/s; "
            f"{count / len(selected):.2f} tears/read; "
            f"queue median/max {median(queue):.2f}/{max(queue):.2f} s"
        )

    default_events, default_seconds = exposure["GD"]
    low_events, low_seconds = exposure["GL"]
    rate_change = (low_events / low_seconds) / (default_events / default_seconds) - 1
    print(
        f"  GPU default -> low, pooled: {default_seconds} -> {low_seconds} read-overlap seconds; "
        f"{default_events} -> {low_events} tears; rate {rate_change:+.1%}"
    )

    print("  Paired mean GPU minus CPU tears/s, by treatment of prompt boundaries:")
    images = sorted({read["image"] for read in reads})
    common = [
        image for image in images
        if all(any(whole for whole, _ in by_crop[cond, image]) for cond in CONDITIONS)
    ]
    for gpu, cpu in (("GD", "CD"), ("GL", "CL")):
        for label, index, candidates in (
            ("whole, pair eligible", 0, images),
            ("whole, all four eligible", 0, common),
            ("overlap, pair eligible", 1, images),
        ):
            differences = []
            for image in candidates:
                cells = [
                    [t for pair in by_crop[cond, image] for t in pair[index]]
                    for cond in (gpu, cpu)
                ]
                if all(cells):
                    gpu_rate, cpu_rate = [sum(observed[t] for t in cell) / len(cell) for cell in cells]
                    differences.append(gpu_rate - cpu_rate)
            print(f"    {gpu}-{cpu} {label}: {sum(differences) / len(differences):+.2f} (n={len(differences)})")


def clock_telemetry(directory):
    print(f"== {directory.relative_to(ROOT)}: VrApi telemetry by block")
    with read_log(directory) as stream:
        samples = []
        for line in stream:
            tear_match = TEAR_LINE.match(line)
            fields = TELEMETRY.search(line)
            if tear_match and fields:
                samples.append((float(tear_match[1]) * 1000, tuple(map(float, fields.groups()))))

    def span(values):
        return f"{min(values):g}..{max(values):g}"

    for block in read_blocks(directory):
        if block["valid"] != "1":
            continue
        first, last = int(block["start_ms"]), int(block["end_ms"])
        rows = [fields for t, fields in samples if first + 3000 <= t <= last]
        if rows:
            cpu_level, gpu_level, cpu, gpu, power, battery, sensor = zip(*rows)
            print(
                f"  {block['block']:>2} {block['cond']:>2}  n={len(rows)}  "
                f"levels CPU {span(cpu_level)} GPU {span(gpu_level)}; "
                f"MHz CPU {span(cpu)} GPU {span(gpu)}; "
                f"PLS {span(power)}; Temp battery {span(battery)} C sensor {span(sensor)} C"
            )
        else:
            print(f"  {block['block']:>2} {block['cond']:>2}: no VrApi telemetry")


def toybox_baselines():
    print("== Toybox app-alone diagnostics from the same VrApi samples")
    warp_time = re.compile(r",TW=([\d.]+)ms")
    for session in ("comp_toybox1", "matched_toy"):
        directory = COMPOSITOR / session
        with read_log(directory) as log:
            samples = [
                (float(tear[1]) * 1000, float(warp[1]))
                for line in log
                if (tear := TEAR_LINE.match(line)) and (warp := warp_time.search(line))
            ]
        for block in read_blocks(directory):
            if block["cond"] != "A" or block["valid"] != "1":
                continue
            first, last = int(block["start_ms"]), int(block["end_ms"])
            times = sorted(warp for t, warp in samples if first + 3000 <= t <= last)
            p95 = times[round(0.95 * (len(times) - 1))]
            print(f"  {session}, block {block['block']}: p95 TW {p95:.2f} ms (n={len(times)})")


def deciding_frame():
    path = LIVE / "live2_xcheck_opt.tsv"
    acted = act_times(path)
    reads = {}
    evidence, action = [], []
    with path.open() as stream:
        for line in stream:
            row = line.rstrip("\n").split("\t")
            if row[0] == "#":
                if len(row) >= 8 and row[5] == "vlm":
                    reads[row[1], int(row[4]), row[7]] = int(row[3])
                continue
            if row[0] == "clip":
                continue
            clip, rule, answer, done, *_ = row
            product, posture, _ = clip.split("_")
            truth = None if posture == "c" else tuple(re_.TRUTH[product])
            if re_.outcome(tri(answer), truth) == "correct":
                evid_s = reads[clip, int(done), answer] * 0.75
                act_s = acted[clip, rule][int(done)] / 1000
                assert act_s >= evid_s
                evidence.append(evid_s)
                action.append(act_s)
    print("== PP-OCRv5 cross-check: scheduled replay arrival of the deciding read's input frame vs loop action")
    print(f"  n={len(evidence)}, median input {median(evidence):g} s, median action {median(action):g} s")
    print(f"  by 12 s: input {sum(t <= 12 for t in evidence)}; action {sum(t <= 12 for t in action)}")


def replay_checkpoints():
    print("== Real-time replay: correct decisions at fixed deadlines and completion")
    for filename, selected_rule in (
        ("live2_ocronly.tsv", "ocr2"),
        ("live2_xcheck_opt.tsv", "xcheck"),
        ("live2_v6t_ocronly.tsv", "ocr2"),
        ("live2_v6t_xcheck.tsv", "xcheck"),
    ):
        path = LIVE / filename
        acted = act_times(path)
        times = []
        with path.open() as stream:
            for row in csv.DictReader(
                (line for line in stream if not line.startswith("#")), delimiter="\t"
            ):
                if row["rule"] != selected_rule:
                    continue
                clip = row["clip"]
                product, posture, _ = clip.split("_")
                truth = None if posture == "c" else tuple(re_.TRUTH[product])
                if re_.outcome(tri(row["answer"]), truth) == "correct":
                    end = int(row["decision_ms"])
                    times.append(acted.get((clip, selected_rule), {}).get(end, end))
        counts = ", ".join(f"{sec} s: {sum(t <= sec * 1000 for t in times)}" for sec in (5, 10, 20))
        print(f"  {filename} ({selected_rule}): {counts}, end: {len(times)}")


def desktop_headset_agreement():
    with VLM.open() as stream:
        headset = {row["image"]: row for line in stream if (row := json.loads(line))}
    totals = Counter()
    for product in sorted(re_.TRUTH):
        if product < "p004":
            continue
        for posture in "abdc":
            for frame in clip_frames(product, posture, headset, {}):
                desktop, device = frame["vlm"], frame["hvlm"]
                assert device is not None
                if desktop == device:
                    label = "same parsed answer"
                elif desktop == re_.rp.NONE:
                    label = "headset date only"
                elif device == re_.rp.NONE:
                    label = "desktop date only"
                else:
                    label = "different dates"
                totals[label] += 1
    print("== Desktop/headset parsed-answer agreement, offline held-out frames")
    for label, count in sorted(totals.items()):
        print(f"  {label}: {count}")


def profiled_kernels():
    print("== Idle encoder kernel traces (tiled path enabled in run_kprof.sh)")
    for path in sorted((ROOT / "data/kprof").glob("*_E.csv.gz")):
        with gzip.open(path, "rt") as stream:
            rows = list(csv.DictReader(stream, skipinitialspace=True))
        slowest = max(rows, key=lambda row: float(row["exec duration (ms)"]))
        print(f"  {path.name}: {slowest['kernel name']}, {float(slowest['exec duration (ms)']):.1f} ms")


def main():
    for session in ("matched_disc", "matched_toy"):
        matched_read_cost(COMPOSITOR / session)
    for directory in (
        COMPOSITOR / "comp_full1",
        COMPOSITOR / "comp_full1b",
        COMPOSITOR / "comp_prio1",
        COMPOSITOR / "comp_toybox1",
        LIVE / "toy_ocr_vs_vlm",
        COMPOSITOR / "matched_disc",
        COMPOSITOR / "matched_toy",
        COMPOSITOR / "matched_e2e_quill",
        COMPOSITOR / "matched_e2e_quill/ubatch128",
        COMPOSITOR / "matched_e2e_quill/ocr_only",
    ):
        clock_telemetry(directory)
    toybox_baselines()
    deciding_frame()
    replay_checkpoints()
    desktop_headset_agreement()
    profiled_kernels()


if __name__ == "__main__":
    main()
