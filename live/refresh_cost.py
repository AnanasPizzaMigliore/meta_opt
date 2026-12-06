"""Recompute the display tables and Quill answer timing from the archived blocks.

From the repository root:
  python live/refresh_cost.py > data/measurements/refresh_cost_2026-12-06.txt
"""
import csv
import json
import re
from collections import Counter, defaultdict
from statistics import median

from display_revision import COMPOSITOR, LIVE, ROOT, act_times, read_blocks, read_log, re_, tri

PER_SECOND = re.compile(
    r"^\s*(\d+\.\d+).*?FPS=\d+/(\d+),.*?Tear=(\d+),.*?Stale=(\d+),.*?App=([\d.]+)ms"
)
DISCOVER_RUNTIME = (COMPOSITOR / "comp_full1", COMPOSITOR / "comp_full1b")
QUILL = COMPOSITOR / "matched_e2e_quill"
MATCHED = (COMPOSITOR / "matched_disc", COMPOSITOR / "matched_toy")


def log_samples(directory):
    with read_log(directory) as stream:
        return [
            (float(m[1]) * 1000, int(m[2]), int(m[3]), int(m[4]), float(m[5]))
            for line in stream
            if (m := PER_SECOND.match(line))
        ]


def block_samples(samples, block):
    first = int(block["start_ms"]) + 3000
    last = int(block["end_ms"])
    return [s for s in samples if first <= s[0] <= last]


def rate(samples):
    return 1000 * sum(s[2] for s in samples) / sum(s[1] for s in samples)


def answer_times(path, rule):
    acted = act_times(path)
    counts, correct = Counter(), []
    with path.open() as stream:
        rows = csv.DictReader((line for line in stream if not line.startswith("#")), delimiter="\t")
        for row in rows:
            if row["rule"] != rule:
                continue
            clip = row["clip"]
            product, posture, _ = clip.split("_")
            truth = None if posture == "c" else tuple(re_.TRUTH[product])
            outcome = re_.outcome(tri(row["answer"]), truth)
            counts[outcome] += 1
            if outcome == "correct":
                stamped = int(row["decision_ms"])
                correct.append(acted.get((clip, rule), {}).get(stamped, stamped) / 1000)
    return counts, correct


def live_read_times(path):
    with path.open() as stream:
        return [
            int(row[6]) / 1000
            for line in stream
            if line.startswith("#\t") and len(row := line.rstrip("\n").split("\t")) >= 8 and row[5] == "vlm"
        ]


def span(values, decimals):
    ends = [f"{v:.{decimals}f}" for v in (min(values), max(values))]
    return "–".join(dict.fromkeys(ends))


def display_table(directories, quill=False):
    groups = defaultdict(list)
    responses = defaultdict(list)
    for directory in directories:
        blocks = read_blocks(directory)
        samples = log_samples(directory)
        reads_file = directory / "reads.jsonl"
        fixed_reads = defaultdict(list)
        if reads_file.exists():
            with reads_file.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    fixed_reads[row["block"]].append(row)

        print(f"== {directory.relative_to(ROOT)}: {sum(b['valid'] == '1' for b in blocks)}/{len(blocks)} valid blocks")
        for block in blocks:
            if block["valid"] != "1":
                continue
            block_id, cond = int(block["block"]), block["cond"]
            selected = block_samples(samples, block)
            refreshes = sum(s[1] for s in selected)
            stale = 100 * sum(s[3] for s in selected) / refreshes
            app_ms = sorted(s[4] for s in selected)
            app_p95 = app_ms[round(.95 * (len(app_ms) - 1))]
            fixed = fixed_reads[block_id]
            reads = [r["wall_s"] for r in fixed]
            files = list(directory.glob(f"*_b{block_id}_{cond}.tsv"))
            if quill and cond != "A":
                assert len(files) == 1
                reads = live_read_times(files[0])
                responses[cond].append(answer_times(files[0], "ocr2" if cond == "O" else "xcheck"))
            rd = median(reads) if reads else None
            row = (stale, rate(selected), app_p95, rd, selected)
            groups[cond].append(row)
            target_hz = ",".join(map(str, sorted({s[1] for s in selected})))
            print(
                f"  {block_id:2} {cond:2}: {len(selected):4} samples, {target_hz} Hz, "
                f"{refreshes:6} refreshes, {sum(s[2] for s in selected):4} tears "
                f"({row[1]:.3f}/1000), stale {stale:.3f}%, App p95 {app_p95:.2f} ms"
                + (f", {len(reads)} reads, read median {rd:.3f} s" if rd is not None else "")
            )
            if fixed and directory.name == "matched_toy":
                overlaps = [
                    s for s in selected
                    if any(r["start_dev_ms"] < s[0] and s[0] - 1000 < r["end_dev_ms"] for r in fixed)
                ]
                in_read = sum(s[2] for s in overlaps)
                print(f"         {len(overlaps)} overlap samples, {in_read} tears in reads, "
                      f"{sum(s[2] for s in selected) - in_read} outside")

    print("  Block ranges: stale %, tears/1000, App p95 ms, read median s")
    for cond, rows in groups.items():
        stale, tears, app, read, _ = zip(*rows)
        print(f"    {cond:2}  {span(stale, 2):13} {span(tears, 2):12} {span(app, 2):14}"
              + (f" {span(read, 2)}" if read[0] is not None else ""))
    if responses:
        print("  Answer summaries, pooled over two replays of the same clips:")
    for cond, blocks in responses.items():
        totals, times = Counter(), []
        for counts, correct in blocks:
            totals.update(counts)
            times.extend(correct)
        print(f"    {cond:2}: {sum(t <= 20 for t in times)} correct by 20 s, "
              f"{totals['correct']} correct at end, {totals['wrong']} wrong, "
              f"{totals['false']} false, {median(times):.2f} s median among correct answers")

    if len(directories) == 1 and directories[0] in MATCHED:
        pooled = {
            cond: rate([sample for row in rows for sample in row[-1]])
            for cond, rows in groups.items()
        }
        baseline = pooled["A"]
        for gpu, cpu in (("GD", "CD"), ("GL", "CL")):
            before, after = pooled[gpu], pooled[cpu]
            print(f"    {gpu}->{cpu}, tears/1000 pooled: {before:.3f} -> {after:.3f} "
                  f"(raw reduction {1 - after / before:.2%}); baseline {baseline:.3f}, "
                  f"excess {before - baseline:.3f} -> {after - baseline:.3f} "
                  f"(excess reduction {1 - (after - baseline) / (before - baseline):.2%})")


def matched_toy_gaps():
    """Under a nominal one-second cadence, audit gaps without imputing their counts."""
    directory = MATCHED[1]
    samples = log_samples(directory)
    with (directory / "reads.jsonl").open() as stream:
        reads = [json.loads(line) for line in stream]
    totals = defaultdict(Counter)
    print("== Matched Toybox: sensitivity to unsampled seconds")
    for block in read_blocks(directory):
        cond = block["cond"]
        if cond not in ("GD", "GL") or block["valid"] != "1":
            continue
        selected = block_samples(samples, block)
        observed = {round(s[0] / 1000) for s in selected}
        gaps = set(range(min(observed), max(observed) + 1)) - observed
        intervals = [(r["start_dev_ms"], r["end_dev_ms"])
                     for r in reads if r["block"] == int(block["block"])]
        missing_during_read = sum(
            any(start < t * 1000 and (t - 1) * 1000 < end for start, end in intervals)
            for t in gaps
        )
        totals[cond].update(samples=len(selected), tears=sum(s[2] for s in selected), gaps=len(gaps),
                            gaps_in_read=missing_during_read)
        print(f"  {block['block']} {cond}: {len(gaps)} unsampled nominal seconds, "
              f"{missing_during_read} overlap a read")
    default, low = totals["GD"], totals["GL"]
    missing = default["gaps"]
    assert low["gaps"] == 0
    needed = low["tears"] / low["samples"] * (default["samples"] + missing) - default["tears"]
    print(f"  To equal the low-priority pooled block rate, the {missing} default gaps would need "
          f"{needed / missing:.2f} tears per unsampled second on average.")


def main():
    table_sessions = (
        DISCOVER_RUNTIME, (COMPOSITOR / "comp_prio1",),
        (COMPOSITOR / "comp_toybox1",), (LIVE / "toy_ocr_vs_vlm",),
        (MATCHED[0],), (MATCHED[1],),
    )
    for sessions in table_sessions:
        display_table(sessions)
    matched_toy_gaps()
    quill_sessions = (QUILL, QUILL / "ubatch128", QUILL / "ocr_only")
    for session in quill_sessions:
        display_table((session,), quill=True)
    print("== Archive inventory, including runs outside the paper's tables")
    files = sorted(ROOT.glob("data/**/blocks.tsv"))
    for file in files:
        blocks = read_blocks(file.parent)
        print(f"  {file.parent.relative_to(ROOT)}: {sum(b['valid'] == '1' for b in blocks)}/{len(blocks)} valid")
    print(f"  {len(files)} archived block logs, {sum(map(len, table_sessions)) + len(quill_sessions)} used in the display tables.")


if __name__ == "__main__":
    main()
