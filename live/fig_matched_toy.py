"""Plot first valid default- and low-priority GPU-encoder blocks of the matched Toybox replay.

From the repository root, run: python live/fig_matched_toy.py
"""
import json
import re

import matplotlib.pyplot as plt

from display_revision import COMPOSITOR, ROOT, read_blocks, read_log

SESSION = COMPOSITOR / "matched_toy"
OUTPUT = ROOT / "data/measurements/matched_toy_timeline_2026-12-06.pdf"
COUNTERS = re.compile(r"^\s*(\d+\.\d+).*?Tear=(\d+),.*?Stale=(\d+),")


def main():
    with read_log(SESSION) as log:
        samples = [
            (float(match[1]), int(match[2]), int(match[3]))
            for line in log
            if (match := COUNTERS.match(line))
        ]
    with (SESSION / "reads.jsonl").open() as stream:
        reads = [json.loads(line) for line in stream]
    blocks = [block for block in read_blocks(SESSION) if block["valid"] == "1"]

    fig, axes = plt.subplots(
        2, 2, figsize=(7.1, 3.15), sharex=True, sharey="row",
        layout="constrained",
    )
    for column, (condition, title) in enumerate((
        ("GD", "Default GPU priority"), ("GL", "Low GPU priority")
    )):
        block = next(block for block in blocks if block["cond"] == condition)
        start = int(block["start_ms"]) / 1000
        end = int(block["end_ms"]) / 1000
        block_id = int(block["block"])
        times, tears, stale = zip(*[
            ((t - start) / 60, tear, old)
            for t, tear, old in samples
            if start + 3 <= t <= end
        ])
        for ax, values, color in zip(axes[:, column], (stale, tears), ("#155778", "#923f1d")):
            for read in reads:
                if read["block"] == block_id:
                    left = (read["start_dev_ms"] / 1000 - start) / 60
                    right = (read["end_dev_ms"] / 1000 - start) / 60
                    ax.axvspan(left, right, color="#e4e6ec", lw=0, zorder=0)
            ax.vlines(times, 0, values, colors=color, lw=0.65)
            ax.set_xlim(0, 10.1)
            ax.set_ylim(bottom=0)
            ax.set_xticks(range(0, 11, 2))
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8, length=2)
        axes[0, column].set_title(title, fontsize=9, loc="left")
    axes[0, 0].set_ylabel("Stale refreshes/s", fontsize=9)
    axes[1, 0].set_ylabel("Logged tears/s", fontsize=9)
    fig.supxlabel("Time into block (min)", fontsize=9)
    fig.savefig(OUTPUT)


if __name__ == "__main__":
    main()
