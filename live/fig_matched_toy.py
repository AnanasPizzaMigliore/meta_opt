"""Plot first valid default- and low-priority GPU-encoder blocks of the matched Toybox replay.

From the repository root, run: python live/fig_matched_toy.py
"""
import json

import matplotlib.pyplot as plt

from refresh_cost import COMPOSITOR, ROOT, block_samples, log_samples, read_blocks

SESSION = COMPOSITOR / "matched_toy"
OUTPUT = ROOT / "data/measurements/matched_toy_refresh_timeline_2026-12-06.pdf"


def main():
    samples = log_samples(SESSION)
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
        block_id = int(block["block"])
        observed = block_samples(samples, block)
        times, tears, stale = zip(*[
            ((t / 1000 - start) / 60, 1000 * tear / hz, 100 * old / hz)
            for t, hz, tear, old, _ in observed
        ])
        seconds = {round(s[0] / 1000) for s in observed}
        gaps = sorted(set(range(min(seconds), max(seconds) + 1)) - seconds)
        for ax, values, color in zip(axes[:, column], (stale, tears), ("#155778", "#923f1d")):
            for read in reads:
                if read["block"] == block_id:
                    left = (read["start_dev_ms"] / 1000 - start) / 60
                    right = (read["end_dev_ms"] / 1000 - start) / 60
                    ax.axvspan(left, right, color="#d3d7e0", lw=0, zorder=0)
            ax.vlines(times, 0, values, colors=color, lw=0.65)
            ax.plot([(t - start) / 60 for t in gaps], [0.97] * len(gaps), linestyle="none",
                    color="#404040", marker="x", markersize=2.2, markeredgewidth=0.6,
                    transform=ax.get_xaxis_transform())
            ax.set_xlim(0, 10.1)
            ax.set_ylim(bottom=0)
            ax.set_xticks(range(0, 11, 2))
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8, length=2)
        axes[0, column].set_title(title, fontsize=9, loc="left")
    axes[0, 0].set_ylabel("Stale (%)", fontsize=9)
    axes[1, 0].set_ylabel("Tear / 1k refreshes", fontsize=9)
    fig.align_ylabels(axes[:, 0])
    fig.supxlabel("Time into block (min)", fontsize=9)
    fig.savefig(OUTPUT, metadata={"Title": "Matched Toybox replay", "Author": ""})


if __name__ == "__main__":
    main()
