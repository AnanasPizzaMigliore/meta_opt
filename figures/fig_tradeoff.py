"""Display cost against time to a correct answer beside Quill Player (paper Figure 3).

Parses data/measurements/refresh_cost_2026-12-06.txt (made by live/refresh_cost.py): per-block refreshes, Tear
counts and stale percentages, and pooled answer summaries for the two VLM sessions and the separate OCR-only session.
Rates are pooled over both blocks of a setting (events / observed refreshes; stale weighted by refreshes).

  python figures/fig_tradeoff.py [out.pdf]
"""
import collections, re, sys
import matplotlib.pyplot as plt

SRC = "data/measurements/refresh_cost_2026-12-06.txt"
SECTIONS = {"data/compositor/matched_e2e_quill:": "s1", "data/compositor/matched_e2e_quill/ubatch128:": "s2",
            "data/compositor/matched_e2e_quill/ocr_only:": "ocr"}
BLOCK = re.compile(r"^\s+\d+\s+(\w+)\s*:\s+\d+ samples, \d+ Hz,\s+(\d+) refreshes,\s+(\d+) tears .*?stale ([\d.]+)%")
ANS = re.compile(r"^\s+(\w+)\s*: (\d+) correct by 20 s, (\d+) correct at end, (\d+) wrong, \d+ false, ([\d.]+) s median")
LABEL = {("s1", "GD"): "GPU enc., default", ("s1", "GL"): "GPU enc., low", ("s1", "CD"): "CPU enc., default",
         ("s1", "CL"): "CPU enc., low", ("s1", "X"): "All on CPU", ("s2", "BD"): "Batched, default",
         ("s2", "BL"): "Batched, low", ("s2", "X"): "All on CPU (s.2)", ("ocr", "O"): "OCR repeat only"}


def parse():
    sec, blocks, ans = None, collections.defaultdict(lambda: [0, 0, 0.0]), {}
    for line in open(SRC):
        if line.startswith("=="):
            sec = SECTIONS.get(line.split()[1])
            continue
        if sec is None:
            continue
        m = BLOCK.match(line)
        if m and m[1] != "A":
            b = blocks[(sec, m[1])]; n = int(m[2]); b[0] += n; b[1] += int(m[3]); b[2] += n * float(m[4])
        m = ANS.match(line)
        if m:
            ans[(sec, m[1])] = (int(m[2]), int(m[3]), int(m[4]), float(m[5]))
    return {k: (1000 * b[1] / b[0], b[2] / b[0], ans[k]) for k, b in blocks.items()}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "data/measurements/quill_tradeoff_2026-12-07.pdf"
    pts = parse()
    for k, (tear, stale, a) in sorted(pts.items()):
        print(f"{LABEL[k]:20s} Tear/1k {tear:5.2f}  stale {stale:5.2f}%  by20 {a[0]:2d}  end {a[1]:2d}  wrong {a[2]}  median {a[3]:.1f} s")
    style = {"s1": dict(marker="o", color="#155778"), "s2": dict(marker="s", color="#7a5195", mfc="white"),
             "ocr": dict(marker="*", color="#923f1d", markersize=8)}
    fig, axes = plt.subplots(2, 1, figsize=(3.33, 3.0), sharex=True, layout="constrained")
    off = {("s1", "GD"): (6, 0), ("s1", "GL"): (-6, 0), ("s1", "CD"): (0, 8), ("s1", "CL"): (0, 8), ("s1", "X"): (6, 0),
           ("s2", "BD"): (-6, 0), ("s2", "BL"): (6, -3), ("s2", "X"): (6, 0), ("ocr", "O"): (7, 0)}
    for (sec, c), (tear, stale, a) in pts.items():
        for ax, y in zip(axes, (stale, tear)):
            ax.plot(a[3], y, linestyle="none", markersize=style[sec].pop("markersize", 5) if False else (8 if sec == "ocr" else 5),
                    **{k: v for k, v in style[sec].items() if k != "markersize"})
        dx, dy = off.get((sec, c), (4, 2))
        axes[1].annotate(LABEL[(sec, c)], (a[3], tear), xytext=(dx, dy), textcoords="offset points", fontsize=6,
                         ha="right" if dx < 0 else ("center" if dx == 0 else "left"), va="center")
    axes[0].set_ylabel("Stale (%)", fontsize=8)
    axes[1].set_ylabel("Tear / 1k refreshes", fontsize=8)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Median time to a correct date (s)", fontsize=8)
    axes[1].set_xlim(8, 42)
    from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
    axes[1].yaxis.set_major_locator(FixedLocator([0.1, 0.3, 1, 3, 10]))
    axes[1].yaxis.set_major_formatter(FixedFormatter(["0.1", "0.3", "1", "3", "10"]))
    axes[1].yaxis.set_minor_locator(NullLocator())
    axes[1].set_ylim(0.1, 10)
    for ax in axes:
        ax.tick_params(labelsize=7, length=2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.align_ylabels(axes)
    fig.savefig(out, metadata={"Title": "Quill trade-off", "Author": ""})


if __name__ == "__main__":
    main()
