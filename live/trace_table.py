"""Paper Table 4 from the per-slice compositor CSVs (no raw traces needed).

  python live/trace_table.py

For each traced session (data/compositor/<session>/compositor_slices.csv.gz, written by live/compositor_trace.py
from the Perfetto traces) and condition: compositor half-frame GPU jobs in a read's prompt phase (encoder and
prefill; all jobs for app alone), late jobs per 1,000 (finish after their scanout begins, margin < 0), and the wait
from the compositor's CPU-side start to the job's GPU start (p99, max, median over late jobs).
"""
import csv
import gzip
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SESSIONS = [("Discover", "matched_disc2_trace", ["A", "GD", "GL", "CD", "CL"]),
            ("Quill", "matched_split_trace_quill", ["A", "GD", "SD"]),
            ("Quill, low priority", "matched_split_trace_low_quill", ["GL", "SL"])]

print(f"{'app':20s} {'cond':4s} {'jobs':>8s} {'late/1k':>8s} {'p99':>6s} {'max':>6s} {'late med':>9s}")
for app, sess, conds in SESSIONS:
    by = {}
    with gzip.open(ROOT / "data/compositor" / sess / "compositor_slices.csv.gz", "rt") as fh:
        for r in csv.DictReader(fh):
            c = r["cond"]
            if c in conds and (r["phase"] == "prompt" or c == "A"):
                by.setdefault(c, []).append((float(r["wait_ms"]), float(r["margin_ms"]) < 0))
    for c in conds:
        w = np.array([x for x, _ in by[c]]); late = np.array([l for _, l in by[c]])
        lm = np.nanmedian(w[late]) if late.any() else float("nan")
        print(f"{app:20s} {c:4s} {len(w):8d} {1000 * late.mean():8.1f} {np.nanpercentile(w, 99):6.1f} {np.nanmax(w):6.1f} {lm:9.1f}")
