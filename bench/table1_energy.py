"""Table 1, energy column: energy per read on battery (energy_bench.py output; 40 crops, 2 rounds in opposite order).

  python bench/table1_energy.py
Per image: mean over the two rounds; per configuration: median over images of the energy a read adds above the
configuration's own idle power, and of its total energy; mean idle power with the model loaded.
"""
import collections
import json
import statistics as st
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "data" / "measurements"
rows = [json.loads(l) for l in open(D / "energy_battery.jsonl")]
by = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    by[r["config"]][r["image"]].append(r)


def med(c, key):
    return st.median(st.mean(x[key] for x in rs) for rs in by[c].values())


print(f"{'config':14s} {'above idle (J)':>15s} {'total (J)':>10s} {'idle (W)':>9s}")
for c in by:
    print(f"{c:14s} {med(c, 'e_above_idle_j'):15.1f} {med(c, 'e_j'):10.1f} "
          f"{st.mean(x['p_idle_w'] for rs in by[c].values() for x in rs):9.2f}")
for a, b in (("orig", "+stop_if"), ("orig_max", "+stop_if_max")):
    print(f"{b} / {a}: above idle {med(b, 'e_above_idle_j') / med(a, 'e_above_idle_j'):.2f}x, "
          f"total {med(b, 'e_j') / med(a, 'e_j'):.2f}x")
