"""Trend of a run's log in chunks of a million decisions: the averages that show how its play changes."""
import json, sys
import numpy as np
rows = [json.loads(l) for l in open(sys.argv[1])]
size = float(sys.argv[2]) if len(sys.argv) > 2 else 1e6
keys = ("won_vs_others", "ko", "length", "foresees", "reads_right", "read_extra", "entropy")
chunks = {}
for r in rows:
    if "won_vs_others" in r and r["won_vs_others"] is not None:
        chunks.setdefault(int(r["decisions"] // size), []).append(r)
print("millions " + " ".join(f"{k:>13}" for k in keys))
for c, part in sorted(chunks.items()):
    vals = [np.mean([r[k] for r in part if r.get(k) is not None]) if any(r.get(k) is not None for r in part) else float("nan") for k in keys]
    print(f"{c * size / 1e6:5.1f}-{(c + 1) * size / 1e6:4.1f} " + " ".join(f"{v:13.3f}" for v in vals) + f"  ({len(part)} updates)")
