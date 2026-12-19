import json, sys, pathlib
import numpy as np
sys.path.insert(0, ".")
from bot import fight, reads
P = np.load("runs/timers/players.npy")
W = P.shape[1] // 2
seen = {f["at"] for f in json.load(open("bot/fields.json")) if f["kind"] != "byte"}
seen_bytes = {f["at"] // 4 for f in json.load(open("bot/fields.json")) if f["kind"] == "byte"}
def runs(mask):
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None: start = i
        if not m and start is not None: out.append((start, i)); start = None
    return [r for r in out if r[1] - r[0] >= 4]
for name, test in (("hit", lambda p: (p >= 600) & (p < 700) & ~np.isin(p, list(reads.LYING))),
                   ("block", lambda p: np.isin(p, [17, 18, 19]))):
    score = np.zeros(W); ends = np.zeros(W); n = 0
    for side in (0, 1):
        rec = P[:, side * W:(side + 1) * W].astype(np.int64)
        for a, b in runs(test(rec[:, fight.PATTERN])):
            seg = rec[a:b]
            d = np.diff(seg, axis=0)
            score += (d == -1).mean(0)
            ends += (np.abs(seg[-1]) <= 1)
            n += 1
    score /= n; ends /= n
    best = np.argsort(-(score + ends))[:6]
    print(name, n, "runs")
    for w in best:
        print(f"  word {w} (0x{w*4:X}): counts down {score[w]:.2f}, ends near 0 {ends[w]:.2f}, seen by bot: {w in seen or w in seen_bytes}")
# a frame count within the current move: goes up by one, back to 0/1 when the move changes
score = np.zeros(W); n = 0
for side in (0, 1):
    rec = P[:, side * W:(side + 1) * W].astype(np.int64)
    pat = rec[:, fight.PATTERN]
    same = pat[1:] == pat[:-1]
    d = np.diff(rec, axis=0)
    score += (d[same] == 1).mean(0) + (np.abs(rec[1:][~same]) <= 1).mean(0)
best = np.argsort(-score)[:6]
print("frame within move")
for w in best:
    print(f"  word {w} (0x{w*4:X}): {score[w]/4:.2f}, seen by bot: {w in seen or w in seen_bytes}")
