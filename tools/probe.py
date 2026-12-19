"""Known inputs, and the fighter area of memory after every frame, to find what is where.

    py -3.13 tools/probe.py <pid> <out.npz>

The match must be running (not frozen). The match is put back afterwards.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import mbenv
from mbenv import pad

AREA = (0x10F9000, 0xB000)          # 0x10F9360 onwards: the fighters and objects, 0xC44 each
GLOBALS = (0xCC9000, 0x4000)        # round state, timers and gauges seem to live around here (0xCC9B50, 0xCCA0EC)

# (frames, player 1 input, player 2 input). 6 is forward for a fighter on the left, 4 back.
SCRIPT = [(60, pad(), pad()), (60, pad(6), pad()), (60, pad(4), pad()), (30, pad(), pad(6)), (30, pad(), pad(4)),
          (40, pad(8), pad()), (40, pad(2), pad(2)), (30, pad(5, 1), pad()), (30, pad(), pad()), (30, pad(5, 2), pad()),
          (30, pad(), pad()), (30, pad(5, 4), pad()), (60, pad(), pad()), (40, pad(6), pad()), (40, pad(), pad(6)),
          (30, pad(5, 1), pad()), (30, pad(5, 2), pad()), (30, pad(5, 4), pad()), (30, pad(5, 1), pad()),
          (120, pad(6), pad())]


def main():
    env = mbenv.Env(int(sys.argv[1]))
    env.watch([AREA, GLOBALS])
    env.hold()
    try:
        env.save(1)
        frames, a, b, labels = [], [], [], []
        for count, one, two in SCRIPT:
            for _ in range(count):
                env.run([(one, two)])
                a.append(env.regions[0].copy())
                b.append(env.regions[1].copy())
                labels.append((one, two))
        env.load(1)
    finally:
        env.release()
    np.savez_compressed(sys.argv[2], area=np.array(a), globals=np.array(b), inputs=np.array(labels))
    print("frames", len(a))


if __name__ == "__main__":
    main()
