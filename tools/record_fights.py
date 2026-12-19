"""Write down what both players do in a running copy, only by reading its memory. The fights are not touched.

    py -3.13 tools/record_fights.py <pid> <seconds> <file.npy>

One row a change: for each player move, frame in it, x, y, health, successful shields. Training shows the game about every
four frames; a reading taken in the middle of a step may mix two frames.
"""
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import mbenv
import peek

AT = (0x1C, 0x20, 0x64, 0x68, 0x8C, 0xB2C)

if __name__ == "__main__":
    pid, seconds, target = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    game, rows, end, reads = peek.Game(pid), [], time.time() + seconds, 0
    words = [a // 4 for a in AT]
    while time.time() < end:
        record = np.frombuffer(game.read(mbenv.PLAYER, mbenv.PLAYER_BYTES * 2), "<i4").reshape(2, -1)
        row = record[:, words].ravel()
        reads += 1
        if not rows or (row != rows[-1]).any():
            rows.append(row.copy())
        time.sleep(0)
    np.save(target, np.array(rows))
    print(pid, "readings", reads, "rows", len(rows))
