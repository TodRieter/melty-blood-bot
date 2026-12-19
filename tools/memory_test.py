"""Does a network use its own memory in the real game? It plays players with habits, best of three and then more rounds: once
remembering, once with its memory and the habit notes emptied before every round, against the same players.

    py -3.13 tools/memory_test.py runs/memory/latest.pt [--opponents 64]
"""
import argparse
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bot.measure import load
from bot.train import Crew, copies


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("network", type=pathlib.Path)
    parser.add_argument("--opponents", type=int, default=64)
    parser.add_argument("--games", type=int, default=8)
    args = parser.parse_args()
    crew = Crew(copies(args.games), int(time.time()) % 2 ** 31, notes=True, listed=False)
    try:
        table = {way: np.array(rows) for way, rows in crew.adaptation(load(args.network), args.opponents).items()}
    finally:
        crew.close()
    for way, rows in table.items():
        print(f"{way:6} health lead by round: " + ", ".join(f"{v:+.2f}" for v in rows.mean(0)))
    gain = (table["kept"] - table["wiped"])[:, 1:].mean(1)
    print(f"remembering is worth {gain.mean():+.3f} +-{1.96 * gain.std(ddof=1) / len(gain) ** .5:.3f} of a health bar a round, from the second round on")


if __name__ == "__main__":
    main()
