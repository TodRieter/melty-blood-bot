"""Random fights on every training copy, recording the players every frame and all actors every 10th frame.

    py -3.13 tools/census.py <out folder> [frames per copy]

Starts each fight from slot 0 and goes back there on a KO or a new round. Leaves the copies held at slot 0.
"""
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import mbenv
from mbenv import pad

HP = 0x8C // 4
DIRS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 6, 4, 2, 5, 5, 3, 1]


def census(pid, frames, rng):
    env = mbenv.Env(pid)
    env.watch([(mbenv.PLAYER, mbenv.PLAYER_BYTES * 2)])
    env.load(0)
    players, actors, owners = [], [], []
    left, now = [0, 0], [pad(), pad()]
    while len(players) < frames:
        for p in (0, 1):
            if left[p] <= 0:
                button = int(1 << rng.integers(4)) if rng.random() < 0.5 else 0
                if rng.random() < 0.1:
                    button = int(rng.choice([3, 5, 6, 9, 12, 7]))
                now[p], left[p] = pad(int(rng.choice(DIRS)), button), int(rng.integers(1, 12))
            left[p] -= 1
        _, rounds = env.run([tuple(now)])
        record = env.regions[0].view("<i4")
        players.append(record.copy())
        if len(players) % 10 == 0:
            at, rows = env.actors()
            actors.append(rows)
            owners.append(at)
        if rounds or record[HP] <= 0 or record[HP + mbenv.PLAYER_BYTES // 4] <= 0:
            env.load(0)
    env.load(0)
    return np.array(players), actors, owners


def main():
    out = pathlib.Path(sys.argv[1])
    frames = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    rng = np.random.default_rng(7)
    for line in open(os.path.join(os.environ.get("MB_GAME", r"E:\MeltyBlood-Bot"), "matchups.txt")):
        pid, one, two = line.split()
        players, actors, at = census(int(pid), frames, rng)
        np.save(out / f"players-{one}-{two}.npy", players)
        np.save(out / f"actors-{one}-{two}.npy", np.concatenate(actors))
        np.save(out / f"actor-at-{one}-{two}.npy", np.concatenate(at))
        np.save(out / f"actor-count-{one}-{two}.npy", np.array([len(a) for a in at]))
        print(one, two, "done", flush=True)


if __name__ == "__main__":
    main()
