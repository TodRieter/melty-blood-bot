"""Measure two networks against the game's CPU and each other, and set up a run that starts from the better one.

    py -3.13 -m bot.compare runs/roster-moves runs/evening-moves runs/moves [--games 4] [--fights 200]

Writes runs/moves/start.pt (the winner), compare-other.pt (the other, never trained against), and
runs/moves-start/latest.pt: the winner with the new moves at a tenth of its presses, for bot.train --start.
"""
import argparse
import pathlib
import time

import numpy as np
import torch

from . import fight, grow_moves, progress
from .train import Crew, copies, plain, together

TRIAL = 0.10            # share of presses the new moves start with


def winner(cpu, duel):
    """0 or 1. cpu: each network's (mean, error) against the CPU. duel: the first's against the second."""
    gap, noise = cpu[0][0] - cpu[1][0], progress.SURE * np.hypot(cpu[0][1], cpu[1][1])
    if abs(gap) > noise:
        return 0 if gap > 0 else 1
    return 0 if duel[0] > 0 else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("one", type=pathlib.Path)
    parser.add_argument("two", type=pathlib.Path)
    parser.add_argument("run", type=pathlib.Path)
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument("--fights", type=int, default=200)
    args = parser.parse_args()
    saved = [torch.load(folder / "latest.pt", weights_only=False) for folder in (args.one, args.two)]
    nets = [plain(row["policy"]) for row in saved]
    crew = Crew(copies(args.games), int(time.time()) % 2 ** 31)
    try:
        started, scores = time.time(), []
        for folder, net, others in ((args.one, nets[0], {"cpu": None, args.two.name: nets[1]}),
                                    (args.two, nets[1], {"cpu": None})):
            tables = crew.evaluate(net, others, args.fights)
            for name in others:
                row = together([rows[name] for rows in tables.values()])
                scores.append(progress.score(row["swings"]))
                print(f"{folder.name} vs {name}: won {row['won']}/{row['fights']}, swing {scores[-1][0]:+.3f} "
                      f"+-{progress.SURE * scores[-1][1]:.3f}   " + ", ".join(
                          f"{pair}: {rows[name]['won']}/{rows[name]['fights']}" for pair, rows in tables.items()), flush=True)
        print(f"took {time.time() - started:.0f} s")
        best = winner((scores[0], scores[2]), scores[1])
        parts = crew.ask("collect", nets[best], 2048)
        rows, frames = (np.concatenate([part[0][key] for part in parts]) for key in ("obs", "frames"))
    finally:
        crew.close()
    policy = {name: value.clone() for name, value in saved[best]["policy"].items()}
    logit = grow_moves.odds(nets[best], rows, frames, TRIAL)
    args.run.mkdir(parents=True, exist_ok=True)
    torch.save(policy, args.run / "start.pt")
    torch.save(saved[1 - best]["policy"], args.run / "compare-other.pt")
    policy["button.bias"] = policy["button.bias"].clone()
    policy["button.bias"][fight.OLD_BUTTONS:] = logit
    begin = args.run.with_name(args.run.name + "-start")
    begin.mkdir(exist_ok=True)
    torch.save({"policy": policy, "pool": saved[best]["pool"], "obs": fight.OBS}, begin / "latest.pt")
    print(f"starting from {(args.one, args.two)[best].name}; new moves start at logit {logit:.2f}")


if __name__ == "__main__":
    main()
