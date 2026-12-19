"""Fresh fights for finished networks, separate from the checks that picked them.

    py -3.13 -m bot.measure runs/moves/best.pt runs/moves/latest.pt --against runs/moves/start.pt runs/moves/compare-other.pt [--fights 400]

Every network also fights the game's CPU. Results overall and by matchup.
"""
import argparse
import json
import pathlib
import time

import torch

from . import fight, progress
from .train import Crew, copies, plain, together


def load(path):
    saved = torch.load(path, weights_only=False)
    state = saved.get("policy", saved)
    if len(state["mean"]) not in (fight.OBS, fight.OBS + fight.NOTES, fight.OBS + fight.NOTES + fight.MORE,
                                 fight.OBS + fight.NOTES + fight.MORE + fight.TIMING,
                                 fight.OBS + fight.NOTES + fight.MORE + fight.TIMING + fight.SHOTS):
        raise SystemExit(f"{path} does not fit the current layout")
    return plain(state)


def wants_notes(states):
    """Must the fights give the habits and score too? Without them such a network reads other numbers in their place, with no
    error: all its results before 2026-12-17 11:30 were measured that way."""
    states = [state for state in states if state is not None]
    notes = any(len(state["mean"]) >= fight.OBS + fight.NOTES for state in states)
    if notes and any("entry.weight" in state for state in states):
        raise SystemExit("a network with habits cannot be measured together with one that reads the move list")
    return notes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("networks", nargs="+", type=pathlib.Path)
    parser.add_argument("--against", nargs="*", type=pathlib.Path, default=[])
    parser.add_argument("--fights", type=int, default=400)
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument("--save", type=pathlib.Path, help="also write {network: {opponent: [mean swing, standard error, won, fights]}}")
    parser.add_argument("--by-pair", type=pathlib.Path, help="also write {network: {opponent: {matchup: the same four numbers}}}")
    args = parser.parse_args()
    networks, others = {str(p): load(p) for p in args.networks}, {p.stem: load(p) for p in args.against}
    crew = Crew(copies(args.games), int(time.time()) % 2 ** 31, notes=wants_notes([*networks.values(), *others.values()]))
    scores, by_pair = {}, {}
    try:
        for path, net in networks.items():
            # Fights against itself say nothing.
            rivals = {p.stem: others[p.stem] for p in args.against if p.resolve() != pathlib.Path(path).resolve()}
            tables = crew.evaluate(net, {"cpu": None, **rivals}, args.fights)
            for name in ("cpu", *rivals):
                row = together([rows[name] for rows in tables.values()])
                mean, error = progress.score(row["swings"])
                scores.setdefault(pathlib.Path(path).stem, {})[name] = [mean, error, row["won"], row["fights"]]
                by_pair.setdefault(pathlib.Path(path).stem, {})[name] = {
                    pair: [*progress.score(rows[name]["swings"]), rows[name]["won"], rows[name]["fights"]] for pair, rows in tables.items()}
                print(f"{path} vs {name}: won {row['won']}/{row['fights']} ({row['won'] / row['fights']:.1%}), swing {mean:+.3f} "
                      f"+-{progress.SURE * error:.3f} | " + ", ".join(
                          f"{pair} {rows[name]['won']}/{rows[name]['fights']}" for pair, rows in tables.items()), flush=True)
        if args.save:
            args.save.write_text(json.dumps(scores))
        if args.by_pair:
            args.by_pair.write_text(json.dumps(by_pair))
    finally:
        crew.close()


if __name__ == "__main__":
    main()
