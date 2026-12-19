"""Which specials change when their button is held, and after how long (2026-12-18, the user: Aoko's Floating Starmine, moon
charge "hold OK", Blowback Edge moves "changed by holding down the button used when activating the skill").

    py -3.13 tools/discover_moves.py <pid> [<pid> ...]        one process per copy; both players of each copy are tried

From the start of a round, with full meter and moon gauge, one player does a motion and a button, keeps the button down for
HOLDS frames, lets go, and is watched for WATCH frames; the other stands still. What happens (the moves it goes through, the
objects it makes) is compared with not holding at all: the first hold that does something else is the charge time.
Results go to runs/moves/<character>.json and are printed.
"""
import json
import multiprocessing as mp
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mbenv
from bot import fight

MOTIONS = {"236": (2, 3, 6), "214": (2, 1, 4), "623": (6, 2, 3), "22": (2, 5, 2), "41236": (4, 1, 2, 3, 6),
           "63214": (6, 3, 2, 1, 4), "421": (4, 2, 1), "2 (moon charge)": (2,), "5": (5,)}
BUTTONS = {"A": fight.A, "B": fight.B, "C": fight.C, "B+C": fight.B | fight.C, "A+B": fight.A | fight.B}
HOLDS = (0, 6, 12, 20, 30, 45, 60, 90)
WATCH = 150


def run_one(game, side, motion, buttons, hold):
    """Frames of inputs from the start: motion one direction a frame, the button on its last, held `hold` frames more."""
    game.env.load(fight.START)
    game.fill_meters()
    rows = game.record().reshape(2, -1)
    facing_right = int(rows[side, fight.X]) <= int(rows[1 - side, fight.X])
    ways = [w if facing_right else fight.MIRRORED[w] for w in motion]
    frames = [(w, 0) for w in ways[:-1]] + [(ways[-1], buttons)] + [(5 if len(motion) > 1 else ways[-1], buttons)] * hold
    frames += [(5, 0)] * WATCH
    moves, objects = [], set()
    for way, pressed in frames:
        inputs = np.zeros((1, 2), np.uint32)
        inputs[0, side] = mbenv.pad(way, pressed)
        inputs[0, 1 - side] = mbenv.pad(5, 0)
        ran, rounds = game.env.run(inputs)
        if rounds:
            break
        move = int(game.record().reshape(2, -1)[side, fight.PATTERN])
        if not moves or moves[-1] != move:
            moves.append(move)
        addresses, actors = game.env.actors()
        for address, actor in zip(addresses, actors):
            if address - game.env_shift() not in fight.PLAYER_ADDRESSES and actor[fight.OWNER] == side:
                objects.add(int(actor.view("<i4")[fight.PATTERN]))
    return [m for m in moves if m not in (0, 10, 11, 12, 13)], sorted(objects)


def work(pid, out):
    game = fight.Fight(pid, seed=0, notes=False, listed=False)
    found = []
    try:
        game.open()
        for side in (0, 1):
            name = game.names[side]
            rows = []
            for motion_name, motion in MOTIONS.items():
                for button_name, buttons in BUTTONS.items():
                    plain = run_one(game, side, motion, buttons, 0)
                    changes = []
                    for hold in HOLDS[1:]:
                        got = run_one(game, side, motion, buttons, hold)
                        if got != plain and (not changes or got != changes[-1]["result"]):
                            new_moves = [m for m in got[0] if m not in plain[0]]
                            new_objects = [o for o in got[1] if o not in plain[1]]
                            changes.append({"hold": hold, "result": got, "new_moves": new_moves, "new_objects": new_objects})
                    rows.append({"input": motion_name + button_name, "plain": plain, "held": changes})
            found.append((name, rows))
    finally:
        game.close()
    out.put((pid, found))


def main():
    pids = [int(p) for p in sys.argv[1:]]
    queue = mp.Queue()
    for pid in pids:
        mp.Process(target=work, args=(pid, queue)).start()
    folder = ROOT / "runs" / "moves"
    folder.mkdir(exist_ok=True)
    for _ in pids:
        pid, found = queue.get()
        for name, rows in found:
            (folder / f"{name.lower().replace(' ', '-')}-{pid}.json").write_text(json.dumps(rows, indent=1))
            print(f"\n{name} (copy {pid}):")
            for row in rows:
                if not row["plain"][0]:
                    continue                    # nothing came out of it
                held = "; ".join(f"held {c['hold']} frames: new moves {c['new_moves']} new objects {c['new_objects']}"
                                 for c in row["held"]) or "holding changes nothing"
                print(f"  {row['input']:>18}: moves {row['plain'][0][:6]} objects {row['plain'][1][:6]} | {held}")


if __name__ == "__main__":
    main()
