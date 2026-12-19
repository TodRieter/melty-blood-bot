"""bot/held.json from tools/discover_moves.py: for every character, its moves that change when the button is held, as
(first choice, choice kept, decisions kept), for fight.Commit. Also a long moon charge for everyone.

    py -3.13 tools/held_table.py            reads runs/moves/<character>-<copy>.json and runs/moves/ids.json
"""
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
MOTIONS = ("236", "214", "623", "22", "421")
SLOTS = 8                       # fight.HELD_SLOTS
MOON = 30                       # frames of a long moon charge


def decisions(frames, motion):
    """Decisions to keep the button down after the first: a motion presses on its last 2 frames, a plain hold on all 4."""
    return math.ceil((frames - (2 if motion else 4)) / 4) + 1


def build(rows):
    table = []
    for row in rows:
        if not row["plain"][0] or not row["held"]:
            continue
        name, hold = row["input"], row["held"][0]["hold"]
        motion = next((m for m in MOTIONS if name.startswith(m) and name[len(m):] in ("A", "B", "C")), None)
        if motion:
            button = name[len(motion):]
            table.append([name, f"hold {button}", decisions(hold, True)])
        elif name in ("5A", "5B", "5C"):
            table.append([f"hold {name[1]}", f"hold {name[1]}", decisions(hold, False)])
    return table[:SLOTS - 1] + [["moon charge", "moon charge", decisions(MOON, False)]]


def main():
    ids = json.loads((ROOT / "runs" / "moves" / "ids.json").read_text())
    out = {}
    for name, character in ids.items():
        files = sorted((ROOT / "runs" / "moves").glob(f"{name}-*.json"))
        out[str(character)] = build(json.loads(files[0].read_text()))
        print(name, out[str(character)])
    (ROOT / "bot" / "held.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
