"""Which moves change when the button is kept down? Holds for 10 decisions against tapping once.

    py -3.13 tools/hold_test.py <pid>
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import mbenv
from bot import fight

NAMES = fight.NAMES_OF_BUTTONS


def attempt(game, side, choices, total=100):
    """(move, frames in it) in order."""
    game.env.load(fight.START)
    record = game.record()
    right = record[side * fight.WORDS + fight.X] <= record[(1 - side) * fight.WORDS + fight.X]
    frames = [frame for d, name in choices for frame in fight.encode(right, d, NAMES.index(name))]
    out = []
    for frame in frames + [mbenv.pad()] * (total - len(frames)):
        row = [mbenv.pad(), mbenv.pad()]
        row[side] = frame
        game.env.run([row])
        move = int(game.record()[side * fight.WORDS + fight.PATTERN])
        if out and out[-1][0] == move:
            out[-1][1] += 1
        else:
            out.append([move, 1])
    return out


game = fight.Fight(int(sys.argv[1]))
game.open()
try:
    for side in (0, 1):
        print(f"player {side + 1}: {game.names[side]}")
        for button, hold in (("A", "hold A"), ("B", "hold B"), ("C", "hold C"), ("shield", "hold D")):
            for d, way in ((0, "standing"), (3, "crouching")):
                tap, held = attempt(game, side, [(d, button)] + [(d, "no button")] * 9), attempt(game, side, [(d, hold)] * 10)
                print(f"  {way} {button}: {'changes' if tap != held else 'same'}   tap {tap}  hold {held}")
        for motion in ("236", "214", "623", "22"):
            for b in "ABC":
                tap = attempt(game, side, [(0, motion + b)] + [(0, "no button")] * 9)
                held = attempt(game, side, [(0, motion + b)] + [(0, "hold " + b)] * 9)
                print(f"  {motion}{b}: {'changes' if tap != held else 'same'}" + (f"   tap {tap}  hold {held}" if tap != held else ""))
finally:
    game.close()
