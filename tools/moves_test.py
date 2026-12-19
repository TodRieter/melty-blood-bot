"""Do the held buttons, motions and dashes come out? Tries every choice from the round start of a held copy.

    py -3.13 tools/moves_test.py <pid>
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import mbenv
from bot import fight


def attempt(game, side, choice, after=40):
    """The moves this side went through, and how far it went toward the opponent."""
    game.env.load(fight.START)
    record = game.record()
    x = [int(record[fight.X]), int(record[fight.WORDS + fight.X])]
    right = x[side] <= x[1 - side]
    moves = []
    for frame in fight.encode(right, 0, choice) + [mbenv.pad()] * after:
        row = [mbenv.pad(), mbenv.pad()]
        row[side] = frame
        game.env.run([row])
        move = int(game.record()[side * fight.WORDS + fight.PATTERN])
        if not moves or moves[-1] != move:
            moves.append(move)
    went = int(game.record()[side * fight.WORDS + fight.X]) - x[side]
    return moves, went if right else -went


game = fight.Fight(int(sys.argv[1]))
game.open()
try:
    for side in (0, 1):
        print(f"player {side + 1}: {game.names[side]} (#{game.characters[side]})")
        plain = {}
        for choice, name in enumerate(fight.NAMES_OF_BUTTONS):
            moves, went = attempt(game, side, choice)
            plain[name] = moves
            same = plain.get(name[-1]) if choice >= fight.OLD_BUTTONS else None
            note = "" if same is None else "  SAME AS TAP" if moves == same else "  new"
            print(f"  {name:10} moves {moves} went {went}{note}")
finally:
    game.close()
