"""Which inputs give which jump: moves, height and distance.   py -3.13 tools/jump_test.py PID"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bot import fight
AT = {name: at for at, name in enumerate(fight.NAMES_OF_BUTTONS)}
game = fight.Fight(int(sys.argv[1]), seed=1, notes=True, listed=False)
game.open()
try:
    for label, plan in {"up, 1 decision": [(7, 0)], "up, 3 decisions": [(7, 0)] * 3, "up-forward": [(8, 0)], "up-forward, 3": [(8, 0)] * 3, "up-back": [(6, 0)],
                        "super": [(0, AT["super jump"])], "super, then up": [(0, AT["super jump"]), (7, 0), (7, 0)],
                        "down, then up": [(3, 0), (7, 0)], "down, then up-forward": [(3, 0), (8, 0)], "down x2, up x3": [(3, 0)] * 2 + [(7, 0)] * 3,
                        "down, then up-forward x3": [(3, 0)] + [(8, 0)] * 3}.items():
        game.reset(middle=False)
        rows = []
        for i in range(26):
            _, _, done, _ = game.step([plan[i] if i < len(plan) else (0, 0), (0, 0)])
            rows.append(game.record().reshape(2, -1)[0].copy())
        moves = list(dict.fromkeys(int(r[fight.PATTERN]) for r in rows))
        air = sum(int(r[fight.Y]) != 0 for r in rows)
        print(f"{label:26} moves {moves}, highest {-min(int(r[fight.Y]) for r in rows)}, in the air {air}, went {int(rows[-1][fight.X]) - int(rows[0][fight.X])}")
finally:
    game.close()
