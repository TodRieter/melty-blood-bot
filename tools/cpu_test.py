"""Does the game's CPU really take over player 2 when asked, and let go again? Player 1 stands still.

    py -3.13 tools/cpu_test.py <pid> [fights]
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bot import fight

game = fight.Fight(int(sys.argv[1]))
fights = int(sys.argv[2]) if len(sys.argv) > 2 else 20
game.open()
try:
    for on in (True, False, True):
        game.cpu(on)
        won, damage, lengths = 0, 0.0, []
        for _ in range(fights):
            game.reset(middle=False)
            done = False
            while not done:
                _, _, done, info = game.step([(0, 0), (0, 0)])
            won += info["winner"] == 1
            damage += 1 - info["lives"][0] / game.full[0]
            lengths.append(info["decisions"])
        print(f"CPU {'on ' if on else 'off'}: player 2 won {won}/{fights}, damage to player 1 {damage / fights:.2f}, "
              f"decisions {min(lengths)}-{max(lengths)}", flush=True)
finally:
    game.cpu(False)
    game.close()
