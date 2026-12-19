"""Do the block choices block? Player 1 attacks up close, player 2 chooses as the bot would.

    py -3.13 tools/block_test.py <pid>
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bot import fight
from contact_test import CLOSE, walk_close

if __name__ == "__main__":
    game = fight.Fight(int(sys.argv[1]))
    game.open()
    pick = {name: at for at, name in enumerate(fight.NAMES_OF_BUTTONS)}
    try:
        print(game.names, "distance", walk_close(game))
        for crouch, attack in [(c, a) for c in (0, 3) for a in ("A", "B", "C")] + [(0, "236A"), (0, "236B"), (0, "214A"), (0, "623A"), (1, "A+shield"), (7, "C")]:
            line = []
            for guard in ("no button", "block high", "block low"):
                game.env.load(CLOSE)
                game.commit.clear()
                game.played, game.decisions = [], 0
                game.lives = begin = [game.life(0), game.life(1)]
                states = set()
                for i in range(16):
                    first = (crouch, pick[attack]) if i in (1, 2) or (crouch == 7 and 4 <= i <= 8) else (0, 0)
                    if crouch == 7 and i < 4:
                        first = (7 if i == 0 else 8, 0)
                    game.step([first, (0, pick[guard])])
                    states.add(int(game.record()[fight.WORDS + fight.PATTERN]))
                kind = "blocked" if states & {17, 18, 19} else "HIT" if any(600 <= s < 700 for s in states) else "missed"
                line.append(f"{guard}: {kind} -{begin[1] - game.life(1)}")
            print(f"{'crouching ' if crouch == 3 else 'jumping ' if crouch == 7 else ''}{attack:9}", " | ".join(line))
    finally:
        game.close()
