"""Before practising: do the throw and heat choices do what the practice counts on? Run on one held training copy.

    py -3.13 tools/throw_test.py <pid>

Throws against standing, blocking and crouch-blocking, then filled meters with heat and the arc drive."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bot import fight, train
from contact_test import CLOSE, walk_close

if __name__ == "__main__":
    game = fight.Fight(int(sys.argv[1]), meter_chance=1.0)
    game.open()
    pick = {name: at for at, name in enumerate(fight.NAMES_OF_BUTTONS)}
    move = lambda side: int(game.record()[side * fight.WORDS + fight.PATTERN])
    try:
        print(game.names, "distance", walk_close(game))
        for side in (0, 1):
            for guard in ("no button", "block high", "block low"):
                for direction in (0, 1, 5):
                    game.env.load(CLOSE)
                    game.commit.clear()
                    game.played, game.decisions, bonus, got, seen = [], 0, train.Bonus(), 0, []
                    game.lives = begin = [game.life(0), game.life(1)]
                    for i in range(16):
                        actions = [(0, pick[guard])] * 2
                        actions[side] = (direction, pick["A+shield"]) if i == 2 else (0, 0)
                        game.step(actions)
                        got += bonus.give((move(0), move(1)))[side]
                        seen += [move(side)] if not seen or seen[-1] != move(side) else []
                    print(f"{game.names[side]:8} throws at {guard:10} direction {direction}: damage {begin[1 - side] - game.life(1 - side):5} bonus {got:.2f} moves {seen}")
            game.reset(middle=None)
            bonus, got, seen = train.Bonus(), 0, []
            print(f"{game.names[side]:8} filled meters {[int(game.record()[s * fight.WORDS + fight.METER]) for s in (0, 1)]}", end=" ")
            for i in range(20):
                actions = [(0, 0), (0, 0)]
                actions[side] = (0, pick["heat"]) if i == 1 else (0, 0)
                game.step(actions)
                got += bonus.give((move(0), move(1)))[side]
                seen += [move(side)] if not seen or seen[-1] != move(side) else []
            print(f"heat: bonus {got:.2f} moves {seen}")
    finally:
        game.close()
