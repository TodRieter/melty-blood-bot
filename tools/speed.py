"""How many frames a second 1, 2, ... copies manage together.   py -3.13 tools/speed.py <pid> ...

Each copy must be in a match and frozen (tools/freeze.py). Random inputs for player 1, no drawing, nothing saved.
"""
import sys
import time

import freeze
import melty

FRAMES, RUNS = 3000, 6


def main():
    pids = [int(p) for p in sys.argv[1:]]
    games = [melty.Melty(p) for p in pids]
    for game in games:
        game.rewind_too(*melty.COUNTERS)
    for count in range(1, len(games) + 1):
        for p in pids[:count]:
            freeze.switch(p, False)
        todo, rates, waiting = [RUNS] * count, [], [None] * count
        start = time.time()
        while any(todo) or any(w is not None for w in waiting):
            for i in range(count):
                game = games[i]
                if waiting[i] is not None and game.done != waiting[i]:
                    rates.append(FRAMES * 1e6 / game.replay_us)
                    waiting[i] = None
                if waiting[i] is None and todo[i]:
                    game.map[melty.PATH:melty.SIZE] = str(melty.RUNS / f"speed{i}").encode().ljust(260, b"\0")
                    game.put(detail=2, random=1, seed=todo[i], keep=int(todo[i] < RUNS), back=1, frames=FRAMES)
                    waiting[i] = game.done
                    todo[i] -= 1
                    game.put(command=melty.PLAY)
            time.sleep(0.002)
        spent = time.time() - start
        for p in pids[:count]:
            freeze.switch(p, True)
        print(f"{count} copies: {count * RUNS * FRAMES / spent:,.0f} frames a second together, "
              f"{sum(rates) / len(rates):,.0f} in each while stepping", flush=True)


if __name__ == "__main__":
    main()
