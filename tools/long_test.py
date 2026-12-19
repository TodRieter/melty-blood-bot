"""Round ends, match ends and long runs.   py -3.13 tools/long_test.py <pid> live|fast <frames> [seed]

live records the running game at normal speed, fast plays random inputs without drawing. Both are then replayed twice.
"""
import sys

import melty


def differ(title, a, b, sites):
    n = min(len(a), len(b))
    print(f"  {title}: {len(a)} and {len(b)} saves, {(a[:n] != b[:n]).any(1).sum()} differ")
    for k, site in enumerate(sites):
        bad = (a[:n, k + 1] != b[:n, k + 1]).nonzero()[0]
        if site and len(bad):
            print(f"     part {site:#x}: {len(bad)} frames, first {bad[0]}, last {bad[-1]}")


def main():
    game, how, frames = melty.Melty(int(sys.argv[1])), sys.argv[2], int(sys.argv[3])
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    melty.RUNS.mkdir(exist_ok=True)
    files = [melty.RUNS / name for name in ("first.hash", "replay1.hash", "replay2.hash")]
    game.rewind_too(*melty.COUNTERS)
    game.run(melty.RECORD if how == "live" else melty.PLAY, files[0], detail=1, random=1, seed=seed, keep=0, back=int(how != "live"),
             frames=frames, wait=frames / 60 * 2 + 30)
    rounds = game.rounds() if how == "fast" else None
    for path in files[1:]:
        path.unlink(missing_ok=True)
        game.run(melty.REPLAY, path, wait=300)
    print(f"{how}, {frames} frames, seed {seed}: {frames * 1e6 / game.replay_us:,.0f} frames a second, "
          f"rounds set up at {rounds} and {game.rounds()}, {game.pads} pad reads, {game.pad_misses} unexpected")
    a, b, c = map(melty.hashes, files)
    differ("first against replay", a, b, game.sites())
    differ("replay against replay", b, c, game.sites())
    game.put(detail=0)


if __name__ == "__main__":
    main()
