"""Train unattended in batches, four copies at a time, on the same matchups unless --pairs "" asks for the whole roster.

    py -3.13 tools/overnight.py [--hours 9] [--batch 65] [--folder runs/moves] [--start runs/moves-start] [--pairs a-b,c-d]

Each batch: start four copies, each muted (and checked), with one of Arcueid, Neco-Arc or Aoko against another
character from the select grid; train on them for --batch minutes; close them; go on with the next four.
Uses the screen and keyboard for about 6 minutes per batch to get through the menus. A copy that fails to
start is closed and skipped. Writes what happened to <folder>/overnight.log. runs/<folder>/stop ends it after
the current batch's training stops (train.py sees the same file).
"""
import os
import argparse
import itertools
import pathlib
import subprocess
import sys
import time

import enter_match

ROOT = pathlib.Path(__file__).resolve().parents[1]
FOLDER = pathlib.Path(os.environ.get("MB_GAME", r"E:\MeltyBlood-Bot"))
GAME = str(FOLDER / "MBTL.exe").lower()
BOTS = ["arcueid", "neco", "aoko"]
TRAINED = {(0, 3), (2, 2), (2, 5)}          # Arcueid, Neco-Arc, Aoko on the grid
OTHERS = [f"r{r}c{c}" for r, c in enter_match.CELLS if (r, c) not in TRAINED]


def schedule(fixed=()):
    if fixed:
        yield from itertools.cycle(fixed)
    for turn in itertools.count():
        for index, other in enumerate(OTHERS):
            bot = BOTS[(index + turn) % 3]
            yield (bot, other) if (index + turn) % 2 == 0 else (other, bot)


def copies():
    """Process ids of running bot copies (never the Steam game)."""
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "Get-Process MBTL -ErrorAction SilentlyContinue | ForEach-Object { \"$($_.Id) $($_.Path)\" }"],
                         capture_output=True, text=True).stdout
    found = []
    for line in out.splitlines():
        pid, _, path = line.strip().partition(" ")
        if pid and path.lower() == GAME:
            found.append(int(pid))
    return found


def close(pids):
    for pid in pids:
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
    time.sleep(3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hours", type=float, default=9)
    parser.add_argument("--batch", type=float, default=65)
    parser.add_argument("--folder", default="runs/moves")
    parser.add_argument("--start", default="runs/moves-start")
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument("--pairs", default="arcueid-aoko,neco-aoko,arcueid-r0c2,neco-r0c2", help="always these matchups, such as arcueid-aoko,neco-aoko (player 1 first)")
    args = parser.parse_args()
    folder = ROOT / args.folder
    folder.mkdir(parents=True, exist_ok=True)
    log = open(folder / "overnight.log", "a", encoding="utf-8", buffering=1)

    def say(text):
        line = time.strftime("%H:%M:%S ") + text
        print(line, flush=True)
        log.write(line + "\n")

    end = time.time() + args.hours * 3600
    pairs = schedule([tuple(pair.split("-")) for pair in args.pairs.split(",")] if args.pairs else ())
    failures = 0
    while time.time() + 15 * 60 < end and not (folder / "stop").exists():
        close(copies())
        rows = []
        for _ in range(args.games):
            one, two = next(pairs)
            before = set(copies())
            try:
                pid = enter_match.enter(one, two)
            except BaseException as error:          # the launcher stops with SystemExit
                if isinstance(error, KeyboardInterrupt):
                    raise
                close(set(copies()) - before)
                say(f"could not start {one} vs {two}: {error}")
                continue
            if enter_match.sound("show", pid) != f"{pid} muted" and not enter_match.mute(pid, 10):
                close([pid])
                say(f"{one} vs {two} would not stay muted, closed it")
                continue
            rows.append((pid, one, two))
            say(f"started {one} vs {two} as {pid}, muted")
        if args.pairs and len(rows) < args.games:
            # The progress checks only compare the same set of matchups.
            close([pid for pid, _, _ in rows])
            rows, pairs = [], schedule([tuple(pair.split("-")) for pair in args.pairs.split(",")])
        if not rows:
            failures += 1
            say("no copy started" + ("; trying again in 5 minutes" if failures < 3 else "; giving up"))
            if failures >= 3:
                break
            time.sleep(300)
            continue
        failures = 0
        (FOLDER / "copies.txt").write_text("".join(f"{pid}\n" for pid, _, _ in rows))
        (FOLDER / "matchups.txt").write_text("".join(f"{pid} {a} {b}\n" for pid, a, b in rows))
        minutes = min(args.batch, (end - time.time()) / 60 - 2)
        say(f"training {minutes:.0f} minutes on {len(rows)} copies")
        with open(folder.parent / (folder.name + ".out"), "a", encoding="utf-8") as out:
            done = subprocess.run([sys.executable, "-m", "bot.train", args.folder, "--minutes", f"{minutes:.1f}",
                                   "--games", str(len(rows)), "--start", args.start],
                                  cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
        say(f"training stopped with code {done.returncode}")
        close([pid for pid, _, _ in rows])
        if done.returncode == 3:
            say("the run ended itself because it was not improving, so no further batch")
            break
        if done.returncode:
            say("training failed, so no further batch")
            break
    close(copies())
    say("overnight run finished")


if __name__ == "__main__":
    main()
