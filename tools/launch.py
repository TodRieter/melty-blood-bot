"""Start the training copies, one after another, each muted and in its match. Takes the screen for ~95 s per copy.

    py -3.13 tools/launch.py arcueid-aoko neco-arcueid aoko-neco aoko-aoko

Writes E:\\MeltyBlood-Bot\\copies.txt (process ids, for sound.ps1) and matchups.txt (pid, player 1, player 2).
"""
import os
import pathlib
import sys

import enter_match

FOLDER = pathlib.Path(os.environ.get("MB_GAME", r"E:\MeltyBlood-Bot"))


def main():
    pairs = [word.split("-") for word in sys.argv[1:]]
    for one, two in pairs:
        if one not in enter_match.ONE or two not in enter_match.TWO:
            raise SystemExit(f"unknown character in {one}-{two}")
    rows = []
    for one, two in pairs:
        pid = enter_match.enter(one, two)
        rows.append((pid, one, two))
        (FOLDER / "copies.txt").write_text("".join(f"{pid}\n" for pid, _, _ in rows))
        (FOLDER / "matchups.txt").write_text("".join(f"{pid} {a} {b}\n" for pid, a, b in rows))
        print(pid, one, two, "muted", flush=True)
    for pid, _, _ in rows:
        print(enter_match.sound("show", pid))


if __name__ == "__main__":
    main()
