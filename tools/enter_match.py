"""Starts the bot copy and goes to an offline Vs CPU match. Takes the screen for about 90 seconds.

    py -3.13 tools/enter_match.py [arcueid|neco|aoko] [arcueid|neco|aoko]     player 1, then the CPU

Ask the user first. Keys: WASD to move, J to confirm. The sequence worked on 2026-12-14.
It stops if another window comes to the front. The copy is muted as soon as it opens its sound. Prints the process id.
"""
import os
import pathlib
import subprocess
import sys
import threading
import time

import melty
import screen

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import mbenv

# A slower PC (MB_SLOW=2: every wait twice as long) needs more time for each screen to appear before its keys.
SLOW = float(os.environ.get("MB_SLOW", "1"))

STEPS = ("w20 j w7 j w4 "                       # logos, title, main menu
         "s w1 j w1.5 s w1 j w6 "               # Versus, Vs CPU, game settings
         "s w0.4 d w0.3 d w0.3 d w0.3 d w0.4 photo w w0.4 "     # difficulty 5, the hardest. It stops there.
         "j w7 a w1 j w9 "                      # start, player 1 side, character select
         "{one} w0.8 j w2 j w3 {two} w1.5 j w1.5 j w4 "
         "j")                           # random stage. The hook then holds the match at its first frame.

# The cursor starts on Arcueid for player 1 and on Ciel for player 2.
ONE = {"arcueid": "w0", "neco": "s w0.3 s w0.3 a", "aoko": "s w0.3 s w0.3 d w0.3 d"}
TWO = {"arcueid": "a", "neco": "s w0.3 s w0.3 a w0.3 a", "aoko": "s w0.3 s w0.3 d"}

# Every other cell of the grid, named by row and column (rows of 8, 8 and 6; the last row starts one column in,
# and its column 7 is Random). Along the top row first, then down. Which character each is: byte 5 of the player.
CELLS = [(0, c) for c in range(8)] + [(1, c) for c in range(8)] + [(2, c) for c in range(1, 7)]


def path(row, column, start):
    side = ("d" if column > start else "a", abs(column - start))
    words = [side[0]] * side[1] + ["s"] * row
    return " w0.3 ".join(words) or "w0"


for _row, _column in CELLS:
    ONE.setdefault(f"r{_row}c{_column}", path(_row, _column, 3))
    TWO.setdefault(f"r{_row}c{_column}", path(_row, _column, 4))

for _name, _cell in (("akiha", "r0c2"), ("ciel", "r0c4"), ("pciel", "r0c0"), ("mash", "r2c3"), ("saber", "r2c4"), ("count", "r2c6")):
    ONE[_name], TWO[_name] = ONE[_cell], TWO[_cell]

SOUND = pathlib.Path(__file__).with_name("sound.ps1")


def sound(do, pid):
    """mute, unmute or show one copy in the Windows mixer. Returns its line, such as '1234 muted'."""
    out = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(SOUND), do, str(pid)],
                         capture_output=True, text=True, timeout=60).stdout
    return out.strip()


def mute(pid, wait=40):
    """Mute as soon as the game has opened its sound, then check it stayed muted."""
    end = time.time() + wait
    while time.time() < end:
        if sound("mute", pid) == f"{pid} muted":
            return True
        time.sleep(0.5)
    return False


def to_front(pid, wait=45):
    """The game's window, in front, 8 seconds after the start or 6 after it appeared. The more copies are open, the
    longer that takes."""
    began = time.time()
    while not (window := screen.window_of(pid)):
        if time.time() - began > wait:
            raise SystemExit(f"its window did not appear in {wait} seconds")
        time.sleep(0.2)
    came = time.time() - began
    time.sleep(max(8, came + 6) - came)
    for _ in range(10):
        window = screen.window_of(pid) or window        # the game may have replaced it
        if screen.front(window):
            print(f"its window came after {came:.1f} s", flush=True)
            return window
        screen.front(screen.desktop())          # takes the focus from a window that does not answer
        time.sleep(0.5)
    raise SystemExit(f"its window came after {came:.1f} s, but another one stays in front")


def enter(one, two):
    pid = melty.start()
    # Mute alongside the menu steps: waiting for it first would throw their timing off.
    muted = []
    thread = threading.Thread(target=lambda: muted.append(mute(pid)), daemon=True)
    thread.start()
    window = to_front(pid)
    for word in STEPS.format(one=ONE[one], two=TWO[two]).split():
        if word == "photo":                     # to check the settings afterwards
            screen.picture(window, pathlib.Path(__file__).resolve().parents[1] / "runs" / f"settings-{one}-{two}.png")
        elif word[0] == "w" and len(word) > 1:
            time.sleep(float(word[1:]) * SLOW)
        else:
            screen.press(window, word)
    # Stop the match at its first frame, so it does not play out against the CPU while other copies start.
    mbenv.Env(pid).hold(timeout=60)
    # A held game stops answering, and after 5 seconds Windows puts a window of its own in its place. That one takes no
    # keys from us, so no other window could be brought to the front for 150 seconds. So leave it before that.
    screen.front(screen.desktop())
    thread.join()
    if not muted[0] or sound("show", pid) != f"{pid} muted":
        raise SystemExit(f"copy {pid} is not muted")
    return pid


if __name__ == "__main__":
    one, two = (sys.argv[1:] + ["arcueid", "aoko"][len(sys.argv) - 1:])[:2]
    print(enter(one, two))
