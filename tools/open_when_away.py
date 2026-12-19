"""Open matchups one after another, only while nobody is at the PC. For when the user has agreed to it.

    py -3.13 tools/open_when_away.py <list file> <give up at HH:MM> saber-aoko mash-aoko ...

Starts after three minutes (or --idle SECONDS) without mouse or keyboard. If the mouse moves, somebody is back: it waits again.
Writes "pid player1 player2" to the list file for each copy that is in its match, muted and checked. Does not touch
copies.txt, so training that is running is left alone.
"""
import ctypes
import pathlib
import subprocess
import sys
import time

import enter_match

IDLE = int(sys.argv.pop(sys.argv.index("--idle") + 1)) if "--idle" in sys.argv else 180       # seconds
if "--idle" in sys.argv:
    sys.argv.remove("--idle")
ROOT = pathlib.Path(__file__).resolve().parents[1]
NUMBERS = {"arcueid": 0, "akiha": 2, "r0c2": 2, "ciel": 11, "pciel": 16, "saber": 12, "aoko": 15, "neco": 19, "mash": 20, "count": 22}


class Last(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint), ("time", ctypes.c_uint)]


def idle():
    last = Last(8, 0)
    ctypes.windll.user32.GetLastInputInfo(ctypes.byref(last))
    return ((ctypes.windll.kernel32.GetTickCount() - last.time) & 0xFFFFFFFF) / 1000


def mouse():
    spot = (ctypes.c_long * 2)()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(spot))
    return tuple(spot)


def characters(pid):
    test = "import sys; from bot import fight; g = fight.Fight(int(sys.argv[1])); g.open(); print(*g.characters); g.close()"
    out = subprocess.run([sys.executable, "-c", test, str(pid)], cwd=ROOT, capture_output=True, text=True, timeout=120)
    return [int(word) for word in out.stdout.split()]


def main():
    listed, until, pairs = pathlib.Path(sys.argv[1]), sys.argv[2], [pair.split("-") for pair in sys.argv[3:]]
    spot, tries = None, 0
    while pairs and tries < len(sys.argv) + 2:
        if spot is None or mouse() != spot:
            print(time.strftime("%H:%M:%S"), "waiting until nobody is at the PC", flush=True)
            while idle() < IDLE:
                if time.strftime("%H:%M") >= until:
                    raise SystemExit(f"gave up at {until}; still to open: {pairs}")
                time.sleep(5)
            spot = mouse()
        if time.strftime("%H:%M") >= until:
            raise SystemExit(f"gave up at {until}; still to open: {pairs}")
        one, two = pairs[0]
        tries += 1
        before = set(subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-Process MBTL).Id"],
                                    capture_output=True, text=True).stdout.split())
        try:
            pid = enter_match.enter(one, two)
            got = characters(pid)
            if got != [NUMBERS[one], NUMBERS[two]]:
                raise SystemExit(f"wrong characters: {got}")
            with open(listed, "a") as out:
                out.write(f"{pid} {one} {two}\n")
            print(time.strftime("%H:%M:%S"), pid, one, two, "ready and muted", flush=True)
            pairs.pop(0)
        except (SystemExit, Exception) as problem:
            print(time.strftime("%H:%M:%S"), one, two, "failed:", problem, flush=True)
            spot = None
            now = set(subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-Process MBTL).Id"],
                                     capture_output=True, text=True).stdout.split())
            for pid in now - before:                # only the copy just started here
                subprocess.run(["taskkill", "/F", "/PID", pid], capture_output=True)
    print("done" if not pairs else f"not opened: {pairs}", flush=True)


if __name__ == "__main__":
    main()
