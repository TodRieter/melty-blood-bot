"""Starts the bot's copy of Melty Blood with the hook, and talks to it.

    py -3.13 tools/melty.py start                 start the bot copy (takes the screen)
    py -3.13 tools/melty.py status <pid>          what the hook sees
    py -3.13 tools/melty.py test <pid> [frames]   record, rewind, replay twice, compare
"""
import os
import ctypes
import mmap
import pathlib
import re
import struct
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
GAME = pathlib.Path(os.environ.get("MB_GAME", r"E:\MeltyBlood-Bot"))
RUNS = GAME / "runs"
NAMES = ["magic", "version", "ticks", "caller", "flags", "command", "frames", "random", "seed", "done", "result",
         "save_size", "replay_us", "pads", "pad_misses", "part2", "dir1", "btn1", "dir2", "btn2", "blocked", "ready", "draw", "dump", "detail", "at", "keep", "back", "extras"]
EXTRAS = len(NAMES) * 4
SITES = EXTRAS + 64 * 4
ROUNDS = SITES + 64 * 4
PATH = ROUNDS + 32 * 4
SIZE = PATH + 260
RECORD, REPLAY, SAVE_ONLY, PLAY = 1, 2, 3, 4
COUNTERS = (0x364B4C0, 0xAFC35C)       # object id counters the game's own save leaves out


class Melty:
    def __init__(self, pid):
        self.map = mmap.mmap(-1, SIZE, tagname=f"MeltyBot-{pid}")
        if self.magic != 0x544C454D:
            raise SystemExit("no hook in that process")

    def __getattr__(self, name):
        if name not in NAMES:
            raise AttributeError(name)
        return struct.unpack_from("<I", self.map, 4 * NAMES.index(name))[0]

    def put(self, **values):
        for name, value in values.items():
            struct.pack_into("<I", self.map, 4 * NAMES.index(name), value)

    def rewind_too(self, *addresses):
        """Dwords outside the save that are put back with it."""
        struct.pack_into(f"<{len(addresses)}I", self.map, EXTRAS, *addresses)
        self.put(extras=len(addresses))

    def sites(self):
        return struct.unpack_from("<64I", self.map, SITES)

    def rounds(self):
        """Frames of the last run on which a round was set up."""
        return list(struct.unpack_from("<32I", self.map, ROUNDS)[:min(self.part2, 32)])

    def status(self):
        return {name: hex(getattr(self, name)) if name in ("caller", "flags") else getattr(self, name)
                for name in NAMES[2:]}

    def run(self, command, path="", wait=120, **values):
        before = self.done
        self.map[PATH:SIZE] = str(path).encode().ljust(260, b"\0")
        self.put(**values)
        self.put(command=command)
        end = time.time() + wait
        while self.done == before:
            if time.time() > end:
                raise SystemExit(f"no answer: {self.status()}")
            time.sleep(0.02)
        if self.result:
            raise SystemExit(f"the hook reports error {self.result}")


# Windowed: 0 full screen, 1 window, 2 full window (borderless)
LIVE_SCREEN = {"Windowed": 2, "PosX": 0, "PosY": 0, "ScreenW": 1920, "ScreenH": 1080}
TRAINING_SCREEN = {"Windowed": 1, "PosX": 0, "PosY": 0, "ScreenW": 1280, "ScreenH": 720}


def with_screen(ini, values):
    for name, value in values.items():
        ini = re.sub(rb"(?m)^(%s=\s*)-?\d+" % name.encode(), rb"\g<1>%d" % value, ini)
    return ini


def start(screen=TRAINING_SCREEN):
    """All copies share one settings file, and each writes it when it closes, so it is set right before every start."""
    for path in GAME.glob("winsave/*/_App.ini"):
        path.write_bytes(with_screen(path.read_bytes(), screen))
    done = subprocess.run([str(ROOT / "harness" / "start.exe"), str(GAME / "MBTL.exe"), str(GAME),
                           str(ROOT / "harness" / "melty.dll")], capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(done.stderr.strip())
    return int(done.stdout)


class State(bytes):
    parts = ()          # where each part of the save starts


def states(path):
    """The save of every frame in a run file."""
    data = pathlib.Path(path).read_bytes()
    at, found = 0, []
    while at < len(data):
        size = struct.unpack_from("<I", data, at)[0]
        state = State(data[at + 4:at + 4 + size])
        state.parts = struct.unpack_from("<64I", data, at + 4 + size)
        found.append(state)
        at += 4 + size + 256
    return found


def hashes(path):
    """One row per frame from a run with detail=1: the save's size, then a hash of each of its parts."""
    import numpy as np
    return np.fromfile(path, "<u4").reshape(-1, 65)


def compare(a, b):
    """(frames that differ, first differing frame, {offset: how many frames}) for equally long saves."""
    bad, offsets = [], {}
    for frame, (x, y) in enumerate(zip(a, b)):
        if x == y:
            continue
        bad.append(frame)
        if len(x) == len(y):
            for i in range(0, len(x), 4):
                if x[i:i + 4] != y[i:i + 4]:
                    offsets[i] = offsets.get(i, 0) + 1
    return bad, offsets


def report(title, a, b):
    bad, offsets = compare(a, b)
    sizes = sum(len(x) != len(y) for x, y in zip(a, b))
    print(f"{title}: {len(a)} and {len(b)} saves, {len(bad)} differ" + (f", first at {bad[0]}" if bad else ""))
    if bad:
        print(f"   {sizes} have a different length; {len(offsets)} places differ in the others")
        for place, count in sorted(offsets.items(), key=lambda x: -x[1])[:25]:
            frame = next(f for f in bad if len(a[f]) == len(b[f]) and a[f][place:place + 4] != b[f][place:place + 4])
            print(f"   +{place:#07x} in {count} frames, first {frame}: {a[frame][place:place + 4].hex()} {b[frame][place:place + 4].hex()}")
    return not bad and len(a) == len(b)


def test(game, frames=600, seed=1):
    RUNS.mkdir(exist_ok=True)
    game.rewind_too(*COUNTERS)
    live, one, two = RUNS / "live.bin", RUNS / "replay1.bin", RUNS / "replay2.bin"
    game.run(RECORD, live, frames=frames, random=1, seed=seed, wait=frames / 60 * 4 + 10)
    print(f"recorded {frames} frames, {game.pads} pad reads, save {game.save_size} bytes")
    for path in (one, two):
        game.run(REPLAY, path)
        print(f"replayed at {frames * 1e6 / max(game.replay_us, 1):,.0f} frames a second, {game.pads} pad reads, "
              f"{game.pad_misses} unexpected")
    a, b, c = states(live), states(one), states(two)
    moving = len({hash(s) for s in a})
    print(f"{moving} of {len(a)} recorded saves are unique")
    same = report("live against replay", a, b)
    return report("replay against replay", b, c) and same


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "start":
        print(start())
    elif what == "status":
        print(Melty(int(sys.argv[2])).status())
    elif what == "test":
        ok = test(Melty(int(sys.argv[2])), *map(int, sys.argv[3:]))
        print("EXACT" if ok else "NOT EXACT")
