"""Talks to the training part of the hook (harness/melty.cpp, MeltyEnv-<pid>) in a running bot copy.

    env = Env(pid); env.hold()
    env.save(0); env.run([(p1, p2)] * 4); env.load(0)
    env.release()

An input is direction | buttons << 20: direction as on a number pad (5 or 0 neutral), buttons A 1, B 2, C 4, D 8
(shield). The hook passes bits 8 and up to the game as raw pad bits, and raw bits 12 to 15 are A to D directly
for players with controller 0 or 1. Player 2 in Vs CPU has no controller (-1), so Env gives it controller 1.
While held, the game window does not draw or answer; release before closing it.
"""
import ctypes
import ctypes.wintypes as w
import struct
import time

import numpy as np

SAVE, LOAD, RUN, VIEW = 1, 2, 3, 4
SLOTS, RUN_MAX, REGIONS, VIEW_BYTES = 64, 4096, 8, 0x40000
HEAD = 14 * 4                        # magic .. regions
REGION_AT = HEAD
INPUT_AT = REGION_AT + REGIONS * 8
VIEW_AT = INPUT_AT + RUN_MAX * 8
ACTORS_AT = VIEW_AT + VIEW_BYTES
ACTOR_MAX, ACTOR_BYTES = 40, 0x500
LIVE_AT = ACTORS_AT + 4 + ACTOR_MAX * 4 + ACTOR_MAX * ACTOR_BYTES
LIVE_FIELDS = {"live": 0, "live_from": 4, "frames": 40, "viewing": 44}    # live_input[4][2] is at 8
SIZE = LIVE_AT + 48
FIELDS = ["magic", "version", "hold", "holding", "command", "slot", "count", "sequence", "status", "ran", "rounds",
          "size", "manual", "regions"]
COUNTERS = (0x364B4C0, 0xAFC35C)     # object ids the game's own save leaves out
PLAYER, PLAYER_BYTES = 0x10F9340, 0xC44
X = 0x64 // 4
SCRATCH = 63                         # slot for short tests
CONTROLLERS = 0xA8DBD4               # controller of each player, -1 for none
PATTERN = 0x1C // 4                  # the move a player is in

k = ctypes.WinDLL("kernel32", use_last_error=True)
k.OpenEventW.restype = w.HANDLE
k.OpenEventW.argtypes = [w.DWORD, w.BOOL, w.LPCWSTR]
k.SetEvent.argtypes = k.ResetEvent.argtypes = [w.HANDLE]
k.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]


class EnvError(RuntimeError):
    pass


# A script function at 0x809450 counts in a list of 10 for each player. It refuses slot -1 and slots from 10 up, but not
# other negative ones, and Neco-Arc's scripts now and then ask for one like -68457. That wrote into other objects and
# crashed the game, minutes or hours later. "Is it -1" becomes "is it negative": those are refused the same way.
COUNTER_CHECK = 0x8094CC
CHECK_MINUS_ONE = bytes.fromhex("83ffff74")     # cmp edi, -1; je
CHECK_NEGATIVE = bytes.fromhex("85ff9078")      # test edi, edi; nop; js


def guard_counters(game):
    """In the memory of a running bot copy only. The files stay as they are."""
    found = game.read(COUNTER_CHECK, len(CHECK_MINUS_ONE))
    if found == CHECK_NEGATIVE:
        return
    if found != CHECK_MINUS_ONE:
        raise EnvError("the game's code is not the version this was made for")
    game.write(COUNTER_CHECK, CHECK_NEGATIVE)


class Env:
    def __init__(self, pid, timeout=10):
        import mmap
        import tools_path  # noqa: F401  (puts tools/ on the path for melty.py)
        import melty
        self.pid = pid
        self.map = mmap.mmap(-1, SIZE, tagname=f"MeltyEnv-{pid}")
        if self.get("magic") != 0x564E454D:
            raise EnvError(f"no training hook in process {pid}")
        self.command_event = k.OpenEventW(0x1F0003, False, f"MeltyEnvCmd-{pid}")
        self.done_event = k.OpenEventW(0x1F0003, False, f"MeltyEnvDone-{pid}")
        self.melty = melty.Melty(pid)
        self.melty.rewind_too(*COUNTERS)
        self.inputs = np.frombuffer(self.map, np.uint32, RUN_MAX * 2, INPUT_AT).reshape(RUN_MAX, 2)
        self.view_bytes = np.frombuffer(self.map, np.uint8, VIEW_BYTES, VIEW_AT)
        self.actor_count = np.frombuffer(self.map, np.uint32, 1, ACTORS_AT)
        self.actor_at = np.frombuffer(self.map, np.uint32, ACTOR_MAX, ACTORS_AT + 4)
        self.actor = np.frombuffer(self.map, np.uint8, ACTOR_MAX * ACTOR_BYTES, ACTORS_AT + 4 + 4 * ACTOR_MAX).reshape(ACTOR_MAX, -1)
        self.regions = []
        self.set("manual", 3)         # both players take our inputs; set 1 to let the game's CPU play player 2
        self.give_controllers()

    def give_controllers(self):
        """Without a controller the game drops all of a player's buttons."""
        import peek
        game = peek.Game(self.pid)
        guard_counters(game)
        for player in (0, 1):
            address = CONTROLLERS + 4 * player
            if struct.unpack("<i", game.read(address, 4))[0] < 0:
                game.write(address, struct.pack("<i", player))

    def at(self, name):
        return LIVE_AT + LIVE_FIELDS[name] if name in LIVE_FIELDS else 4 * FIELDS.index(name)

    def get(self, name):
        return struct.unpack_from("<I", self.map, self.at(name))[0]

    def set(self, name, value):
        struct.pack_into("<I", self.map, self.at(name), value & 0xFFFFFFFF)

    # --- live play: the game runs and draws as normal (hook version 4) ---

    def live(self, on):
        if on and self.get("version") < 4:
            raise EnvError("this copy has an older hook without live play: restart it")
        self.set("live", int(bool(on)))

    def snapshot(self, after=None, timeout=1.0):
        """Wait until the live frame count reaches after (default: the next frame), then copy what view shows.
        Returns (frame, regions, (addresses, actors))."""
        after = self.get("frames") + 1 if after is None else after
        end = time.time() + timeout
        while True:
            frame = self.get("frames")
            if (frame - after) % 2 ** 32 < 2 ** 31 and not self.get("viewing"):
                regions = [region.copy() for region in self.regions]
                actors = Env.actors(self)
                if self.get("frames") == frame and not self.get("viewing"):
                    return frame, regions, actors
            if time.time() > end:
                raise EnvError("the game is not running live frames")
            time.sleep(0.0005)

    def give(self, first_frame, inputs):
        """inputs: [4, 2] numbers for the four frames from first_frame on, then the last one stays."""
        struct.pack_into("<8I", self.map, LIVE_AT + 8, *(int(v) for v in np.asarray(inputs).reshape(-1)))
        self.set("live_from", first_frame)

    def watch(self, regions):
        """[(address at the preferred base, length)] copied to view after every command."""
        if len(regions) > REGIONS or sum(n for _, n in regions) > VIEW_BYTES:
            raise ValueError("too much to watch")
        for i, (address, length) in enumerate(regions):
            struct.pack_into("<II", self.map, REGION_AT + 8 * i, address, length)
        self.set("regions", len(regions))
        self.regions, at = [], 0
        for address, length in regions:
            self.regions.append(self.view_bytes[at:at + length])
            at += length

    def hold(self, timeout=5):
        self.set("hold", 1)
        end = time.time() + timeout
        while not self.get("holding"):
            if time.time() > end:
                self.set("hold", 0)
                raise EnvError("the game did not stop: is a match running?")
            time.sleep(0.005)

    def release(self):
        self.set("hold", 0)

    def call(self, command, slot=0, count=0, timeout=10):
        self.set("slot", slot)
        self.set("count", count)
        self.set("command", command)
        before = self.get("sequence")
        k.ResetEvent(self.done_event)
        k.SetEvent(self.command_event)
        if k.WaitForSingleObject(self.done_event, int(timeout * 1000)) != 0 or self.get("sequence") == before:
            raise EnvError(f"command {command} got no answer")
        if self.get("status"):
            raise EnvError(f"command {command} failed with {self.get('status')}")

    def save(self, slot):
        self.call(SAVE, slot)

    def load(self, slot):
        self.call(LOAD, slot)

    def actors(self):
        """(addresses, records) of everything acting after the last command: players, shots, effects."""
        n = int(self.actor_count[0])
        return self.actor_at[:n].copy(), self.actor[:n].copy()

    def view(self):
        self.call(VIEW)

    def run(self, inputs):
        """inputs: [n, 2] numbers, one per frame and player. Returns (frames run, rounds set up). Stops at a new round."""
        n = len(inputs)
        self.inputs[:n] = inputs
        self.call(RUN, count=n)
        return self.get("ran"), self.get("rounds")


def ready(env, limit=3000):
    """From a held match, step neutral frames until both players can walk and attack. Returns the frames it took.

    Walking toward each other, or pressing A, has to change both players from what standing still gives.
    """
    env.watch([(PLAYER, PLAYER_BYTES * 2)])
    words = PLAYER_BYTES // 4
    for frame in range(limit):
        env.save(SCRATCH)
        outcomes = []
        for test in ([(pad(), pad())] * 2, [(pad(6), pad(4))] * 2, [(pad(5, 1), pad(5, 1))] * 2):
            env.run(test)
            record = env.regions[0].view("<i4")
            outcomes.append(record[[X, X + words, PATTERN, PATTERN + words]].copy())
            env.load(SCRATCH)
        still, walked, pressed = outcomes
        if (still[:2] != walked[:2]).all() and (still[2:] != pressed[2:]).all():
            return frame
        env.run([(pad(), pad())])
    raise EnvError("the players never got control")


def pad(direction=5, buttons=0):
    return direction | buttons << 20
