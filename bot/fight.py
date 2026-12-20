"""One-on-one fights on the real Melty Blood simulation: observations, actions, rewards, resets.

Everything is seen from the acting player's side. Directions are forward and back, not right and left,
so one network can play either side. The copy of the game must be held at a round start saved in slot 0
(tools/launch.py, then tools/prepare.py).
"""
import os
import time
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import mbenv
from . import habits, moves

# Characters are known by the game's own number (byte 5 of the player), which goes up to about 25.
ROSTER = 32
KNOWN = {0: "arcueid", 15: "aoko", 19: "neco"}
OLD_ORDER = [0, 19, 15]         # the first run's character slots (arcueid, neco, aoko) as game numbers
CHARACTER = 5                   # byte: which character a player is
START = 0                       # slot with the start of a round
MIDDLES = range(8, 60)          # slots for mid-round starts
CLOSE = range(60, 62)           # slots with both players standing next to each other, for the throw drill
GAPS = (13000, 20000)           # how far apart in those
DRILL = 60                      # decisions in one drill: 4 seconds
SOUNDS = 0xA2EB20               # the game's sound effect manager: waiting sounds from +0x18 to +0x1C
# The game's pool of shots and effects. Every object begins with the same value, which tells the game its kind.
POOL, POOL_SIZE, POOL_BYTES, POOL_KIND = 0xCCE700, 2000, 0x868, 0x9D926C
DAMAGE = pathlib.Path(__file__).resolve().parents[1] / "runs" / "damage"     # fights after which the pool was damaged
REPEAT = 4                      # frames per decision, 15 decisions a second
WINS = 2                        # rounds that win a match
# Scoring by position (2026-12-20, "Meter value" trials): the change of (health lead + METER_VALUE * meter lead), so spending
# meter costs what a bar is worth until it pays off and charging gains it. HEALING counts health won back (Forced Release).
METER_VALUE, HEALING = 0.0, 0.0     # health bars a bar of meter is worth; share of healing counted. Off unless scoring says so.
def position_won(before, after, lives_before, lives_now, full):
    """For each side, what METER_VALUE and HEALING add for one step: meter gained (or spent, below 0) and health won back."""
    return [HEALING * max(0, now - then) / whole + METER_VALUE * (int(after[side * WORDS + METER]) - int(before[side * WORDS + METER])) / 10000
            for side, (then, now, whole) in enumerate(zip(lives_before, lives_now, full))]


DEALT, TAKEN = 1.0, 1.0         # reward a full health bar dealt, penalty a full bar taken (bot/scoring.py changes them)
KO_WIN, TIME_WIN = 1.0, 0.3     # for winning a round: a real knockout is worth more than being ahead when time is up
MAX_DECISIONS = 900             # 60 seconds, well inside the game's own round clock
WORDS = mbenv.PLAYER_BYTES // 4
X, Y, HEALTH = 0x64 // 4, 0x68 // 4, 0x8C // 4
PATTERN = 0x1C // 4             # the move a player is in
PATTERNS = 1024
OWNER = 0x4EC                   # byte: which player an object belongs to
VX, VY = 0x1D0 // 4, 0x1D8 // 4
POSITION = 100000.0             # rough size of positions, to keep the numbers we work out near one

# Directions: neutral, forward, down-forward, down, down-back, back, up-back, up, up-forward.
FACING_RIGHT = [5, 6, 3, 2, 1, 4, 7, 8, 9]
FACING_LEFT = [5, 4, 1, 2, 3, 6, 9, 8, 7]
DIRECTIONS = 9
A, B, C, D = 1, 2, 4, 8         # D is shield
PRESS = (1, 1, 1, 0)            # held three frames, then let go, so every choice is a new press
HOLD = (1, 1, 1, 1)             # never let go: choosing it again keeps the button down
LATE = (0, 0, 1, 1)             # pressed as a motion ends
NONE = (0, 0, 0, 0)
# Directions of each motion, facing right, one a frame. The chosen direction is not used for these.
MOTIONS = {"236": (2, 3, 6, 6), "214": (2, 1, 4, 4), "623": (6, 2, 3, 3), "22": (2, 5, 2, 2)}
MIRRORED = {1: 3, 2: 2, 3: 1, 4: 6, 5: 5, 6: 4, 7: 9, 8: 8, 9: 7}
# The button choices: (name, buttons, when they are down, motion or None)
_CHOICES = ([(name, buttons, PRESS, None) for name, buttons in
             (("no button", 0), ("A", A), ("B", B), ("C", C), ("shield", D), ("A+B", A | B), ("B+C", B | C),
              ("A+shield", A | D), ("C+shield", C | D))]
            + [(f"hold {name}", buttons, HOLD, None) for name, buttons in (("A", A), ("B", B), ("C", C), ("D", D))]
            + [(motion + name, buttons, LATE, ways) for motion, ways in MOTIONS.items()
               for name, buttons in (("A", A), ("B", B), ("C", C))]
            + [("dash", 0, NONE, (6, 5, 6, 6)), ("back-dash", 0, NONE, (4, 5, 4, 4))]
            + [("block high", 0, NONE, (4, 4, 4, 4)), ("block low", 0, NONE, (1, 1, 1, 1)),
               ("heat", A | B | C, PRESS, None), ("236B+C", B | C, LATE, MOTIONS["236"])]
            # Since 2026-12-17, from the game's tutorial. Last Arc needs four bars, which only exist after losing a round.
            # A moon charge goes on for as long as it is chosen: meter and moon gauge for health.
            + [("last arc", A | B | C | D, PRESS, None), ("moon charge", A | B, HOLD, (2, 2, 2, 2)),
               ("super jump", 0, NONE, (2, 2, 8, 8))]
            # Since 2026-12-18 (tools/discover_moves.py): 421 (Aoko has specials on it), and each character's moves that change
            # when the button is held (Floating Starmine, Blowback Edge, a long moon charge): see HELD and Commit.
            + [("421" + name, buttons, LATE, (4, 2, 1, 1)) for name, buttons in (("A", A), ("B", B), ("C", C))]
            + [(f"held {i}", 0, NONE, None) for i in range(1, 9)])
HELD_SLOTS = 8
FIRST_HELD = len(_CHOICES) - HELD_SLOTS
# {character: [(first choice, choice kept, decisions kept)]} for the held slots, from tools/held_table.py
HELD = {int(k): v for k, v in json.loads(pathlib.Path(__file__).with_name("held.json").read_text()).items()}
BLOCKS = range(27, 29)           # these two last several decisions, see Commit
BLOCK_FOR = 4
SEEN_BUTTONS = 31               # choices told apart in the history a network is shown; later ones are left blank there
OLD_BUTTONS = 9                 # choices the networks from before 2026-12-15 know
NAMES_OF_BUTTONS = [choice[0] for choice in _CHOICES]
BUTTONS = [choice[1] for choice in _CHOICES]

FIELDS = json.loads(pathlib.Path(__file__).with_name("fields.json").read_text())
_INT = np.array([f["at"] // 4 for f in FIELDS if f["kind"] == "int"])
_FLOAT = np.array([f["at"] // 4 for f in FIELDS if f["kind"] == "float"], dtype=np.int64)
_BYTE = np.array([f["at"] for f in FIELDS if f["kind"] == "byte"], dtype=np.int64)
_MIRROR = np.array([f["mirror"] for f in FIELDS if f["kind"] == "int"]
                   + [f["mirror"] for f in FIELDS if f["kind"] == "float"]
                   + [False] * len(_BYTE))
PLAYER_FEATURES = len(FIELDS) + ROSTER
OTHERS = 8                      # nearest shots and effects
OTHER_FEATURES = 9
HISTORY = 4
EXTRA = 6
METER, MOON = 0xA0 // 4, 0x958 // 4    # super meter (10000 for heat, 30000 for an arc drive) and moon gauge (10000 is full)
GAUGES = 10                     # missing from fields.json: they take so many values that fields.py took them for timers
HISTORY_ROW = DIRECTIONS + SEEN_BUTTONS
OBS = 2 * PLAYER_FEATURES + EXTRA + OTHERS * OTHER_FEATURES + GAUGES + HISTORY * HISTORY_ROW + 4
HISTORY_AT = OBS - 4 - HISTORY * HISTORY_ROW
FRAMES = ROSTER * PATTERNS             # rows of the move embedding
NOTES = habits.SIZE             # the other player's habits and the score (bot/habits.py), after the OBS features
HEAT_LEFT, HEALTH_KEPT = 0xF0 // 4, 0x90 // 4       # time left of heat (10000 a bar), and health that heat gives back
MORE = 6                        # with notes, after them: see more(). Networks from before 2026-12-17 do not read these
# With notes, after MORE: see timing(). Found 2026-12-18 in runs/timers (tools: runs/timers/find.py). Older networks do not read them.
STUN, FREEZE, IN_MOVE = 0x2DC // 4, 0x298 // 4, 0x72C // 4      # frames of hit or block stun left, of hitstop left, into the move
TIMING = 6
# With notes, after TIMING: see shots(). 2026-12-18 (runs/projectiles): the bots lost most to Aoko's beams, whose position is
# where they start, next to her. The OTHERS block only shows the 8 nearest of anything, effects too, each as one number.
ATTACK = 0x76C // 4             # set on a player for a whole attack, on an object while it is an attack (not an effect)
CODE = 6                        # each character's each object its own code of +-1, to tell shots apart
THEIRS, OWN = 6, 2              # slots for the other player's objects (attacks first, then the nearest), then for own
SHOT_FEATURES = 8 + CODE
SHOTS = (THEIRS + OWN) * SHOT_FEATURES
_CODES = np.random.default_rng(20261218).choice(np.array([-1.0, 1.0], np.float32), (ROSTER * PATTERNS, CODE))
SEEN = OBS + 2 * moves.LENGTH * moves.FEATURES      # what observe() gives: OBS features, then the move list. Notes go between
SHIELDS = 0xB2C // 4            # successful shields in a row


def encode(facing_right, direction, button):
    """The REPEAT inputs for one decision, as numbers for mbenv."""
    _, buttons, when, ways = _CHOICES[button]
    if ways is None:
        ways = [(FACING_RIGHT if facing_right else FACING_LEFT)[direction]] * REPEAT
    elif not facing_right:
        ways = [MIRRORED[way] for way in ways]
    return [mbenv.pad(way, buttons * on) for way, on in zip(ways, when)]


ENCODED = np.array([[[encode(right, d, b) for b in range(len(BUTTONS))] for d in range(DIRECTIONS)]
                    for right in (0, 1)], np.uint32)


def gauges(players, side):
    """Own meter and moon gauge, then the other player's, and whether they are enough."""
    out = []
    for who in (side, 1 - side):
        meter, moon = int(players[who, METER]), int(players[who, MOON])
        out += [meter / 10000, meter >= 10000, meter >= 30000, moon / 10000, moon >= 5000]
    return out


def more(players, side):
    """For both players, own first: time left of heat, four bars (last arc and blood heat), and how much health heat would give back."""
    out = []
    for who in (side, 1 - side):
        row = players[who]
        out += [int(row[HEAT_LEFT]) / 10000, int(row[METER]) >= 40000, max(0, int(row[HEALTH_KEPT]) - int(row[HEALTH])) / 10000]
    return np.array(out, np.float32)


def timing(players, side):
    """For both players, own first: stun left, hitstop left, frames into the current move. Scaled to about 0 to 2."""
    out = []
    for who in (side, 1 - side):
        row = players[who]
        out += [min(max(int(row[STUN]), 0), 60) / 30, min(max(int(row[FREEZE]), 0), 30) / 15, min(max(int(row[IN_MOVE]), 0), 120) / 60]
    return np.array(out, np.float32)


def shot_code(character, pattern):
    return _CODES[character * PATTERNS + min(max(int(pattern), 0), PATTERNS - 1)]


def shots(objects, players, side, characters):
    """objects: (owner, pattern, x, y, vx, vy, attack, frames out). For each slot: there, an attack, where (ahead of side
    positive), speed, frames out (capped at 2 s), how far, and its code."""
    you = 1 - side
    x, y = float(players[side, X]), float(players[side, Y])
    dx = float(players[you, X]) - x
    flip = 1.0 if dx > 0 or (dx == 0 and side == 0) else -1.0
    out = np.zeros(SHOTS, np.float32)
    distance = lambda o: float(np.hypot(o[2] - x, o[3] - y))
    for first, owner, count in ((0, you, THEIRS), (THEIRS, side, OWN)):
        mine = sorted((o for o in objects if o[0] == owner), key=lambda o: (not o[6], distance(o)))[:count]
        for index, (_, pattern, ox, oy, vx, vy, attack, out_for) in enumerate(mine):
            at = (first + index) * SHOT_FEATURES
            out[at:at + 8] = (1, bool(attack), (ox - x) * flip / POSITION, (oy - y) / POSITION, vx * flip / 1000, vy / 1000,
                              min(max(out_for, 0), 120) / 60, distance((owner, pattern, ox, oy)) / POSITION)
            out[at + 8:at + SHOT_FEATURES] = shot_code(characters[owner], pattern)
    return out


class Commit:
    """A block goes on for BLOCK_FOR decisions, whatever is chosen meanwhile: blocking only works when it is kept up."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.going, self.left = [None, None], [0, 0]

    def free(self, side):
        return self.left[side] == 0

    def take(self, side, direction, button, character=None):
        """The (direction, button) that is really done. A held slot is its character's move: the first choice, then the
        button kept down for as many decisions as it needs (nothing, if the character has no move in that slot)."""
        if self.left[side]:
            self.left[side] -= 1
            return self.going[side]
        if button in BLOCKS:
            self.going[side], self.left[side] = (direction, button), BLOCK_FOR - 1
        if button >= FIRST_HELD:
            rows = HELD.get(character, [])
            if button - FIRST_HELD >= len(rows):
                return 0, 0
            first, kept, count = rows[button - FIRST_HELD]
            self.going[side], self.left[side] = (0, NAMES_OF_BUTTONS.index(kept)), count
            return 0, NAMES_OF_BUTTONS.index(first)
        return direction, button


def knocked_out(record):
    """Is somebody beaten? Not just at 0 health: blocking can take the last of it, and the game goes on until a real hit."""
    rows = record.reshape(2, -1)
    return any(int(row[HEALTH]) <= 0 and 600 <= int(row[PATTERN]) < 700 for row in rows)


def pressure(record):
    """Is one player attacking the other up close, or is one getting up? Good moments to practise defence."""
    rows = record.reshape(2, -1)
    moves = [int(v) for v in rows[:, PATTERN]]
    if any(590 <= move <= 594 for move in moves):
        return True
    if abs(int(rows[0, X]) - int(rows[1, X])) > 25000:
        return False
    attacks = [1 <= move <= 9 or 100 <= move < 590 for move in moves]
    return any(attacks[side] and (moves[1 - side] <= 19 and not attacks[1 - side]) for side in (0, 1))


ZONE = 40000                    # further apart than this, with a shot out that is an attack: zoning, practised from (train)


def zoning(objects, record):
    rows = record.reshape(2, -1)
    return abs(int(rows[0, X]) - int(rows[1, X])) > ZONE and any(o[6] for o in objects)


def matchups():
    """{pid: (player 1, player 2)} of the running training copies."""
    out = {}
    for line in open(os.path.join(os.environ.get("MB_GAME", r"E:\MeltyBlood-Bot"), "matchups.txt")):
        pid, one, two = line.split()
        out[int(pid)] = (one, two)
    return out


class Fight:
    limit = max_decisions = MAX_DECISIONS
    notes, books, middle_scores, came = False, (), {}, False

    def __init__(self, pid, seed=0, middle_chance=0.4, max_decisions=MAX_DECISIONS, delay=0, notes=False, listed=True,
                 meter_chance=0.0, ahead=False, reads=False):
        """pid: which copy of the game. delay: how many decisions late each player sees the fight.
        meter_chance: how many practice fights begin with meter for heat (not those that measure: middle=False).
        notes: whole matches. reset(same=True) goes on with the next round, and the networks are shown the habits."""
        self.env = mbenv.Env(pid)
        self.env.watch([(mbenv.PLAYER, mbenv.PLAYER_BYTES * 2)])
        self.pid = pid
        self.ahead = ahead              # only for training: how far it looks ahead (bot/train.py)
        self.reads = reads              # only for training: extra reward for reads (bot/read_score.py)
        self.names = matchups().get(pid, ("player 1", "player 2"))
        self.characters = [0, 0]        # read from the game in open()
        self.rng = np.random.default_rng(seed)
        self.middle_chance, self.meter_chance = middle_chance, meter_chance
        self.max_decisions = max_decisions
        self.delay = delay
        self.limit = max_decisions
        self.moves, self.middle_moves, self.middle_scores = moves.MoveList(), {}, {}
        self.listed = listed            # show the networks this round's moves (bot/moves.py); older ones ignore them
        self.with_cpu = False           # the game's own CPU plays player 2
        self.middles = []
        self.played, self.began = [], (START, False)
        self.notes = notes
        self.books, self.score = [habits.Book(0), habits.Book(1)], [0, 0]
        self.hidden = [False, False]    # for tests: do not show this player the habits
        self.seen = []
        self.history = np.zeros((2, HISTORY, HISTORY_ROW), np.float32)
        self.inputs = np.zeros((REPEAT, 2), np.uint32)
        self.commit = Commit()
        self.full = None

    # --- control -----------------------------------------------------------

    def open(self):
        self.env.hold()
        try:
            self.env.load(START)
        except mbenv.EnvError:
            # A fresh copy: wait until both players can move and attack, and keep that as the round start.
            mbenv.ready(self.env)
            self.env.watch([(mbenv.PLAYER, mbenv.PLAYER_BYTES * 2)])
            self.env.save(START)
        self.read_characters()
        self.full = [self.life(0), self.life(1)]

    def read_characters(self):
        raw = self.record().view(np.uint8)
        self.characters = [min(int(raw[side * mbenv.PLAYER_BYTES + CHARACTER]), ROSTER - 1) for side in (0, 1)]

    def close(self):
        self.env.load(START)            # stays held at the round start, ready for the next run

    def record(self):
        return self.env.regions[0].view("<i4")

    def life(self, side):
        return max(0, int(self.record()[side * WORDS + HEALTH]))

    def prepare_close(self):
        """Walk both players together and keep that, for reset(close=True)."""
        self.gaps = []
        for slot, gap in zip(CLOSE, GAPS):
            self.env.load(START)
            before, same = None, 0
            for _ in range(400):
                record = self.record()
                apart = abs(int(record[WORDS + X]) - int(record[X]))
                same = same + 1 if apart == before else 0
                before = apart
                # Wide characters touch before the smallest gap and cannot get closer.
                if apart < gap or (same >= 15 and apart < 30000):
                    break
                right = int(record[X]) <= int(record[WORDS + X])
                self.env.run([(mbenv.pad(6 if right else 4), mbenv.pad(4 if right else 6))])
            else:
                raise RuntimeError(f"copy {self.pid}: the players did not get close")
            self.env.run([(mbenv.pad(), mbenv.pad())] * 20)
            record = self.record()
            self.gaps.append(abs(int(record[WORDS + X]) - int(record[X])))
            self.env.save(slot)

    def tell(self, side, plan, rng):
        """Start a match with this player knowing the other's habits already."""
        self.books[side].expect(plan, rng)

    def next_round(self):
        """After a knockout: let the game set up its next round, with the meters it carries over (the loser also gets a
        full bar), until both players can move. About 860 frames."""
        self.env.set("manual", 3)
        self.mend()
        neutral = [(mbenv.pad(), mbenv.pad())] * 40
        for _ in range(150):        # a round that is not over after all ends with its clock
            if self.came or self.env.run(neutral)[1]:
                break
        else:
            raise RuntimeError(f"copy {self.pid}: the next round did not come")
        self.env.run([(mbenv.pad(), mbenv.pad())] * 215)
        mbenv.ready(self.env)
        self.env.watch([(mbenv.PLAYER, mbenv.PLAYER_BYTES * 2)])
        self.env.view()
        self.hush()
        self.cpu(self.with_cpu)
        if self.with_cpu:
            self.wake_cpu()
        self.moves, self.played, self.began, self.limit = moves.MoveList(), [], (START, self.with_cpu), self.max_decisions
        for book in self.books:
            book.next_round()
        return self.begin()

    def begin(self):
        self.decisions = 0
        self.commit.clear()
        self.history[:] = 0
        self.seen = []
        self.lives = [self.life(0), self.life(1)]
        return self.observe()

    def reset(self, middle=None, same=False, close=False):
        """close: a drill of DRILL decisions that begins next to each other. same: the next round of this match."""
        if same and self.notes and not close:
            return self.next_round()
        for book in self.books:
            book.clear()
        if close:
            middle = False
        rich = middle is None and self.rng.random() < getattr(self, "meter_chance", 0)
        if middle is None:
            middle = bool(self.middles) and self.rng.random() < self.middle_chance
        slot = int(self.rng.choice(self.middles)) if middle else int(self.rng.choice(CLOSE)) if close else START
        self.limit = DRILL if close else self.max_decisions
        self.env.load(slot)
        self.moves = self.middle_moves[slot].copy() if middle else moves.MoveList()
        self.hush()
        self.mend()
        self.played, self.began = [], (slot, self.with_cpu)     # inputs of this fight, and how it began
        if self.with_cpu:
            self.wake_cpu()
        if rich:
            self.fill_meters()
        self.score = list(self.middle_scores.get(slot, (0, 0))) if middle else [0, 0]
        return self.begin()

    def cpu(self, on):
        """From the next reset on: let the game's own CPU play player 2, or take it back."""
        self.with_cpu = bool(on)
        self.env.set("manual", 1 if on else 3)

    def wake_cpu(self):
        """The saves have player 2 as ours. Give it to the CPU in the held game."""
        self.env_shift()
        self._peek.write(mbenv.PLAYER + mbenv.PLAYER_BYTES + 6, b"\x01")

    def fill_meters(self):
        """Give both players 10000 (enough for heat) to 40000 (full) super meter in the held game."""
        self.env_shift()
        for side in (0, 1):
            value = int(self.rng.integers(10000, 40001)).to_bytes(4, "little")
            for at in (0xA0, 0xA4):
                self._peek.write(mbenv.PLAYER + side * mbenv.PLAYER_BYTES + at, value)
        self.env.view()                 # the view was copied before this

    def hush(self):
        """Drop the sounds waiting to be played. A held game never plays them, and every new one searches them all:
        after two hours that was two million, and three quarters of the training time."""
        self.env_shift()
        first = self._peek.read(SOUNDS + 0x18, 4)
        self._peek.write(SOUNDS + 0x1C, first)

    def mend(self):
        """Repair the pool of shots and effects. Now and then something in the game changes an object's first value
        (what does it is unknown; so far only with Neco-Arc), and much later, setting up a round, the game jumps to a
        wrong address because of it. All objects have the same first value at all times, so any other is damage.
        The fight just played is kept in DAMAGE, to replay and find the cause. Returns [(object, how far off)]."""
        self.env_shift()
        right = POOL_KIND + self._peek.shift
        kinds = np.frombuffer(self._peek.read(POOL, POOL_SIZE * POOL_BYTES), "<u4")[::POOL_BYTES // 4].astype(np.int64)
        damaged = [(int(i), int(kinds[i]) - right) for i in np.flatnonzero(kinds != right)]
        if not damaged:
            return damaged
        if len(damaged) > 50:
            raise RuntimeError(f"copy {self.pid}: the pool of shots and effects is not where it should be")
        for index, _ in damaged:
            self._peek.write(POOL + index * POOL_BYTES, right.to_bytes(4, "little"))
        print(f"{time.strftime('%H:%M:%S')} copy {self.pid}: repaired {damaged}", flush=True)
        if self.played:
            DAMAGE.mkdir(exist_ok=True)
            np.savez(DAMAGE / f"{time.strftime('%m%d-%H%M%S')}-{self.pid}.npz", inputs=np.array(self.played),
                     slot=self.began[0], cpu=self.began[1], damaged=np.array(damaged))
        return damaged

    def keep_middle(self):
        """Keep the position as it is now as a later starting point."""
        free = [slot for slot in MIDDLES if slot not in self.middles]
        slot = free[0] if free else int(self.rng.choice(self.middles))
        self.env.save(slot)
        # observe() lists the saved moment again after a reset, so keep the list from before it.
        self.middle_moves[slot] = self.earlier.copy()
        self.middle_scores[slot] = tuple(self.score)
        if free:
            self.middles.append(slot)

    def under_pressure(self):
        return pressure(self.record())

    def zoned(self):
        return zoning(getattr(self, "objects", []), self.record())

    def step(self, actions):
        """actions: two (direction, button). Returns obs, rewards, done, info."""
        record = self.record()
        x = (int(record[X]), int(record[WORDS + X]))
        right = (x[0] <= x[1], x[1] < x[0])
        for side, choice in enumerate(actions):
            direction, button = self.commit.take(side, *choice, getattr(self, "characters", (None, None))[side])
            self.inputs[:, side] = ENCODED[int(right[side]), direction, button]
            self.remember(side, direction, button)
        self.played.append(self.inputs.copy())
        _, rounds = self.env.run(self.inputs)
        self.decisions += 1
        # Once the next round is set up, the health is that of the new one.
        lives = list(self.lives) if rounds else [self.life(0), self.life(1)]
        lost = [max(0, before - after) / full for before, after, full in zip(self.lives, lives, self.full)]
        rewards = [DEALT * lost[1] - TAKEN * lost[0], DEALT * lost[0] - TAKEN * lost[1]]
        if (METER_VALUE or HEALING) and not rounds:     # a new round sets meter and health up again: not earned
            won = position_won(record, self.record(), self.lives, lives, self.full)
            rewards = [rewards[0] + won[0] - won[1], rewards[1] + won[1] - won[0]]
        self.lives = lives
        ko = min(lives) <= 0 if rounds else knocked_out(self.record())
        self.came = rounds > 0
        done = ko or rounds > 0 or self.decisions >= self.limit
        cut = done and not ko and not rounds and self.limit < self.max_decisions        # only the end of a drill: nobody won
        winner = None
        if done and not cut:
            share = [life / full for life, full in zip(lives, self.full)]
            gap = share[0] - share[1]
            winner = 0 if gap > 0 else 1 if gap < 0 else None
        if winner is not None:
            bonus = KO_WIN if ko else TIME_WIN
            rewards = [r + (bonus if side == winner else -bonus) for side, r in enumerate(rewards)]
        more = False
        if done and self.notes and (ko or rounds) and winner is not None:
            self.score[winner] += 1
            more = max(self.score) < WINS
        info = {"winner": winner, "ko": ko, "lives": lives, "decisions": self.decisions, "cut": cut, "more": more} if done else None
        return self.observe(), tuple(rewards), done, info

    def remember(self, side, direction, button):
        history = self.history[side]
        history[1:] = history[:-1].copy()
        history[0] = 0
        history[0, direction] = 1
        if button < SEEN_BUTTONS:
            history[0, DIRECTIONS + button] = 1

    # --- observation -------------------------------------------------------

    def observe(self):
        """Once a decision. (features [2, SEEN], move numbers [2, 2 + 2 * moves.LENGTH]: own now, other now, then the
        move list)."""
        obs, now = self.look()
        self.earlier = self.moves.copy()
        if self.notes:
            record = self.record().reshape(2, WORDS)
            seen = [[int(v) for v in record[:, word]] for word in (PATTERN, SHIELDS, X, Y)]
            objects = self.shot_objects()
            self.objects = objects
            rows = []
            for side, book in enumerate(self.books):
                book.see(*seen)
                rows.append(np.concatenate([book.numbers((self.score[side], self.score[1 - side]), self.hidden[side]), more(record, side),
                                            timing(record, side), shots(objects, record, side, self.characters)]))
            obs = np.concatenate([obs, np.array(rows)], 1)
        if self.listed:
            record = self.record().reshape(2, WORDS)
            self.moves.add([int(v) for v in record[:, PATTERN]], list(self.lives), [int(v) for v in record[:, SHIELDS]],
                           abs(int(record[0, X]) - int(record[1, X])) / POSITION, [int(v) / POSITION for v in record[:, Y]])
            rows, numbers = self.moves.read(self.characters)
            obs, now = np.concatenate([obs, rows.reshape(2, -1)], 1), np.concatenate([now, numbers], 1)
        delays = (self.delay, self.delay) if isinstance(self.delay, int) else self.delay     # for both, or for each player
        if max(delays):
            self.seen.append((obs, now))
            del self.seen[:-max(delays) - 1]
            late = [self.seen[max(0, len(self.seen) - 1 - delay)] for delay in delays]
            obs, now = np.array([late[side][0][side] for side in (0, 1)]), np.array([late[side][1][side] for side in (0, 1)])
        obs[:, HISTORY_AT:HISTORY_AT + self.history[0].size] = self.history.reshape(2, -1)
        return obs, now

    def shot_objects(self):
        """Shots and effects for shots(): the hook copies only the first 0x500 bytes of each, so frames out and whether it is
        an attack are read from the game itself."""
        self.env_shift()
        addresses, actors = self.env.actors()
        out = []
        for address, actor in zip(addresses, actors):
            owner = int(actor[OWNER])
            if address - self._shift in PLAYER_ADDRESSES or owner not in (0, 1):
                continue
            try:
                tail = np.frombuffer(self._peek.read(int(address) + IN_MOVE * 4, (ATTACK - IN_MOVE + 1) * 4, fixed=False), "<i4")
            except OSError:
                continue                # gone meanwhile
            words = actor.view("<i4")
            out.append((owner, int(words[PATTERN]), float(words[X]), float(words[Y]), float(words[VX]), float(words[VY]),
                        bool(tail[-1]), int(tail[0])))
        return out

    def look(self):
        record = self.record()
        raw = record.view(np.uint8)
        players = record.reshape(2, WORDS)
        values = np.empty((2, len(FIELDS)), np.float32)
        values[:, :len(_INT)] = players[:, _INT]
        values[:, len(_INT):len(_INT) + len(_FLOAT)] = players[:, _FLOAT].view(np.float32)
        for side in (0, 1):
            values[side, len(_INT) + len(_FLOAT):] = raw[side * mbenv.PLAYER_BYTES + _BYTE]
        x, y = players[:, X].astype(np.float64), players[:, Y].astype(np.float64)
        moves = [self.characters[side] * PATTERNS + min(max(int(players[side, PATTERN]), 0), PATTERNS - 1)
                 for side in (0, 1)]
        addresses, actors = self.env.actors()
        others = []
        for address, actor in zip(addresses, actors):
            if address - self.env_shift() in PLAYER_ADDRESSES:
                continue
            words = actor.view("<i4")
            others.append((float(words[X]), float(words[Y]), int(actor[OWNER]), float(words[PATTERN]),
                           float(actor[4]), float(words[VX]), float(words[VY])))
        obs = np.zeros((2, OBS), np.float32)
        n = PLAYER_FEATURES
        for side in (0, 1):
            you = 1 - side
            dx = x[you] - x[side]
            flip = 1.0 if dx > 0 or (dx == 0 and side == 0) else -1.0
            out = obs[side]
            for at, who in ((0, side), (n, you)):
                part = values[who].copy()
                part[_MIRROR] *= flip
                out[at:at + len(FIELDS)] = part
                out[at + len(FIELDS) + self.characters[who]] = 1
            o = 2 * n
            out[o:o + EXTRA] = (abs(dx) / POSITION, (y[you] - y[side]) / POSITION, x[side] * flip / POSITION,
                                side, you, self.decisions / self.max_decisions)
            o += EXTRA
            near = sorted(others, key=lambda row: abs(row[0] - x[side]))[:OTHERS]
            for index, (ox, oy, owner, pattern, state, vx, vy) in enumerate(near):
                at = o + index * OTHER_FEATURES
                out[at:at + OTHER_FEATURES] = (1, owner == side, owner == you, (ox - x[side]) * flip / POSITION,
                                               (oy - y[side]) / POSITION, pattern / PATTERNS, state,
                                               vx * flip / 1000, vy / 1000)
            out[HISTORY_AT - GAUGES:HISTORY_AT] = gauges(players, side)
            out[OBS - 4:] = (self.lives[side] / self.full[side], self.lives[you] / self.full[you], flip, side)
        if not np.abs(obs).max() <= 1e7:
            np.nan_to_num(obs, copy=False, nan=0.0, posinf=1e7, neginf=-1e7)
            np.clip(obs, -1e7, 1e7, out=obs)
        return obs, np.array([[moves[0], moves[1]], [moves[1], moves[0]]], np.int64)

    def env_shift(self):
        if not hasattr(self, "_shift"):
            sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
            import peek
            self._peek = peek.Game(self.pid)
            self._shift = self._peek.shift
        return self._shift


PLAYER_ADDRESSES = (mbenv.PLAYER, mbenv.PLAYER + mbenv.PLAYER_BYTES)
