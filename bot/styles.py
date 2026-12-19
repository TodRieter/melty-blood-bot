"""Scripted opponents. Each takes (obs row, rng) and returns (direction, button).

Directions count from neutral 0, then 1 forward, 2 down-forward, 3 down,
4 down-back, 5 back, 6 up-back, 7 up, 8 up-forward.
"""
from . import fight, reads

DISTANCE = 2 * fight.PLAYER_FEATURES        # index of |dx| / 100000 in the observation. Rounds start 0.82 apart.


def idle(obs, rng):
    return 0, 0


def mash(obs, rng):
    return int(rng.integers(fight.DIRECTIONS)), int(rng.integers(len(fight.BUTTONS)))


def rush(obs, rng):
    """Walk in, then press attacks."""
    if obs[DISTANCE] > 0.25:
        return 1, 0
    return int(rng.choice([0, 1, 3])), int(rng.integers(1, 8))


def guard(obs, rng):
    """Crouch-block, and answer now and then up close."""
    if obs[DISTANCE] < 0.3 and rng.random() < 0.15:
        return 3, int(rng.integers(1, 7))
    return (4, 0) if rng.random() < 0.8 else (5, 0)


def jump(obs, rng):
    """Jump in with attacks."""
    if rng.random() < 0.35:
        return 8, 0
    return 1, int(rng.choice([0, 0, 3, 2, 1]))


ALL = {"idle": idle, "mash": mash, "rush": rush, "guard": guard, "jump": jump}


class Strings:
    """Comes close and attacks in strings: three to six attacks in a row, low, high or a throw, then a short pause.
    Gives the bot something to block."""
    LOW, STAND = 3, 0

    def __init__(self, rng):
        self.named = {name: at for at, name in enumerate(fight.NAMES_OF_BUTTONS)}
        self.patience = float(rng.uniform(0.2, 0.8))        # how often it waits after a string
        self.plan = []

    def string(self, rng):
        if rng.random() < 0.15:
            return [(1, self.named["A+shield"])]            # throw
        out = []
        for name in ("A", "A", "B", "C")[int(rng.integers(0, 2)):]:
            out += [(self.LOW if rng.random() < 0.6 else self.STAND, self.named[name])] * int(rng.integers(1, 3))
        if rng.random() < 0.5:
            out.append((0, self.named[str(rng.choice(["236A", "236B", "214A", "214B"]))]))
        if rng.random() < self.patience:
            out += [(4, 0)] * int(rng.integers(1, 5))
        return out

    def __call__(self, obs, rng):
        if obs[DISTANCE] > 0.22 and not self.plan:
            return (1, self.named["dash"]) if rng.random() < 0.3 else (1, 0)
        if not self.plan:
            self.plan = self.string(rng)
        return self.plan.pop(0)


class Turtle:
    """Walks up and blocks nearly everything, high and low. Throws beat it, attacks hardly do."""

    def __init__(self, rng):
        self.named = {name: at for at, name in enumerate(fight.NAMES_OF_BUTTONS)}
        self.pokes = float(rng.uniform(0.05, 0.2))

    def __call__(self, obs, rng):
        if obs[DISTANCE] > 0.3 and rng.random() < 0.5:
            return 1, 0
        if obs[DISTANCE] < 0.3 and rng.random() < self.pokes:
            return 3 if rng.random() < 0.5 else 0, self.named[str(rng.choice(["A", "B", "C"]))]
        return 0, self.named["block high" if abs(obs[DISTANCE + 1]) > 0.05 else "block low"]


class Habits:
    """A made-up player with a few strong habits, different for every seed."""

    def __init__(self, rng):
        # For close, middle, and far: three favourite actions, and how long they are held.
        self.favourites = [[(int(rng.integers(fight.DIRECTIONS)), int(rng.integers(len(fight.BUTTONS))), int(rng.integers(1, 6)))
                            for _ in range(3)] for _ in range(3)]
        self.odds = rng.dirichlet([0.5] * 3, 3)
        self.loose = rng.uniform(0, 0.2)
        self.left = 0

    def __call__(self, obs, rng):
        if self.left <= 0:
            distance = obs[DISTANCE]
            where = 0 if distance < 0.25 else 1 if distance < 0.6 else 2
            self.action = self.favourites[where][int(rng.choice(3, p=self.odds[where]))]
            if where == 2 and rng.random() < 0.7:
                self.action = (int(rng.choice([1, 8])), 0, 3)       # come closer, or nothing happens
            if rng.random() < self.loose:
                self.action = (int(rng.integers(fight.DIRECTIONS)), int(rng.integers(len(fight.BUTTONS))), 1)
            self.left = self.action[2]
            self.left -= 1
            return self.action[:2]
        self.left -= 1
        # Hold the direction. Pressing again every time would be a different habit.
        return self.action[0], 0


def own(net):
    """This network with a memory of its own, if it has one: the same network may play the other side too."""
    return net.fresh() if getattr(net, "remembers", 0) else net


class Leaning:
    """A trained network with strong likes and dislikes, different for every seed."""

    def __init__(self, net, rng, strength=1.5):
        self.net = own(net)
        self.lean = (rng.normal(0, strength, fight.DIRECTIONS), rng.normal(0, strength, len(fight.BUTTONS)))

    def __call__(self, obs, frames, rng):
        direction, button, _, _ = self.net.act(obs[None], frames[None], rng, self.lean)
        return int(direction[0]), int(button[0])


_AT = {name: at for at, name in enumerate(fight.NAMES_OF_BUTTONS)}


class Planted:
    """A trained network with habits planted in it: in some moments it nearly always does the same thing. Different for
    every seed. Some change their mind during the match, so a habit seen is not to be trusted forever."""
    ANSWERS = {"attack": [(0, "A"), (3, "A"), (0, "B"), (0, "623C")], "shield": [(0, "shield")], "block": [(4, "block low")],
               "throw": [(0, "A+shield")], "jump": [(7, "no button"), (6, "no button")], "back-dash": [(0, "back-dash")]}
    AIR = ("early attack", "late attack", "air shield", "empty jump")
    LIKELY = ("wake-up", "after blocking", "jump-in", "after they shield", "after being shielded", "when they dash in")
    HOLD = 4                        # decisions an answer is kept up once it can act

    def __init__(self, net, rng, side):
        self.net, self.rng, self.side = own(net), rng, side
        count = int(rng.integers(2, 5))
        self.plan = {"wake-up": None, "after blocking": None} if rng.random() < 0.5 else {}
        for moment in rng.permutation(self.LIKELY)[:count]:
            self.plan[str(moment)] = None
        for moment in self.plan:
            self.plan[moment] = self.pick(moment)
        self.loyal = float(rng.uniform(0.7, 1.0))
        self.change = int(rng.integers(5, 12)) if rng.random() < 0.4 else None       # habits used until it changes one
        self.used = 0
        self.next_round()

    def pick(self, moment):
        options = self.AIR if moment == "jump-in" else list(self.ANSWERS)
        option = str(self.rng.choice(options))
        if moment == "jump-in":
            return option, (0, _AT["no button"])
        direction, button = self.ANSWERS[option][int(self.rng.integers(len(self.ANSWERS[option])))]
        return option, (direction, _AT[button])

    def habits(self):
        """The plan in the words of bot/habits.py."""
        return {{"when they dash in": "when I dash in"}.get(moment, moment): option for moment, (option, _) in self.plan.items()}

    def next_round(self):
        self.before, self.moment, self.left = None, None, 0

    def begin(self, moment, left):
        if moment in self.plan and self.rng.random() < self.loyal:
            self.moment, self.left = moment, left
            self.used += 1
            if self.change and self.used >= self.change:
                self.plan[moment] = self.pick(moment)
                self.used = 0

    def __call__(self, obs, frames, record, rng):
        rows = record.reshape(2, -1)
        mine, other = (int(rows[who, fight.PATTERN]) for who in (self.side, 1 - self.side))
        shields = [int(rows[who, fight.SHIELDS]) for who in (self.side, 1 - self.side)]
        height = int(rows[self.side, fight.Y])
        if not self.before and mine in reads.UP | reads.RISEN:
            self.begin("wake-up", self.HOLD)            # the fight starts in the middle of it
        if self.before:
            my_last, last, my_shields, their_shields, _ = self.before
            near = abs(int(rows[0, fight.X]) - int(rows[1, fight.X])) < reads.MIDDLE
            if mine in reads.UP and my_last not in reads.UP:
                self.begin("wake-up", self.HOLD)
            elif my_last in reads.BLOCKING and mine not in reads.BLOCKING and not reads.hurt(mine):
                self.begin("after blocking", self.HOLD)
            elif shields[0] > my_shields:
                self.begin("after they shield", self.HOLD)
            elif shields[1] > their_shields:
                self.begin("after being shielded", self.HOLD)
            elif other in reads.DASHES and last not in reads.DASHES and near and height == 0 and not self.moment:
                self.begin("when they dash in", self.HOLD)
            elif mine in reads.FORWARD_JUMPS and my_last not in reads.FORWARD_JUMPS and not self.moment:
                self.begin("jump-in", 30)
        falling = self.before is not None and height > self.before[4]
        self.before = (mine, other, *shields, height)
        if self.moment and self.left > 0 and not reads.hurt(mine):
            if self.moment == "jump-in":
                action = self.in_the_air(height, falling)
                if action:
                    return action
            else:
                if mine not in reads.UP | reads.RISEN:      # still getting up: keep at it until it can act
                    self.left -= 1
                return self.plan[self.moment][1]
        self.moment = None
        direction, button, _, _ = self.net.act(obs[None], frames[None], rng)
        return int(direction[0]), int(button[0])

    def in_the_air(self, height, falling):
        self.left -= 1
        option = self.plan["jump-in"][0]
        if height == 0 and self.left < 26:
            return None                             # landed
        if option == "early attack" and not falling and self.left < 27:
            return 0, _AT["B"]
        if option == "late attack" and falling:
            return 0, _AT["C"]
        if option == "air shield" and falling:
            return 0, _AT["shield"]
        return 1, 0


class Punisher:
    """A trained network that does not let bad attacks go: it waits just out of reach more than the network would, blocks or
    shields what comes, and hits players who missed, were blocked or swing at nothing. Once it hits, the network does the rest.
    Which attack reaches from where differs by character, so it tries some and keeps to those that work (shared by all punishers
    of a copy)."""
    STARTS = [(0, "A"), (3, "A"), (0, "B"), (3, "B"), (0, "C"), (3, "C"), (1, "dash"), (0, "236A"), (0, "236B"), (0, "623B"),
              (0, "214B"), (1, "A+shield")]
    BANDS = (14000, 22000, 32000, 45000, 60000)
    tries = {}                      # {(character, band): [[worked, tried] for every start]}

    def __init__(self, net, rng, side):
        self.net, self.rng, self.side = own(net), rng, side
        self.late = int(rng.integers(2, 5))             # decisions before it reacts: 133 to 267 ms
        self.careful = float(rng.uniform(0.6, 0.95))    # how often it defends against an attack it sees
        self.shields = float(rng.uniform(0.05, 0.35))
        self.waits = float(rng.uniform(0.1, 0.5))       # how often it holds back in between
        self.next_round()

    def next_round(self):
        self.age, self.out, self.open, self.defends, self.pause = 0, 99, None, None, 0

    def pick(self, character, band):
        rows = self.tries.setdefault((character, band), [[0.0, 0.0] for _ in self.STARTS])
        odds = [(worked + 1 + self.rng.normal(0, 0.7)) / (tried + 3) for worked, tried in rows]      # tries all, then the best
        return int(max(range(len(odds)), key=odds.__getitem__))

    def __call__(self, obs, frames, record, rng):
        raw = record.reshape(2, -1)
        me, them = raw[self.side], raw[1 - self.side]
        mine, other = int(me[fight.PATTERN]), int(them[fight.PATTERN])
        apart = abs(int(me[fight.X]) - int(them[fight.X]))
        swinging = reads.attacking(other)
        self.age = self.age + 1 if swinging else 0
        self.out = 0 if mine in reads.BLOCKING else self.out + 1
        if not swinging:
            self.defends = None
        if self.open:                                   # did the punish work?
            rows, at, left = self.open
            if reads.hurt(other) or other in (56, 57):
                rows[at][0] += 1
                self.open = None
            elif left <= 0 or reads.hurt(mine):
                self.open = None
            else:
                self.open = rows, at, left - 1
        busy = reads.hurt(mine) or reads.attacking(mine) or mine in reads.UP | reads.RISEN
        if not busy and not reads.hurt(other) and apart < self.BANDS[-1]:
            missed = self.age >= self.late + 1 and self.out > 2     # it has been swinging for a while and nothing touched me
            stuck = swinging and self.out in (1, 2)                 # I blocked it, and it is still going
            if missed or stuck:
                band = next(i for i, edge in enumerate(self.BANDS) if apart < edge)
                at = self.pick(int(me.view("u1")[fight.CHARACTER]), band)
                rows = self.tries[int(me.view("u1")[fight.CHARACTER]), band]
                rows[at][1] += 1
                self.open = rows, at, 5
                direction, name = self.STARTS[at]
                return direction, _AT[name]
            if swinging and self.age >= self.late and apart < 45000:
                if self.defends is None:
                    roll = rng.random()
                    self.defends = "no" if roll > self.careful else "shield" if rng.random() < self.shields else "block"
                high = int(them[fight.Y]) != 0
                if self.defends == "shield":
                    return (0 if high else 3), _AT["shield"]
                if self.defends == "block":
                    return 0, _AT["block high" if high else "block low"]
            if not swinging and 20000 < apart:
                if self.pause <= 0 and rng.random() < self.waits * 0.2:
                    self.pause, self.walk = int(rng.integers(3, 12)), int(rng.choice([0, 4, 5, 1]))
                if self.pause > 0:
                    self.pause -= 1
                    return self.walk, 0
        direction, button, _, _ = self.net.act(obs[None], frames[None], rng)
        return int(direction[0]), int(button[0])


class Zoner:
    """A trained network that zones, the way the user perfected the bot on 2026-12-18 (Aoko, 214B from full screen every two
    seconds, never coming in): it keeps its distance, backs off when the bot comes, and throws a shot whenever it is free.
    Which special is a shot that lands from far differs by character, so it tries them and keeps to those that hit (shared by
    all zoners of a copy). Up close the network fights."""
    SHOTS = [(0, "236A"), (0, "236B"), (0, "236C"), (0, "214A"), (0, "214B"), (0, "214C"), (0, "421A"), (0, "421B"),
             (0, "22A"), (0, "22B"), (0, "held 1"), (0, "held 2"), (0, "held 3"), (0, "held 4")]
    CLOSE = 30000           # nearer than this the network plays
    BACK, UP_BACK = 5, 6    # direction choices (fight.FACING_RIGHT)
    tries = {}              # {character: [[landed, thrown] for every shot]}
    LOOP = 0.5              # share that play the user's loop: one shot all match, at the user's rhythm
    FAVOURITE = {15: ("214B", "held 3")}    # Aoko's Starmine, tapped and held (the user, 2026-12-18: both kinds). It hangs before it goes off, so the 40-decision count undersells it.

    def __init__(self, net, rng, side):
        self.net, self.rng, self.side = own(net), rng, side
        self.rhythm = int(rng.integers(6, 30))           # decisions between shots: the user's was about 25
        self.keep = float(rng.uniform(80000, 140000))    # how far away it wants to be
        self.loop, self.fixed = bool(rng.random() < self.LOOP), None
        if self.loop:
            self.rhythm = int(rng.integers(20, 31))
        self.next_round()

    def next_round(self):
        self.wait, self.open = 0, None

    def pick(self, character):
        rows = self.tries.setdefault(character, [[0.0, 0.0] for _ in self.SHOTS])
        odds = [(landed + 1 + self.rng.normal(0, 0.7)) / (thrown + 3) for landed, thrown in rows]
        return int(max(range(len(odds)), key=odds.__getitem__))

    def __call__(self, obs, frames, record, rng):
        raw = record.reshape(2, -1)
        me, them = raw[self.side], raw[1 - self.side]
        mine, other = int(me[fight.PATTERN]), int(them[fight.PATTERN])
        apart = abs(int(me[fight.X]) - int(them[fight.X]))
        if self.open:                                   # did the shot land?
            rows, at, left = self.open
            if reads.hurt(other):
                rows[at][0] += 1
                self.open = None
            elif left <= 0 or reads.hurt(mine):
                self.open = None
            else:
                self.open = rows, at, left - 1
        self.wait -= 1
        if apart < self.CLOSE:
            direction, button, _, _ = self.net.act(obs[None], frames[None], rng)
            return int(direction[0]), int(button[0])
        if reads.hurt(mine) or reads.attacking(mine) or mine in reads.BLOCKING or mine in reads.UP | reads.RISEN:
            return 0, 0
        if apart < self.keep:
            if rng.random() < 0.15:
                return 0, _AT["back-dash"]
            return (self.UP_BACK if rng.random() < 0.2 else self.BACK), 0
        if self.wait <= 0:
            character = int(me.view("u1")[fight.CHARACTER])
            if self.loop and self.fixed is None:
                names = self.FAVOURITE.get(character)
                self.fixed = [[n for _, n in self.SHOTS].index(name) for name in names] if names else [self.pick(character)]
            at = int(rng.choice(self.fixed)) if self.loop else self.pick(character)
            rows = self.tries.setdefault(character, [[0.0, 0.0] for _ in self.SHOTS])
            rows[at][1] += 1
            self.open, self.wait = (rows, at, 40), self.rhythm
            direction, name = self.SHOTS[at]
            return direction, _AT[name]
        return 0, 0
