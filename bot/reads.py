"""Reading the opponent: which moment of the match is it, and what did they choose?

Looks at both players once a decision (four frames), only at what can be seen: moves, positions, successful shields.
Move numbers found with tools/contact_test.py and tools/record_fights.py; those below 100 and the 600s are the same for
every character tried. Docs: docs/superpowers/specs/2026-12-15-read-and-counter-design.md.
"""
import collections

Event = collections.namedtuple("Event", "moment option move band corner")

BLOCKING = {17: "stand block", 18: "crouch block", 19: "air block"}
SHIELDS = {80, 81, 82}
THROWS = {55, 56, 57}
LOWS, AIR_ATTACKS = {4, 5, 6}, {7, 8, 9}
NORMALS = {1, 2, 3} | LOWS | AIR_ATTACKS
SHIELD_COUNTERS = {94: "shield counter", 95: "shield counter", 98: "shield counter",     # standing, air, low
                   96: "leaping shield counter"}
JUMPS = {34, 35, 36, 37}                # leaving the ground; 38 to 40 follow
FORWARD_JUMPS = {35, 38}
DASHES, BACK_DASHES = {43}, {46}
UP, RISEN = {590, 591}, {593, 594}      # getting up off the ground, and its last part
LYING = {648, 649, 659, 662}
RECOVERING = 32                         # in the air right after being hit, and falling after an air move
FIRST_SPECIAL, LAST_SPECIAL = 100, 590
NEAR, MIDDLE = 25000, 60000             # distance; a round starts at 82,000
WALL = 240000                           # further out than this counts as the corner
DRIFT = 3200                            # an air recovery faster than this a decision has a direction
UNSURE = {"dash": 4, "shield": 3}       # a throw can begin as one of these for this many decisions
HELD = 22                               # decisions a successful shield lasts at most if they press nothing more
WINDOW = 12                             # decisions to choose in (0.8 s) before it counts as waiting


def hurt(move):
    return 600 <= move < 700


def attacking(move):
    return move in NORMALS or FIRST_SPECIAL <= move < LAST_SPECIAL


def kind(move):
    """What sort of choice a move is, or None while nothing has been chosen."""
    if move in BLOCKING:
        return "block"
    if move in SHIELDS:
        return "shield"
    if move in SHIELD_COUNTERS:
        return SHIELD_COUNTERS[move]
    if move in THROWS:
        return "throw"
    if move in JUMPS:
        return "jump"
    if move in DASHES:
        return "dash"
    if move in BACK_DASHES:
        return "back-dash"
    return "attack" if attacking(move) else None


# What a player can begin next. A network with a memory learns to foresee it (bot/train.py).
NEXT = ("nothing new", "normal attack", "low attack", "air attack", "special", "block", "shield", "shield counter", "throw", "jump",
        "dash", "back-dash")
SOON = 15                               # decisions ahead: one second


def choice(move):
    """Place in NEXT of what this move is, 0 if it is no choice (being hit, standing, walking)."""
    if move in LOWS:
        return 2
    if move in AIR_ATTACKS:
        return 3
    if FIRST_SPECIAL <= move < LAST_SPECIAL:
        return 4
    name = {"attack": "normal attack", "leaping shield counter": "shield counter"}.get(kind(move), kind(move))
    return NEXT.index(name) if name else 0


def coming(moves, over):
    """For every decision, what this player began next within SOON decisions. -1: the fight was cut off, nobody knows.
    moves: the move at every decision. over: the fight ended after the last of them."""
    out, after, where = [0] * len(moves), 0, len(moves) + SOON + 1
    for t in reversed(range(len(moves))):
        near = where - t <= SOON
        out[t] = after if near else 0 if over or t + SOON < len(moves) else -1
        if t and moves[t] != moves[t - 1] and choice(moves[t]):
            after, where = choice(moves[t]), t
    return out


DANGER = 8                              # decisions ahead: about half a second


def danger(moves, over):
    """For every decision, 1 if an attack reaches this player (being hit or blocking begins) within DANGER decisions, 0 if not,
    -1 if the fight was cut off before that could be known. moves: this player's move at every decision."""
    contact = lambda m: hurt(m) or m in BLOCKING
    out, coming = [0] * len(moves), None
    for t in reversed(range(len(moves))):
        if coming is not None and coming - t <= DANGER:
            out[t] = 1
        else:
            out[t] = 0 if over or t + DANGER < len(moves) else -1
        if contact(moves[t]) and (t == 0 or not contact(moves[t - 1])):
            coming = t
    return out


class Reader:
    def __init__(self, me):
        self.me, self.them = me, 1 - me
        self.clear()

    def clear(self):
        """A new round."""
        self.open = {}                  # moment: [decisions left, the move it started in, decisions held, choice so far]
        self.before = None
        self.jump = None                # highest point of their jump so far
        self.recovery = None            # [where it began, decisions, side they face]
        self.launched = False

    def waiting(self):
        """The moments in which the opponent is choosing right now."""
        return list(self.open)

    def see(self, moves, shields, xs, ys):
        """One decision: both players' moves, successful shields in a row, x and y. Returns the choices just made."""
        me, them = self.me, self.them
        mine, move, x, y = moves[me], moves[them], xs[them], ys[them]
        gap = abs(xs[me] - x)
        band = "near" if gap < NEAR else "middle" if gap < MIDDLE else "far"
        out = []

        def say(moment, option):
            out.append(Event(moment, option, move, band, abs(x) > WALL))

        if self.before is None:
            self.before = (mine, move, shields[me], shields[them], y)
            return out
        my_last, last, my_shields, their_shields, height = self.before
        new, shielded = move != last, shields[them] > their_shields
        choice = "shield" if shielded else kind(move) if new else None

        # What they choose in the moments opened earlier.
        for moment, state in list(self.open.items()):
            state[0] -= 1
            if hurt(move):
                del self.open[moment]           # hit before choosing anything
            elif (moment == "wake-up" and move in UP | RISEN) or (not choice and (
                    (moment == "after they shield" and move in SHIELDS) or (moment == "after being shielded" and move == state[1]))):
                state[0] = WINDOW               # they can't act yet
                state[2] += 1
                if moment == "after they shield" and state[2] > HELD:
                    say(moment, "shield")       # pressed again: same move, but longer
                    del self.open[moment]
            elif choice in UNSURE and not shielded and not state[3]:
                state[0], state[3] = UNSURE[choice], choice
            elif choice:
                say(moment, choice if choice == "throw" else state[3] or choice)
                del self.open[moment]
            elif state[0] <= 0:
                say(moment, state[3] or "wait")
                del self.open[moment]

        # Moments that begin now.
        if move in UP and last not in UP:
            self.open["wake-up"] = [WINDOW, move, 0, None]
        if last in BLOCKING and move not in BLOCKING and not hurt(move):
            if choice and (choice not in UNSURE or shielded):
                say("after blocking", choice)
            else:
                self.open["after blocking"] = [UNSURE[choice], move, 0, choice] if choice else [WINDOW, move, 0, None]
        if shielded:
            self.open["after they shield"] = [WINDOW, move, 0, None]
        if shields[me] > my_shields:
            self.open["after being shielded"] = [WINDOW, move, 0, None]
        free = kind(move) is None and not hurt(move) and move not in UP | RISEN and y == 0
        if gap < MIDDLE and mine != my_last and free:
            for started, moment in ((DASHES, "when I dash in"), (JUMPS, "when I jump"), (BACK_DASHES, "when I back off")):
                if mine in started:
                    self.open[moment] = [WINDOW, move, 0, None]

        self.jump_in(move, new, y, height, gap, say)
        self.recover(move, last, x, xs[me], say)
        self.defend(mine, move, last, shielded, say)
        if new and attacking(move) and move != RECOVERING:
            say(f"move from {band}", move)
        if mine in BLOCKING and my_last not in BLOCKING and (attacking(move) or attacking(last)):
            say("blocked by me", move if attacking(move) else last)
        self.before = (mine, move, shields[me], shields[them], y)
        return out

    def jump_in(self, move, new, y, height, gap, say):
        if move in FORWARD_JUMPS and new and (self.jump is None or move in JUMPS) and gap < 2 * MIDDLE:
            self.jump = True
        if not self.jump:
            return
        if hurt(move) or move in BLOCKING:
            self.jump = None
        elif new and move in SHIELDS:
            say("jump-in", "air shield")
            self.jump = None
        elif new and attacking(move):
            say("jump-in", "late attack" if y > height else "early attack")     # up is negative
            self.jump = None
        elif y == 0 and height < 0:
            say("jump-in", "empty jump")
            self.jump = None

    def recover(self, move, last, x, my_x, say):
        if hurt(move) and move not in LYING:
            self.launched = True
        if move == RECOVERING and hurt(last):
            self.recovery = [x, 0, 1 if my_x > x else -1]
            self.launched = False
        elif self.recovery:
            begin, count, toward = self.recovery
            count += 1
            self.recovery[1] = count
            if count == 2 or move != RECOVERING:
                speed = (x - begin) * toward / count
                say("recovery", "forward" if speed > DRIFT else "back" if speed < -DRIFT else "straight up")
                self.recovery = None
        elif move in UP and last not in UP and self.launched:
            say("recovery", "none")
            self.launched = False
        elif not hurt(move):
            self.launched = False

    def defend(self, mine, move, last, shielded, say):
        sort = "lows" if mine in LOWS else "jump attacks" if mine in AIR_ATTACKS else "other attacks" if attacking(mine) else None
        if sort is None:
            return
        if shielded:
            say(f"against my {sort}", "shield")
        elif move in BLOCKING and last not in BLOCKING:
            say(f"against my {sort}", BLOCKING[move])
        elif hurt(move) and not hurt(last):
            say(f"against my {sort}", "hit")
