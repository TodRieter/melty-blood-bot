"""The policy network, and a copy of it in numpy for fast single steps."""
import copy

import numpy as np
import torch
from torch import nn

from . import fight, moves, reads

EMBED = 16
WIDTHS = (512, 256)
CLIP = 5.0
# Reading the move list. Every entry goes through the same small layer. The newest few of each player are passed on in
# order; over the whole list, the current moment asks a few questions and gets back what the matching entries say.
ENTRY, NEAR, QUESTIONS = 32, 8, 4
LIST = (2 * NEAR + QUESTIONS) * ENTRY
# A memory of its own: numbers the network rewrites at every decision and keeps for the whole match. What goes in them it learns.
MEMORY, LONGEST = 128, 1200     # how many; decisions (80 s) the slowest of them hold on at first


class Policy(nn.Module):
    """Features, move list and move numbers in (see Fight.observe). Direction, button and value out."""

    def __init__(self, inputs=fight.OBS, widths=WIDTHS, reads_list=True, buttons=len(fight.BUTTONS), memory=0, danger=False):
        super().__init__()
        self.reads_list = reads_list
        self.frames = nn.Embedding(2 * fight.FRAMES, EMBED)
        nn.init.normal_(self.frames.weight, std=0.1)
        now = inputs + 2 * EMBED
        if reads_list:
            self.entry = nn.Linear(EMBED + moves.FEATURES, ENTRY)
            self.ask = nn.Linear(now, QUESTIONS * ENTRY)
        sizes = [now + (LIST if reads_list else 0), *widths]
        self.body = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))
        self.direction = nn.Linear(sizes[-1], fight.DIRECTIONS)
        self.button = nn.Linear(sizes[-1], buttons)         # older networks know fewer
        self.value = nn.Linear(sizes[-1], 1)
        for layer in self.body:
            nn.init.orthogonal_(layer.weight, 2 ** 0.5)
            nn.init.zeros_(layer.bias)
        for layer, gain in ((self.direction, 0.01), (self.button, 0.01), (self.value, 1.0)):
            nn.init.orthogonal_(layer.weight, gain)
            nn.init.zeros_(layer.bias)
        self.remembers = memory
        if memory:
            self.memory = nn.GRU(sizes[-1], memory)
            self.recall = nn.Linear(memory, sizes[-1], bias=False)
            self.guess = nn.Linear(sizes[-1], len(reads.NEXT))      # what the opponent begins next
            nn.init.zeros_(self.recall.weight)          # at first it changes nothing: a trained network plays on as it did
            with torch.no_grad():                       # some of it fades within a moment, some lasts most of a match
                hold = torch.log(torch.exp(torch.rand(memory) * np.log(LONGEST - 1)) + 1e-3)
                self.memory.bias_ih_l0.zero_()
                self.memory.bias_hh_l0.zero_()
                self.memory.bias_ih_l0[memory:2 * memory] = hold
        if memory and danger:
            self.danger = nn.Linear(sizes[-1], 1)       # train --danger: is an attack about to reach it (reads.danger)
            nn.init.zeros_(self.danger.weight)
            nn.init.zeros_(self.danger.bias)
        self.register_buffer("mean", torch.zeros(inputs))
        self.register_buffer("std", torch.ones(inputs))

    @classmethod
    def like(cls, state):
        """An untrained network of the same size as these weights."""
        layers = sum(name.startswith("body.") and name.endswith(".weight") for name in state)
        return cls(len(state["mean"]), [len(state[f"body.{i}.weight"]) for i in range(layers)], "entry.weight" in state,
                   len(state["button.bias"]), state["recall.weight"].shape[1] if "recall.weight" in state else 0,
                   "danger.weight" in state)

    def forward(self, obs, frames):
        """Single moments. A network with a memory has an empty one here: see sequence."""
        x = self.features(obs, frames)
        if self.remembers:
            x = self.remember(x[None], x.new_zeros(len(x), self.remembers))[0]
        return self.heads(x)

    def sequence(self, obs, frames, place, shape, before):
        """Moments that belong together: row i is at place[i] of shape (decisions, stretches) counted row by row, and before is
        the memory at the beginning of every stretch. Returns direction, button, value and the guess for every row."""
        x = self.features(obs, frames)
        whole = x.new_zeros(shape[0] * shape[1], x.shape[1]).index_copy(0, place, x).view(*shape, -1)
        x = self.remember(whole, before).flatten(0, 1)[place]
        self.seen = x                   # for the danger head (train.update_memory)
        return *self.heads(x), self.guess(x)

    def remember(self, x, before):
        out, _ = self.memory(nn.functional.layer_norm(x, x.shape[-1:]), before[None])
        return x + self.recall(out)

    def heads(self, x):
        return self.direction(x), self.button(x), self.value(x).squeeze(1)

    def features(self, obs, frames):
        known = len(self.mean)
        x = ((obs[:, :known] - self.mean) / self.std).clamp(-CLIP, CLIP)
        x = torch.cat([x, self.frames(frames[:, :2]).flatten(1)], 1)
        if self.reads_list:
            x = self.read(x, obs[:, known:], frames[:, 2:])
        for layer in self.body:
            x = torch.relu(layer(x))
        return x

    def read(self, x, rows, numbers):
        """x with what the move list says added at the end."""
        rows = rows.view(len(x), 2 * moves.LENGTH, moves.FEATURES)
        there = rows[:, :, 0]
        entries = torch.relu(self.entry(torch.cat([self.frames(numbers), rows], 2))) * there[:, :, None]
        match = self.ask(x).view(len(x), QUESTIONS, ENTRY) @ entries.transpose(1, 2) / ENTRY ** 0.5
        match = match.masked_fill(there[:, None] == 0, -1e9)
        # One more place to look, with nothing in it, for when no entry matters.
        share = torch.softmax(torch.cat([match, match.new_zeros(len(x), QUESTIONS, 1)], 2), 2)[:, :, :-1]
        near = [entries[:, at:at + NEAR].flatten(1) for at in (0, moves.LENGTH)]
        return torch.cat([x, *near, (share @ entries).flatten(1)], 1)


def times(x, weight):
    """x @ weight. One row at a time is about five times quicker for very small batches."""
    if len(x) > 4:
        return x @ weight
    return np.stack([row @ weight for row in x])


def widen(state, inputs):
    """The same network with more features at the end, which it ignores until it learns to use them."""
    old = len(state["mean"])
    extra = inputs - old
    state = dict(state)
    if extra:
        state["mean"] = torch.cat([state["mean"], torch.zeros(extra)])
        state["std"] = torch.cat([state["std"], torch.full((extra,), 0.3)])
        weight = state["body.0.weight"]
        state["body.0.weight"] = torch.cat([weight[:, :old], torch.zeros(len(weight), extra), weight[:, old:]], 1)
    return state


def more_buttons(state, logit=-5.0):
    """The same network with the button choices it does not know yet. They start out rare."""
    state, new = dict(state), len(fight.BUTTONS) - len(state["button.bias"])
    if new:
        state["button.weight"] = torch.cat([state["button.weight"], torch.zeros(new, state["button.weight"].shape[1])])
        state["button.bias"] = torch.cat([state["button.bias"], torch.full((new,), logit)])
    return state


def with_danger(state):
    """A network with a memory, with the head that foresees an attack reaching it. It plays the same: nothing else reads it."""
    state = dict(state)
    if "recall.weight" in state and "danger.weight" not in state:
        state["danger.weight"] = torch.zeros(1, state["direction.weight"].shape[1])
        state["danger.bias"] = torch.zeros(1)
    return state


def with_memory(state, size=MEMORY):
    """The same network with a memory of its own. Plays exactly the same until it learns to use it."""
    state = dict(state)
    if "recall.weight" not in state:
        old = Policy.like(state)
        new = Policy(len(state["mean"]), [layer.out_features for layer in old.body], old.reads_list, len(state["button.bias"]), size)
        state.update({name: value for name, value in new.state_dict().items() if name.startswith(("memory.", "recall.", "guess."))})
    return state


def with_list(state):
    """A network from before the move list, able to read it. Plays the same until it learns to use it."""
    state = dict(state)
    if "entry.weight" not in state:
        new, weight = Policy(len(state["mean"])).state_dict(), state["body.0.weight"]
        state.update({name: new[name] for name in ("entry.weight", "entry.bias", "ask.weight", "ask.bias")})
        state["body.0.weight"] = torch.cat([weight, torch.zeros(len(weight), LIST)], 1)
    return state


def without_list(state):
    """A network with its move list taken out: it plays as if the list were always empty."""
    state = dict(state)
    if "entry.weight" in state:
        for name in ("entry.weight", "entry.bias", "ask.weight", "ask.bias"):
            del state[name]
        state["body.0.weight"] = state["body.0.weight"][:, :-LIST].clone()
    return state


def bigger(state, widths):
    """The same network with wider layers. The new units start at random and count for nothing until trained."""
    if "recall.weight" in state:
        raise ValueError("a network with a memory cannot be made bigger")
    old = Policy.like(state)
    new = Policy(len(state["mean"]), widths, "entry.weight" in state, len(state["button.bias"])).state_dict()
    before = [layer.out_features for layer in old.body]
    out = {name: value.clone() for name, value in state.items()}
    for i, (was, size) in enumerate(zip(before, widths)):
        seen = before[i - 1] if i else state["body.0.weight"].shape[1]
        weight, bias = new[f"body.{i}.weight"].clone(), new[f"body.{i}.bias"].clone()
        weight[:was, :seen], weight[:was, seen:] = state[f"body.{i}.weight"], 0
        bias[:was] = state[f"body.{i}.bias"]
        out[f"body.{i}.weight"], out[f"body.{i}.bias"] = weight, bias
    for head in ("direction", "button", "value"):
        weight = state[f"{head}.weight"]
        out[f"{head}.weight"] = torch.cat([weight, torch.zeros(len(weight), widths[-1] - before[-1])], 1)
    return out


class Fast:
    """The same network in numpy. For batches of one or two it is far quicker than torch."""

    def __init__(self, state):
        w = {name: np.array(value.detach().numpy() if torch.is_tensor(value) else value, np.float32) for name, value in state.items()}
        self.mean, self.std, self.frames = w["mean"], w["std"], w["frames.weight"]
        self.body = [(w[f"body.{i}.weight"].T, w[f"body.{i}.bias"]) for i in range(sum(n.startswith("body.") and n.endswith(".bias") for n in w))]
        self.direction = (w["direction.weight"].T, w["direction.bias"])
        self.button = (w["button.weight"].T, w["button.bias"])
        self.value = (w["value.weight"].T, w["value.bias"])
        self.reads_list = "entry.weight" in w
        if self.reads_list:
            self.entry, self.ask = ((w[f"{name}.weight"].T, w[f"{name}.bias"]) for name in ("entry", "ask"))
        self.remembers = w["recall.weight"].shape[1] if "recall.weight" in w else 0
        self.mind, self.before = {}, None       # {player: its memory}; what it was before the last decision, a row each
        if self.remembers:
            self.cell = [w[f"memory.{name}_l0"].T for name in ("weight_ih", "bias_ih", "weight_hh", "bias_hh")]
            self.recall, self.guess = w["recall.weight"].T, (w["guess.weight"].T, w["guess.bias"])

    def fresh(self):
        """The same network with an empty memory of its own: for another player, or another match at the same time."""
        new = copy.copy(self)
        new.mind, new.before = {}, None
        return new

    def forget(self):
        """Before every match. Between the rounds of one it keeps what it remembers."""
        self.mind.clear()

    def step(self, x, before):
        """The memory after these moments, as in torch.nn.GRU."""
        n = self.remembers
        x = (x - x.mean(1, keepdims=True)) / np.sqrt(x.var(1, keepdims=True) + 1e-5)
        into, kept = times(x, self.cell[0]) + self.cell[1], times(before, self.cell[2]) + self.cell[3]
        reset, hold = (1 / (1 + np.exp(-(into[:, at:at + n] + kept[:, at:at + n]))) for at in (0, n))
        return (1 - hold) * np.tanh(into[:, 2 * n:] + reset * kept[:, 2 * n:]) + hold * before

    def __call__(self, obs, frames):
        # Older networks know nothing of the move list at the end.
        known = len(self.mean)
        x = np.clip((obs[:, :known] - self.mean) / self.std, -CLIP, CLIP)
        x = np.concatenate([x, self.frames[frames[:, :2]].reshape(len(obs), -1)], 1)
        if self.reads_list:
            asked = (times(x, self.ask[0]) + self.ask[1]).reshape(len(x), QUESTIONS, ENTRY)
            x = np.concatenate([x, np.stack([self.read(*row) for row in zip(obs[:, known:], frames[:, 2:], asked)])], 1)
        for weight, bias in self.body:
            x = np.maximum(times(x, weight) + bias, 0)
        if self.remembers:
            # Whose memory: every row says which player it is. Only act() lets the memory move on.
            self.who = [int(row[fight.OBS - 1]) for row in obs]
            none = np.zeros(self.remembers, np.float32)
            self.before = np.stack([self.mind.get(side, none) for side in self.who])
            self.after = self.step(x, self.before)
            x = x + times(self.after, self.recall)
            guess = times(x, self.guess[0]) + self.guess[1]
            guess = np.exp(guess - guess.max(1, keepdims=True))
            self.foreseen = guess / guess.sum(1, keepdims=True)      # its odds over reads.NEXT, a row each
        out = [times(x, weight) + bias for weight, bias in (self.direction, self.button, self.value)]
        return out[0], out[1], out[2][:, 0]

    def read(self, rows, numbers, asked):
        """What one player's move list says, as in Policy.forward. Only looks at the entries that are there."""
        rows = rows.reshape(-1, moves.FEATURES)
        at = np.flatnonzero(rows[:, 0])
        near, found = np.zeros((2 * NEAR, ENTRY), np.float32), np.zeros((QUESTIONS, ENTRY), np.float32)
        if len(at):
            x = np.concatenate([self.frames[numbers[at]], rows[at]], 1)
            entries = np.maximum(x @ self.entry[0] + self.entry[1], 0)
            place = np.where(at < moves.LENGTH, at, at - moves.LENGTH + NEAR)
            new = at % moves.LENGTH < NEAR
            near[place[new]] = entries[new]
            match = asked @ entries.T / ENTRY ** 0.5
            top = np.maximum(match.max(1, keepdims=True), 0)
            share = np.exp(match - top)
            found = share / (share.sum(1, keepdims=True) + np.exp(-top)) @ entries
        return np.concatenate([near.ravel(), found.ravel()])

    def act(self, obs, frames, rng, lean=None):
        """Sampled (directions, buttons, log probabilities, values). lean is added to the logits."""
        direction, button, value = self(obs, frames)
        if self.remembers:
            self.mind.update(zip(self.who, self.after))
        if lean is not None:
            direction, button = direction + lean[0], button + lean[1][:button.shape[1]]
        rows = np.arange(len(obs))
        picks, total = [], np.zeros(len(obs), np.float32)
        for logits in (direction, button):
            logp = logits - logits.max(1, keepdims=True)
            logp = logp - np.log(np.exp(logp).sum(1, keepdims=True))
            pick = (logp + rng.gumbel(size=logp.shape)).argmax(1)
            total += logp[rows, pick]
            picks.append(pick)
        return picks[0], picks[1], total, value


def load(file, **options):
    """torch.load for our own saves, without the memory it keeps (2026-12-21): the full unpickler (weights_only=False) kept
    about the file's size each time in this torch (2.7, Windows), so the progress view and the bot you play, which load every
    new save, grew by gigabytes. The safe one keeps nothing; numpy arrays (in the saves' scale and pool) are allowed in it.
    Anything else it refuses is loaded the old way."""
    import numpy as np
    import pickle
    allowed = [np._core.multiarray._reconstruct, np.ndarray, np.dtype, np._core.multiarray.scalar,
               *[kind for kind in vars(np.dtypes).values() if isinstance(kind, type)]]
    with torch.serialization.safe_globals(allowed):
        try:
            return torch.load(file, weights_only=True, **options)
        except pickle.UnpicklingError:
            if hasattr(file, "seek"):
                file.seek(0)
            return torch.load(file, weights_only=False, **options)
