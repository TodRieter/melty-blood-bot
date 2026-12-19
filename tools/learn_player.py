"""Makes a network that plays like the person in matches/*.npz, to train against. Uses no game.

    py -3.13 tools/learn_player.py START.pt OUT.pt [--character 15]

Every choice they made (4 frames) is put in the words of bot/fight.py: direction, button, motion or block. The file has the
controller's own buttons, so for each stretch of time CONTROLS says what they were set to. START (a trained network with
fight.OBS features) is then taught to make the same choices; whole rounds are kept back to see when to stop.
"""
import argparse
import glob
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bot import fight, reads

A, B, C, D = fight.A, fight.B, fight.C, fight.D
# (from this file name on, {bit of the controller: buttons}), worked out from the moves that followed
CONTROLS = [("20260101", {0: A | B | C, 1: C, 2: A, 3: B, 4: A | B, 6: D, 11: B | C}),
            ("20261217-1247", {0: A, 2: B, 3: C, 4: A | B, 6: D, 11: B | C}),
            ("20261217-1253", {0: A, 1: B, 3: C, 4: A | B, 6: D, 11: B | C})]
AT = {name: at for at, name in enumerate(fight.NAMES_OF_BUTTONS)}
LETTERS = {A: "A", B: "B", C: "C"}
PRESSED = {A: "A", B: "B", C: "C", D: "shield", A | B: "A+B", B | C: "B+C", A | D: "A+shield", C | D: "C+shield",
           A | B | C: "heat", A | B | C | D: "last arc"}
HELD = {A: "hold A", B: "hold B", C: "hold C", D: "hold D"}
BACK = 16                       # frames a motion may take


def has(ways, wanted):
    """Do these directions contain the wanted ones in this order?"""
    ways = iter(ways)
    return all(any(way in step for way in ways) for step in wanted)


def motion(ways):
    """The motion in the last directions (facing right), or None."""
    if has(ways[-12:], [(6,), (2,), (3, 6)]) and ways[-1] in (3, 6, 2) and 3 in ways:
        return "623"
    if has(ways, [(2,), (3,), (6,)]):
        return "236"
    if has(ways, [(2,), (1,), (4,)]):
        return "214"
    if has(ways, [(2,), (5, 0), (2,)]):
        return "22"
    return None


def choices(pads, frames, record, controls):
    """(direction, button) for every decision, or None where the inputs were not recorded."""
    at = {int(f): (int(d) or 5, combine(int(raw), controls)) for f, d, raw in pads}
    rows, out = record.reshape(len(record), 2, -1), []
    for i, start in enumerate(frames):
        start = int(start) + 1
        right = int(rows[i, 0, fight.X]) <= int(rows[i, 1, fight.X])
        turn = (lambda w: w) if right else (lambda w: {1: 3, 3: 1, 4: 6, 6: 4, 7: 9, 9: 7}.get(w, w))
        now = [at.get(f) for f in range(start, start + fight.REPEAT)]
        if None in now:
            out.append(None)
            continue
        ways = [turn(at[f][0]) for f in range(start - BACK, start + fight.REPEAT) if f in at]
        before = at.get(start - 1, (5, 0))[1]
        new, last = 0, before
        for _, buttons in now:
            new |= buttons & ~last
            last = buttons
        way = turn(now[-1][0])
        direction = fight.FACING_RIGHT.index(way)
        if new:
            # Two buttons never go down on quite the same frame.
            together = new
            for f in range(start + fight.REPEAT, start + fight.REPEAT + 2):
                if f in at and new != D:
                    together |= at[f][1] & ~last & (A | B | C | D)
            if together in LETTERS:
                done = motion(ways)
                if done:
                    out.append((direction, AT[done + LETTERS[together]]))
                    continue
                longer = all(at.get(f, (5, 0))[1] & together for f in range(start + 4, start + 12))
                out.append((direction, AT[HELD[together] if longer else LETTERS[together]]))
                continue
            if together == B | C and motion(ways) == "236":
                out.append((direction, AT["236B+C"]))
                continue
            if together == A | B and way in (1, 2, 3):
                out.append((direction, AT["moon charge"]))
                continue
            name = PRESSED.get(together) or PRESSED.get(new & -new)
            out.append((direction, AT[name]))
            continue
        kept = now[0][1] & now[-1][1]
        if kept in HELD:
            out.append((direction, AT[HELD[kept]]))
            continue
        if has(ways[-10:], [(6,), (5,), (6,)]) and way == 6 and ways[-1 - fight.REPEAT] != 6:
            out.append((direction, AT["dash"]))
            continue
        if has(ways[-10:], [(4,), (5,), (4,)]) and way == 4 and ways[-1 - fight.REPEAT] != 4:
            out.append((direction, AT["back-dash"]))
            continue
        theirs = int(rows[i, 1, fight.PATTERN])
        if way in (1, 4) and int(rows[i, 0, fight.Y]) == 0 and reads.attacking(theirs):
            out.append((direction, AT["block low" if way == 1 else "block high"]))
            continue
        out.append((direction, 0))
    return out


def combine(raw, controls):
    out = 0
    for bit, buttons in controls.items():
        if raw >> bit & 1:
            out |= buttons
    return out


def load(character):
    """[(features, move numbers, directions, buttons)] for every round as this character."""
    out = []
    for file in sorted(glob.glob(str(pathlib.Path(__file__).resolve().parents[1] / "matches" / "*.npz"))):
        name, data = pathlib.Path(file).name, np.load(file)
        about = json.loads(str(data["about"]))
        if about["characters"][0] != character:
            continue
        controls = [c for since, c in CONTROLS if name >= since][-1]
        chosen = choices(data["pads"], data["frame"], data["record"], controls)
        obs, moves = data["seen"][:, 0, :fight.OBS].copy(), data["moves"][:, 0, :2]
        late = about["delay"][0] if isinstance(about["delay"], list) else about["delay"]
        if late:                            # what the bots saw was late for the level. The person saw it as it was
            obs[:-late], moves = obs[late:].copy(), np.concatenate([moves[late:], moves[-late:]])
            chosen = chosen[:-late]
        history = np.zeros((fight.HISTORY, fight.HISTORY_ROW), np.float32)
        rows = []
        for i, choice in enumerate(chosen):
            obs[i, fight.HISTORY_AT:fight.HISTORY_AT + history.size] = history.ravel()
            if choice is None:
                continue
            history[1:] = history[:-1].copy()
            history[0] = 0
            history[0, choice[0]] = 1
            if choice[1] < fight.SEEN_BUTTONS:
                history[0, fight.DIRECTIONS + choice[1]] = 1
            rows.append((i, *choice))
        at = np.array(rows)
        out.append((obs[at[:, 0]], moves[at[:, 0]], at[:, 1], at[:, 2]))
    return out


def main():
    import torch
    from bot.model import Policy, more_buttons
    parser = argparse.ArgumentParser()
    parser.add_argument("start", type=pathlib.Path)
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument("--character", type=int, default=15)
    args = parser.parse_args()
    rounds = load(args.character)
    held = [r for i, r in enumerate(rounds) if i % 7 == 3]
    seen = [r for i, r in enumerate(rounds) if i % 7 != 3]
    join = lambda part: [torch.as_tensor(np.concatenate([r[k] for r in part])) for k in range(4)]
    train, check = join(seen), join(held)
    count = np.bincount(train[3].numpy(), minlength=len(fight.BUTTONS))
    print(len(rounds), "rounds,", len(train[0]), "choices,", len(check[0]), "kept back. Their buttons:",
          {fight.NAMES_OF_BUTTONS[i]: f"{count[i] / count.sum():.1%}" for i in np.argsort(-count)[:22]})
    state = more_buttons(torch.load(args.start, weights_only=False)["policy"])
    assert len(state["mean"]) == fight.OBS, "START must not read the habits"
    torch.manual_seed(0)
    net = Policy.like(state)
    net.load_state_dict(state)
    # Their play is judged without the numbers no person sees exactly; a little noise and dropped features stop learning by heart.
    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.05)
    spread = net.std

    def loss(part, pick=None, noise=0.0):
        obs, moves, d, b = part if pick is None else [x[pick] for x in part]
        if noise:
            obs = obs + noise * spread * torch.randn_like(obs) * (torch.rand_like(obs) < 0.5)
        got = net(obs, moves)
        return torch.nn.functional.cross_entropy(got[0], d), torch.nn.functional.cross_entropy(got[1], b), got

    best, bad, kept = 1e9, 0, None
    for epoch in range(60):
        net.eval()
        with torch.no_grad():
            d, b, got = loss(check)
            right = (got[1].argmax(1) == check[3]).float().mean().item()
            pressed = check[3] != 0
            right_press = (got[1][pressed].argmax(1) == check[3][pressed]).float().mean().item()
        if epoch % 4 == 0:
            print(f"epoch {epoch}: kept back, direction {d:.3f} button {b:.3f}, button right {right:.1%}, when they pressed one {right_press:.1%}", flush=True)
        if d + b < best - 1e-3:
            best, bad, kept = float(d + b), 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 5:
                break
        net.train()
        for pick in torch.randperm(len(train[0])).split(256):
            d, b, _ = loss(train, pick, noise=0.3)
            optimizer.zero_grad()
            (d + b).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"policy": kept, "obs": fight.OBS, "character": args.character, "rounds": len(rounds)}, args.out)
    print("saved", args.out, "loss", round(best, 3))


if __name__ == "__main__":
    main()
