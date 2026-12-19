"""Give a network from before 2026-12-15 the new button choices: held buttons, motions and dashes.

    py -3.13 -m bot.grow_moves runs/roster runs/roster-moves [logit]

It plays exactly as before: the new choices start with no weight on anything seen and the odds given by logit.
-20 (the default) is never, which is right for opponents and for measuring. A learner needs more, see odds().
"""
import math
import pathlib
import sys

import torch

from . import fight

NEW_ROW = fight.DIRECTIONS + fight.SEEN_BUTTONS         # one remembered action


def old_obs(buttons):
    """Features of a network from then. None of them saw the meter and the moon gauge."""
    return fight.OBS - fight.GAUGES - fight.HISTORY * (fight.SEEN_BUTTONS - buttons)


def columns(buttons=fight.OLD_BUTTONS):
    """Where each feature of a network with this many button choices is in the new layout."""
    start, old_row = fight.HISTORY_AT, fight.DIRECTIONS + buttons
    target = list(range(start - fight.GAUGES))
    for index in range(fight.HISTORY):
        target += range(start + index * NEW_ROW, start + index * NEW_ROW + old_row)
    return torch.tensor(target + list(range(fight.OBS - 4, fight.OBS)))


def grow(state, new_logit):
    buttons = len(state["button.bias"])
    new, old = fight.SEEN_BUTTONS - buttons, old_obs(buttons)
    if not new or len(state["mean"]) != old:
        raise ValueError(f"cannot grow a network with {buttons} button choices and {len(state['mean'])} features")
    out, target = dict(state), columns(buttons)
    out["mean"], out["std"] = torch.zeros(fight.OBS), torch.full((fight.OBS,), 0.3)
    out["mean"][target], out["std"][target] = state["mean"], state["std"]
    weight = state["body.0.weight"]
    grown = torch.zeros(len(weight), weight.shape[1] + fight.OBS - old)
    grown[:, target], grown[:, fight.OBS:] = weight[:, :old], weight[:, old:]
    out["body.0.weight"] = grown
    weight = state["button.weight"]
    out["button.weight"] = torch.cat([weight, torch.zeros(new, weight.shape[1])])
    out["button.bias"] = torch.cat([state["button.bias"], torch.full((new,), float(new_logit))])
    return out


def odds(state, rows, frames, share=0.10, buttons=fight.OLD_BUTTONS):
    """The logit that gives all new choices together this share of presses, on average over these observations."""
    from .model import Fast
    import numpy as np
    logits = Fast(state)(rows, frames)[1][:, :buttons].astype(np.float64)
    total = np.log(np.exp(logits).sum(1))
    low, high = -20.0, 20.0
    for _ in range(50):
        middle = (low + high) / 2
        got = (1 / (1 + np.exp(total - middle - math.log(fight.SEEN_BUTTONS - buttons)))).mean()
        low, high = (middle, high) if got < share else (low, middle)
    return middle


def main():
    source, target = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    logit = float(sys.argv[3]) if len(sys.argv) > 3 else -20
    saved = torch.load(source / "latest.pt", weights_only=False)
    target.mkdir(parents=True, exist_ok=True)
    torch.save({"policy": grow(saved["policy"], logit), "pool": [grow(state, -20) for state in saved["pool"]],
                "obs": fight.OBS, "grown_from": str(source)}, target / "latest.pt")
    print(f"saved {target / 'latest.pt'} with {len(saved['pool'])} older versions")


if __name__ == "__main__":
    main()
