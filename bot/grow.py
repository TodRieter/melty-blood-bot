"""Turn a network from the three-character run into one that knows the whole roster.

    py -3.13 -m bot.grow runs/first runs/first-grown

The first run knew characters by slot (Arcueid, Neco-Arc, Aoko). Now they are known by the game's own number,
with room for fight.ROSTER of them. What it learned is moved to the new places; new characters start blank.
Then train with: py -3.13 -m bot.train runs/<new> --start runs/first-grown
"""
import pathlib
import sys

import torch

from . import fight

OLD_CHARACTERS = 3
OLD_PATTERNS = fight.PATTERNS


def columns(fields):
    """Where each old feature goes in the new layout."""
    old_player = fields + OLD_CHARACTERS
    old_obs = 2 * old_player + (fight.OBS - 2 * fight.PLAYER_FEATURES)
    target = []
    for index in range(old_obs):
        if index < 2 * old_player:
            side, at = divmod(index, old_player)
            new = at if at < fields else fields + fight.OLD_ORDER[at - fields]
            target.append(side * fight.PLAYER_FEATURES + new)
        else:
            target.append(index - 2 * old_player + 2 * fight.PLAYER_FEATURES)
    return old_obs, torch.tensor(target)


def grow(state):
    fields = len(fight.FIELDS)
    old_obs, target = columns(fields)
    if len(state["mean"]) != old_obs:
        raise SystemExit(f"expected {old_obs} features, found {len(state['mean'])}")
    out = dict(state)
    mean, std = torch.zeros(fight.OBS), torch.full((fight.OBS,), 0.3)
    mean[target], std[target] = state["mean"], state["std"]
    out["mean"], out["std"] = mean, std
    weight = state["body.0.weight"]
    grown = torch.zeros(len(weight), fight.OBS + weight.shape[1] - old_obs)
    grown[:, target] = weight[:, :old_obs]
    grown[:, fight.OBS:] = weight[:, old_obs:]
    out["body.0.weight"] = grown
    frames = state["frames.weight"]
    table = torch.randn(2 * fight.FRAMES, frames.shape[1]) * 0.1
    for slot, number in enumerate(fight.OLD_ORDER):
        table[number * fight.PATTERNS:(number + 1) * fight.PATTERNS] = frames[slot * OLD_PATTERNS:(slot + 1) * OLD_PATTERNS]
    out["frames.weight"] = table
    return out


def main():
    source, target = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    saved = torch.load(source / "latest.pt", weights_only=False)
    target.mkdir(parents=True, exist_ok=True)
    torch.save({"policy": grow(saved["policy"]), "pool": [grow(state) for state in saved["pool"]],
                "obs": fight.OBS, "grown_from": str(source)}, target / "latest.pt")
    print(f"{len(saved['pool'])} older versions grown too; saved {target / 'latest.pt'}")


if __name__ == "__main__":
    main()
