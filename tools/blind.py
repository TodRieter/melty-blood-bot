"""A copy of a network that can't see its move list, to measure what the list is worth.

    py -3.13 tools/blind.py runs/list/best.pt runs/list/blind.pt

Same weights, but nothing read from the list gets through: the same as an always empty list (checked here).
"""
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bot import fight, moves
from bot.model import LIST, Fast
from bot.train import plain

state = dict(torch.load(sys.argv[1], weights_only=False)["policy"])
blind = {**state, "body.0.weight": state["body.0.weight"].clone()}
blind["body.0.weight"][:, -LIST:] = 0
rng = np.random.default_rng(0)
obs = np.concatenate([rng.normal(size=(64, fight.OBS)), rng.random((64, fight.SEEN - fight.OBS))], 1).astype(np.float32)
empty = obs.copy()
empty[:, fight.OBS:] = 0
frames = rng.integers(0, fight.FRAMES, (64, 2 + 2 * moves.LENGTH))
for a, b in zip(Fast(plain(blind))(obs, frames), Fast(plain(state))(empty, frames)):
    np.testing.assert_allclose(a, b, atol=1e-3)
torch.save(blind, sys.argv[2])
print("written", sys.argv[2])
