"""Does the graphics card give the same outputs as the cpu for the memory network over stretches?"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import numpy as np, torch
from bot.model import Policy, Fast
from bot import train
state = torch.load("runs/reads-fast/latest.pt", weights_only=False)["policy"]
size = len(state["mean"]); rng = np.random.default_rng(0)
T, B = 128, 16
obs = torch.tensor(rng.normal(size=(T * B, size)).astype(np.float32)); frames = torch.tensor(rng.integers(0, 1000, (T * B, 2)))
place = torch.arange(T * B); before = torch.zeros(B, 128)
outs = {}
for device in ("cpu", "cuda"):
    p = Policy.like(state); p.load_state_dict(state); p.to(device)
    with torch.no_grad():
        d, b, v, g = p.sequence(obs.to(device), frames.to(device), place.to(device), (T, B), before.to(device))
    outs[device] = [x.cpu() for x in (d, b, v, g)]
for name, a, c in zip(("direction", "button", "value", "guess"), outs["cpu"], outs["cuda"]):
    print(f"{name}: largest difference {float((a - c).abs().max()):.2e}")
lp = lambda x: torch.log_softmax(x, 1)
print("button log-odds largest difference", float((lp(outs['cpu'][1]) - lp(outs['cuda'][1])).abs().max()))
print("allow_tf32", torch.backends.cuda.matmul.allow_tf32, "cudnn tf32", torch.backends.cudnn.allow_tf32)
