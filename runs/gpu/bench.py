"""The learning step of the new setup (24,576 decisions, a memory network) on the cpu and on the graphics card."""
import copy, sys, time, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
import numpy as np, torch
from bot import train, reads
from bot.model import Policy
saved = torch.load("runs/reads-fast/latest.pt", weights_only=False)
state = saved["policy"]
n, size = 24576, len(state["mean"])
rng = np.random.default_rng(0)
data = {"obs": rng.normal(size=(n, size)).astype(np.float32), "frames": rng.integers(0, 1000, (n, 2)),
        "direction": rng.integers(0, 9, n), "button": rng.integers(0, len(state["button.bias"]), n),
        "logp": np.full(n, -4.0, np.float32), "adv": rng.normal(size=n).astype(np.float32), "ret": rng.normal(size=n).astype(np.float32),
        "value": rng.normal(size=n).astype(np.float32), "mask": rng.random(n) < 0.8, "at": np.concatenate([np.arange(512)] * (n // 512)),
        "memory": np.zeros((n, 128), np.float32), "next": rng.integers(0, len(reads.NEXT), n)}
torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
for device in sys.argv[1].split(","):
    train.DEVICE = torch.device(device)
    torch.manual_seed(0)
    policy = Policy.like(state); policy.load_state_dict(state); policy.to(train.DEVICE)
    opt = torch.optim.Adam(policy.parameters(), lr=train.RATE, eps=1e-5)
    np.random.seed(0)
    train.update(policy, opt, {k: v[:4096] for k, v in data.items()})       # warm up
    if device != "cpu": torch.cuda.synchronize()
    for attempt in range(2):
      start = time.time(); np.random.seed(1)
      stats = train.update(policy, opt, data)
      if device != "cpu": torch.cuda.synchronize()
      print(attempt, f"{device}: {time.time() - start:.1f} s for one update; gain {stats['gain']:.4f} value_loss {stats['value_loss']:.4f} kl {stats['kl']:.4f}", flush=True)
