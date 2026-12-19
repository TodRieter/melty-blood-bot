"""Slim copies of bots for GitHub, so another machine can play them and train on from them (2026-12-19).

A full save is ~130 MB (GitHub refuses files over 100 MB): the network is 8.7 MB, the optimizer 17 MB, the pool of
older versions it spars with 104 MB. A slim copy keeps the network, the KEEP newest of the pool and the progress.
Training from one (--start runs/<name>) starts a fresh optimizer, as every --start does.

    py -3.13 tools/share_bots.py export zoner zoner-sma habits2 you     runs/<name> -> shared/<name>
    py -3.13 tools/share_bots.py import                                 shared/* -> runs/* (not over a bot already there)
    py -3.13 tools/share_bots.py import --over                          also over one already there
"""
import pathlib
import shutil
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS, SHARED = ROOT / "runs", ROOT / "shared"
KEEP = 4
SMALL = ("title.txt", "notes.txt", "before.txt")
sys.path.insert(0, str(ROOT))


def export(name):
    source = RUNS / name
    saved = torch.load(source / "latest.pt", weights_only=False, map_location="cpu")
    slim = {key: value for key, value in saved.items() if key != "optimizer"}
    if "pool" in slim:
        slim["pool"] = slim["pool"][-KEEP:]
    target = SHARED / name
    target.mkdir(parents=True, exist_ok=True)
    torch.save(slim, target / "latest.pt")
    for small in SMALL:
        if (source / small).exists():
            shutil.copy(source / small, target / small)
    if not (source / "before.txt").exists():
        from bot.train import lineage           # the checkpoint loop's folder knows its earlier decisions elsewhere
        if lineage(source):
            (target / "before.txt").write_text(str(lineage(source)))
    size = (target / "latest.pt").stat().st_size / 1e6
    print(f"{name}: {size:.0f} MB -> shared/{name}")


def bring(name, over):
    target = RUNS / name
    if (target / "latest.pt").exists() and not over:
        print(f"{name}: runs/{name} is there already (import --over to replace it)")
        return
    target.mkdir(parents=True, exist_ok=True)
    for file in (SHARED / name).iterdir():
        shutil.copy(file, target / file.name)
    print(f"{name}: shared/{name} -> runs/{name}")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("export", "import"):
        raise SystemExit(__doc__)
    if sys.argv[1] == "export":
        for name in sys.argv[2:] or ["zoner", "habits2", "you"]:
            export(name)
    else:
        for folder in sorted(SHARED.iterdir()) if SHARED.exists() else []:
            if (folder / "latest.pt").exists():
                bring(folder.name, "--over" in sys.argv)


if __name__ == "__main__":
    main()
