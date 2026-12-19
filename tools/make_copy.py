"""Makes the bot's own copy of the game. The big data files are hard links, so they take no extra space.

    py -3.13 tools/make_copy.py

Nothing in the Steam install is changed. Run it again after a game update: it replaces the program
and the links, and leaves the bot copy's own saves alone.
"""
import os
import pathlib
import shutil

STEAM = pathlib.Path(os.environ.get("MB_STEAM", r"E:\SteamLibrary\steamapps\common\MELTY BLOOD TYPE LUMINA"))
BOT = pathlib.Path(os.environ.get("MB_GAME", r"E:\MeltyBlood-Bot"))
OWN = {"MBTL.exe", "steam_api.dll", "___English"}       # real copies
SKIP = {"Viewer", "Replay", "ScreenShot", "winsave"}


def main():
    BOT.mkdir(exist_ok=True)
    for source in STEAM.rglob("*"):
        path = source.relative_to(STEAM)
        if path.parts[0] in SKIP:
            continue
        target = BOT / path
        if source.is_dir():
            target.mkdir(exist_ok=True)
            continue
        target.unlink(missing_ok=True)
        if path.name in OWN:
            shutil.copy2(source, target)
        else:
            os.link(source, target)
    for name in ("Replay", "ScreenShot"):
        (BOT / name).mkdir(exist_ok=True)
    if not (BOT / "winsave").exists():
        shutil.copytree(STEAM / "winsave", BOT / "winsave")
    (BOT / "steam_appid.txt").write_text("1372280")
    print("ready in", BOT)


if __name__ == "__main__":
    main()
