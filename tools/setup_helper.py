"""The laptop's side of the one-click setup (run by "Melty Bot Helper Setup.cmd", which Melty Bot makes) (2026-12-19).

    py -3.13 tools/setup_helper.py --trainer 192.168.0.93 --key <key>

Finds MELTY BLOOD TYPE LUMINA in the Steam libraries, makes the bot's own copy next to it (hard links: no extra
space; the Steam install is not changed), sets it windowed like the desktop's copy, remembers the trainer, and puts
a "Melty Bot Helper" shortcut on the desktop.
"""
import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import winreg

ROOT = pathlib.Path(__file__).resolve().parents[1]
GAME_FOLDER = pathlib.Path("steamapps") / "common" / "MELTY BLOOD TYPE LUMINA"
SETTINGS = {"Windowed": "2", "DebKeepAspect": "1"}      # as the desktop's bot copy


def libraries():
    places = []
    for hive, key in ((winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam"), (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam")):
        try:
            with winreg.OpenKey(hive, key) as opened:
                for name in ("SteamPath", "InstallPath"):
                    try:
                        places.append(pathlib.Path(winreg.QueryValueEx(opened, name)[0]))
                    except OSError:
                        pass
        except OSError:
            pass
    out = []
    for steam in places:
        out.append(steam)
        listing = steam / "steamapps" / "libraryfolders.vdf"
        if listing.exists():
            out += [pathlib.Path(path.replace("\\\\", "\\")) for path in re.findall(r'"path"\s+"([^"]+)"', listing.read_text(errors="ignore"))]
    return list(dict.fromkeys(out))


def find_game():
    for library in libraries():
        if (library / GAME_FOLDER / "MBTL.exe").exists():
            return library / GAME_FOLDER
    return None


def windowed(game):
    for ini in (game / "winsave").rglob("_App.ini"):
        text = ini.read_text()
        for name, value in SETTINGS.items():
            text = re.sub(rf"^{name}=.*$", f"{name}= {value}", text, flags=re.M)
        ini.write_text(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trainer", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--winsave", help="zip of the training PC's bot copy settings and saves (the setup file has it)")
    args = parser.parse_args()
    steam = find_game()
    if steam is None:
        raise SystemExit("MELTY BLOOD TYPE LUMINA is not installed in Steam here. Install it (no need to start it), then run the setup again.")
    game = pathlib.Path(steam.drive + "\\") / "MeltyBlood-Bot"          # the same drive: hard links need it
    if args.winsave and not (game / "winsave").exists():
        import zipfile
        zipfile.ZipFile(args.winsave).extractall(game)  # windowed, difficulty 5, all unlocked: no need to start the game here
    if not (game / "winsave").exists() and not (steam / "winsave").exists():
        raise SystemExit("No game settings: start MELTY BLOOD TYPE LUMINA once from Steam in Offline Mode, close it, run the setup again.")
    os.environ["MB_STEAM"], os.environ["MB_GAME"] = str(steam), str(game)
    for name in ("MB_STEAM", "MB_GAME"):
        subprocess.run(["setx", name, os.environ[name]], capture_output=True)
    subprocess.run([sys.executable, str(ROOT / "tools" / "make_copy.py")], check=True)
    windowed(game)
    print(f"The bot's copy of the game: {game}")
    saved = ROOT / "runs" / "helper.json"
    saved.parent.mkdir(exist_ok=True)
    old = json.loads(saved.read_text()) if saved.exists() else {}
    saved.write_text(json.dumps({**old, "trainer": args.trainer, "key": args.key}, indent=1))
    desktop = pathlib.Path(os.environ["USERPROFILE"]) / "Desktop"
    shortcut = (desktop if desktop.exists() else ROOT) / "Melty Bot Helper.cmd"
    shortcut.write_text(f'@echo off\r\ntitle Melty Bot Helper\r\nset "MB_STEAM={steam}"\r\nset "MB_GAME={game}"\r\n'
                        f'cd /d "{ROOT}"\r\ngit pull --ff-only\r\npy -3.13 tools\\helper.py\r\npause\r\n')
    print(f"Made {shortcut}: double-click it to help the training on {args.trainer}.")


if __name__ == "__main__":
    main()
