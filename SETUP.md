# Setting up another machine

The bot trains on copies of Melty Blood: Type Lumina that run on the same PC (offline only), with a hook DLL in each.

## 1. The game and its bot copy
- Install MBTL from Steam. Never point the bot at the Steam install itself: it works on a copy.
- If the game or the copy is not on drive E:, set these once (PowerShell, then open a new window):
  ```powershell
  setx MB_STEAM "D:\SteamLibrary\steamapps\common\MELTY BLOOD TYPE LUMINA"
  setx MB_GAME "D:\MeltyBlood-Bot"
  ```
  Defaults: `E:\SteamLibrary\...\MELTY BLOOD TYPE LUMINA` and `E:\MeltyBlood-Bot`.
- Make the bot copy: `py -3.13 tools/make_copy.py` (windowed, its own saves).

## 2. Python
- Python 3.13 from python.org, then `py -3.13 -m pip install -r requirements.txt torch`.

## 3. The graphics card (training learns there; it works without one, slower)
Make a second Python for training in `.venv-gpu` (the app looks for it there):
```powershell
py -3.13 -m venv .venv-gpu
.venv-gpu\Scripts\pip install numpy pillow
```
- **NVIDIA** (e.g. a laptop): install PyTorch's CUDA build. Pick Windows / Pip / CUDA on https://pytorch.org/get-started/locally/
  and run the command it gives with `.venv-gpu\Scripts\pip`. Check: `.venv-gpu\Scripts\python -c "import torch; print(torch.cuda.is_available())"` prints True.
- **AMD** (the desktop): AMD's PyTorch for ROCm on Windows, as installed on 2026-12-17.
Nothing else changes: training uses `--device cuda`, which means the card for both builds.

## 4. Bots
Saved bots are not in git (20 GB). Slim copies of the best ones are in `shared/`:
```powershell
py -3.13 tools/share_bots.py import
```
copies them into `runs/`. `habits2` and `you` must be there: training uses them as practice opponents.
To bring a bot back to another machine: `py -3.13 tools/share_bots.py export <folder>`, commit `shared/`, pull there, import.
A bot trained on two machines becomes two bots: train different characters on each and pick the better one.

## 5. Train
Open **Melty Bot.bat**, Train page: pick matchups, start from a bot, Add to the queue. Opening the game copies takes the
screen for about 2 minutes each; copies are muted. See HANDOFF.md for how everything works.
