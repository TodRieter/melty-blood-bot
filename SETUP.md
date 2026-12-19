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

## 5. Two PCs, one bot (the whole roster)
The PC that trains (the desktop) learns; the other PC (the laptop) only plays fights for it, so one bot learns from both.
1. Desktop: Melty Bot, Train page, **Other PCs: Let other PCs help**. It shows the command for the laptop, with this PC's
   address and key (the key is in `runs\helper-key.txt`). Start a training: the next one that starts lets helpers in.
   Windows may ask once whether Python may use the network: allow it on **private** networks.
2. **One click:** on the same card, **Make the laptop's setup file**. Copy `Melty Bot Helper Setup.cmd` to the laptop
   (USB stick; it holds the key, so don't post it) and double-click it there. It installs Git, GitHub CLI and Python 3.13
   if missing (winget asks its own questions), has you sign in to GitHub in the browser, gets this code into
   Documents\Melty Blood Bot, installs numpy/pillow/torch, makes the bot's copy of the game next to the Steam install
   (MBTL must be installed; it does not need starting: the file carries the desktop's bot settings and saves), and puts
   **Melty Bot Helper** on the desktop: double-click that to help (it pulls the latest code first).
   **The laptop's Steam must be in Offline Mode** (Steam menu > Go Offline...) while it helps: the copies sign in to the
   same account, and online Steam can disconnect the desktop's copies. The helper refuses to start while Steam is online. Or by hand, step 3:
3. Laptop, in its clone of this folder, with its own bot copy of the game (steps 1-2; no graphics card needed for this):
   ```powershell
   py -3.13 tools/helper.py --trainer 192.168.0.93 --key <the key> --copies 4 --hours 2
   ```
   Every 2 hours it asks the desktop for the pairings with the fewest decisions trained (all 45 pairings of the
   9 characters, mirrors too) that nobody plays yet, opens them muted (this takes the laptop's screen ~2 minutes a copy),
   plays them for the desktop, then switches. The address and key are remembered; next time `py -3.13 tools/helper.py`.
   Stop: Ctrl+C, or create `runs\helper-stop`. The training goes on without it.
4. Both PCs need the same code: `git pull` on both. A helper with other code is refused and says so.
5. The desktop can rotate too: run the same command on it with `--trainer 127.0.0.1` (it takes this screen every
   rotation; `--idle 180` waits until you have been away for 3 minutes).
Decisions trained per pairing: `runs\<training>\schedule.json`. A round of learning has the same size as without helpers:
they make rounds come sooner, they do not change how the bot learns.

## 6. Train
Open **Melty Bot.bat**, Train page: pick matchups, start from a bot, Add to the queue. Opening the game copies takes the
screen for about 2 minutes each; copies are muted. See HANDOFF.md for how everything works.
