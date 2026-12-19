# Melty Blood: Type Lumina bot

Started 2026-12-14. Sister project: `C:\Users\Thomas Wilson\Documents\Skullgirls Bot` (read its HANDOFF.md and README.md for the method and the mistakes already made).

## What the user wants

A bot like the Skullgirls one: the real game's simulation driven much faster than normal, self-play training on this PC, then live fights against the user with fixed difficulty levels, the on-screen level panel, and fights against the game's CPU that the user can watch. It should adapt mid-match (did not work yet in Skullgirls, see there). An automatic difficulty is wanted later.

Chosen over DNF Duel because it looks much easier. `Documents\DNF Duel Bot` stays as it is. **Characters to train first (user, 2026-12-14): Neco-Arc, Arcueid and Aoko.** The whole roster is wanted eventually. The user plays Aoko Aozaki (they wrote "Aioko", to be confirmed) and another girl whose name they did not remember; `docs\character_select.png` is there to pick her from.

## Rules

- Offline only. Never use it in online modes.
- Never touch the Steam install (`E:\SteamLibrary\steamapps\common\MELTY BLOOD TYPE LUMINA`) or the user's saves. Use a separate bot copy.
- No training until the save, rewind and replay test passes exactly, and the user has agreed to start.
- Taking the screen or keyboard: ask first, and wait until the PC has been idle.
- Note any game setting that gets changed and put it back.

## Approaches considered

1. Hook the game's own save, load and frame step (chosen: training is only practical when faster than real time).
2. Screenshots and virtual controllers, like the old DNF Duel bot (real time only, far too slow).
3. Read memory but play in real time (fallback if 1 fails).

## Found so far, from reading MBTL.exe (build of 2026-12-09, 7,281,664 bytes). Nothing has been tested in the running game.

32-bit, preferred base 0x400000, address randomisation on, code not encrypted, no anti-cheat files found, no RestartAppIfNecessary import. Game state lives mostly in static data (.data is 46 MB). Addresses below are at the preferred base.

| What | Address | Details |
|---|---|---|
| Save | 0x589940 | args (flag, buffer, unused), callee cleans 12 bytes, returns the size. Big-endian, written field by field, so it should hold no pointers. Online uses a 0x100000-byte buffer. |
| Load | 0x5893D0 | same arguments |
| Flag | | 0 in training mode, 1 in the online code |
| Frame step, part 1 | 0x4FD3A0 | ecx = small struct. First bytes 55 8B EC 51 53, so a five-byte detour fits |
| Frame step, part 2 | 0x4FD160 | only called when [0xC0BDDC] is not 0 |
| Frame step, part 3 | 0x4FBE70 | ecx = same struct |
| Whole frame with given inputs | 0x58A2F0 | ecx = inputs, 2 on the stack. Online only wrapper, also calls the GGPO session |
| Inputs | 0x1BA7BF4 | four dwords: +0 P1, +4 P2, +8 and +0xC second halves. The online step fills them from big-endian words at +0, +0x10, +8, +0x18 |
| Offline frame loops | 0x4FB412, 0x4FD728, 0x4FD94C | callers of the step parts. Which one Versus uses is not known |
| Training mode save and load | 0x4FD797, 0x4FD7D9 | buffer 0xAFC420, request in [0xCAB9FC]: 1 save, 2 load |
| Offline input writer | 0x5AB7CE | likely writes 0x1BA7BF4 |
| GGPO sync test | 0x4801C0 | starts the built-in rewind self-test, used at 0x58A7B6 when an argument is set |
| GGPO callbacks | 0x58A746 | save 58AA00, load 58AA50, free 58A9D0, advance 58AC10, event 58ACA0 |

Load online also fixes up what looks like effect or sound lists (0xA2EB20). That may be needed after a load.

Tools: `tools\static\` (rtti.py finds classes and functions, dis.bat disassembles, fn.py prints a function from mb.asm, which dis.bat writes). `harness\inject.exe` is the 32-bit DLL loader from Skullgirls.

Backed up: `backups\2026-12-14` holds winsave and the Steam cloud folder.

## Built on 2026-12-14 and run in the game the same day

- `tools\make_copy.py` made `E:\MeltyBlood-Bot`. Its own `winsave\...\_App.ini` has Windowed=1; the Steam install still has 0.
- `harness\melty.cpp` (hook) and `harness\start.cpp` (starter), built with `harness\build.bat`. The starter loads the hook before the game runs any code and closes the game if the hook refuses to load (checked with another program).
- **The game writes to Steam Cloud (`data1.dat`), so the bot copy could overwrite the user's cloud save.** The hook answers cloud writes, achievements, stats and leaderboard uploads without carrying them out. Always start the copy with `tools\melty.py start`, never by double-clicking MBTL.exe.
- `tools\melty.py test <pid>` records 600 frames with random inputs for both players, rewinds, replays twice with the frame flags {1,0,0} and compares every save.

Corrections from reading further:
- Offline the step does **not** use the inputs at 0x1BA7BF4 (only when byte [0x1BA7C7C] is set, so online). Each step calls 0x50EF70 for both players, which reads the pad with 0x50F680 (ecx = player, edx = direction out, stack = buttons out, caller cleans) at 0x50F19A, then puts it in the history at 0xCABEE0 (0x1F8 per player, 9 entries of 0x38, newest last, the direction byte first, one byte per button from +4). The hook replaces the call at 0x50F19A.
- Flags in the struct for the step parts: byte 0 update, byte 1 draw. Offline {1,1,1}; online uses {1,0,0} to re-simulate.
- The loop at 0x4FD94C (function 0x4FD840, called from 0x595980) also handles the training save and load.

## Result of the save, rewind and replay test: exact

Offline Vs CPU (difficulty 3), Arcueid against Aoko, random inputs for player 1, the game's CPU as player 2.

- Two object id counters are missing from the game's own save: 0x364B4C0 and 0xAFC35C. The hook rewinds them too (`COUNTERS` in tools\melty.py). Without that, replays differ only in those ids.
- With them: three fights of 600 frames (seeds 11, 12, 13), each replayed twice. All 601 saves of each pair are byte-for-byte the same. The CPU opponent's decisions replay exactly as well.
- Replay speed without drawing: about 6,000 to 6,600 frames a second in one copy (the game runs at 60). That is the step alone, without saving, observations or a network.
- A live fight against its replay: fighters and objects are the same in every frame. These parts of the save differ:
  - 0x544040 (looks like camera and effects, with handles that are only given out when something is drawn). Replaying with the draw flag on removes it except for the first 14 frames.
  - 0x589240, in 1 to 125 of 601 frames, and at frame 0 its length changes by the load alone. Not identified.
  - 0x588CC0 (44 frames in one of three fights) and 0x589080 (39 frames in one fight). Not identified; both were gone with drawing on in the fight where 0x589080 showed up.
- Do not replay many frames with the draw flag on: the game was gone after 240 of them (no crash in the Windows log, cause not confirmed).
- Versus uses the loop at 0x4FD94C. The save is about 180 to 215 KB.
- The Steam blocks stopped 4 calls per session. Afterwards the Steam saves and the cloud save were compared with the backup: unchanged.

### Second round of tests, 2026-12-14

- New in the hook: PLAY (random inputs, no drawing, from now or from the last run's start), `detail` (1 = a hash of each part per frame, 2 = nothing), `back` (go back to the start afterwards, so the match on screen goes on), and a list of the frames on which a round was set up (4FD160).
- Round changes: runs of 8,000 frames crossed two new rounds; replays were identical, round changes on the same frames. A live minute (3,300 frames) replayed identically too.
- **Match end is not rewound.** A 12,000-frame run went past the end of the match; the game then left the fight for the rematch menu, and confirm did nothing there afterwards. Training must stop or rewind before a match is decided (round-based like Skullgirls).
- Part 0x589240 still differs now and then between a first run and its replays (never between two replays): one or two dwords in records of reused effect or projectile slots (stale leftovers in pool slots, e.g. 0 against 5). It clears by itself and nothing else changes because of it.
- Four copies at once (Arcueid–Aoko, Neco-Arc–Arcueid, Neco-Arc–Aoko, Aoko–Neco-Arc): each replays exactly. Speed without drawing or saving: 1 copy 7,900 frames a second, 2 copies 15,400, 3 copies 20,200, 4 copies 25,500 together (CPU Ryzen 5 5600X). About 850 MB of memory each.
- Tools: `enter_match.py [p1] [cpu]` (arcueid, neco, aoko; works in one go, about 90 seconds), `freeze.py stop|go`, `long_test.py`, `speed.py`. Frozen copies keep their match; the CPU wins the match if a copy is left running unfrozen.
- Steam saves and cloud save compared with the backup after these tests: unchanged.

Not tested: Moon Drive and Arc Drive on purpose, two human players, more than four copies, hours-long runs.

## Training part, built 2026-12-14

**The training environment (hook, `MeltyEnv-<pid>`, version 3; Python `mbenv.py`).** Python sets `hold`; the game thread then
waits inside the frame step and does one command per event: SAVE/LOAD a slot (64 slots in the game's memory, with the
two id counters), RUN up to 4,096 frames with given inputs (no drawing, flags {1,0,0}; stops on its own when a new round
is set up), VIEW. After every command it copies watched memory (the two player records) and every actor in the game's
actor list (0xCAAD04: {entries, ?, count}, 8 bytes an entry, first dword the object) into shared memory. While held the
window does not answer; that is expected.

**What was found on the way:**
- Player records are at **0x10F9340 and 0x10F9340 + 0xC44** (not 0x10F9360). Offsets: 0x1C move (pattern), 0x20 frame in
  it, 0x64 x, 0x68 y (negative is up), 0x8C health, 0x90 red health, 0x1D0/0x1D8 speeds, 0x4EC player number.
  Full health: Arcueid 12000, Aoko 11700, Neco-Arc 10000. Rounds start at x = -40960 and 40960.
- **Byte 6 of a player record is 1 when the game's CPU plays it.** It is in the save, so the hook clears it after every
  load and run for the players in `manual` (both by default; 1 would leave player 2 to the CPU, for CPU fights later).
- **Player 2 in Vs CPU has no controller (0xA8DBD8 = -1), and then the game drops all its buttons** (0x50ED50 → 0x50EE20).
  `mbenv.Env` gives it controller 1. For controllers 0 and 1, raw pad bits 12 to 15 are A, B, C and D (shield) directly;
  `mbenv.pad(direction, buttons)` puts the buttons there. Lower raw bits go through the key settings and are not used.
- At the first held frame the round is not even set up. Walking works about 480–570 frames later, attacks another 180.
  `mbenv.ready()` steps until walking and pressing A both change both players, and slot 0 is saved there.
- Actors besides the two players: effects and shots, about 5 a frame, up to 40. Owner is byte 0x4EC.

**Starting the copies:** `py -3.13 tools/launch.py arcueid-aoko neco-arcueid aoko-neco aoko-aoko` (about 70 s of
screen and keyboard per copy). Each copy is muted by a background thread as soon as it opens its sound (waiting for that
first broke the menu timing), held at the first frame of its match (otherwise the CPU plays the match out while the
others start), and checked muted at the end. Writes `E:\MeltyBlood-Bot\copies.txt` (pids, read by `tools\sound.ps1`)
and `matchups.txt`. Then, for each copy: `mbenv.ready(env)`, `env.save(0)` (done for the running copies on 2026-12-14).

**The bot** (`bot\`, from the Skullgirls bot): `fields.py` picks what the bot sees from census recordings
(`tools\census.py`): 496 values of each player record (numbers, floats, and packed fields byte by byte; timers, addresses
and text left out; 17 position and speed fields mirrored), saved in `bot\fields.json`. `fight.py` adds the character,
distances, the 8 nearest actors, the last 4 actions and both health shares: 1,152 numbers, plus the move of each player
(character × 1024 moves) for an embedding. Actions: 9 directions relative to the opponent × 9 button choices (none, A, B,
C, D, AB, BC, AD, CD), held 3 frames of 4. Reward as in Skullgirls (health swing as shares of full health, ±1 for a KO,
±0.3 when time is up at 900 decisions). `train.py`, `model.py`, `styles.py` as in Skullgirls; notes are not built yet.

**First run:** `py -3.13 -m bot.train runs/first --minutes 120 --games 4`, started 2026-12-14. Speed about 3,000
decisions a second for the four copies together (12,000 frames). Stop early by creating `runs\first\stop`; running the
same command again carries on.

## Next steps

1. Confirm the user's other character (they play Aoko and one more).
2. Look at the first run's evaluations; then levels, panel, live play against a person, CPU fights to watch, notes on
   the opponent (mid-match adapting), automatic difficulty.

## Watching the bot, built 2026-12-14

The hook (env version 4) has a live mode: the game runs and draws normally, and every frame it clears the CPU flag,
copies the view and counts `frames`; players in `manual` take `live_input[4][2]` from frame `live_from` on (the
last of the four repeats). Fields are appended after the actor array, so older offsets are unchanged.
`mbenv.Env.live/snapshot/give` use it. `py -3.13 -m bot.watch runs/first [--pid N] [--version version-01000.pt]`
plays the network against itself at normal speed, from slot 0 (saved via `ready` on a fresh copy), 3 seconds of
the knockout between fights, a score line per fight. Ctrl+C holds the copy at slot 0. Copies started before the
rebuild have the old hook and must be restarted. First watched copy: pid 29208, Aoko vs Neco-Arc, muted.

## Whole roster, play mode, adapting (2026-12-14, evening)

- **Characters by number.** `fight.py` now knows characters by the game's own number, byte +5 of the player
  (Arcueid 0, Aoko 15, Neco-Arc 19), with room for 32 (`ROSTER`). The first run's network was moved into that
  layout by `bot/grow.py` into `runs/first-grown` (checked: same outputs). `runs/first` itself no longer loads
  with the new code. The old fight.py is in `backups/fight-3chars.py`.
- **Grid cells.** `enter_match.py` knows every select-grid cell as `r<row>c<column>` (rows of 8, 8, 6; the last
  row starts at column 1). Arcueid r0c3, Neco-Arc r2c2, Aoko r2c5. Which character a cell is shows up as `(#n)` in
  the training log's matchup names.
- **Overnight:** `tools/overnight.py --hours 9` rotates four muted copies at a time through one of the three
  trained characters against each other cell, 65 minutes of `bot.train runs/roster --start runs/first-grown`
  per batch. Log: `runs/roster/overnight.log`, training output `runs/roster.out`. It closes every bot copy at
  the start of each batch.
- **Watching crashed once:** in `bot.watch` the copy vanished in the second fight, no Windows error. Suspect:
  loading slot 0 while the game draws (the 0x544040 part, see above). Play mode never loads.
- **Play:** `bot/play.py` (desktop shortcut "Melty Blood bot", or `Play the Melty bot.bat`): starts the copy
  with sound if needed; you pick Vs CPU, the bot takes player 2 via live mode (manual = 2). Levels 1-5 only
  delay what it sees (5, 4, 3, 2, 0 decisions).
- **Adapting:** `bot/adapt.py`, on top of the network: per situation (near/middle/far, opponent above or not)
  the average health swing over 8 decisions after each direction and button; better-than-usual choices get up
  to +1.5 logits. `tools/adapt_test.py <pid>` compares with and without on scripted opponents: not run yet.
- **Not tested yet:** play mode against a person.

## Overnight roster run (2026-12-14 21:31 to 06:30)

- `tools/overnight.py` ran 9 batches (4 copies each, all muted and checked), 8,319 updates, 68 million decisions. Ended normally; no copies left open. Network: `runs/roster/latest.pt`.
- Cell to character number (byte +5): r0c0 #16, r0c1 #1, r0c2 #2, r0c4 #11, r0c5 #8, r0c6 #17, r0c7 #10, r1c0 #4, r1c1 #13, r1c2 #6, r1c3 #3, r1c4 #5, r1c5 #9, r1c6 #14, r1c7 #1 (!), r2c1 #21, r2c3 #20, r2c4 #12, r2c6 #22. Known: Arcueid r0c3 #0, Neco r2c2 #19, Aoko r2c5 #15.
  r1c7 came out as #1, the same as r0c1, so the r1c7 path in `tools/enter_match.py` probably lands on the wrong cell; that character got no training. Numbers 7 and 18 never appeared.
- Scripted opponents: 14-16/16 throughout (they were already beaten before the run).
- Against the starting network (runs/first-grown, called "untrained" in the log), half the fights on each side: 49% of wins over the first half of the night, 37% over the last 9 evaluations (53/144). The roster network got worse head-to-head against where it started, even when the start plays a character it never saw. Likely cause: self-play pool drift. Idea: keep the start network in the opponent pool permanently.
- `bot.play` picks the newest of runs/roster and runs/first-grown, so it now uses runs/roster.

## Game setting changed for training (put back when training ends)

2026-12-15: Versus > Vs CPU > Game Difficulty in the bot copy was **3**; `tools\enter_match.py` now sets it to 5 (the highest; it does not wrap round). The Steam install was not touched.

## Training that measures itself, first run (2026-12-15)

- New moves (held buttons, motions, dashes), the hardest CPU as opponent, progress checks and the automatic stop: see `docs\superpowers\plans\2026-12-15-training-that-proves-itself.md` and the ledger `2026-12-15-progress.md`.
- `runs\moves` ended itself at 131 minutes (flat). Fresh test, 400 fights each (`bot.measure`): best.pt (53 min) beat the CPU 58.8%, its start 49.8%; difference in health swing +0.116 +-0.072. Head to head with its start 51.2%: level. The gain is real but small and only against the CPU. The first check made it look bigger because the learner then pressed new moves at random a tenth of the time.
- **Why training slowed down:** a held game queues every sound effect (manager 0xA2EB20, list +0x18 to +0x1C) and never plays them, and each new one searches the whole list: 2 million after two hours, 84% of the time. `Fight.hush()` empties it before every fight. Fights are unchanged (positions, health, moves and frames equal in 5,580 replayed steps). Earlier runs had this too.
- `runs\current.txt` = moves, so the desktop shortcut plays `runs\moves\best.pt`.

## Move list run (2026-12-15 evening)

- `runs\list` (network with a full-round move list, `bot\moves.py`) beat the previous best 61.3% of 400 fights, level against the CPU (59%). With the list blanked (`tools\blind.py`) it plays just as well, so the list itself adds nothing measurable. `runs\current.txt` = list. Not played live yet.
- `bot\reads.py` recognizes the opponent's moments and choices (plan 2, not connected to play mode). `tools\record_fights.py` records running copies without disturbing them.
- One copy vanished during training at 14:12, cause unknown. `tools\crash_watch.py` records the error if it happens again.
- `bot\match_list.py`: the whole-match list the habits are read from; `tools\reads_test.py` and `tools\habit_test.py` check the reading in the game. Play mode tells what it noticed after each round but does not counter yet. Old play.py: `backups\play-before-reads.py`.
- **Crash cause (2026-12-15, 19:12 and 19:54):** something changes the first value of an object in the shot/effect pool, and the game crashes on it at a later round setup (which happens only when the round clock runs out). Seen so far only in Neco-Arc copies. `Fight.mend()` repairs every wrong value before each fight, prints "repaired", and keeps the fight before it in `runs\damage` to replay. **Cause found:** the game lets a script count in a negative slot (0x809450); `mbenv.guard_counters()` closes that in every bot copy when it is opened.
- `bot.train` takes any network size from `--start` (`model.bigger`, `model.without_list`); a network without the move list trains about twice as fast.
- **Size test (2026-12-15):** 1024x512 lost to 512x256 after equal training time (42% of 804 fights). Keep (512, 256). Overnight run: `tools/night.py`, results in `runs/night/night.log`, best version `runs/night/best.pt`.
- **Night result (2026-12-16):** no new best in 7 rounds; best version stays `runs/night/best.pt` (80% against the CPU). `tools/night.py` only alternated 1x and 2x temperature and kept restarting from the best: fix that before using it again (details at the end of the ledger).
- **2026-12-16:** 31 choices now (blocks that last, heat, arc drive) and the bot sees super meter and moon gauge; older networks need `grow_moves.grow`. Live play uses `runs/champion/best.pt`. Next run: `runs/defence`. Check mechanics with `tools/mechanics.py`.
