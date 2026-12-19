# Training That Proves Itself: Implementation Plan (1 of 3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the bot held buttons, special-move motions and dashes, train it against the game's hardest CPU, and make every run measure itself and stop when it isn't improving.

**Architecture:** Motions fit inside one 4-frame decision, so they become extra choices on the existing button head; older networks are grown to the new layout. The game's CPU becomes a training opponent by handing it player 2. A separate module judges progress from large, fixed checks; `train.py` obeys it.

**Tech Stack:** Python 3.13, numpy, torch, unittest; existing C++ hook (no rebuild needed in this plan).

**Spec:** `docs/superpowers/specs/2026-12-15-read-and-counter-design.md`

**The other two plans:** 2 = recognizing moments and options, plus the counter table. 3 = counters in play mode, plus the planted-habit proof. Each is written when the one before it is done, because the table depends on the network this plan produces. State labels move from first to plan 2: nothing here needs them.

## Global Constraints

- Offline only. Use only `E:\MeltyBlood-Bot`, started through the tools. Never touch the Steam install or the user's saves.
- Mute every training copy and check it. Play mode has sound on.
- Ask before taking the screen or keyboard, and check that the user isn't playing. Put back changed game settings.
- Skullgirls Bot and DNF Duel Bot folders are read only.
- At least 100 fights per yardstick, reported with a 95% interval. This plan uses 200.
- Stop after an hour without a gain beyond the noise, or when a yardstick clearly falls. Keep the best version.
- No unattended overnight run until a shorter run has shown a clear gain.
- The project is not a git repository. Where a commit would go, copy the changed files to `backups\<task>\`.
- Run tests from the project root: `py -3.13 -m unittest discover tests -v`. Tests must not need the game.

## Review Focus

- The user opens the desktop shortcut mid-project: play mode must load a network that fits the current layout, or say plainly which folder doesn't fit. (Task 2)
- A held button followed by a fresh press of the same button: the press must not be silently lost forever; one release frame is enough. (Task 1)
- A fight against the CPU followed by self-play in the same copy: player 2 must go back to our inputs. (Task 3)
- A run stopped and restarted: the progress history and best version must carry on, not start over. (Task 4)
- One lucky or unlucky check: it must not stop a run or crown a best version that isn't. (Task 4)

---

### Task 1: Held buttons, motions and dashes

**Files:** Modify `bot/fight.py`. Create `tests/test_moves.py`, `tools/moves_test.py`.

**Interfaces, produces:**
- `fight.BUTTONS`: 27 choices. 0–8 unchanged. 9–12 hold A, B, C, D. 13–24 are motions `236, 214, 623, 22` × `A, B, C`, in that order. 25 is dash, 26 is back-dash.
- `fight.NAMES_OF_BUTTONS: list[str]`, e.g. `"hold A"`, `"236A"`, `"dash"`.
- `fight.encode(facing_right: bool, direction: int, button: int) -> list[int]` (4 inputs). `ENCODED` keeps its shape rule `[2, 9, len(BUTTONS), 4]`.

Frame patterns, facing right (mirror left and right otherwise). The chosen direction is ignored for motions and dashes:

| Choice | Directions | Button on frames |
|---|---|---|
| hold X | chosen direction ×4 | 1–4 |
| 236X | 2, 3, 6, 6 | 3–4 |
| 214X | 2, 1, 4, 4 | 3–4 |
| 623X | 6, 2, 3, 3 | 3–4 |
| 22X | 2, 5, 2, 2 | 3–4 |
| dash / back-dash | 6, 5, 6, 6 / 4, 5, 4, 4 | none |

- [ ] **Step 1: Write failing tests** in `tests/test_moves.py`:
  - choices 0–8 encode exactly as in `backups/fight-before-moves.py` for both facings and all directions;
  - `encode(True, 0, 13)` equals `[pad(2), pad(3), pad(6, A), pad(6, A)]`, and `encode(False, 0, 13)` equals `[pad(2), pad(1), pad(4, A), pad(4, A)]`;
  - two "hold A" decisions in a row have A down on all 8 frames;
  - "hold A" followed by plain A (choice 1) has at least one frame without A within the 8 frames, so a third decision can press again;
  - `len(BUTTONS) == len(NAMES_OF_BUTTONS) == 27`.
- [ ] **Step 2:** Back up `bot/fight.py` as `backups/fight-before-moves.py`. Run the tests; expect failures.
- [ ] **Step 3:** Implement. Run the tests; expect a pass.
- [ ] **Step 4: Check in the game** with `tools/moves_test.py <pid>`. From slot 0, for each of Arcueid, Neco-Arc and Aoko, play each new choice, then 20 neutral frames. Print the move numbers (`PATTERN`) it reached beside those of the plain button. Expected:
  - every motion the character has reaches a move number the plain button doesn't;
  - dash moves the player farther than walking;
  - holding gives a different result from tapping for at least one button.

  If one-frame steps don't register, give motions two decisions instead and change the table above before going on. Record the results in `HANDOFF.md`.

### Task 2: Grow the existing networks to the new choices

**Files:** Create `bot/grow_moves.py`, `tests/test_grow_moves.py`. Modify `bot/play.py`.

**Interfaces:**
- Consumes: Task 1's `BUTTONS`.
- Produces: `grow_moves.grow(state: dict, new_logit: float) -> dict`. CLI: `py -3.13 -m bot.grow_moves runs/roster runs/roster-moves`, writing `latest.pt` with `"obs": fight.OBS`.
- Produces: `play.choose() -> pathlib.Path`, the network file to play. It reads the folder name in `runs/current.txt`, and prefers `best.pt` over `latest.pt`.

The button head gains 18 outputs. The history block gains 18 columns for each of the 4 remembered actions, which shifts the last 4 features. New columns get weight 0, mean 0, std 0.3. New outputs get weight 0 and bias `new_logit`.

- [ ] **Step 1: Write failing tests:**
  - with `new_logit=-20`, the grown network gives the same direction logits, first 9 button logits and value as the old one on 64 random inputs mapped to the new layout (tolerance 1e-4);
  - with `new_logit=-20`, 10,000 samples never pick choices 9–26;
  - `play.choose()` with a network whose `obs` doesn't match raises `SystemExit` naming the folder.
- [ ] **Step 2:** Run; expect failures. Implement; expect a pass.
- [ ] **Step 3:** Grow `runs/roster` → `runs/roster-moves` and `runs/first-grown` → `runs/evening-moves` with -20. Write `evening-moves` in `runs/current.txt` until Task 5 decides.
- [ ] **Step 4:** Check that `bot/adapt.py` and `bot/styles.py` take their sizes from `fight.BUTTONS`, and fix any fixed number.

### Task 3: The game's hardest CPU as an opponent

**Files:** Modify `bot/fight.py`, `bot/train.py`, `tools/enter_match.py`. Create `tools/cpu_test.py`, `tests/test_opponents.py`.

**Interfaces, produces:**
- `Fight.cpu(on: bool) -> None`. On: `manual = 1` and byte 6 of player 2 is written as 1 after every `reset`. Off: `manual = 3`.
- Opponent name `"cpu"` in `choose_opponent`. The bot always takes player 1 against it.
- Opponent shares in `train.SHARES`: cpu 0.30, scripts 0.05, anchor 0.10, pool 0.20, self 0.35. The share of a missing anchor or pool goes to self.
- `enter_match.enter(one, two)` sets the CPU difficulty to the highest on the way through the game settings screen.

- [ ] **Step 1: Find out in the game.** With the screen free, take a screenshot of the Vs CPU settings screen, note the current difficulty, and work out the key presses to the highest. Add them to `STEPS`, and confirm with a second screenshot. Write the old value in `HANDOFF.md`, to be put back when the project's training ends.
- [ ] **Step 2: Check the handover** with `tools/cpu_test.py <pid>`. Over 20 fights with player 1 idle, it prints wins and damage for: the CPU on, then our neutral inputs, then the CPU on again. Expected: the CPU wins nearly all fights when on, and does no damage when off. If writing byte 6 isn't enough to wake the CPU, stop and find out what else differs from a fresh match before going on.
- [ ] **Step 3: Write failing tests** for `choose_opponent`: over 100,000 draws each share is within 0.01 of the table; with no anchor and no pool, self gets 0.65.
- [ ] **Step 4:** Implement. Run the tests; expect a pass. Run 2 minutes of training on one copy; expect results against `"cpu"` in the log and no errors.

### Task 4: Progress checks, best version and the stop rule

**Files:** Create `bot/progress.py`, `tests/test_progress.py`. Modify `bot/train.py`.

**Interfaces, produces:**
- `progress.Reading(minutes: float, scores: dict[str, tuple[float, float]])`: for each yardstick, the mean health swing per fight and its standard error.
- `progress.verdict(readings: list[Reading], window: float = 60) -> tuple[str, str]`: `("go on" | "flat" | "falling", reason in plain words)`.
- `progress.better(new: Reading, best: Reading) -> bool`.
- `<run>/progress.jsonl` (one reading per line), `<run>/best.pt`, and one plain line per check in the output.

Rules:
- Yardsticks: `cpu`, `start` (the run's first network), `held-out` (`compare-*.pt`, never trained against). 200 fights each, every 20 minutes of training, and one reading before training starts.
- Compare the latest reading with the newest one at least `window` minutes older. A change counts when it exceeds 1.96 × the combined standard error.
- **flat:** that older reading exists and no yardstick shows a counted gain.
- **falling:** the same yardstick shows a counted fall in two checks in a row.
- **better:** the mean over the yardsticks is higher by more than one combined standard error.
- `flat` and `falling` end the run, save it, and print the reason and where the best version is.

- [ ] **Step 1: Write failing tests** with made-up readings (standard error 0.03):
  - steady gains of 0.1 per check for two hours → `"go on"` at every check;
  - no change for 60 minutes → `"flat"`, but `"go on"` at 40 minutes;
  - one check with a fall of 0.3 followed by recovery → never `"falling"`;
  - the same fall in two checks in a row → `"falling"`, with the yardstick's name in the reason;
  - a new reading 0.02 higher → `better` is False; 0.2 higher → True;
  - readings written to and read back from `progress.jsonl` give the same verdict.
- [ ] **Step 2:** Run; expect failures. Implement; expect a pass.
- [ ] **Step 3:** Wire it into `train.py`, replacing the 16-fight check. Evaluation must return per-fight swings so the standard error can be computed. A restarted run reads `progress.jsonl` and goes on from it.
- [ ] **Step 4:** Time one full check on four copies. If it takes more than 3 minutes, lengthen the spacing, not the fights.

### Task 5: Pick the starting network, then a short run that must prove itself

**Files:** Create `tools/compare.py`. Modify `tools/overnight.py` (add `--pairs`, a fixed list of matchups), `HANDOFF.md`.

Matchups, kept fixed so readings can be compared: `arcueid-aoko`, `neco-aoko`, `arcueid-r0c2`, `neco-r0c2`: Arcueid and Neco-Arc against both of the user's characters, as the user asked. (r0c2 is Akiha; the user said yes to her on 2026-12-15.)

- [ ] **Step 1:** Tell the user the screen is needed for about 7 minutes. Start the four copies, muted and checked.
- [ ] **Step 2:** `tools/compare.py` measures `roster-moves` and `evening-moves` against the hardest CPU and against each other, 200 fights each, with intervals. Start from the one that does better against the CPU; if they can't be told apart, from the winner of the head-to-head. The other becomes `compare-other.pt`, the held-out yardstick.
- [ ] **Step 3:** Make the learner's copy with `new_logit` set so that the 18 new choices together start at about 10% of presses. Opponents and yardsticks keep -20.
- [ ] **Step 4:** Train up to 3 hours in `runs/moves` under the stop rule.
- [ ] **Step 5:** Report to the user: the first and best reading for each yardstick with intervals, how often each new choice is used, and why the run ended.
  - **Clear gain:** put `moves` in `runs/current.txt`, offer a longer run, and write plan 2.
  - **Flat or falling:** don't repeat the run. Find the cause first. Change one thing at a time, starting with the CPU share, then the reward for new moves.
