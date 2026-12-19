# Make Melty Blood bot training faster: instructions

Written 2026-12-18 for whoever picks this up (another AI or a person). Read all of it before changing anything.

## Goal

Raise training throughput (decisions per second, the `rate` field in `runs/<run>/log.jsonl`) without changing what the
bot learns. Today: about 650 decisions/s on 11-12 game copies. Target: 1,000-1,500/s.

## Ground rules (from the owner; do not break them)

- Project folder: `C:\Users\Thomas Wilson\Documents\Melty Blood Bot` (not a git repo: copy a file into
  `backups/before-stretch/` before editing it). Game copies: `E:\MeltyBlood-Bot` only. Never touch the Steam install
  `E:\SteamLibrary\...\MELTY BLOOD TYPE LUMINA` or the owner's saves. Offline only.
- Training is running all the time (`runs/twin_chain.py`, output `runs/twin-chain5.out`, current run `runs/zoner`).
  Do not stop it. Code edits take effect at the next 3M-decision stretch, when twin_chain restarts `bot.train`.
  Run tests at below-normal priority:
  `py -3.13 -m unittest discover tests` (370 tests, all passing on 2026-12-18).
- Every game copy stays muted (`tools/keep_muted.ps1` watches them).
- A speed change must not change the training data. Prove that with a test, or by comparing a short run before and after.

## What is known (measured)

1. **The learning step (GPU) is not the bottleneck.** Each update takes about 34 s: 32 s collecting fights in the game
   workers, 2 s learning (`collect` vs `seconds` in log.jsonl). `--overlap` would hide the 2 s (about 6%).
2. **One game step plus the network is cheap.** `runs/profile_step.py` played 1,500 decisions on one copy, with the
   others training, at **2.46 ms a decision**: game 0.91 ms (`mbenv.call`), network 0.75 ms (`model.Fast`), reading the
   game state 0.71 ms (`fight.observe`, of which shots ~0.36 ms). Full profile: `runs/profile.txt`.
3. **In real training a worker step takes about 16-30 ms.** Each update collects ~22,500 kept decisions on 11 copies in
   32 s. A worker keeps about 2,048 decisions per collect; in self-play both sides count, against rivals only one side does.
4. Each worker already limits its math libraries to 1 thread (`bot/train.py`, Crew), so it is not thread oversubscription.
5. The trainer waits for **every** worker before it learns (`Crew.receive`), so the slowest worker sets the pace.

So about 85% of the time goes somewhere in `Collector.collect` (`bot/train.py`) that the standalone profile did not
include: the rival/practice opponent's network, round starts (`Collector.start` -> `fight.Fight.reset`, which loads a
saved state and steps until both players can act), memory bookkeeping (`finish_all`, `reads.coming`, `reads.danger`),
the reward scorers (reads, meter), `pulse` pictures and replay keeping, or waiting for the slowest worker.

## Done 2026-12-18 21:10

Worker profile: 26% idle waiting for the slowest copy. Fixed with pieces (`PIECES` in bot/train.py, Crew.gather).
What is left: networks 27% (opponent `play()` alone 10%), `fight.observe` 15%, the game 27% (fixed cost).

## Step 1: read the real worker profile (already armed)

`bot/train.py` `work()` now profiles worker 0 for its first `PROFILED = 8` collects when the file
`runs/<run>/profile-worker` exists. `runs/zoner/profile-worker` is in place, so at the next stretch (after the
checkpoint around 19:30 on 2026-12-18) it writes **`runs/zoner/worker-profile.txt`** and deletes the flag.
To profile again later: create the flag file in the current run folder and wait for the next stretch.

The first line gives the collect time, kept decisions, and how long the worker **waited for the trainer**. Then:

- **Waited is large (more than ~10% of the total)**: workers sit idle while others finish or while the GPU learns.
  Go to Step 2A.
- **Otherwise**: sort by cumulative time and find what inside `Collector.collect` costs more than ~1 ms a decision
  beyond `mbenv.call`, `Fast.__call__` and `fight.observe`. Go to Step 2B for that function.

## Step 2A: stop waiting

1. **Turn on `--overlap`** (already in `bot/train.py`): workers start the next collect with the weights from before the
   update. It is slightly off-policy (one update stale); PPO tolerates that. Add `--overlap` to both `bot.train`
   command lists in `runs/twin_chain.py` (search for `"--danger", "--start"`). Expected: about +6%.
2. **Uneven workers**: have every worker return its own collect time (add it to the `results` it sends) and log the
   min and max per update. If the max is much larger than the median, either stop each worker at a time limit instead
   of a decision count (send `want` as seconds and have `collect` stop at whole rounds when it is up), or open more copies
   than workers wait for and take the first N that finish.

## Step 2B: make the slow part cheaper (most likely candidates, in order)

1. **Round starts** (`Fight.reset`, `mbenv.ready`, `prepare_close`, `env.load`): if a reset costs over ~0.5 s, cache the
   ready state per matchup and position once and `load` it instead of stepping frames each round.
2. **Opponent network** (`play()` in `bot/train.py` runs a second `Fast` each step against rivals and the pool): run it
   only on decisions where that side is free (`game.commit.free`), and reuse the last choice otherwise.
3. **Memory bookkeeping per round** (`finish_all`, `reads.coming`, `reads.danger`): these are pure Python over lists;
   vectorise with numpy arrays built once per round.
4. **`fight.shots`**: sorting and Python tuples per object (~0.18 ms a side). Only worth it if everything above is done.
5. **`pulse.careful(... "keep" ...)`** appends a tuple of Python lists every decision for possible replays. If it shows
   in the profile, keep raw numpy rows and convert only in `over()` when a replay is asked for.

For each change: write a test that the collected arrays are identical for a fixed seed before and after (a fake game
like those in `tests/test_train_loop.py`), run the whole suite at low priority, then watch `rate` in log.jsonl for one
stretch. Record the before/after rate in `docs/superpowers/plans/2026-12-18-progress.md`.

## Step 3: more copies, only if the CPU has room

16 copies saturated the 6 cores earlier (twin_chain caps training at 12). Once a worker step is cheaper, try 14-16
training copies: open them with `tools/open_when_away.py` only when the owner is away (it takes the screen about
2 minutes each; ask first), mute them, add them to `E:\MeltyBlood-Bot\copies.txt`, and raise the `min(12, ...)` in
`runs/twin_chain.py`.

## What not to do

- Do not speed up by cutting what the bot sees (shots, reads, memory) or by changing rewards. Those are decided.
- Do not lower the frames per decision (4) or skip game frames: the bot must play the real game.
- Do not kill or restart the training to test something: use a free copy (`runs/profile_when_free.py` shows how to
  take one copy out of `copies.txt` for one stretch) or the worker profile flag.
