# TODO

Ideas and follow-ups not started yet, most wanted first. Started 2026-12-18.

## Asked for
- **Advanced tab in the app to tweak training** (2026-12-18, low priority). Change how the score (reward) is calculated
  and what goes into it — e.g. meter, time, health, read results, any other game value — without editing code.
  Likely shape: the reward as a list of named terms with weights (and on/off), saved per run folder, read by
  bot/train.py's Collector when a run starts; the tab lists every value the bot can see (fight.FIELDS, gauges, timers,
  shots) to build new terms from. Also expose the main training settings (entropy, learning rate, memory slices,
  danger/zoning on or off).

- **Beat zoning and projectiles: the biggest weakness the user sees, by far** (2026-12-18). Ideas, most promising first:
  1. DONE 17:55: styles.Zoner + train --zoners (on in the main loop after the meter test). Check it helps.
     held moves), so the bots meet zoning in many more fights than the 1% of long-range starts they get now.
  2. More practice starts at long range with a shot out (KEEP_ZONING 0.01 -> ~0.05), maybe only in a zoning run.
  3. Fix the zoning probe for copies where Aoko is player 1 (it needs Akiha as player 1 now, so it failed in the meter
     test), and report damage taken from range at every checkpoint so progress is visible.
  4. Check what the bots do against a beam: block, jump, dash through, or walk into it (replays + the shots inputs).

- **Hide choices the bot cannot afford** (2026-12-18, after the meter test): mask Last Arc below 4 bars, meter moves below
  1 bar, Forced Release without the meter for it, so no decision goes to an input that does nothing (the user saw
  "last arc" chosen without the bars). Masks from fight.gauges flags; training must apply the same mask when it
  recomputes old choices' odds (logp), or PPO goes wrong. Start it in a new run, not mid-test.

## Follow-ups
- Training tab: run the checkpoint loop (3M steps, best.pt, zoning probe, stop when flat or at 100M) from the app
  instead of runs/twin_chain.py, with progress shown in the tab.
- Run tools/discover_moves.py on Mash, Count and Powered Ciel (only on training copies: needs a pause between
  checkpoints), then tools/held_table.py, so their held slots are not empty.
- **Speed up training 1.5-3x** - full instructions in docs/speed-plan.md; worker profile armed for the next stretch (profile 18:13, runs/profile.txt): game + network + inputs are only 2.46 ms a decision a copy
  (~400/s each), but real training gets ~11 ms. The rest is in the training worker: opponent network, reward bookkeeping,
  pictures to the window (pulse), keep_middle saves, waiting at the sync point. Next: profile a real worker (cProfile inside
  train.work, env var to switch it on). Shot reading is only ~0.5 ms: not worth speeding up.
- Retest longer memory slices (34 s) once the bot uses memory for zoning patterns; use more matches per measurement.
- Meter use: bots rarely hold or spend 2+ bars; practice starting with full meter.
- Refresh the copy of the user ("you") from recorded matches against the bot.
- More matches per checkpoint: measurement noise (±5 points) is bigger than run-to-run luck (0.8 points).
- Remove old shortcuts once the app has been tried.
