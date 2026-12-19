# Read and counter: design

Written 2026-12-15 for the Melty Blood: Type Lumina bot (`C:\Users\Thomas Wilson\Documents\Melty Blood Bot`). Read `HANDOFF.md` first for how the game hook, training and play mode work.

## Intent

The user plays against the bot (`bot\play.py`, the "Melty Blood bot" desktop shortcut) and wants it to adapt the way a good human opponent does. It should notice that in a particular moment of a match they keep picking the same option, and punish that option the next time the moment comes up.

The current adapting (`bot\adapt.py`) can't do that. It only knows six coarse situations (close, middle or far, times whether the opponent is in the air). It also never looks at what the *opponent* chose, only at which of its own presses went well. After their first real match the user said its log looked unsophisticated.

## Goals

The bot reads the opponent's habits in these moments, which are the user's list and a minimum:

1. **Wake-up:** what the opponent does as they get up from a knockdown (attack or reversal, shield, block, jump, back-dash, throw).
2. **After a blocked string:** what they do when the bot's string on them ends (attack, shield, jump, back-dash, throw, keep blocking).
3. **Jump-ins:** what they do when they jump at the bot (attack early or late, air shield, empty jump into a throw or low).
4. **Recovery direction:** which way they tech or recover after being hit into the air or knocked down (forward, back, neutral, none).
5. **Spamming:** one move used over and over at a range, whatever the moment.
6. **Reactions to movement:** what they do when the bot dashes in, jumps, or backs off.
7. **After they shield:** what they do after shielding the bot's attack.
8. **After being shielded:** what they do after the bot shields their attack.
9. **Block patterns:** standing, crouching or shielding against the bot's high, low and throw options.
10. **Unsafe moves:** moves they throw out that lose on block. The counter is to block and punish.

The design must let more moments be added later; the user expects to think of more.

For each habit it reads, the bot plays a counter that has been **tested in the game**, not guessed.

The bot's window says in plain words what it read and what it's doing about it, for example:
- "After blocked strings you shield (5 of 6) → throwing. Throw beats shield there 78% in testing."
- "Throw after your shield failed twice → stopped."

It must be proved with a test before the user is told it works.

## Non-goals

- Testing counters during the match in a hidden copy (approach 3 below). It might come later on the same groundwork.
- Teaching the network itself to use the read (approach 1 below).
- The automatic difficulty.
- Online play of any kind.

## Anti-goals (failure even if it technically works)

- **Locking onto a read too fast:** after one or two occurrences, so that a single choice by the user flips the bot's play. Reads need evidence.
- **Being trivially baited:** a read the user can exploit forever once they notice it. The bot must drop a counter that keeps failing and must not counter 100% of the time.
- **Getting weaker overall:** the counters must not make the bot lose more against opponents who have no habits. The network still plays everything that isn't a confident read.
- **A log that lies:** the log must only claim a counter "beats" an option when testing showed it does, with the number.

## Constraints (from the user, still in force)

- Offline only.
- Never touch the Steam install (`E:\SteamLibrary\steamapps\common\MELTY BLOOD TYPE LUMINA`) or the user's saves. Use only the bot copy `E:\MeltyBlood-Bot`, started with `tools\melty.py start` or the existing launch tools.
- Mute every training copy and check it is muted; play mode has sound on.
- Ask before taking the screen and keyboard (approved for tests and training).
- Put back any game setting that gets changed.
- Leave the Skullgirls Bot and DNF Duel Bot folders unchanged.
- The hook DLL can only be rebuilt with every bot copy closed, so hook changes can't happen while the user plays or training runs.

## Approaches considered

1. **Teach the network to use the read.** Feed it the read as input and train against opponents with planted habits. Cheapest to build, but the same idea gained nothing measurable in the Skullgirls bot (kept notes vs none: +0.006 ± 0.024 life bars). Rejected.
2. **Counter table built by testing in the fast copies. Chosen by the user.** Detect each moment in real fights and save the position. From each saved position, replay with the opponent forced into each option and the bot trying each reply from a fixed list, and record which replies win. At play time, look up the counter for a confident read. It's deterministic, explainable, measurable, and uses the exact save and replay the training already relies on. Downsides: the counters come from a fixed reply list, and building the table takes hours of copy time per bot character.
3. **Test counters during the match** in a hidden fast copy loaded with the live position. The most precise, but it isn't known whether the live game state can be moved to another copy. Not now.

## Design

### Part 1: groundwork (needed before anything else)

**Labels for game states.** The bot reads about 500 unlabelled values per player (`bot\fields.json`) plus the move number ("pattern", +0x1C) and the frame within it (+0x20). None of these is known to mean knocked down, in blockstun, in hitstun, shielding, a successful shield, teching, or airborne.

Find out from the game by putting each state on purpose in a training copy and recording which values or patterns change. This uses the existing census and probe tools. Moves shared by every character, such as being hit, blocking, lying down and shielding, are likely shared pattern numbers or flags. Check that across at least the three trained characters and two others.

The result is a small module (call it `bot\states.py`) that answers, for each player on each frame: knocked down or getting up, blocking (and high or low), hit, shielding, shield succeeded, air recovery (and its direction), airborne, attacking (and which move), and whether a move is on block.

**Reading the opponent's choice.** In play mode the opponent is a person. Their choice in a moment is read from what they did in the frames that follow:
- the pad history the game keeps (0xCABEE0, 0x1F8 per player, 9 entries; see HANDOFF);
- the states above (shielding, blocking low, jumped, back-dashed, attacked with move X, threw).

The same reader must work on the network and on scripted opponents, so it can be tested in the training copies.

**Moves that need a held button or a motion.** The bot currently presses every button for 3 frames and then lets go (`fight.PRESS`). It has no motions, so it can't do held-button moves and rarely does specials or dashes. The counter replies need at least reversals, back-dash, dash and held moves. Add whole-input "macros" (for example quarter-circle forward + button, dragon punch + button, dash, back-dash, hold button N frames) that the reply list and scripted opponents can use.

Adding macros as choices for the network itself was agreed earlier as a separate change, together with training against the game's hardest CPU. It can share the same macro code. This design only needs the macros to exist for replies and test opponents.

### Part 2: the moments and options

Each moment is a detector on the states and the input history. It fires at a decision point: the frame where the opponent has a choice. For a blocked string, for example, that's the frame their blockstun ends.

Each moment defines its own list of opponent options, matching the goals list above. A detector also records context that may change the best counter: distance band, whether either player is in the corner, and the bot's meter and the opponent's meter (as coarse bands). Which context to key on is part of the build: start with distance band and corner, and add more only where testing shows the best counter differs.

Spamming (goal 5) isn't tied to a single frame. It's a frequency of one move at a range within a time window. Unsafe moves (goal 10) are recognized from the table itself: an opponent move that testing shows loses on block.

### Part 3: building the counter table (in the fast training copies)

For each bot character (Arcueid, Neco-Arc, Aoko to begin with):

1. **Harvest positions.** Play fights in the fast copies: the bot against the game's CPU at its hardest level, plus the bot against itself, across many opponent characters. Whenever a detector fires, save the position.
   - The game has 64 save slots, so harvesting and testing are done in batches within one copy session.
   - Keep a spread of positions for each moment and context, not just the first ones found.
2. **Try every option against every reply.** From each position, for each opponent option that's possible there and each bot reply from the reply list:
   - load the position;
   - force the opponent's option and the bot's reply through their inputs;
   - after the forced part ends, let the current network play both sides for a fixed horizon (start with 2 seconds);
   - score the result as health swing, plus a bonus for ending with the opponent knocked down or in hitstun and the same penalty the other way.

   Save and replay are exact (HANDOFF, "Result of the save, rewind and replay test"), so each pairing needs a single run.
3. **Reply list for each bot character.**
   - Block standing.
   - Block crouching.
   - Shield: standing, crouching and in the air where possible.
   - Throw.
   - Fastest normal, and best anti-air normal.
   - Reversal special if the character has one (using macros).
   - Back-dash, jump back, neutral jump.
   - A meaty attack on wake-up.
   - Wait, block, then punish: block, and let the network punish once the opponent recovers.
4. **Store a table** keyed by (bot character, moment, context, opponent option). For each reply it holds:
   - the mean score;
   - its spread;
   - how often it came out ahead;
   - the number of positions it was tested from.

   Save it as a file in `runs\` next to the network it was made with.

Spread the work over the four fast copies. Keep it resumable and stoppable with a `stop` file, like training.

### Part 4: using it in play mode

**The read.** For each moment and context, keep a record of the opponent's options over the match, which lasts across rounds and rematches. Weight recent occurrences more. A read is confident when one option has at least 3 occurrences and at least 60% of the recent ones. The exact rule is left to the build; it must meet the anti-goals.

**The counter.** When a moment comes up and there is a confident read, use the reply with the best tested score against that option in that moment and context, but only if:
- that reply clearly beats what the network would do (its table score is higher by a margin);
- and it was tested from enough positions.

Play the counter with a probability that grows with confidence and never reaches 100%. Otherwise the network plays as usual.

**Live record.** Track how each counter does in this match. If a counter fails twice in a row against a read, fall back to the next-best reply, or stop countering that read until new evidence comes in. This is how the bot avoids being baited forever.

**Levels.**
- Level 1 makes no reads.
- Higher levels need less evidence and counter more often.
- Level 5 reads fastest.

The existing reaction delays per level stay.

**Log.** After each round, and when a read is first acted on, print in plain words:
- the read;
- the counter;
- its tested win share;
- how the counter has done live.

Keep it short: only reads that changed since the last line.

**Replaces** the current `bot\adapt.py` lean in play mode. Back up the old file.

### Part 5: proof before telling the user it works

1. **Detectors and option readers:** checks in the training copies. Force each state and each option with scripted inputs and confirm the detector and reader say the right thing, for all three bot characters.
2. **Planted-habit test** (a new tool beside `tools\adapt_test.py`):
   - Scripted opponents are given a fixed habit in one or more moments, for example always shielding on wake-up or always teching back.
   - Measure, over a match of several rounds, the bot with read-and-counter against the bot with the network only:
     - the outcome in the planted moments;
     - the overall health swing.
   - Also measure against opponents with no planted habits, to show it doesn't get weaker (anti-goal).
   - Report means with spreads. "Works" means a clear gain in the planted moments and no loss overall.
3. **One live match** with the user, sound on, before calling it done.

## Settled after review (calls made by Claude; the user may overrule)

- **Network and order.** Every table score depends on the network that plays out the horizon, so a new network means rebuilding the tables. Order:
  1. groundwork (state labels, option readers, macros);
  2. the planned CPU-sparring retrain, with macros and held buttons as network choices and the drift fix;
  3. then the tables, built with that network;
  4. play mode uses the same network.

  If the retrain doesn't beat its starting point, the tables are built with `runs/first-grown` instead.
- **The network's own reply is a column.** Each position and opponent option also gets runs where the network picks its own reply, 4 samples each, averaged. "Clearly beats the network" compares against that column.
- **Goals 6 and 9** (reactions to movement, block patterns): here the bot's own action starts the moment, so the bot's action is part of the context.
  - For goal 9, the table answers "which of my mixups beats how they block".
  - For goal 6, it answers "which of my approach options beats how they react".

  The opponent's options are read the same way as elsewhere.
- **Levels and timing.** Counters are planned on the decision frame from the undelayed state, so the tested numbers stay true. Levels limit reads instead of delaying them:
  - level 1 never counters;
  - level 2 counters only very strong reads (5 or more occurrences, 80% or more), and at most half the time;
  - levels 3 to 5 need less evidence and counter more often.

  The network's reaction delays per level stay as they are.
- **"Works" in the planted-habit test.** Measure enough rounds for a 95% interval. Success means both:
  - in the planted moments, the read-and-counter bot's mean score beats the network-only bot and the interval excludes zero;
  - against opponents with no habits, the overall health swing is no worse than -0.02 life bars at the interval's lower end.

  Report the actual numbers either way.

## Added 2026-12-15 with the user's answers

- **Opponent characters for the first table (user):** Aoko (#15, r2c5) and their second character, "the shiki girl". No woman named Shiki is on this roster. Claude's reading is Akiha Tohno, Shiki's sister (r0c2, #2). The user said yes to this on 2026-12-15. Start with Aoko, which doesn't depend on it.
- **Training must prove it is improving (user: no time wasted on a bot that isn't learning).** Every training run from now on has:
  - **Fixed yardsticks that never change during the run:** win rate and health swing against the game's CPU at its hardest level, against the run's starting network, and against one saved network that is never trained against. The scripted opponents are already beaten and don't count as evidence of progress.
  - **Enough fights to tell:** the old 16-fight checks were too noisy. Use at least 100 fights per yardstick and report the 95% interval.
  - **A best version:** the network with the best yardstick result is kept separately, and is the one play mode and later runs use. Never simply the newest.
  - **A stop rule:** if an hour of training brings no gain beyond the noise, or a yardstick clearly falls, the run stops by itself, keeps the best version and says why. The next run must change something, not repeat.
  - No unattended overnight run until a shorter run has shown a clear gain under these rules.

## Left to the builder

- How to find the state labels (Part 1), and the exact detector rules.
- Which context to key the table on beyond distance and corner.
- The exact reply list per character: which reversal, which anti-air, which meaty.
- Score horizon and bonus sizes.
- The confidence rule and live-fallback details, within the anti-goals.
- How the table work is shared with the planned CPU-sparring training (both need the four copies). Order them sensibly and say so to the user.
- Code layout, following the existing `bot\` style.
