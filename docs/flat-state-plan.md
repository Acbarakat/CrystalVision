# Plan: a flat game state, to reach 10x (issue #128)

Goal: every kind of game takes a tenth of the time of the original version
(f987977), and the same seeds still give identical results.

**Status:** the owner accepted the plan and [its five recommendations](#decisions)
on 25 December 2026. Phase 0 is done; [its result](#phase-0-result) is **go**.
Phase 1 is done too, [in a simpler way than planned](#phase-1-result): a game can
go to the block and back at any decision. With [phase 2](#phase-2-result), games of
the environment play on the block when the engine is compiled. The plain Python
engine stays on its objects, because the block makes it slower. With
[phase 3](#phase-3-result), agents and simulations choose, pay and play on the block
too, and searches and random games pass 10x. Next is phase 4, the card scripts.

## Summary

- **What to build.** The whole game state becomes one block of numbers, and the
  rules work on that block. It stays Python and Cython, from one set of source
  files. No other language is needed.
- **What the prototype shows.** Listing the legal actions is about 80x faster
  than in the compiled engine of PR #131, and copying a game about 900x. At
  15,516 points in real games no list was different; 8% of them use rare rules
  that the prototype does not cover yet.
- **What to expect.** Searches 23x or more, random games 16x or more, linear-Q
  snapshot games about 10x, records and replays 15x or more. These are
  projections. The largest unknown was how much faster *applying* an action gets.
  Phase 0 measured it: about 100x where no card script is involved.
- **What will not reach 10x.** Games with a network player, unless batching is
  allowed for them, because the network itself takes most of the time. Memory of
  a whole process also stays short of 10x; memory per live game gets there.
- **PR #131.** Merge it first and build on it.

## Where the time goes now

Share of the time in the compiled engine of PR #131:

| Work | ISMCTS search | Random | Snapshot |
| --- | --- | --- | --- |
| Listing legal actions | 28% | 26% | 19% |
| Applying actions, turn changes | 21% | 30% | 43% |
| Rule checks and triggers | 15% | 10% | 6% |
| Environment, agent, search tree | 11% | 8% | 4% |
| Choosing payments | 10% | 8% | 5% |
| Python functions called by card scripts | 5% | 8% | 3% |
| Lua itself | 4% | 7% | 5% |
| Declaring targets | 4% | 4% | 1% |
| Copying games | 2% | 1% | under 1% |
| Linear-Q features | – | – | 16% |

Two things follow:

- **Copying is not the bottleneck.** One simulated game in a search makes about
  1 copy, 103 moves, 276 priority points, 304 legal-action lists and 254 rule
  checks. A cheap copy alone would gain 2%.
- **There is no single hot spot.** Each simulated game makes about 52,000 Python
  calls on small objects. All of the engine has to work on numbers, not only the
  slowest function.

## 1. Data model

**One block per game.** An `array('i')` of 32-bit integers, about 14 KB. It
holds the turn and phase, the random generator, and for each player the zones,
permanents and counters. The stack is in it too.

| Now | Then |
| --- | --- |
| `CardDefinition` objects in lists | Card numbers in fixed-size rows with a count |
| `Permanent` objects with 40+ fields | Rows of about 12 numbers with a unique id |
| Card facts worked out from text and scripts | One read-only table, a row per printing, shared by all games |
| Action objects | One number each; objects only for agents, records and the UI |
| Log lines as text | Message codes, turned into text when somebody reads them |
| `random.Random` | The same generator inside the block, with identical draws |

- **Sizes.** Each row is as long as the rules can ever need, and every write
  checks the limit. An overflow is an error, never silent damage. In 11,187
  decisions the largest values were 7 cards in hand, 6 Forwards and 6 stack
  entries.
- **Rare fields.** 94% of permanents use none of the unusual fields. Those
  fields, and the few Lua functions kept for later, stay in a small Python
  dictionary by unique id.
- **Copying.** A plain memory copy, plus the dictionary if it is not empty. It
  takes 0.2 µs, so copy-on-write is not worth its complexity.
- **Legal actions.** Listed from scratch each time, not incrementally. A full
  list takes 0.18 µs. Keeping a list up to date would save less than that and
  would add a new way to be wrong.
- **One definition.** A schema file names every field. The offsets, the Cython
  types and the Python properties are generated from it.

**Python objects become views.** *Phase 1 measured this and
[chose otherwise](#phase-1-result): the objects stay as they are, next to the
block.* The plan was: `Permanent`, `PlayerState` and the zones keep
their names and attributes, but read and write the block. Each permanent has one
view per game, so `is` comparisons keep working. That matters because the UI, the
LLM player and the tests use these objects: the tests alone create about 440
permanents by hand and touch zones about 2,500 times.

**Card scripts stay as they are.** All 507 Lua files keep working unchanged.
`LuaEffectContext` (133 methods) and `LuaTarget` (51 methods) keep their methods,
but look things up by unique id in the block. Two changes save time around them:

- the printing table says which events a card handles, so Lua is only called for
  those;
- simple conditions and values that scripts give as data are evaluated in Cython.

## 2. Language and the Python fallback

Python and Cython, as in PR #131. The new core is written as ordinary `.py` files
that work on the block, with types in the `.pxd` files. The prototype confirms
that this costs nothing: compiled, it is as fast as a version with hand-written C
structs.

The same files run without a build. For legal actions that is 1.3x to 1.5x faster
than today's Python engine. So there is one copy of the rules, and the fallback
stays.

I looked at two alternatives and recommend neither:

- **A second fast engine next to the current one.** Every rule and card change
  would have to be made twice.
- **Another language.** It is not needed for 10x. What remains slow after the
  rewrite is Lua and the network, which another language would not change.

## 3. Prototype

The first prototype (branch `Acbarakat/flat-state-plan`) covered copying and legal
actions only; phase 0 has replaced it. It loaded the state at every priority point
of 24 random and snapshot games, for both seats, and compared its list with the
engine's.

| Priority points | Result |
| --- | --- |
| 14,077 | identical list |
| 198 | identical, except abilities whose condition only Lua can answer |
| 1,241 (8%) | reported as not covered (rare rules) |
| **0** | **different** |

| Mean time per call | Engine, Python | Engine, compiled (#131) | Prototype, Python | Prototype, compiled | Against #131 |
| --- | --- | --- | --- | --- | --- |
| Legal actions | 31.6 µs | 14.3 µs | 23.8 µs | 0.18 µs | **81x** |
| Copy of a game | 236 µs | 192 µs | – | 0.20 µs | **940x** |
| Rule check (separate version with C structs) | – | 1.8 µs | – | 0.04 µs | **about 50x** |

These ran on one thread each while the #121 experiment used the rest of the
machine. **Not measured:** applying actions, payments, card scripts and the
environment. The speeds below assume modest gains for them.

## 4. Phases

Each phase is its own pull request and leaves a working engine. The projection
combines the shares above with a gain for each kind of work. "Cautious" assumes
40x for legal actions, 20x for rule checks, 8x for payments, 4x for applying
actions, 3x for environment and agent, 2x for script functions, targets and
features, and nothing for Lua.

| Phase | Content | Search | Random | Snapshot | Effort |
| --- | --- | --- | --- | --- | --- |
| today | PR #131 | 4.8–5.7x | 4.0–4.4x | 2.8x | – |
| 0 | Schema, printing table, shadow check, **go/no-go measurement** | same | same | same | 2–3 h |
| 1 | A game goes to the block and back (planned: objects become views) | same | same | same | 4–6 h |
| 2 | Priority loop: legal actions, rule checks, trigger scan | 8–10x | 6–7x | 3.7x | 3–4 h |
| 3 | Applying actions, payments, random generator, log, state digest | 15–20x | 11–15x | 7–8x | 5–8 h |
| 4 | Card-script functions on the block | 17–28x | 14–22x | 7–10x | 4–6 h |
| 5 | Search, environment and feature loops on numbers | **23–54x** | **16–33x** | **10–20x** | 2–4 h |
| 6 | Server and memory work; old code removed | same | same | same | 1–2 h |

Speeds are against f987977, from cautious to optimistic. Effort is the time a
coding agent needs, about 21 to 33 hours in all, without the owner's reviews. It
is a rough estimate. Most of it is builds, checks and fixing differences: one full
check takes about an hour on 2 threads, and each phase needs several.

**Phase 0 decides whether to go on.** It moves a small slice (draw, play a Backup,
make CP, pass, damage) onto the block and measures it. If everything else reaches
its cautious value:

| Gain for applying actions | Search | Random | Snapshot |
| --- | --- | --- | --- |
| 1.5x | 16x | 11x | 6x |
| 2x | 19x | 13x | 7x |
| 3x | 21x | 15x | 9x |
| 4x | 23x | 16x | 10x |

Searches and random games have room to spare. Snapshot games are the ones at
risk. If the slice gains less than 2x, I stop and report before phase 1.

### Phase 0 result

**Go.** Applying actions is about 100x faster on the block than in the compiled
engine of PR #131. The threshold was 2x, and the cautious assumption was 4x.

Phase 0 moved more than the planned slice: playing Characters, attacks, parties,
blocks, battle and player damage, breaking, turn changes, discards, passing
priority and the log. It leaves to the engine whatever needs a card script
(triggers, Summons, abilities, EX Bursts) or a rare rule.

**Exactness.** `shadow.py` repeats every move of real games on a block and compares
the whole state, the log text and the next legal actions.

| Games | Moves | Played by the block | Different |
| --- | --- | --- | --- |
| random, both sub-decision modes (400) | 43,926 | 52% | **0** |
| snapshot, both sub-decision modes (600) | 46,988 | 67% | **0** |
| ISMCTS10 v snapshot (5), simulated moves included | 79,564 | 49% | **0** |

The random and snapshot games ran under `PYTHONHASHSEED` 0 and 2, the search games
under 0. The full test suite passes on both engines.

**Speed.** Mean time per move, for the moves the block can play:

| Work | Random: #131 | Block | Faster | Snapshot: #131 | Block | Faster |
| --- | --- | --- | --- | --- | --- | --- |
| **Applying the action** | 47.9 µs | 0.41 µs | **118x** | 41.1 µs | 0.40 µs | **104x** |
| Rule checks | 21.3 µs | 0.52 µs | 41x | 17.6 µs | 0.46 µs | 39x |
| Legal actions | 52.6 µs | 0.42 µs | 126x | 40.0 µs | 0.29 µs | 140x |
| Whole move | 122.1 µs | 1.25 µs | 97x | 98.7 µs | 1.04 µs | 95x |

- The slowest kind of move still gains 67x (blocks, with their battle damage).
- With 400 different moves in turn, so that the processor cannot learn one by
  heart, whole moves are 73x to 100x faster.
- Without a build, the core runs these moves 1.7x to 2x faster than the Python
  engine.

**What this does not show.** These moves take 33% to 49% of the engine's time for
moves. The rest mostly involves scripts, which phase 4 moves and nobody has
measured yet. About a fifth to a third of the time for applying actions is covered.
What the rest has to gain, with every other kind of work at its cautious value:

| Gain for the rest of applying actions | Search | Random | Snapshot |
| --- | --- | --- | --- |
| none | 16x | 11x | 5x |
| 2x | 21x | 15x | 8x |
| 4x | 25x | 18x | 11x |

So searches and random games should pass 10x even if the rest of applying actions
gains nothing. Snapshot games need about 4x there. They remain the ones at risk.

One number is worse than planned: a block takes 14 KB instead of 7 to 10 KB,
because every zone has room for the most cards the rules allow. Copying it takes
about 1 µs when the states differ. That does not matter for speed, and 15 to 25 KB
per live game is still possible, but only at the upper end.

```bash
python -m crystalvision.simulation.engine.build
python -m crystalvision.simulation.engine.flat.shadow --games 20
```

`measure.py`, which timed these moves, was removed in phase 2: games play on the
block now, so `learning/bench.py` times it.

### Phase 1 result

A game can now go to the block at any decision and come back after the block has
played a move (`engine/flat/bridge.py`). Cards and permanents stay the same objects
on the way, so `is` comparisons in the interface, the agents and the tests keep
working. The core and the bridge are part of the engine's own build.
`rules.py`, `abilities.py` and all other engine modules are unchanged.

**The objects did not become views.** I measured three ways to connect the two:

| Way | What it costs |
| --- | --- |
| Attributes that read the block (the plan) | Games on the Python engine take 16% to 24% longer, because a move reads about 250 fields and writes about 20 |
| Objects that remember what changed | Copying a game takes twice as long in Python, and state, zones, copying and the translator all become more complicated |
| **Write the whole state when it is needed** | Nothing for a game that does not use the block |

The last one is also the simplest. It is only needed around a move that the block
cannot play, and it is short next to such a move:

| Mean time | Random | Snapshot |
| --- | --- | --- |
| Objects to block | 12.7 µs | 11.8 µs |
| Block to objects | 8.7 µs | 8.1 µs |
| A move that is left to the engine | 371 µs | 310 µs |

Without a build, the way there and back takes 110 to 125 µs, next to 430 to 515 µs
for a move that is left to the engine. The block saves about as much on a move it
plays, so in Python the block may gain nothing before it can play most moves.
Phase 2 has to measure that, and keep the Python engine on objects if it is so.

**Exactness.** Every move was repeated on the block and read back into objects, and
the game went on with these objects instead of the engine's. A whole game is then
the same as on `main` only if nothing was lost on the way.

| Check | Size | Different |
| --- | --- | --- |
| Whole games that go to the block and back, against `main` | 890 games, 454,428 moves, 195,712 of them followed by objects read back | **0** |
| More games, compared move by move | 236,448 moves | **0** |
| Traced games on both engines against `main` | 1,900 games | **0** |

The first and last rows ran under `PYTHONHASHSEED` 0 and 2, half of the games each.
So did the second, but for its ISMCTS10 games and 7,498 moves on the Python engine,
which ran under 0. The full test suite passes on both engines.

**Speed.** No kind of game is slower. What Cython compiles for the existing modules
is the same text as on `main`, byte for byte.

**What it changes for the next phases.** The block plays whole moves instead of
single steps inside a move. So phase 2 can let games play on it right away, move by
move, starting in the environment, which the freeze of `rules.py` allows. The moves
it can play already are 48% (random) and 65% (snapshot) of all moves, and 32% and
50% of the time for moves.

### Phase 2 result

Games of the environment now play on the block (`engine/flat/play.py`), searches
and their simulations included. `rules.py` and `abilities.py` are unchanged.

**How a move is played.** A move is a chain of small steps: the action, rule
processes, the list of legal actions, and passes, until somebody has a choice.
Each step is tried on the block first. A step that needs a card script or a rare
rule is taken back and played by the engine on the objects, and the block then
follows. So one trigger no longer sends a whole move to the engine. Where only a
number is missing (a power, a keyword, a cost, a condition), the block asks the
engine for it and goes on.

| Steps played on the block | Random | Snapshot | Decks from all sets |
| --- | --- | --- | --- |
| The action itself | 86% | 90% | 85% |
| Rule processes | 99% | 99% | 99% |
| Passes | 85% | 88% | 85% |
| Lists of legal actions | 99% | 99% | 98% |
| Payments for a card, random agent | 92% | 96% | 87% |

The rest is mostly triggers, Summons and what resolves from the stack, which phase 4
moves.

**Speed, compiled.** Time per game against `main`, both with a tuned build, measured
at the same time with a core for each process. Short games are medians of three runs
of 150 games; the others are one run of 10 to 500 games. The last column comes from a
separate run of the original version and this one on the same games (one run each,
with 5 games for ISMCTS50).

| Players | `main` | On the block | Faster | Than the original |
| --- | --- | --- | --- | --- |
| ISMCTS10 v snapshot | 3.53 s | 2.29 s | **1.54x** | **8.1x** |
| ISMCTS50 v snapshot | 15.9 s | 10.4 s | **1.53x** | **9.0x** |
| ISMCTS50, heuristic sub-decisions | 18.0 s | 13.5 s | **1.33x** | **8.2x** |
| ISMCTS50 v2, arm A2 | 14.7 s | 11.4 s | **1.28x** | |
| ISMCTS50 v2, arm A3 | 6.56 s | 5.07 s | **1.29x** | |
| random v random | 25.1 ms | 16.1 ms | **1.56x** | **6.6x** |
| random, heuristic sub-decisions | 27.1 ms | 19.3 ms | **1.40x** | **6.2x** |
| snapshot v snapshot | 23.7 ms | 18.2 ms | **1.30x** | **3.8x** |
| snapshot, heuristic sub-decisions | 23.0 ms | 18.0 ms | **1.28x** | **3.6x** |
| network v snapshot | 92 ms | 83 ms | 1.10x | 2.1x |
| guided ISMCTS50 v snapshot | 7.12 s | 6.71 s | 1.06x | 2.3x |

A process needs up to 3 MB more. These are the gains that the plan expected after this
phase: 8x to 10x for ISMCTS50, 6x to 7x for random and 3.7x for snapshot games.

The block stays valid from move to move only while nothing else touches the objects.
Searches already promised that for their copies. `play_game`, which plays the games of
the benchmarks, ladders and training, now promises it for the live game too. The
engine then also stops checking each chosen action, which policies pick from its own
legal actions. Without this promise, random games gain 7% and snapshot games 4%. That
is what other users of the environment get, unless they set `trusted` as well.

**The plain Python engine does not gain.** It takes 1.2 to 1.4 times as long on the
block, so it stays on the objects, with the same time as before or a little less:

| Players | `main` | Objects | Block | Block instead of objects |
| --- | --- | --- | --- | --- |
| random v random | 40.5 ms | 36.3 ms | 50.6 ms | 1.4x as long |
| snapshot v snapshot | 30.1 ms | 27.1 ms | 33.2 ms | 1.2x as long |
| ISMCTS10 v snapshot | 4.97 s | 4.95 s | 6.83 s | 1.4x as long |

The rules themselves are about twice as fast on the block in plain Python too
([phase 0](#phase-0-result)). But of the 470 µs for a move in a random game, bringing
block and objects up to date takes about 120 µs and the steps that the engine still
plays 105 µs, more than the rules save. `CRYSTALVISION_BLOCK_PLAY` (`auto`, `on`,
`off`) chooses; `auto` means on with the compiled engine only.

**Exactness.**

| Check | Size | Different |
| --- | --- | --- |
| Traced games against `main`, compiled engine | 950 games, 2,666 searches | **0** |
| Traced games against `main`, Python engine, block off and on | 1,850 games | **0** |
| Every move on the engine and on the block, new random and snapshot games | 896,745 moves | **0** |
| The same for ISMCTS10 games, simulated moves included | 3,252,086 moves | **0** |
| The same for random decks from all sets | 3,600 games, 387,239 moves | **0** |

The numbers are for the final version. On the way, these checks found four rare
mistakes. The rarest showed up once in over a million moves of searches: Lann
(1-027H) still limits who may block his party after he has left it. All four are
fixed and have tests. A still rarer one cannot be ruled out;
`CRYSTALVISION_BLOCK_PLAY=off` plays without the block. Earlier phases only checked
decks with cards of Opus I. The shadow check now also has the workload `any`: random
decks from all sets.

**What is left.** In a search, triggers, Summons and abilities on the engine take
about 38% of the time (18% is in Lua), answers to the block's questions 11%, and
keeping block and objects in step 15%. All three shrink with every rule that moves to
the block, which is phases 3 and 4. The players of live games still read objects,
which is phase 5.

```bash
python -m crystalvision.simulation.engine.flat.shadow --workloads any --games 200
CRYSTALVISION_BLOCK_PLAY=off python -m crystalvision.simulation.learning.bench time
```

### Phase 3 result

What surrounds a move now runs on the block as well. `rules.py` and `abilities.py` are
unchanged.

- **Random moves.** The rollouts of a search, and games of two random policies,
  choose, pay and play on the block. They draw the same random numbers as before.
- **Objects on demand.** A game's objects are brought up to date when somebody asks
  the environment for `env.game`, not after every move. A rollout never asks.
- **Payments.** The block now also finds those of the heuristic agent, for abilities,
  and for cards whose cost the board changes.
- **End of turn.** Effects that end with the turn end on the block. They were behind
  nine of ten turns that the engine had to finish.
- **Copies.** Those between block and objects only take what is in use. Those for a
  simulation leave out what it never reads.
- **Log and state digest.** Both are written by compiled code.
- **Snapshot players** no longer value a move that is the only legal one, or count
  cards for a report that nobody gets. A game with a logger still records both.

| Steps played on the block | Random, phase 2 | Now | Snapshot, phase 2 | Now |
| --- | --- | --- | --- | --- |
| The action itself | 86% | 87% | 90% | 90% |
| Passes | 85% | 87% | 88% | 90% |
| Payments (now also for abilities and the heuristic agent) | 92% | over 99% | 96% | over 99% |

**Speed, compiled.** Time per game against `main` (phase 2) and the original, all on
the same games, with tuned builds and a core for each process. Random and snapshot
games are medians of five runs of 150 games. The others are medians of three runs of 5
games (ISMCTS10: 10, network: 150), and one run for the original.

| Players | Original | `main` | Now | Than `main` | Than the original |
| --- | --- | --- | --- | --- | --- |
| ISMCTS10 v snapshot | 20.2 s | 2.53 s | 1.91 s | **1.33x** | **10.6x** |
| ISMCTS50 v snapshot | 108 s | 12.5 s | 9.43 s | **1.32x** | **11.5x** |
| ISMCTS50, heuristic sub-decisions | 136 s | 17.9 s | 11.7 s | **1.53x** | **11.7x** |
| ISMCTS50 v2, arm A2 | | 11.1 s | 8.97 s | **1.24x** | |
| ISMCTS50 v2, arm A3 | | 4.36 s | 3.39 s | **1.29x** | |
| random v random | 124 ms | 17.9 ms | 11.5 ms | **1.56x** | **10.8x** |
| random, heuristic sub-decisions | 133 ms | 20.9 ms | 12.8 ms | **1.63x** | **10.4x** |
| snapshot v snapshot | 73.7 ms | 19.2 ms | 10.9 ms | **1.76x** | **6.8x** |
| snapshot, heuristic sub-decisions | 70.6 ms | 19.9 ms | 11.7 ms | **1.70x** | **6.0x** |
| network v snapshot | 224 ms | 107 ms | 99.5 ms | 1.08x | 2.3x |
| guided ISMCTS50 v snapshot | 17.2 s | 7.15 s | 6.57 s | 1.09x | 2.6x |

Other runs of the same comparison gave 9.5x to 10.8x for random games, 6.0x to 6.8x
for snapshot games and 10.6x to 11.7x for searches.

Searches and random games are now past 10x. That is still less than the plan expected
of this phase (15x to 20x for searches, 11x to 15x for random and 7x to 8x for snapshot
games). It counted on everything that applies an action. But a step with a card script
is still played by the engine as a whole, with its payment, targets and triggers.
These steps come with phase 4.

Command-line games (6.1x), recorded games (4.6x) and replays (4.1x) hardly gain. They
call `Game.apply` themselves and so stay on the objects. Compiled digests make recorded
games and replays about 1.06x faster.

**Memory.** Little changes, and it stays far from a tenth. A process needs 64 to 73 MB
instead of the 134 to 181 MB of the original, **2.1x to 2.5x** less. A game in progress
takes 149 KB, against 172 KB on `main` and 285 KB for the original, **1.9x** less.
[More about that](#memory) is below.

**The plain Python engine** still plays on objects by default. It is as fast as on
`main`, and 1.1x to 1.3x faster in snapshot games.

**Exactness.**

| Check | Size | Different |
| --- | --- | --- |
| Traced games against `main`, compiled engine | 950 games, 2,666 searches | **0** |
| Traced games against `main`, Python engine, block off and on | 1,800 games, 2,180 searches | **0** |
| Every move on the engine and on the block, new random and snapshot games | 840,275 moves | **0** |
| The same for ISMCTS10 games, simulated moves included | 3,907,974 moves | **0** |
| The same for random decks from all sets | 3,600 games, 388,587 moves | **0** |

All of them ran on the final version. The last three rows now compare whole payments,
not only which cards pay. New random games were in addition played out a second time in
one go and compared at the end. The full test suite passes on both engines.

**What is left.** In a search, about half of the time goes to steps that the engine
plays because of a card script (half of that is Lua), 14% to keeping block and objects
in step, 10% to the code around the block, and 5% each to copies and to the search
itself. The first two shrink in phase 4. In snapshot games, the features of the player
take about 40%, which is phase 5.

### Other kinds of games

| Kind | Before the rewrite | After the rewrite |
| --- | --- | --- |
| Recorded game | 4.0x | 16–29x (phase 3 writes the state digests in Cython) |
| Verified replay | 3.8x | 15–27x |
| Human game, command line | 5.7x | at least 15x for the engine's part |
| Human game, pygame frame | 19x | same; drawing is the rest |
| Network v snapshot, exact | 1.8x | **about 2.5x at most** |
| Guided search v snapshot, exact | 2.1x | **about 3.3x at most** |
| Network v snapshot, batched | 2.7x | about 10–16x |
| Guided search v snapshot, batched | 5x | about 7.5–13x |

The network alone takes 104 of 157 ms in a network game. Exact results need the
same one-at-a-time calculation on the CPU, so the engine cannot help there.
Batching is already in PR #131, but it changes the last digits of the network's
output: 1 of 430 moves differed.

### Memory

| | Original | Today | After the rewrite |
| --- | --- | --- | --- |
| One live game | 285 KB | 149 KB | about 15–25 KB (**11–19x**) |
| One process without a network | 132–181 MB | 58–71 MB | about 50–60 MB (**about 3x**) |
| Extra worker in a pool (private) | 50–60 MB | 15–16 MB | about the same |

- A live game keeps its objects next to the block until nothing needs them. Until
  then it takes more, not less: it was 103 KB before phase 2. Of the 149 KB, the block
  and what belongs to it take about 45, and script objects that wait for Lua's garbage
  collector 37. The rest is the state, the cards of the decks, the log and the random
  generators. All of that shrinks in phases 5 and 6.
- A process cannot get 10x smaller while it uses Python (11 MB), numpy (14 MB),
  gymnasium (11 MB) and the card database (5 MB). A server that skips numpy and
  gymnasium could save about 25 MB of that.

### Checks in every phase

- All 460 traced games match `main` in every decision, state digest and search
  statistic, under `PYTHONHASHSEED` 0 and 2, on the compiled and the Python
  engine.
- The full test suite passes on both engines. Tests are not changed to fit.
- A **shadow check**, new in phase 0, runs old and new code on the same state and
  stops at the first difference. It also covers rare rules, over thousands of
  extra games.
- The core also plays the games as plain Python, which stops at a position outside
  an array. C does not.
- No workload may get slower than in the phase before.

### Risks

| Risk | What limits it |
| --- | --- |
| Applying actions gains less than assumed | Measured in phase 0, before the large work |
| Rare rules (8% of points in the prototype) hide differences | Shadow check; anything not yet moved uses the old code |
| A bug in raw memory access corrupts a game | Limits checked on every write; the same games in plain Python, which checks positions |
| Going back to the objects costs more than it saves | It only happens around a step that the block cannot play; phase 2 measured whole games with and without the block |
| Rule or card changes at the same time cause conflicts | Short phases; see question 4 |
| PR #130 (#121) also changes `ismcts.py` | Merge it before phase 5 |

## Games per server process

| | Today (measured) | After the rewrite (estimate) |
| --- | --- | --- |
| Random decisions per second, one process | 2,819 | 8,000–16,000 |
| Memory for 1,000 live games | about 100 MB | about 25 MB |
| CPU for 1,000 human games, one decision per 5 s each | about 7% of a core | about 2% of a core |
| One ISMCTS50 bot move | about 1 s | about 0.2–0.3 s |
| Games per core against an ISMCTS50 bot that moves every 5 s | about 3–5 | about 10–20 |

- **Human games:** plan for 1,000 per process. By CPU and memory 10,000 would
  fit after the rewrite, but then one crash ends more games. PR #131 can already
  carry 1,000, so a server for human games does not have to wait.
- **Bot games:** searches set the limit. They belong in separate worker
  processes, so that human games never wait for them.

These figures cover the engine only, not connections or storage.

## 5. PR #131

Merged first, as the base, on 26 December 2026. The rewrite uses its translator,
build, engine switch, cached builds and trace tools in every phase. It was also
useful at once: searches are about 5x faster than the original.

Some of it is replaced later, mainly the compiled object classes. That is a small
part.

Its full-size benchmarks are in [speed.md](speed.md).

## Decisions

The owner accepted all five recommendations on 25 December 2026:

1. The rewrite starts with phase 0 and its go/no-go measurement.
2. PR #131 is merged first, after its full-size benchmarks.
3. Network players may use batching on the GPU in ladders and training. Exact play
   stays the default, and registered experiments stay exact.
4. `rules.py` and `abilities.py` do not change during phases 1 to 4. New card
   scripts can go on.
5. About 3x less memory per process is enough, with more than 10x per live game.
