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
too, and searches and random games pass 10x. With [phase 4](#phase-4-result), most card
scripts run on the block: searches are about 50x faster than the original and random
games about 40x. With [phase 5](#phase-5-result), snapshot games, recorded games, replays
and command-line games pass 10x too. With [phase 6](#phase-6-result), a game that waits
for its next move takes 6.5 to 12 KB instead of 285, and a server plays thousands
of games in one process or several. That was the last phase.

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
- **What will not reach 10x.** Memory of a whole process; memory per live game gets there.
  Games with a network player were not expected to, because the network itself takes most
  of the time. They did in the end, with [a compiled network](#network-players).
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

### Phase 4 result

Most of what the cards do now happens on the block. `rules.py` and `abilities.py` are
unchanged.

- **Programs from the Lua scripts.** The Lua files stay the only source of what a card
  does. `lua.py` reads a script, `programs.py` turns each of its functions into a
  program of numbers, and compiled code runs that. 739 of the 971 functions have a
  program. The others run in Lua as before, so a new script always works. It is only
  slower while it uses something that `programs.py` does not know.
- **Field abilities as rows.** What a script says in a table (power, keywords,
  protection, damage and costs) becomes rows of the printing table. The block nearly
  never has to ask the engine about them any more.
- **What surrounds them.** The stack, auto-abilities, EX Bursts, choosing targets,
  effects that end with the turn, and everything that happens as a permanent leaves the
  field are on the block.
- **`core.py` is five files now:** `board.py`, `core.py`, `damage.py`, `effects.py` and
  `turns.py`.

| Steps played on the block | Random, phase 3 | Now | Snapshot, phase 3 | Now | Decks from all sets, now |
| --- | --- | --- | --- | --- | --- |
| The action itself | 87% | over 99% | 90% | over 99% | 97% |
| Passes | 87% | over 99% | 90% | over 99% | 96% |
| Rule processes, lists of legal actions, payments | 99% | over 99% | 99% | over 99% | 99% |

**Speed, compiled.** Time per game with tuned builds and a core for each process, on the
same games. The times for `main` (phase 3) and now are medians of three runs, of 750
random or snapshot games, 10 ISMCTS10, 150 network and 5 other games. The last column
comes from one more run together with the original.

| Players | Original | `main` | Now | Than `main` | Than the original |
| --- | --- | --- | --- | --- | --- |
| ISMCTS10 v snapshot | 19.7 s | 1.96 s | 0.43 s | **4.6x** | **52x** |
| ISMCTS50 v snapshot | 101 s | 9.65 s | 1.98 s | **4.9x** | **54x** |
| ISMCTS50, heuristic sub-decisions | 127 s | 11.9 s | 2.47 s | **4.8x** | **52x** |
| ISMCTS50 v2, arm A2 | | 8.71 s | 5.82 s | **1.50x** | |
| ISMCTS50 v2, arm A3 | | 3.40 s | 1.53 s | **2.2x** | |
| random v random | 119 ms | 13.4 ms | 2.8 ms | **4.8x** | **41x** |
| random, heuristic sub-decisions | 137 ms | 13.5 ms | 2.9 ms | **4.7x** | **47x** |
| snapshot v snapshot | 78.8 ms | 12.7 ms | 8.4 ms | **1.51x** | **9.4x** |
| snapshot, heuristic sub-decisions | 73.3 ms | 13.4 ms | 8.4 ms | **1.60x** | **8.7x** |
| network v snapshot | 207 ms | 104 ms | 93.9 ms | 1.10x | 2.4x |
| guided ISMCTS50 v snapshot | 14.8 s | 7.24 s | 6.79 s | 1.07x | 2.3x |

Searches and random games gain far more than the plan expected of this phase (17x to 28x
and 14x to 22x). It assumed that a function of a card gets twice as fast. But as long as
Lua ran, a game had to go to the objects and back for each of them, and that is gone too.
Snapshot games are where the plan expected them (7x to 10x). They and arms A2 and A3
compute their features from objects, which is phase 5.

100 games in one process, moved in turn with random moves, now make 7,000 decisions per
second instead of 4,900. Command-line games, recorded games, replays and frames take as
long as on `main`: they play on objects.

**The plain Python engine** still plays on objects, and is as fast as on `main`. On the
block it is now 1.1x faster in random games and searches, but 1.15x slower in snapshot
games, so `auto` still means on with the compiled engine only.

**Memory.** A process needs 68 to 73 MB, up to 6 MB more than on `main`: machine code,
programs and rows. That is **1.9x to 2.5x** less than the original. A game in progress
takes 141 KB instead of 149 KB, **2.0x** less than the original. That is still objects
and block side by side, which phases 5 and 6 can end.

**Exactness.**

| Check | Size | Different |
| --- | --- | --- |
| Traced games against `main`, compiled engine | 950 games, 2,666 searches | **0** |
| Traced games against `main`, Python engine, block off and on | 1,800 games, 2,180 searches | **0** |
| Every move on the engine and on the block, new random and snapshot games | 898,956 moves | **0** |
| The same for ISMCTS10 games, simulated moves included | 3,247,016 moves | **0** |
| The same for random decks from all sets | 3,600 games, 387,090 moves | **0** |
| The same for boards that suit each card with a script | 6,000 games, 106,063 moves | **0** |

All of them ran on the final version of the rules. The full test suite passes on both
engines.

Random games seldom bring together what a card needs, so the shadow check has a new
workload, `cards`: every card with a script, one after the other, each on a board that
suits it. In 3,000 of these games, 710 of the 739 programs ran. It found one difference
that is on `main` too: two cards of one name can stay on the field if one of them cannot
be broken, and the block did not look at them again when the next card entered. That is
fixed and has a test. A second new test compares the rows of every card with the
engine's own answers.

```bash
python -m crystalvision.simulation.engine.flat.shadow --workloads cards --games 1000
```

**The two known bugs.**

- #136 (a search deletes another copy of the card) does not happen in games any more:
  since #73 every copy in a deck is an object of its own. It only shows when a test puts
  one object into a zone twice. A new test keeps it that way.
- #134 (2-077L stops a game under heuristic targeting) is still there. Its cause is in
  `abilities.py`, which stays frozen until this phase is over.

**What is left.** In a search, a quarter of the time goes to copies, 15% to the code
around the block, 12% to keeping block and objects in step, and 10% each to listing
actions and to the search itself. Lua takes under 2%. In snapshot games, all moves
together take a fifth of the time. The features of the player take a quarter, and
bringing the objects up to date for them an eighth. That is phase 5. With decks from all
sets, 4% of the steps still go to the engine. Most of these come from cards that become
Forwards, look at the top of the deck, or choose cards in the Break Zone.

### Phase 5 result

What surrounds the moves is on numbers now too. `rules.py` and `abilities.py` are
unchanged.

- **Features from the block.** `facts.py` reads the features of a position, and of every
  legal action in it, from the block. Snapshot players and arms A2 and A3 value and play
  their actions by number, so most actions of a game never become objects.
- **Command-line games.** `engine/loop.py` plays a game between two agents on the block.
  `simulate.py` and replays use it, and any other program can.
- **Recorded games and replays.** A recorder notes the choices that the block makes, and
  a replay feeds them back to it. Records are the same to the last byte.
- **State digests.** A digest hashes a text of 17 KB. Only the zones, permanents and
  fields that changed are written again.

**Speed, compiled.** Time per game with tuned builds and a core for each process, on the
same games. The times for `main` (phase 4) and now are medians, mostly of three
to nine runs, of 750 random or snapshot games, 100 network, 10 ISMCTS10 and 5 other games.
The last column comes from separate runs of the original and this version side by side.
The times of the original for searches and network players are those of phase 4.

| Players | Original | `main` | Now | Than `main` | Than the original |
| --- | --- | --- | --- | --- | --- |
| ISMCTS10 v snapshot | 19.7 s | 0.42 s | 0.42 s | same | 44x |
| ISMCTS50 v snapshot | 101 s | 2.10 s | 2.03 s | same | 45x |
| ISMCTS50, heuristic sub-decisions | 127 s | 2.45 s | 2.42 s | same | 46x |
| ISMCTS50 v2, arm A2 | | 5.08 s | 3.71 s | **1.4x** | |
| ISMCTS50 v2, arm A3 | | 1.61 s | 1.63 s | same | |
| random v random | 127 ms | 3.0 ms | 3.0 ms | same | 41x |
| random, heuristic sub-decisions | 134 ms | 3.1 ms | 3.0 ms | same | 39x |
| snapshot v snapshot | 81.9 ms | 8.6 ms | 4.9 ms | **1.76x** | **16x** |
| snapshot, heuristic sub-decisions | 80.4 ms | 8.6 ms | 5.2 ms | **1.65x** | **15x** |
| network v snapshot | 207 ms | 97 ms | 99 ms | same | 2.4x |
| guided ISMCTS50 v snapshot | 14.8 s | 6.12 s | 6.04 s | same | 2.3x |

"Same" is a difference of at most 4%, which is less than that between two runs. Searches
are as fast as on `main`, but next to the original they came out at 44x to 46x this time,
not at the 52x to 54x of phase 4. That ratio depends on how busy the machine is.

| Loop | Original | `main` | Now | Than `main` | Than the original |
| --- | --- | --- | --- | --- | --- |
| Command-line game, two `RandomAgent` seats | 113 ms | 23.1 ms | 2.4 ms | **9.5x** | **47x** |
| The same game, recorded | 238 ms | 61.3 ms | 21.0 ms | **2.9x** | **11x** |
| Verified replay of the record | 218 ms | 53.8 ms | 21.4 ms | **2.5x** | **10x** |
| One pygame frame (`rgb_array`) | 149 ms | 13.2 ms | 11.9 ms | same | 13x |

Every kind of game without a network is now at least 10x faster than the original.
Snapshot games are where the plan expected them (10x to 20x), and command-line games are
well past it (15x). Recorded games reach 11x and replays 10x, not the 15x of the plan. Three
quarters of their time goes to state digests, one after each step. SHA-256 alone takes a
quarter, and what it hashes cannot change without making old records unreadable. The
objects have to follow the block for each digest too. Arm A2 gains because it values
every position with features.

**The plain Python engine** is as fast as on `main` in all of these games.

**Memory** is what it was: a process needs 66 to 74 MB (**1.9x to 2.5x** less than
the original) and a game in progress 142 KB (**2.0x** less). Objects and block still
exist side by side. That is phase 6.

**Exactness.**

| Check | Size | Different |
| --- | --- | --- |
| Traced games against `main`, compiled engine | 950 games, 2,666 searches | **0** |
| Traced games against `main`, Python engine, block off and on | 1,800 games, 2,180 searches | **0** |
| Every move on the engine and on the block, new random and snapshot games | 745,137 moves | **0** |
| The same for ISMCTS10 games, simulated moves included | 3,320,867 moves | **0** |
| The same for random decks from all sets | 3,600 games, 387,308 moves | **0** |
| The same for boards that suit each card with a script | 6,000 games, 106,102 moves | **0** |
| Recorded games and replays, on the engine and on the block (new) | 1,200 games, 131,971 moves | **0** |
| Records against `main`, compared byte by byte | 400 games | **0** |
| Command-line runs against `main`: output and saved files | 90 seeds, 383 runs | **0** |

All of them ran on the final version of the code. The full test suite passes on both
engines. The shadow check has a new workload, `records`: games between random and heuristic
agents that are recorded, replayed, and compared with the engine's own record.

```bash
python -m crystalvision.simulation.engine.flat.shadow --workloads records --games 100
```

**Bugs.** The checks of this phase found two small faults of phase 4, which are on `main`
until this is merged. Both are fixed and have a test.

- **Effects on a Forward that has left.** Cloud gives +1000 power to each Forward that
  attacks. If the first member of a party was broken before that, the block did not
  remember its bonus. The opponent can still block the rest of the party, and features
  look at the power of that first member. So the value of the block was slightly wrong
  for snapshot players and arms A2 and A3. It was found once in 3,000 new random games
  and never in 3,000 snapshot games. The shadow check now compares everything about
  permanents that have left, as long as a battle, the stack or an ability refers to them.
- **Abilities that wait for a Forward to break** (Rygdea, Cid Raines) were lost if the
  block then had to leave a choice to the engine. That only happens without the
  `SeededSelectors` that all traced games and experiments use.

#134 (2-077L stopped a game under heuristic targeting) is an older bug in `abilities.py`.
It is fixed in a pull request of its own (#149).

**What is left.** Speed is where the plan wanted it, except with a network player, where
the network itself takes the time. Phase 6 is about memory and the server: a live game
that needs no objects, and the old code that nothing uses any more.

### Phase 6 result

Between two moves a game needs almost nothing, and a server can keep thousands of them.
`rules.py` and `abilities.py` are unchanged.

- **Games at rest** (`rest.py`). `env.rest()` keeps the numbers of the block as few
  bytes (about 430), a compressed log, and which cards there are. The state, the cards and
  the arrays go. When somebody plays on or asks for the game, it wakes up by itself and
  makes only the objects that are needed. Games share their card objects and arrays.
- **What the block cannot say stays.** In 12% to 18% of positions some permanents stay as
  objects, because of effects on them. With random decks from all sets, all objects stay
  in 3% of positions; with starter decks that did not happen.
- **A deep rest** also replaces each random generator (2.9 KB) by its seed and the number of
  draws, from which it is made again exactly.
- **A server** (`simulation/server`). `GameRegistry` keeps the games of one process, checks
  every request, and lets games rest. `GameServer` spreads them over several processes.
  [How to use them](speed.md#a-server-for-many-games).

**Memory of one game**, after 60 decisions, and for a new one:

| | Original | `main` | Now, in play | At rest | After waiting 2 s |
| --- | --- | --- | --- | --- | --- |
| Game in progress | 285 KB | 142 KB | 139 KB | 12 KB (**24x**) | 6.5 KB (**44x**) |
| New game | 54 KB | 94 KB | 91 KB | 9.7 KB (**5.6x**) | |

**Many games in one process**, stepped in turn. Memory is the process's own
(anonymous) memory. On `main` and before, a list of environments holds the games; now a
`GameRegistry` does.

| Live games | Original | `main` | Now | Decisions per second, original | `main` | Now |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 76 MB | 35 MB | 35 MB | 1,260 | 4,380 | 7,260 |
| 10 | 76 MB | 36 MB | 36 MB | 1,080 | 6,650 | **26,000** |
| 100 | 98 MB | 49 MB | 41 MB | 1,040 | 5,970 | 6,100 |
| 1,000 | 366 MB | 178 MB | **61 MB** | 1,010 | 6,070 | 5,090 |
| 10,000 | | | 211 MB | | | 2,400 |

The games themselves take 26 MB for 1,000 instead of 290 MB (**11x less**); the rest is the
process. All versions play the same games, move for move. With up to 16 games none has to
rest, and the server is faster than a list of environments because it plays random moves
on the block. With more games each move first wakes its game, which costs about 0.1 ms.
Then 1,000 games make 16% fewer decisions per second than on `main`, and 5.0x as many as
in the original. A larger `awake` avoids that and takes 0.14 MB for each game. With 10,000
games (8 decisions each, the others 60) most have waited for more than two seconds, so they
wake from a deep rest.

**A server with players outside**: 1,000 games against random policies, driven by one thread
that sends the requests of all games together.

| Processes | Requests per second | Decisions per second | Memory per process | All processes together |
| --- | --- | --- | --- | --- |
| 1 | 6,000 | 4,000 | 37 MB | 103 MB |
| 2 | 11,500 | 7,700 | 25 MB | 118 MB |
| 4 | 20,700 | 13,900 | 18 MB | 140 MB |

All of them play the same games. "All processes together" includes the one that sends the
requests and counts shared memory once. A single request on its own takes about 0.5 ms
there and back.

**Everything else** is about as fast as before. Time per game with tuned builds, medians
of 3 to 10 runs:

| Players | `main` | Now |
| --- | --- | --- |
| ISMCTS10 v snapshot | 0.37 s | 0.38 s |
| ISMCTS50 v snapshot | 1.69 s | 1.76 s |
| ISMCTS50, heuristic sub-decisions | 1.82 s | 1.85 s |
| ISMCTS50 v2, arm A2 | 3.78 s | 3.78 s |
| ISMCTS50 v2, arm A3 | 1.83 s | 1.77 s |
| random v random | 2.9 ms | 2.8 ms |
| random, heuristic sub-decisions | 3.0 ms | 3.0 ms |
| snapshot v snapshot | 5.1 ms | 4.9 ms |
| snapshot, heuristic sub-decisions | 5.1 ms | 5.2 ms |
| network v snapshot | 90 ms | 92 ms |
| guided ISMCTS50 v snapshot | 8.0 s | 8.1 s |

ISMCTS10 and ISMCTS50 searches came out 2% to 4% slower. Runs of one version differ
by up to 8%, so that may be chance. Command-line games, recorded games, replays and frames
take the same time as on `main`.

**Exactness.** In the shadow check, the game on the block now rests before 30% of its
moves, half of the time deeply, while the engine plays the same game without a rest.

| Check | Size | Different |
| --- | --- | --- |
| Traced games against `main`, compiled engine | 950 games, 2,666 searches | **0** |
| Traced games against `main`, Python engine, block off and on | 1,800 games, 2,180 searches | **0** |
| Every move on the engine and on the block, for eight kinds of games | 3,649,926 moves, 1,151,728 rests | **0** |
| Recorded games against `main`, every digest | 200 games | **0** |
| Command-line runs against `main`: output and saved files | 30 seeds, 128 runs | **0** |
| Games of a server against the same games alone | in the test suite | **0** |

The full test suite passes on both engines.

**A bug that was there before.** An extra sweep over random decks from all sets found a
game that stopped with "The ability source cannot pay its dull cost". It is fixed and has a
test. Selphie dulls and sacrifices herself to use her ability. The block had paid that when
it found that it had to leave the ability to the engine, and it did not make her ready
again. This needs the compiled engine, a permanent that is the last one in its zone, and an
effect that the block leaves to the engine in the middle of a step. It happened in one of
about 7,000 games with such decks, and in none of the traced games. The numbers in the table
are from after the fix. The timings are from before it; it adds one comparison per permanent.

**What did not get smaller.** A process still needs about 35 MB of its own before its
first game, for Python, numpy, the card database and the engine. Its peak in each workload
is the same as on `main`: **1.9x to 2.5x** less than the original. A game takes its full
size while it is being played, and so does every game of a program that never calls `rest`.

**What is left.** A network protocol, a view for each player that hides what the other one
knows, and storage are part of #23. Choices while an effect resolves are still made by the
sub-decision policy, for players outside too. No old code could go: the plain Python engine,
the window and the moves that the block cannot play still use all of it.

### Network players

The plan left them out: torch took 61% to 68% of the time in their games, and only batching on
a GPU, which can change a move, seemed to help. After phase 6 they were measured part by part.
`rules.py` and `abilities.py` are unchanged.

| Part of a game on `main` | network v snapshot | guided ISMCTS50 v snapshot |
| --- | --- | --- |
| The network (torch) | 68% | 61% |
| Building its input | 13% | 11% |
| Batches and tensors | 5.5% | 5% |
| The game itself, and the search | 9% | 19.5% |

- **The network** (`learning/_forward.pyx`). More than 90% of the time in torch was the fixed
  cost of starting each operation, not arithmetic. The compiled network does the same
  additions and multiplications in the same order as torch, so
  [every bit is the same](speed.md#the-compiled-network). One position takes 0.18 ms instead of
  about 2 ms. Side by side it takes 0.13 ms, because the kernels of torch work on six rows
  at a time, and rows of several positions can share them.
- **Its input** comes from the block (`encoder.encode_position`), in three packed arrays that
  the network, a batch or a server take as they are. NumPy arrays are made only when somebody
  asks for them.
- **Searches** (all of them, not only guided ones) copy only the block. A copy that never
  needed objects is used again for the next simulation. Random generators are made when
  something draws from them. Actions have numbers in the tree instead of tuples.
- **Several positions at once.** In one round of Gumbel's method, each action at the root has
  simulations that do not depend on those of the others. They take turns, so the network gets
  up to eight positions at a time. The tree is the same.
- **Batching on a GPU.** Batched games are greenlets instead of threads, one half plays while
  the GPU works for the other half, and a batch is one piece of memory all the way.

| Time per game | Original | `main` | Now | Faster than original |
| --- | --- | --- | --- | --- |
| network v snapshot, exact | 201 ms | 72 to 82 ms | 12 ms | **17x** |
| guided ISMCTS50 v snapshot, exact | 17.0 s | 5.8 s | 0.67 s | **25x** |
| network v snapshot, batched, one process | | 56 ms | 11 ms | 18x |
| guided ISMCTS50 v snapshot, batched, one process | | 2.9 s | 0.70 s | about 29x |
| Memory of an exact process | 730 to 747 MB | 670 to 681 MB | 73 to 76 MB | **10x less** |

These are from an idle machine, with builds that are not tuned. The batched guided games are
other ones than the exact ones; on the same games exact play takes 0.81 s. A second
measurement, with tuned builds that took turns on one core while the computer was in use,
gave 17x and 26x. Searches without a network
became 1.1x to 1.4x faster than on `main`; random and snapshot games stayed as they were.
Those two were only measured on the busy computer, so they are rough.

**Exactness.**

| Check | Size | Different |
| --- | --- | --- |
| Traced games against `main`, compiled engine, block on and off | 1,900 games, 5,332 searches | **0** |
| Traced games against `main`, Python engine, block off and on | 1,900 games, 5,332 searches | **0** |
| More games against `main`, compiled engine: results and search statistics | 6,675 games, 175 of them with a search | **0** |
| Compiled network against torch, every bit, alone and side by side | 192 positions in each build | **0** |
| Input from the block against input from the objects, random decks from all sets | 79,182 positions | **0** |
| Every move on the engine and on the block | 79,133 moves | **0** |

The full test suite passes on both engines.

**What the GPU adds now.** Little: about a tenth of the time in a guided search, nothing with
a raw network ([table](speed.md#batched-network-players-opt-in)). Of the 0.45 ms that a
position of a guided search costs, about 0.13 ms are the network, and a batch still has to be
packed, sent and read. The rest is the game and the search, spread over many small parts:
the input, the moves, the copies and the tree.

**A bug that was there before.** When the block has to leave a step to the engine, it takes
back what it did. The compiled engine did not bring back the entries of break watches ("when
it is put into the Break Zone this turn") that the step had changed. No checked game showed
it; it is fixed, and copies that are used again rely on that.

### Other kinds of games

| Kind | Before the rewrite | Planned | Now |
| --- | --- | --- | --- |
| Recorded game | 4.0x | 16–29x | **11x** |
| Verified replay | 3.8x | 15–27x | **10x** |
| Human game, command line | 5.7x | at least 15x for the engine's part | **47x** |
| Human game, pygame frame | 19x | same; drawing is the rest | unchanged; 13x when measured again |
| Network v snapshot, exact | 1.8x | **about 2.5x at most** | **17x** ([after phase 6](#network-players)) |
| Guided search v snapshot, exact | 2.1x | **about 3.3x at most** | **25x** |
| Network v snapshot, batched | 2.7x | about 10–16x | 18x |
| Guided search v snapshot, batched | 5x | about 7.5–13x | about 29x |

The limits for exact play assumed that torch has to do the arithmetic. Batching changes the
last digits of the network's output: 1 of 430 moves differed.

### Memory

| | Original | Planned | Now (phase 6) |
| --- | --- | --- | --- |
| One live game | 285 KB | about 15–25 KB (11–19x) | 6.5–12 KB between moves (**24–44x**), 139 KB in play |
| One process without a network | 132–181 MB | about 50–60 MB (about 3x) | 66–74 MB (**1.9–2.5x**) |
| Extra worker in a pool (private) | 50–60 MB | about the same as before (15–16 MB) | 15–16 MB |

- A game in play has its objects next to the block: the block, the copy that says what has
  changed and the lists of actions take about 55 KB, the rest is the state, the cards, the
  log and the random generators. Between two moves none of that is needed.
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

| | PR #131 | Estimate of the plan | Now (phase 6) |
| --- | --- | --- | --- |
| Random decisions per second, one process | 2,819 | 8,000–16,000 | 5,000–6,000, or 26,000 with up to 16 games |
| Memory for 1,000 live games | about 100 MB | about 25 MB | about 26 MB (original: 290 MB) |
| CPU for 1,000 human games, one decision per 5 s each | about 7% of a core | about 2% of a core | 6% to 11% of a core, server included |
| One ISMCTS50 bot move, on average | about 1 s | about 0.2–0.3 s | about 0.07 s |
| Games per core against an ISMCTS50 bot that moves every 5 s | about 3–5 | about 10–20 | about 50 |

- **Human games:** plan for 1,000 per process. By CPU and memory 10,000 fit, but then
  one crash ends more games.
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
   stays the default, and registered experiments stay exact. *Changed on 27 December 2026,
   when [exact play had become almost as fast](#network-players): exact play everywhere, also in
   ladders and training. Batching stays as an option for who asks for it.*
4. `rules.py` and `abilities.py` do not change during phases 1 to 4. New card
   scripts can go on.
5. About 3x less memory per process is enough, with more than 10x per live game.
