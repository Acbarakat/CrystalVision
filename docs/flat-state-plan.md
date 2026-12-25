# Plan: a flat game state, to reach 10x (issue #128)

Goal: every kind of game takes a tenth of the time of the original version
(f987977), and the same seeds still give identical results. This is a plan. Only
a small prototype exists, and no rewrite has started.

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
  projections. The largest unknown is how much faster *applying* an action gets,
  so phase 0 measures that before the large work starts.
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

**One block per game.** An `array('i')` of 32-bit integers, about 7 to 10 KB. It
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

**Python objects become views.** `Permanent`, `PlayerState` and the zones keep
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

[The prototype](flat-state-prototype/) covers copying and legal actions only. It
loads the state at every priority point of 24 random and snapshot games, for both
seats, and compares its list with the engine's.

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
machine. The command is at the top of `check.py`. **Not measured:** applying actions, payments, card scripts and the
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
| 1 | State moves into the block; objects become views | 5–6x | 4x | 2.8x | 4–6 h |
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

### Other kinds of games

| Kind | Today | After the rewrite |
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
| One live game | 285 KB | 103 KB | about 15–25 KB (**11–19x**) |
| One process without a network | 132–181 MB | 58–71 MB | about 50–60 MB (**about 3x**) |
| Extra worker in a pool (private) | 50–60 MB | 15–16 MB | about the same |

- By phase, a live game's state, log and random generator (about 40 of the
  103 KB) shrink in phases 1 and 3. Action objects and environment data go in
  phases 2, 5 and 6.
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
- The test suite also runs on a build with bounds checks.
- No workload may get slower than in the phase before.

### Risks

| Risk | What limits it |
| --- | --- |
| Applying actions gains less than assumed | Measured in phase 0, before the large work |
| Rare rules (8% of points in the prototype) hide differences | Shadow check; anything not yet moved uses the old code |
| A bug in raw memory access corrupts a game | Limits checked on every write; test run with bounds checks |
| Views make the Python fallback slower in phases 1 and 2 | Measured per phase; the phase is not finished until that is fixed |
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

**Merge it first, as the base.** The rewrite uses its translator, build, engine
switch, cached builds and trace tools in every phase. It is also useful now:
searches are about 5x faster than the original. Folding it into the rewrite would
delay that and make one very large review.

Some of it is replaced later, mainly the compiled object classes. That is a small
part.

Still open on #131: the full-size before/after benchmarks. The current numbers
come from small runs on a busy machine. They need the whole machine, so they can
only run after the #121 experiment ends, around 14:30 PST on 26 December.

## Questions for the owner

1. **Start the rewrite with phase 0 and its go/no-go measurement?** I recommend
   yes.
2. **Merge PR #131 first, after its full-size benchmarks?** I recommend yes. If
   so, may I run them when #121 ends and mark the PR ready?
3. **May network players use batching to reach 10x?** Without it they stay at
   about 2.5x to 3.3x. I recommend allowing it for ladders and training, and
   keeping exact play as the default.
4. **Can rule changes pause during phases 1 to 4?** New card scripts can go on.
   I recommend a pause for changes to `rules.py` and `abilities.py` only.
5. **Is about 3x less memory per process enough, with more than 10x per live
   game?** Going further would mean dropping numpy and gymnasium from game
   processes.
