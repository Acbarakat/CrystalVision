# Speed and memory of the simulation (issue #128)

For the same seeds, every game, every search and every saved record is identical
to the original version (f987977). The one exception is opt-in:
[batched network players](#batched-network-players-opt-in).

The target was a tenth of the time and a tenth of the memory. With the
[compiled engine](#the-compiled-engine) and [games on the block](#games-on-the-block)
every kind of game takes a tenth of the time or less. A game that waits for its next move
takes less than a tenth of the memory, and so do a ladder with a pool of workers and a
process with a network player. Training runs and single processes do not get there:

- searches without a network are **44x to 54x faster** (and a little more since that was
  measured), random games **39x to 41x**, linear-Q snapshot games **15x to 16x**, and
  rendered frames 13x;
- command-line games are **47x** faster, recorded games **11x** and replays **10x**;
- games with a network player are **17x** (raw network) and **25x** (guided search)
  faster on one CPU core, with the same moves. [Batching on a GPU](#batched-network-players-opt-in)
  adds little to that now;
- a game in progress takes **24x to 44x less memory** between two moves, and 2.1x less
  while it is played. A process with 1,000 games takes 61 MB instead of 366 MB;
- a ladder with 12 workers takes **10x less memory**, 70 to 87 MB in total, and **50x less**
  with network players. Training runs that play games take **7x less**;
- a process on its own takes **3.4x to 4.7x less**, 39 MB, and **13x less** with a network
  player, because it does not load torch any more. [A tenth is out of
  reach](#what-is-left-on-the-way-to-10x) without a network: Python alone takes 9 to 11 MB.

The changes before the compiled engine (#129) made games 1.6x to 2.8x faster, the
compiled engine and the smaller savings with it another 1.2x to 2.1x, and games on
the block 8x to 10x for searches and random games and 5x for snapshot games. Games with a
network player gained most from [the compiled network](#the-compiled-network).
[What is left](#what-is-left-on-the-way-to-10x) says what the rest would take.

## Results

Three versions played the same games on an otherwise idle machine (i7-5960X, 7
cores in WSL, Python 3.12.3):

- **original:** f987977, before any of this work;
- **before:** 24cd2ae, `main` just before the compiled engine;
- **now:** the compiled engine, tuned build, before games moved to the block. What
  that adds is measured in the plan, for [phase 2](flat-state-plan.md#phase-2-result),
  [phase 3](flat-state-plan.md#phase-3-result), [phase 4](flat-state-plan.md#phase-4-result),
  [phase 5](flat-state-plan.md#phase-5-result) and
  [phase 6](flat-state-plan.md#phase-6-result), and for
  [network players](flat-state-plan.md#network-players) after that. The numbers at the top
  include all of it, and so do the tables for memory and for pools.

Six processes ran at a time, each on a physical core of its own, with the
versions mixed. Short games are medians of three runs. Single runs were within
about 10% of the ratios shown.

### Games

| Players | Games | Time per game, original | Before | Now | Faster than original | Than before |
| --- | --- | --- | --- | --- | --- | --- |
| random v random | 150 | 115 ms | 47 ms | 25 ms | **4.5x** | 1.9x |
| random v random, heuristic sub-decisions | 150 | 125 ms | 52 ms | 26 ms | **4.8x** | 2.0x |
| snapshot v snapshot | 150 | 69 ms | 39 ms | 23 ms | **3.0x** | 1.7x |
| snapshot v snapshot, heuristic sub-decisions | 150 | 68 ms | 38 ms | 23 ms | **2.9x** | 1.7x |
| network (#122) v snapshot | 500 | 201 ms | 122 ms | 104 ms | **1.9x** | 1.2x |
| ISMCTS10 v snapshot | 10 | 17.7 s | 6.6 s | 3.5 s | **5.0x** | 1.9x |
| ISMCTS50 v snapshot | 10 | 87.1 s | 31.1 s | 15.5 s | **5.6x** | 2.0x |
| ISMCTS50 v snapshot, heuristic sub-decisions | 10 | 102.3 s | 37.3 s | 17.6 s | **5.8x** | 2.1x |
| ISMCTS50 v2, arm A2 (#121) v snapshot | 10 | | 27.2 s | 14.8 s | | 1.8x |
| ISMCTS50 v2, arm A3 (#121) v snapshot | 10 | | 12.5 s | 6.4 s | | 1.9x |
| guided ISMCTS50 (#122) v snapshot | 30 | 17.1 s | 8.8 s | 7.3 s | **2.4x** | 1.2x |

Peak memory (RSS) of one process that loads everything itself: the original, 15deea6
(`main` before the last savings), and now:

| Players | Original | 15deea6 | Now | Smaller than original |
| --- | --- | --- | --- | --- |
| random or snapshot | 134 MB | 71 MB | 40 MB | **3.4x** |
| ISMCTS10 | 144 MB | 69 MB | 39 MB | **3.7x** |
| ISMCTS50 | 179 MB | 71 MB | 39 MB | **4.6x** |
| ISMCTS50, heuristic sub-decisions | 182 MB | 72 MB | 39 MB | **4.7x** |
| ISMCTS50 v2, arms A1, A2 and A3 | | 73 MB | 39 MB | |
| network | 733 MB | 74 MB | 55 MB | **13x** |
| guided ISMCTS50 | 748 MB | 75 MB | 56 MB | **13x** |

Network players spent nearly all of their memory on torch, which they
[no longer load](#the-compiled-network). What they need on top of the others is numpy, the
weights and the features of the cards. Games are as fast as at 15deea6, and those of
snapshot players 1.5x faster.

Without a build, the same code runs on the Python engine: 1.7x to 3.6x faster
than the original, and 1.1x to 1.3x faster than before.

### Loops around the engine

| Loop | Original | Before | Now | Faster than original | Than before |
| --- | --- | --- | --- | --- | --- |
| Command-line game, two `RandomAgent` seats | 140 ms | 50 ms | 25 ms | **5.6x** | 2.0x |
| The same game, recorded | 278 ms | 108 ms | 63 ms | **4.4x** | 1.7x |
| Verified replay of the record | 227 ms | 95 ms | 56 ms | **4.1x** | 1.7x |
| One pygame frame (`rgb_array`) | 158 ms | 12 ms | 12 ms | **13x** | same |

### Many live games at once

Games stepped in turn with random moves, as a game server would. Memory is what
the process has to itself.

| Live games in one process | Decisions per second, original | Before | Now | Faster than original | Memory, original | Before | Now |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1277 | 1660 | 3035 | **2.4x** | 48 MB | 23 MB | 24 MB |
| 10 | 1025 | 1946 | 4440 | **4.3x** | 49 MB | 24 MB | 23 MB |
| 100 | 949 | 2383 | 4693 | **4.9x** | 71 MB | 35 MB | 34 MB |

On the block, and with a [server](#a-server-for-many-games) that keeps the games:

| Live games in one process | Decisions per second | Than original | Memory | Original |
| --- | --- | --- | --- | --- |
| 1 | 7,260 | 5.8x | 35 MB | 76 MB |
| 10 | 26,000 | 24x | 36 MB | 76 MB |
| 100 | 6,100 | 5.9x | 41 MB | 98 MB |
| 1,000 | 5,090 | 5.0x | 61 MB | 366 MB |

A game takes 12 KB of Python memory between two moves, and 6.5 KB once it has
waited for two seconds, instead of 285 KB. While it is played it has its objects and its
block, which is 139 KB.

### Experiments with a pool of workers

Small runs with 12 workers, each version alone on the whole machine: the
original, 15deea6 (`main` before [pools shared more](#what-a-pool-shares)), and now. Memory is
the highest total for all processes; shared pages count once (PSS). Every version played the
same games.

| Run | Memory, original | 15deea6 | Now | Smaller than original | Time, original | 15deea6 | Now |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ladder, random and snapshot, 6000 games | 719 MB | 323 MB | 70 MB | **10.3x** | 60 s | 5.0 s | 4.9 s |
| Ladder, ISMCTS10 and snapshot, 320 games | 935 MB | 294 MB | 87 MB | **10.7x** | 539 s | 11.1 s | 11.4 s |
| Ladder, network and snapshot, 2000 games | 4718 MB | 296 MB | 94 MB | **50x** | 40 s | 4.0 s | 4.5 s |
| Training, `phase_td` | 700 MB | 345 MB | 100 MB | **7.0x** | 128 s | 15 s | 15 s |
| Training data, `phase_distill --stages data` | 866 MB | 301 MB | 119 MB | **7.3x** | 524 s | 30 s | 30 s |

A worker has 3 to 6 MB to itself, instead of 47 to 360 MB. All of them together share
34 MB, and 41 MB in a training run, which needs numpy.

### What a pool shares

A forked worker has the memory of its parent, page by page (4 KB), until it writes to a
page. Python writes to what it only reads: every object has a count of its references. So
each worker soon had a copy of its own of nearly everything. `game_pool` now prepares the
parent before it forks:

1. It loads cards, scripts and weights, and plays a few short games. What the engine works
   out once per card is then there for all workers. No game depends on that.
2. All that the modules hold is marked as living for ever, which is Python's own way not to count
   references. The garbage collector leaves it alone too.
3. Free pieces between these objects are taken, and lists of free objects emptied, so that
   the objects of a game get pages of their own.
4. Machine code that only the start needed goes back to the system.

Lua's collector looks at young objects only for the same reason, and each game begins with
freeing the one before. Without the compiled engine only part of this happens.

## How to measure

```bash
export PYTHONHASHSEED=0 SDL_VIDEODRIVER=dummy PYTHONPATH=.
python -m crystalvision.simulation.learning.bench time --workloads ismcts10 --workers 3
python -m crystalvision.simulation.learning.bench loops
python -m crystalvision.simulation.learning.bench many --counts 1 10 100
python -m crystalvision.simulation.learning.bench many --counts 100 --processes 4
python -m crystalvision.simulation.learning.bench many --counts 1000 --hosted
python -m crystalvision.simulation.learning.bench served --counts 1000 --processes 4
python -m crystalvision.simulation.learning.bench pool --workers 6 --cache /tmp/empty-dir
```

The tool can measure another checkout, so the same file times both sides. Run
the two at the same time:

```bash
git worktree add --detach /tmp/base f987977
PYTHONPATH=/tmp/base python -P crystalvision/simulation/learning/bench.py time --out base.json &
PYTHONPATH=$PWD python -P crystalvision/simulation/learning/bench.py time --out new.json &
```

Give each process a physical core of its own (`taskset -c 2`, `-c 4`, ...): two
that share a core slow each other down, and the ratio is then wrong by up to a
third. Repeat short games. The first run with a network player that uses torch can be much
slower than the next, because torch comes from the disk.

### Proving that nothing changed

`trace` writes one line per game with every decision: the legal actions, the
choice, a digest of the whole state and the statistics of the search. `compare`
checks two traces field by field.

```bash
PYTHONPATH=/tmp/base python -P crystalvision/simulation/learning/bench.py trace --workers 4 --out base.jsonl
PYTHONPATH=$PWD python -P crystalvision/simulation/learning/bench.py trace --workers 4 --out new.jsonl
python -m crystalvision.simulation.learning.bench compare base.jsonl new.jsonl
```

The compiled and the Python engine both play every traced game as `main` did
before them (24cd2ae), under `PYTHONHASHSEED` 0 and 2. That is 475 games each
time, with 44,918 decisions and 1,333 searches:

| Players | Games per engine and hash seed | Identical |
| --- | --- | --- |
| random and snapshot, both sub-decision modes | 400 | all |
| network v snapshot | 30 | all |
| ISMCTS10 v snapshot | 10 | all |
| ISMCTS50 v snapshot, both sub-decision modes | 10 | all |
| ISMCTS50 v2, arms A1, A2 and A3 (#121) v snapshot | 15 | all |
| guided ISMCTS50 v snapshot | 10 | all |

`main` in turn plays the 460 games of the players that the original has exactly
as f987977 did (`PYTHONHASHSEED` 0).

The ladder's search players run with `verify=True`, so each search also checked
that it left the live game unchanged.

## How to run fast

- **Use `game_pool`.** `learning/pool.py` loads the card database, the scripts,
  the starter decks and (through `preload`) any network once in the parent,
  then forks. Every runner in `learning/` uses it. A new runner should too: a
  plain `ProcessPoolExecutor` loads everything again in each worker. Pass
  `preload=[load_numpy]` (`learning/lazy.py`) if the workers learn.
- **Do not keep futures that are done.** A future holds its result. Take it out of your
  table with `futures.pop(future)`, as the runners do.
- **Import heavy modules where they are used**, not at the top of a module that games
  need: `from .lazy import np` for numpy, and torch, PettingZoo and gymnasium inside the
  function. A test checks that a game of random, snapshot or ISMCTS players loads none of them.
- **Search players that only need the move** can set `early_stop=True` on
  `ISMCTSPolicy`, as the ladder does. The chosen move is the same; the
  recorded visit counts are not, so it stays off by default.
- **Play network players exactly**, in ladders and training too: one process per core, no
  GPU. That is what every runner does. [Batching](#batched-network-players-opt-in) saves about
  a tenth of the time at best and can change moves, so it is only for who asks for it.
- **Build the compiled engine for network players too.** They then play without torch
  ([the compiled network](#the-compiled-network)), which took two thirds of their time and
  most of their memory. A machine that only plays does not need torch at all.
- **Where torch is used**, give it one thread per worker (`cpu_inference_mode`, already the
  default for network players): the workers already fill the cores. The CPU-only build of
  torch is enough for games, and needs 318 MB instead of 651 MB.
- **Do not import pandas in a worker.** `load_deck_codes` reads a deck file
  without it; `load_deck` is for analysis code. pandas with pyarrow costs about
  60 MB per process.
- **A process that plays for a long time** (a server) should call
  `engine.memory.freeze_loaded_data()` once after loading. The garbage
  collector then stops walking the card database and the scripts.
- **Finished copies.** Code that clones a game to look ahead should call
  `engine.clone.discard(copy)` when it is done. Lua keeps references to the
  copy until its next full collection, so it otherwise stays in memory.

## The compiled engine

The same Python files can be compiled to C with Cython. Every game stays
identical, and is 1.4x to 1.7x as fast as on the Python engine, before what
[games on the block](#games-on-the-block) and [the compiled network](#the-compiled-network)
add. Build it once per checkout:

```bash
poetry install --with simulation,compiled     # Cython; needs gcc or clang too
python -m crystalvision.simulation.engine.build --jobs 4
python -m crystalvision.simulation.engine.build --status
```

A build takes some minutes, mostly in the C compiler. It is kept in
`~/.cache/crystalvision/engine` (or `CRYSTALVISION_ENGINE_CACHE`) under a digest
of the sources, and used from then on by everything that imports the engine.
After any edit to a compiled file the engine is Python again until the next
build, so a stale build can never play.

`--tune` makes the engine about another 10% faster (13% in a search) and is worth
it for a long run or a server. It compiles twice, with a few games in between that show the C compiler
which paths matter, so it takes about three times as long and needs gcc. It
changes the layout of the machine code, not what it computes.

`CRYSTALVISION_ENGINE` chooses the engine:

| Value | Engine |
| --- | --- |
| `auto` (default) | compiled if these sources were built, else Python |
| `python` | always Python |
| `compiled` | compiled, or an error if it was not built |

Python stays the reference. To compare the two, trace the same games with both:

```bash
CRYSTALVISION_ENGINE=python python -m crystalvision.simulation.learning.bench trace --out python.jsonl
CRYSTALVISION_ENGINE=compiled python -m crystalvision.simulation.learning.bench trace --out compiled.jsonl
python -m crystalvision.simulation.learning.bench compare python.jsonl compiled.jsonl
```

### Games on the block

With the compiled engine, games of the environment (`FFTCGAECEnv`: every player,
search and training run), command-line games, recorded games and replays play most steps
of a move on one block of numbers instead of Python objects, card scripts included. The
engine still plays what needs a rare rule, or something in a script that the block does
not know yet. The [plan](flat-state-plan.md#phase-2-result) says how, how it was checked
and what it gains. The interface (`engine/ui.py`) and other programs that call
`Game.apply` themselves do not use it.

A program with its own loop around `FFTCGAECEnv` gains most when it calls
`env.play_trusted()` after each reset, as `play_game` does. It then promises to pick
only from the legal actions and to change nothing in the game itself. The objects of
the game are then brought up to date only when somebody asks for `env.game`, so:

- take `env.game` again after every move instead of keeping it in a variable;
- ask `env.over`, `env.winner`, `env.decision_player` and `env.hand_card(seat, index)`
  where that is all you need: they answer without the objects;
- move with `env.advance(index)` if you do not need the rewards and terminations of
  PettingZoo;
- ask `env.count_actions()` if you need no more than the number of actions, and
  `decision_features(env, seat)` or `decision_phis(env, seat)` for the features of all of
  them (`learning/features.py`, `learning/phase1_features.py`), and
  `encode_decision(env, seat)` for the input of a network (`learning/encoder.py`). As long as
  nobody asks for `env.legal_actions`, no action becomes an object.

A program without an environment gains with `engine/loop.py`. `play(game, agents, limit)`
runs a whole game between two agents. For a loop of your own, `Loop(game)` has
`legal_actions()` and `apply(action, seat)`, which do the same as those of the game. Each
action is still checked. Nothing else may change the game between two moves, but anybody
may look at it. A `GameRecorder` can listen as before.

`CRYSTALVISION_BLOCK_PLAY` chooses:

| Value | Games of the environment |
| --- | --- |
| `auto` (default) | on the block with the compiled engine, on objects with the Python one |
| `on` | on the block; in Python this is 1.1x faster in random games and searches and 1.15x slower in snapshot games |
| `off` | on objects |

After a change to the rules or to card scripts, check that both still play the same
moves:

```bash
python -m crystalvision.simulation.engine.flat.shadow --games 20
python -m crystalvision.simulation.engine.flat.shadow --workloads any --games 200
python -m crystalvision.simulation.engine.flat.shadow --workloads cards --games 1000
python -m crystalvision.simulation.engine.flat.shadow --workloads records --games 100
```

A new card script needs no second version. `engine/flat/programs.py` reads the Lua file
and makes a program of each function. If a function uses something it does not know, the
engine runs it in Lua as before, only slower. This lists the reasons:

```python
from crystalvision.simulation.engine.cards import load_card_database
from crystalvision.simulation.engine.flat.printings import current_printings

printings = current_printings()
printings.number(load_card_database().get("1-007R"))
print(printings.no_program)
```

A script *key* that the block does not know leaves every game with that card to the
engine, and a test names the key.

What to know when changing the engine:

- There is one source. `engine/translate.py` works out C types from the
  annotations, so a wrong annotation (`Permanent` for a value that can be a
  `Card`) raises `TypeError` in the compiled engine. The fields of the core
  classes are declared in the `.pxd` files next to the modules; a new field
  needs a line there. A new field of a permanent also needs a place in the flat
  state (`engine/flat/bridge.py`); a test names the field that has none.
- The compiled classes are fixed: their functions cannot be replaced and
  `Game` cannot be subclassed. Tests that do so carry
  `@pytest.mark.python_engine` and are skipped on the compiled engine.
- To make a card in play another card, call `permanent.replace_card(card)`.
- Lua runs as before, through the same `LuaEffectContext`.

### The compiled network

A network player asked torch for one position at a time. The network is small, so more than
90% of that time went into starting a hundred small operations, not into arithmetic. With
the compiled engine, `learning/_forward.pyx` does the same arithmetic itself: **every bit of
the result is that of torch** on one CPU thread, about ten times as fast, and the process never loads
torch.

This needs a CPU with AVX2 and FMA, and a network of the size that `distill.py` trains. The
last step of a build compares 192 random positions, in batches of many sizes, with the torch
that is installed. If one bit differs, or without all this, network players use torch as
before. This says which it is, and why:

```bash
python -m crystalvision.simulation.learning.inference
```

`CRYSTALVISION_NETWORK` chooses:

| Value | Network players |
| --- | --- |
| `auto` (default) | the compiled network if it gives the bits of the installed torch, else torch |
| `torch` | always torch |
| `compiled` | the compiled network, or an error that says why it cannot be used |

A guided search asks for several positions at once where the order does not matter: the
actions at the root that Gumbel's method compares in one round have simulations of their own.
The network is faster with several positions side by side, and the results are the same.

## Batched network players (opt-in)

**Exact play is the default everywhere**: in ladders, in the games that training data comes
from, and in registered experiments. No runner turns batching on, and none has an option for
it. Use it only by calling `learning/batching.py` yourself, as below. (Training the weights
themselves still uses the GPU. That has nothing to do with this.)

`learning/batching.py` plays many games side by side and evaluates their positions together
on a GPU.

**It is hardly worth it any more.** Since the network is compiled, most of the time goes into
the games themselves, which a GPU does not play. On this machine it saves about a tenth of the
time in a guided search and nothing with a raw network, and takes 1.2 GB of memory and a GPU.
Larger networks would change that, because their arithmetic costs more.

**The moves are not guaranteed to be those of the normal evaluator.** Batches are
padded and use other matrix kernels, which changes the last bits of the logits
and so, now and then, a move. So do not put such games into a ladder's cache, training data or
a registered experiment.

```python
from crystalvision.simulation.learning import batching, ladder

checkpoint = ladder.WEIGHTS / ladder.REGISTRY["guided50_heur"].weights
for index, record in batching.play_batched(play, tasks, [checkpoint], workers=4):
    ...
```

`play(task)` is ordinary code that plays one game, for example
`ladder.play_one`. Players made by the ladder or by `distill.py` find the shared
evaluator by themselves; other code asks `evaluation.provided(checkpoint)`.

- `workers=0` plays in this process. Games take turns in a fixed order, so a run repeats
  exactly on the same device. On a GPU, one half of them plays while the network has the
  positions of the other half.
- With `workers=N`, one more process owns the model and the GPU, and the game
  processes never load torch. Which positions share a pass then depends on
  timing.
- A game server can keep one `batching.InferenceServer` and give each game
  process a `RemoteEvaluator`; any number of simultaneous games and searches
  then share one copy of the model.
- It uses `greenlet`, which `poetry install --with simulation` installs. Without it each game
  is a thread, and changing between threads makes a guided game about 20% slower. The games
  are the same.

`python -m crystalvision.simulation.learning.bench batched` measures it. Time per game with an
RTX 4090, model loading included in the batched times:

| Players | Exact, one process | Batched, one process | Exact, four processes | Batched, four processes and a server |
| --- | --- | --- | --- | --- |
| network v snapshot | 12 ms | 11 ms | 3.7 ms | 3.9 ms |
| guided ISMCTS50 v snapshot | 0.81 s | 0.70 s | 0.22 s | 0.19 to 0.20 s |
| Memory in total | 0.08 GB | 1.3 GB | 0.33 GB | 1.45 GB |

Each row has the same games for one process, and for four. Before the network was compiled,
one process took 56 ms and 2.9 s with batching.

CUDA itself takes about 0.5 GB, once. In a check of 430 positions, one move
differed from the normal evaluator's.

## Many games in one process

Games share the card database, the Lua scripts and the per-card facts
(`card_info`). All of it is read-only during play. Each game owns its state, its
random generator and its field indexes, so games can be stepped in any order in
one process and play as they would alone (a test checks this).

### A server for many games

`crystalvision/simulation/server` keeps the games and plays them. A `GameRegistry` has
the games of one process:

```python
from crystalvision.simulation.server import GameRegistry

registry = GameRegistry()
game = registry.create([deck, other_deck], seed=7, seats=(None, "random"))
while not game.over:
    if game.seat == 0:  # a player outside: a person, or another program
        actions = registry.actions(game.id, 0)
        game = registry.act(game.id, 0, choose(actions), game.revision)
    else:  # the policies of the server, until somebody outside has to decide
        game = registry.play(game.id)
```

A seat is `None` for a player outside, `"random"`, or the name of a player of the
[benchmark ladder](benchmark-ladder.md). Each game is exactly the one that would be
played alone with the same seed and choices. A request that is late, not legal or not
from the player who has to decide is refused, and changes nothing. `payments` lists the
ways to pay for an action, and `export` and `restore` play a game again in another
process from its seed and choices.

A `GameServer` has the same methods and spreads the games over several processes, one
registry each. Slow players, such as searches, get processes of their own, so nobody
else waits for them:

```python
from crystalvision.simulation.server import GameServer

if __name__ == "__main__":
    with GameServer(processes=4, thinkers=2) as server:
        game = server.create([deck, other_deck], seats=(None, "ismcts50"))
        answers = server.submit_all([(game.id, "status"), (game.id, "actions", 0)])
        print([answer.result() for answer in answers])
```

`submit` and `submit_all` return futures, so one thread can serve many players
(`asyncio.wrap_future` makes them awaitable). Send many requests together where
possible: with 1,000 games in four processes, that was about five times as fast as a
message for each.

**Memory.** Between two moves a game takes about 12 KB, and about 6.5 KB once it
has waited for two seconds: the numbers of its block as few bytes, its compressed log,
and what only objects can say. Its cards and its state are made again when somebody asks
for them. Only the 16 games that were used last stay as they are (`awake`). A program
that keeps environments itself can do the same with `env.rest()`: the environment
wakes up by itself when it is used. Take `env.game` anew after that, because its objects are
other ones then.

**Not there yet.** This is the part that keeps and plays games. A network protocol, a
view of the game for each player that hides what only the other one may know, and
storage on disk belong to #23. What a player chooses while an effect resolves (targets,
"you may") is still decided by the sub-decision policy of the seat, for players outside
too.

### Limits

Two limits remain for any server:

- the Lua runtime is one per process and not thread-safe, so only one game of a process
  can be played at a time (a registry takes care of that). Use processes for more cores;
- automatic Lua garbage collection is off (a workaround for lupa 2.8, see
  `engine/scripting.py`). Garbage is collected when a game is created and 16 KB
  of it are there. A server that goes for hours without creating one should call
  `get_registry().full_gc()` now and then (under 1 ms).

## What made the difference

| Change | Where |
| --- | --- |
| One small copier per type in place of `copy.deepcopy` | `engine/clone.py` |
| An index per player from script key to the field cards that have it, so rare questions cost one lookup | `engine/state.py` (`FieldIndex`) |
| Names, keywords, base costs and Elements worked out once per card | `engine/cards.py` (`card_info`) |
| "Can this be paid?" answered by counting CP; payments are listed only when one must be chosen | `engine/rules.py` (`CpSources`) |
| Priority passes that change nothing no longer re-run rule processes; empty windows end early | `engine/rules.py` |
| A search does not re-check the legality of an action it took from the engine's own list | `Game.apply(trusted=True)` |
| Finished copies are taken apart at once, and Python collects garbage less often during a search | `clone.discard`, `engine/memory.py` |
| The network's operations are called directly for a single decision, and zone features are cached | `learning/network.py`, `learning/encoder.py` |
| The network's arithmetic is compiled, bit for bit that of torch, for up to eight positions side by side | `learning/_forward.pyx`, `learning/inference.py` |
| The input of the network comes from the block, in three packed arrays | `engine/flat/facts.py`, `learning/encoder.py` (`Position`) |
| A search copies only the block, uses its copies again, and makes a random generator only when something draws from it | `learning/ismcts.py`, `engine/flat/play.py` (`start_again`), `engine/agents.py` |
| A guided search asks for the positions of several root actions at once | `learning/guided.py` |
| Batched games are greenlets, and play while the GPU works | `learning/batching.py`, `learning/network.py` |
| Deck files are read without pandas; workers are forked from one loaded parent | `simulation/decks.py`, `learning/pool.py` |
| Workers go on sharing what the parent loaded ([how](#what-a-pool-shares)) | `engine/memory.py`, `engine/_native.pyx`, `learning/pool.py` |
| Games without a network that is trained load no numpy, gymnasium or PettingZoo; numpy's one product comes straight from its library | `learning/scores.py`, `learning/lazy.py`, `envs/pettingzoo.py` (`GameEnv`) |
| A card becomes an object when somebody asks for it; the other 4,000 stay packed, and so do the texts of the scripts | `engine/cards.py` (`PackedCards`), `engine/scripting.py` |
| Permanents use slots; environment spaces are built only when read | `engine/state.py`, `envs/pettingzoo.py` |
| A script that offers a single kind of target is asked on the real game, up to that offer; only the rest still run on a copy (1,600 copies became 72 in 80 random games) | `engine/rules.py` (`declare_targets`), `engine/abilities.py` (`ChoiceProbe`) |
| A search steps its copies without PettingZoo's bookkeeping | `envs/pettingzoo.py` (`advance`) |
| Stack objects hold a function and its arguments instead of a closure, so copies need no special case | `engine/state.py` (`Later`) |
| The engine compiled to C, with C types worked out from the annotations; optionally tuned with a profile of real games | `engine/build.py`, `engine/translate.py`, `*.pxd` |
| Shuffles and random picks draw from the generator directly, with the same draws as `random` | `engine/draws.py` |
| Names and activations read from the printed text are kept per card | `engine/abilities.py` |
| Heuristic payments are scored before they are built, so only the chosen one is | `engine/heuristics.py`, `engine/agents.py` |
| Features are collected in Python lists and become one array at the end | `learning/encoder.py`, `learning/features.py`, `learning/phase1_features.py` |
| Most steps of a move in the environment are played on one block of numbers, and so are the choices and payments of random players | `engine/flat/` ([plan](flat-state-plan.md)) |
| Card scripts are read once and become programs of numbers and rows, so Lua hardly runs during a game | `engine/flat/lua.py`, `programs.py`, `field_abilities.py`, `effects.py` |
| Objects are brought up to date only when somebody asks for the game | `envs/pettingzoo.py`, `engine/flat/play.py` |
| A copy for a simulation leaves out what the simulation never reads | `envs/pettingzoo.py` (`replaced_in_simulations`) |
| Snapshot players do not value a move that is the only legal one, unless the game is logged | `learning/linear_q.py`, `learning/phase1.py` |
| Lua's garbage is collected when there is enough of it, not for every game | `engine/scripting.py` |
| Features come from the block, and a snapshot player picks and plays its action by number | `engine/flat/facts.py`, `learning/features.py`, `learning/phase1_features.py` |
| Command-line games, recorded games and replays are played on the block, with the choices that a record holds | `engine/loop.py`, `engine/replay.py` |
| A state digest rewrites only the zones, permanents and fields that changed, and the random state only after a draw | `engine/flat/text.py`, `engine/digest.py`, `engine/replay.py` |
| Between two moves a game is a few hundred bytes of numbers and a compressed log; its objects are made again when somebody asks | `engine/flat/rest.py`, `simulation/server/` |
| Frames are copied one colour plane at a time | `engine/render.py` |

## Tried and not kept

| Idea | Result |
| --- | --- |
| Cython on the unchanged Python code | `rules.py` 13% faster, other modules no gain or slower; it took typed classes for the whole engine at once ([above](#the-compiled-engine)) |
| Compiling `engine/zones.py` | impossible: Cython calls the overriding method where a `list` subclass calls `list.append(self, …)` |
| Turning the garbage collector off during a search | 5% faster |
| mypyc | 12 minutes to build and failed at run time; needs the engine rewritten around its class rules |
| Python 3.13 and 3.14, with and without the JIT | at most 10% faster on one ISMCTS10 game; the JIT was slower |
| Remembering legal-action lists | only 13% repeat |
| Remembering network results | only 3 to 7% repeat |
| TorchScript for the network | no faster than calling the operations directly |

## What is left on the way to 10x

Every kind of game is there. What remains:

- **Recorded games and replays** are just there. Three quarters of their time goes to
  the state digest after each step, a quarter to SHA-256 alone. Less would take another
  format for new records.
- **The interface** (`engine/ui.py`) plays on objects, because it calls `Game.apply`
  itself. It waits for a human most of the time.
- **Memory of one process.** A tenth of the original would be 13 to 18 MB. Python alone
  takes 9 to 11 MB, and the engine with its cards and scripts most of the other 30 MB, so
  this is out of reach. Many games per process and forked workers share it: a game that waits adds
  6.5 to 12 KB, a worker 3 to 6 MB. So run one experiment with many workers, not many
  experiments with one.
- **Memory of training runs** that play games. With 12 workers a tenth would be 70 to 87 MB.
  The workers share 41 MB, and each needs 4 to 6 MB for the weights and games that it
  learns from.
- **torch.** A process that trains, or that uses batching itself, still loads it, and it is
  nearly all of its memory. Games with the compiled network do not.
- **Fewer simulated decisions**, with shorter rollouts or a leaf evaluator. That
  changes the player, so it needs its own strength test. Arm A3 of #121 is one
  such player: 6.4 s per game instead of 17.6 s, with its strength in
  [phase-ismcts-v2-results.md](phase-ismcts-v2-results.md).
