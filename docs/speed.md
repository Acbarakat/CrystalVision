# Speed and memory of the simulation (issue #128)

Everything here is behaviour-preserving: for the same seeds, every game, every
search and every saved record is identical to `main` before the change
(f987977).

The target was a tenth of the time and a tenth of the memory. This work does
not reach it:

- games are **1.6x to 2.7x faster**, and rendered frames 11x;
- a process without torch needs **2.2x to 2.6x less memory**, and a pool of
  workers **3.2x to 3.6x less**.

[What is left](#what-is-left-on-the-way-to-10x) says what the rest would take.

## Results

Measured side by side: `main` and this branch ran the same games at the same
time on the same machine (i7-5960X, 14 threads in WSL, Python 3.12.3), so
other load affects both alike. Search times vary a lot between games, so compare
the ratios, not single times.

### Games

| Players | Games | Time per game, main | Now | Faster | Memory, main | Now | Smaller |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random v random | 150 | 114 ms | 46 ms | **2.5x** | 134 MB | 54 MB | 2.5x |
| random v random, heuristic sub-decisions | 150 | 123 ms | 49 ms | **2.5x** | 134 MB | 54 MB | 2.5x |
| snapshot v snapshot | 150 | 64 ms | 34 ms | **1.9x** | 133 MB | 53 MB | 2.5x |
| snapshot v snapshot, heuristic sub-decisions | 150 | 65 ms | 35 ms | **1.8x** | 132 MB | 53 MB | 2.5x |
| network (#122) v snapshot | 30 | 155 ms | 94 ms | **1.6x** | 689 MB | 651 MB | 1.1x |
| ISMCTS10 v snapshot | 10 | 17.0 s | 6.7 s | **2.6x** | 98 MB | 44 MB | 2.2x |
| ISMCTS50 v snapshot | 5 | 94.7 s | 35.3 s | **2.7x** | 124 MB | 52 MB | 2.4x |
| ISMCTS50 v snapshot, heuristic sub-decisions | 5 | 122.9 s | 46.0 s | **2.7x** | 137 MB | 52 MB | 2.6x |
| guided ISMCTS50 (#122) v snapshot | 5 | 14.0 s | 7.7 s | **1.8x** | 707 MB | 657 MB | 1.1x |

"Memory" is the peak RSS of one process that loads everything itself. Network
players spend nearly all of theirs on torch; see [below](#how-to-run-fast) for
the smaller CPU-only build.

### Loops around the engine

| Loop | main | Now | Faster |
| --- | --- | --- | --- |
| Command-line game, two `RandomAgent` seats | 132 ms | 53 ms | **2.5x** |
| The same game, recorded | 268 ms | 112 ms | **2.4x** |
| Verified replay of the record | 226 ms | 101 ms | **2.2x** |
| One pygame frame (`rgb_array`) | 142 ms | 12 ms | **11x** |

### A pool of workers

A small ladder run, total for all processes. Shared pages count once (PSS).

| Pool | Time, main | Now | Total memory, main | Now | Smaller | Private memory per worker, main | Now |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random and snapshot, 6 workers, 600 games | 12 s | 8 s | 409 MB | 128 MB | **3.2x** | 50 MB | 15 MB |
| ISMCTS10 and snapshot, 5 workers, 60 games | 72 s | 32 s | 395 MB | 119 MB | **3.3x** | 60 MB | 16 MB |
| network and snapshot, 4 workers, 80 games | 9 s | 8 s | 1764 MB | 492 MB | **3.6x** | 355 MB | 16 MB |

### Many live games at once

Games stepped in turn with random moves, as a game server would. Memory is what
the process has to itself; for four processes it is the total, with shared pages
counted once.

| Live games | Decisions per second, main | Now | Faster | Memory, main | Now |
| --- | --- | --- | --- | --- | --- |
| 1 in one process | 911 | 2383 | **2.6x** | 54 MB | 22 MB |
| 10 in one process | 937 | 2358 | **2.5x** | 54 MB | 23 MB |
| 100 in one process | 1018 | 2305 | **2.3x** | 74 MB | 35 MB |
| 100 in four processes | 4944 | 9168 | **1.9x** | 317 MB | 104 MB |

One game in progress takes 111 KB of Python memory instead of 285 KB (measured
with 100 live games after 60 decisions each), and a new game 43 KB instead of
54 KB.

## How to measure

```bash
export PYTHONHASHSEED=0 SDL_VIDEODRIVER=dummy PYTHONPATH=.
python -m crystalvision.simulation.learning.bench time --workloads ismcts10 --workers 3
python -m crystalvision.simulation.learning.bench loops
python -m crystalvision.simulation.learning.bench many --counts 1 10 100
python -m crystalvision.simulation.learning.bench many --counts 100 --processes 4
python -m crystalvision.simulation.learning.bench pool --workers 6 --cache /tmp/empty-dir
```

The tool can measure another checkout, so the same file times both sides. Run
the two at the same time:

```bash
git worktree add --detach /tmp/base f987977
PYTHONPATH=/tmp/base python -P crystalvision/simulation/learning/bench.py time --out base.json &
PYTHONPATH=$PWD python -P crystalvision/simulation/learning/bench.py time --out new.json &
```

### Proving that nothing changed

`trace` writes one line per game with every decision: the legal actions, the
choice, a digest of the whole state and the statistics of the search. `compare`
checks two traces field by field.

```bash
PYTHONPATH=/tmp/base python -P crystalvision/simulation/learning/bench.py trace --workers 4 --out base.jsonl
PYTHONPATH=$PWD python -P crystalvision/simulation/learning/bench.py trace --workers 4 --out new.jsonl
python -m crystalvision.simulation.learning.bench compare base.jsonl new.jsonl
```

For this change, the traces of `main` and of the branch agree on every game
played, under `PYTHONHASHSEED` 0 and 2:

| Players | Games, seed 0 | Games, seed 2 |
| --- | --- | --- |
| random and snapshot, both sub-decision modes | 160 of 160 | 160 of 160 |
| network v snapshot | 15 of 15 | 15 of 15 |
| ISMCTS10 v snapshot | 5 of 5 | 5 of 5 |
| ISMCTS50 v snapshot | 5 of 5 | not run |
| ISMCTS50 v snapshot, heuristic sub-decisions | 5 of 5 | not run |
| guided ISMCTS50 v snapshot | 10 of 10 | 10 of 10 |

The ladder's search players run with `verify=True`, so each search also checked
that it left the live game unchanged.

## How to run fast

- **Use `game_pool`.** `learning/pool.py` loads the card database, the scripts,
  the starter decks and (through `preload`) any network once in the parent,
  then forks. Every runner in `learning/` uses it. A new runner should too: a
  plain `ProcessPoolExecutor` loads everything again in each worker.
- **Search players that only need the move** can set `early_stop=True` on
  `ISMCTSPolicy`, as the ladder does. The chosen move is the same; the
  recorded visit counts are not, so it stays off by default.
- **One torch thread per worker** (`cpu_inference_mode`, already the default for
  network players): the workers already fill the cores.
- **Install the CPU-only torch build** where games are only played, not trained
  on. A process with a network player then needs 318 MB instead of 651 MB. The
  20 network and guided games traced with torch 2.11.0+cpu match those played
  with the CUDA build.
- **Do not import pandas in a worker.** `load_deck_codes` reads a deck file
  without it; `load_deck` is for analysis code. pandas with pyarrow costs about
  60 MB per process.
- **A process that plays for a long time** (a server) should call
  `engine.memory.freeze_loaded_data()` once after loading. The garbage
  collector then stops walking the card database and the scripts.
- **Finished copies.** Code that clones a game to look ahead should call
  `engine.clone.discard(copy)` when it is done. Lua keeps references to the
  copy until its next full collection, so it otherwise stays in memory.

## Many games in one process

Games share the card database, the Lua scripts and the per-card facts
(`card_info`). All of it is read-only during play. Each game owns its state, its
random generator and its field indexes, so games can be stepped in any order in
one process and play as they would alone (a test checks this).

Two limits remain for a server:

- the Lua runtime is one per process and not thread-safe, so step the games of
  one process from one thread and use processes for more cores;
- automatic Lua garbage collection is off (a workaround for lupa 2.8, see
  `engine/scripting.py`). Garbage is collected when a game is created. A server
  that goes for hours without creating one should call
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
| Deck files are read without pandas; workers are forked from one loaded parent | `simulation/decks.py`, `learning/pool.py` |
| Permanents use slots; environment spaces are built only when read | `engine/state.py`, `envs/pettingzoo.py` |
| Frames are copied one colour plane at a time; a state digest rewrites the random state only after it changed | `engine/render.py`, `engine/replay.py` |

## Tried and not kept

| Idea | Result |
| --- | --- |
| Cython on the unchanged Python code | `rules.py` 13% faster, other modules no gain or slower; compiled dataclass modules crashed |
| mypyc | 12 minutes to build and failed at run time; needs the engine rewritten around its class rules |
| Python 3.13 and 3.14, with and without the JIT | at most 10% faster on one ISMCTS10 game; the JIT was slower |
| Remembering legal-action lists | only 13% repeat |
| Remembering network results | only 3 to 7% repeat |
| TorchScript for the network | no faster than calling the operations directly |

## What is left on the way to 10x

The profile of a search is flat: no Python function takes more than 5% of the
time, so more tuning of single functions gives little. What could give a larger
step changes how the engine is built or what an experiment computes:

- **A compiled core.** Moving game state and legal actions to a typed, compiled
  module is the only route seen here to a large factor at identical results. It
  is a rewrite of the hot half of `rules.py` and `abilities.py`, not a build flag,
  and how much it would give has not been measured.
- **Batched network inference** across games, on the GPU. It changes the last
  bits of the network's output and so some moves; it would have to be opt-in.
- **Fewer simulated decisions**, with shorter rollouts or a leaf evaluator. That
  changes the player, so it belongs to #121 and needs its own strength test.
