# Speed and memory of the simulation (issue #128)

For the same seeds, every game, every search and every saved record is identical
to the original version (f987977). The one exception is opt-in:
[batched network players](#batched-network-players-opt-in).

The target was a tenth of the time and a tenth of the memory. With the
[compiled engine](#the-compiled-engine) the largest searches come more than
halfway there; the other games and memory do not:

- searches are **4.8x to 5.7x faster**, random games **4.0x to 4.4x**, linear-Q
  snapshot games **2.8x**, and rendered frames 19x;
- games with a network player are **1.8x to 2.1x faster** one at a time, and
  about **2.7x** (raw network) and **5x** (guided search) with batching;
- a process without torch needs **2.3x to 2.6x less memory**, and a pool of
  workers **3.2x to 3.6x less**.

[What is left](#what-is-left-on-the-way-to-10x) says what the rest would take.

## Results

Measured side by side: the original version and this one (compiled engine, tuned
build) played the same games at the same time on the same machine (i7-5960X, 14
threads in WSL, Python 3.12.3). A long experiment used the other 12 threads, so
single times are higher than on an idle machine; compare the ratios.

### Games

| Players | Games | Time per game, original | Now | Faster | Memory, original | Now | Smaller |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random v random | 60 | 201 ms | 46 ms | **4.4x** | 134 MB | 59 MB | 2.3x |
| random v random, heuristic sub-decisions | 60 | 203 ms | 50 ms | **4.0x** | 135 MB | 60 MB | 2.3x |
| snapshot v snapshot | 60 | 103 ms | 37 ms | **2.8x** | 132 MB | 58 MB | 2.3x |
| snapshot v snapshot, heuristic sub-decisions | 60 | 104 ms | 38 ms | **2.8x** | 133 MB | 58 MB | 2.3x |
| network (#122) v snapshot | 30 | 283 ms | 155 ms | **1.8x** | 730 MB | 663 MB | 1.1x |
| ISMCTS10 v snapshot | 5 | 27.2 s | 5.7 s | **4.8x** | 140 MB | 61 MB | 2.3x |
| ISMCTS50 v snapshot | 5 | 167.1 s | 29.2 s | **5.7x** | 179 MB | 70 MB | 2.5x |
| ISMCTS50 v snapshot, heuristic sub-decisions | 5 | 213.0 s | 40.9 s | **5.2x** | 181 MB | 71 MB | 2.6x |
| guided ISMCTS50 (#122) v snapshot | 5 | 24.9 s | 12.0 s | **2.1x** | 748 MB | 672 MB | 1.1x |

"Memory" is the peak RSS of one process that loads everything itself. Network
players spend nearly all of theirs on torch; see [below](#how-to-run-fast) for
the smaller CPU-only build.

Without a build, the same code runs on the Python engine: 1.6x to 2.7x faster
than the original.

### Loops around the engine

| Loop | Original | Now | Faster |
| --- | --- | --- | --- |
| Command-line game, two `RandomAgent` seats | 265 ms | 47 ms | **5.7x** |
| The same game, recorded | 477 ms | 120 ms | **4.0x** |
| Verified replay of the record | 386 ms | 103 ms | **3.8x** |
| One pygame frame (`rgb_array`) | 327 ms | 17 ms | **19x** |

### Many live games at once

Games stepped in turn with random moves, as a game server would. Memory is what
the process has to itself.

| Live games in one process | Decisions per second, original | Now | Faster | Memory, original | Now |
| --- | --- | --- | --- | --- | --- |
| 1 | 597 | 2847 | **4.8x** | 53 MB | 22 MB |
| 10 | 646 | 2568 | **4.0x** | 54 MB | 23 MB |
| 100 | 728 | 2819 | **3.9x** | 75 MB | 33 MB |

One game in progress takes 103 KB of Python memory instead of 285 KB (measured
with 100 live games after 60 decisions each), and a new game 35 KB instead of
54 KB.

### A pool of workers

A small ladder run on the Python engine, total for all processes. Shared pages
count once (PSS).

| Pool | Time, main | Now | Total memory, main | Now | Smaller | Private memory per worker, main | Now |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random and snapshot, 6 workers, 600 games | 12 s | 8 s | 409 MB | 128 MB | **3.2x** | 50 MB | 15 MB |
| ISMCTS10 and snapshot, 5 workers, 60 games | 72 s | 32 s | 395 MB | 119 MB | **3.3x** | 60 MB | 16 MB |
| network and snapshot, 4 workers, 80 games | 9 s | 8 s | 1764 MB | 492 MB | **3.6x** | 355 MB | 16 MB |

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

The compiled and the Python engine both play every traced game as `main` did
before, under `PYTHONHASHSEED` 0 and 2 (460 games each time):

| Players | Games per engine and hash seed | Identical |
| --- | --- | --- |
| random and snapshot, both sub-decision modes | 400 | all |
| network v snapshot | 30 | all |
| ISMCTS10 v snapshot | 10 | all |
| ISMCTS50 v snapshot | 5 | all |
| ISMCTS50 v snapshot, heuristic sub-decisions | 5 | all |
| guided ISMCTS50 v snapshot | 10 | all |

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

## The compiled engine

The same Python files can be compiled to C with Cython. Every game stays
identical, and is up to twice as fast as on the Python engine. Build it once per
checkout:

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

What to know when changing the engine:

- There is one source. `engine/translate.py` works out C types from the
  annotations, so a wrong annotation (`Permanent` for a value that can be a
  `Card`) raises `TypeError` in the compiled engine. The fields of the core
  classes are declared in the `.pxd` files next to the modules; a new field
  needs a line there.
- The compiled classes are fixed: their functions cannot be replaced and
  `Game` cannot be subclassed. Tests that do so carry
  `@pytest.mark.python_engine` and are skipped on the compiled engine.
- To make a card in play another card, call `permanent.replace_card(card)`.
- Lua runs as before, through the same `LuaEffectContext`.

## Batched network players (opt-in)

A network player spends most of a decision inside the network. On a GPU,
evaluating many positions takes about as long as one, so `learning/batching.py`
plays many games side by side and answers their network requests together.

**The moves are not guaranteed to be those of the normal evaluator.** Batches are
padded and use other matrix kernels, which changes the last bits of the logits
and so, now and then, a move. Nothing uses batching unless it is asked to.
Registered experiments and ladder ratings must not.

```python
from crystalvision.simulation.learning import batching, ladder

checkpoint = ladder.WEIGHTS / ladder.REGISTRY["guided50_heur"].weights
for index, record in batching.play_batched(play, tasks, [checkpoint], workers=4):
    ...
```

`play(task)` is ordinary code that plays one game, for example
`ladder.play_one`. Players made by the ladder or by `distill.py` find the shared
evaluator by themselves; other code asks `evaluation.provided(checkpoint)`.

- `workers=0` plays in this process. Games take turns and a pass runs when all
  of them wait for one, so a run repeats exactly on the same device.
- With `workers=N`, one more process owns the model and the GPU, and the game
  processes never load torch. Which positions share a pass then depends on
  timing.
- A game server can keep one `batching.InferenceServer` and give each game
  process a `RemoteEvaluator`; any number of simultaneous games and searches
  then share one copy of the model.

`python -m crystalvision.simulation.learning.bench batched` measures it. With the
compiled engine on two CPU threads and an RTX 4090, model loading included:

| Players | One at a time, CPU | Side by side, one process | Two game processes and a server |
| --- | --- | --- | --- |
| network v snapshot | 128 ms per game | 88 ms | 87 ms |
| guided ISMCTS50 v snapshot | 9.5 s per game | 5.0 s | 3.7 s |
| Memory in total | 0.66 GB | 1.2 GB | 1.3 GB, of which 40 MB per game process |

CUDA itself takes about 0.5 GB, once. In a check of 430 positions, one move
differed from the normal evaluator's.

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
| A script that offers a single kind of target is asked on the real game, up to that offer; only the rest still run on a copy (1,600 copies became 72 in 80 random games) | `engine/rules.py` (`declare_targets`), `engine/abilities.py` (`ChoiceProbe`) |
| A search steps its copies without PettingZoo's bookkeeping | `envs/pettingzoo.py` (`advance`) |
| Stack objects hold a function and its arguments instead of a closure, so copies need no special case | `engine/state.py` (`Later`) |
| The engine compiled to C, with C types worked out from the annotations; optionally tuned with a profile of real games | `engine/build.py`, `engine/translate.py`, `*.pxd` |
| Shuffles and random picks draw from the generator directly, with the same draws as `random` | `engine/draws.py` |
| Names and activations read from the printed text are kept per card | `engine/abilities.py` |
| Heuristic payments are scored before they are built, so only the chosen one is | `engine/heuristics.py`, `engine/agents.py` |
| Features are collected in Python lists and become one array at the end | `learning/encoder.py`, `learning/features.py`, `learning/phase1_features.py` |
| Frames are copied one colour plane at a time; a state digest rewrites only the permanents that changed, and the random state only after a draw | `engine/render.py`, `engine/replay.py` |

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

A search's profile is flat in both engines, so tuning single functions gives
little. In the compiled engine, 60% of the time goes to Python's own runtime:
making, reading and freeing lists, dicts and tuples, at hundreds of places. The
engine's own machine code takes about a third, and Lua 4%. What remains:

- **Game state in C data.** Zones, permanents and actions are still Python
  objects, because the rules, the card scripts and the tools all read them. The
  next step in speed needs another data model for all of these. That is a
  rewrite, not tuning.
- **Memory.** Python with numpy and the card database takes about 50 MB before
  the first game, so a tenth of the original 134 MB is out of reach for one
  process. Many games per process and forked workers share it: a live game adds
  about 0.1 MB, a worker about 16 MB.
- **torch.** One process with a network player spends nearly all its memory on
  it. Batching moves that to one process for all games.
- **Fewer simulated decisions**, with shorter rollouts or a leaf evaluator. That
  changes the player, so it belongs to #121 and needs its own strength test.
