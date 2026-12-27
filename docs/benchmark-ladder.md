# Benchmark ladder: a rated, paired evaluation pool (#120)

`RandomPolicy` is saturated (every linear-Q learner scores 0.89-0.97 against
it), and the one other yardstick is a single committed snapshot. The ladder
replaces both with a pool of **frozen players** that play **identical, paired
games** against each other, cache every result, and are summarised by a rating
table **and** the full win-rate matrix. It trains nothing and changes no rules.

```bash
PYTHONHASHSEED=0 PYTHONPATH=. SDL_VIDEODRIVER=dummy \
  python -m crystalvision.simulation.learning.ladder --out runs/ladder
```

That one command plays every pairing that is not cached yet and rebuilds
`runs/ladder/ladder.json` and `ladder.md`. Useful flags:

| Flag | Meaning |
| --- | --- |
| `--plan` | print the pairings, games still missing and estimated CPU time; play nothing |
| `--report-only` | rebuild the table from the cache; play nothing |
| `--players a b ...` | registered ids (default: the seven below) |
| `--games N` | games per condition for pairings with no ISMCTS player (default 100) |
| `--search-games N` | games per condition for pairings with an ISMCTS player (default 8) |
| `--block dev\|heldout\|<int>` | seed block (default `dev`; see [claims](#claims-come-from-the-held-out-block)) |
| `--conditions ...` | subset of the five conditions |
| `--workers N` | processes (default: CPUs - 2; `0` runs inline) |
| `--cache DIR` | cache location (default `<out>/cache`) |

`N` must be a multiple of 4 (see [Schedule](#schedule)).

## Players

A player is a policy plus its sub-decision mode (#119). `Player` (in
`learning/ladder.py`) is frozen; its **version hash** covers every field that
changes how it plays plus the SHA-256 of its weights file, so a retrained
weights file or a changed iteration count is a new player.

| Id | Policy | Targets / payments | In default pool |
| --- | --- | --- | --- |
| `random` | `RandomPolicy` | deterministic / random | yes |
| `bd_init` | Phase 0 BD init `weights_avg` (`phase0_linear_q_select.json`, 21 features) | deterministic / random | yes |
| `snapshot_det` | committed snapshot (`phase1_cards_random_opus1_select.json`, `weights_avg`, 240 features) | deterministic / random | yes |
| `snapshot_heur` | the same snapshot | heuristic / heuristic | yes |
| `ismcts10` / `ismcts25` / `ismcts50` | SO-ISMCTS, c 0.7, random rollouts, `reveal=forget`, `verify=True`, `early_stop=True` | deterministic / random | yes |
| `random_heur`, `bd_init_heur`, `ismcts50_heur`, `ismcts100` | variants for #119 / deeper search | as named | no (register-only) |
| `network_heur` | #122 distilled policy/value network, seed 25 (`distill_net_seed25.pt` + `.json` sidecar), raw argmax over legal actions, CPU, one thread, deterministic; needs the [compiled engine](speed.md#the-compiled-network) or `torch` | heuristic / heuristic | no (register-only) |
| `network3_heur` / `network3_it2_heur` | #122 Stage 3 networks: iteration 1 seed 28 (`distill_net_stage3_seed28.pt`) and iteration 2 seed 31 (`distill_net_stage3_seed31.pt`), trained on guided-search ExIt + DAgger labels; raw argmax as `network_heur` | heuristic / heuristic | no (register-only) |
| `guided50_heur` | #122 Stage 2 network-guided SO-ISMCTS (`guided` kind) with the seed-25 network: PUCT priors (c_puct 1.25), network leaf values, Gumbel root (m 16), 50 iterations, `reveal=forget`, `verify=True`; its search constants enter its version hash; needs the compiled engine or `torch` | heuristic / heuristic | no (register-only) |
| `ismcts50_v2_a1` / `ismcts50_v2_a2` / `ismcts50_v2_a3` | #121 arms A1 / A2 / A3 (`ismcts_v2` kind): SO-ISMCTS 50 iterations, c 0.7, `reveal=forget`, `verify=True`, `early_stop=True`, heuristic sub-decisions for both seats inside the simulations; rollouts uniform random (A1), the snapshot's ε-greedy linear policy with ε 0.1 (A2), or random cut after 20 steps and scored by the committed leaf evaluator (A3, `ismcts_v2_leaf_value.json`); the arm's search settings and the evaluator / rollout-weights SHA-256 enter the version hash ([phase-ismcts-v2-protocol.md](phase-ismcts-v2-protocol.md)); not yet rated on the held-out block (deferred, [results §7](phase-ismcts-v2-results.md#7-ladder-rows-120-held-out-block-deferred)) | heuristic / heuristic | no (register-only) |

`random`, `bd_init`, `snapshot_det` and `snapshot_heur` also play a **mirror**
(the player against itself) for calibration; ISMCTS rows do not (too costly).
A `guided` row is a searching player like ISMCTS: it is costly (its pairings
use `--search-games`), `verify` is on, and the table counts its searches.
Adding the kind changed no other player's version hash (a test recomputes them
with the pre-`guided` formula). The same holds for the
`ismcts_v2` kind (#121): its rows are searching players too, and adding it
changed no recorded version.

**Information.** Every player decides through `choose_index(env, seat)` on its
own seat's view, with `reveal=forget`. ISMCTS determinizes what its seat cannot
see, and every ISMCTS row runs with `verify=True`: after each search the live
game's fingerprint is compared with the one before it, a mismatch raises, and
the table reports `verified/total` searches and a contamination count (which
must be 0). `early_stop=True` returns the same move as a full search (it only
skips iterations that cannot change the most-visited action), so it changes
cost, not play. One known limit: ISMCTS simulations reuse the live game's
per-seat selectors, so against `snapshot_heur` the search models its
opponent's heuristic sub-decisions. That is knowledge of the opponent's
policy, not of hidden cards.

## Schedule

All pairings of a seed block play the same games, a function of
(block, condition, game index) only:

* **Seeds.** `200,000,000 + block * 1,000,000 + condition_index * 20,000 + k`.
  The ladder space is disjoint from the training (0+), checkpoint
  (7,000,000), held-out (9,000,000), ISMCTS speed and rehearsal
  (31,000,000-65,000,000) and #119 A/B (94,000,000-95,000,000) spaces; a test
  asserts it. Condition indices are fixed (`starter_mix`, `random_opus1`,
  `same_FFVII`, `same_FFX`, `same_FFXIII`), so a condition keeps its seeds
  whatever subset is played. Room is left for more conditions.
* **Duplicates.** Games `2k` and `2k + 1` share a game seed, decks and first
  player; the two players swap seats. Over four games each player sits in each
  seat and goes first and second equally, so seat and first-player effects and
  deck luck in `random_opus1` and `starter_mix` cancel inside every pairing.
  The two halves of a duplicate are correlated, so the Wilson CIs below are
  slightly conservative.
* **Mirrors** would replay the identical game in both halves of a duplicate (a
  greedy policy against itself), which would make 0.5 an identity. They use
  their own seeds (`+ 10,000 + game index`), so their score is a measurement.
* **Policy RNG** is seeded from the game seed and the player's side in the
  pairing, never from the seat.
* **Conditions.** The five verified ones. A held-out random-deck condition over
  Opus I-III follows once such a deck builder exists (it gets a new condition
  index, so existing seeds do not move).

## Cache

One JSONL file per (player version, opponent version, condition, block):
`<cache>/<block>/<condition>/<a.id>@<hash>__<b.id>@<hash>.jsonl`, one line per
game index (the pair is ordered by key, so `A v B` and `B v A` are one file).
`plan()` lists, per pairing, the game indices not on file; `run()` plays only
those. Consequences, all tested:

* **A new player plays only its new pairings** (against everyone, plus its
  mirror). Existing pairings are untouched.
* **More games** (`--games 200` after `--games 100`) play only indices 100-199.
* **Interrupted runs resume**; a write cut off mid-line is replayed.
* **A new version of a player** (weights, sub-decision mode, iterations,
  search constants) has a new key and replays its own pairings.

The hash does *not* cover engine or heuristic code. After a rules, engine or
`heuristics.py` change, bump `LADDER_SCHEMA` in `ladder.py` (or use a fresh
`--cache`); each game record carries the commit that played it, and the table
lists all of them.

## Table

`ladder.md` / `ladder.json` contain, for one block:

* the commit(s) that played the cached games and the commit the table was built
  at (with a dirty flag), `PYTHONHASHSEED` values, the seed block and its
  derivation, bootstrap settings, Python and numpy versions;
* every player's sub-decision (targets and payments) modes, version hash and
  weights hash;
* **ratings:** a Bradley-Terry fit on the Elo scale (400 / ln 10 x log
  strength), anchored at `random` = 0, with a 95% percentile CI from a
  bootstrap that redraws each (pairing, condition) cell's wins / draws / losses
  (1,000 resamples). A prior of half a virtual game per observed pairing keeps
  an unbeaten player finite. Draws count half;
* **the full pairwise matrix** with Wilson CIs, so non-transitivity stays
  visible, and a list of significant three-player cycles;
* **seat split** per player (went first / second, seat 0 / 1) and **per-condition
  ratings**;
* per-pairing, per-condition counts (games, wins, draws, losses, seconds per
  game);
* safety counts: aborted (crash / action-space overflow), truncated, verified
  searches, contamination.

**Checks** (the table says `PASS`, `FAIL` or `INCOMPLETE` if a needed player is
missing):

* **Calibration:** the `random` and `snapshot_det` mirrors land at 0.5 within
  their Wilson CI (the other mirrors are printed). With 95% intervals a correct
  harness still misses about one mirror in twenty, so a `FAIL` on one mirror
  calls for a bigger `--games`, not an immediate bug hunt.
* **Order:** ISMCTS50 > `snapshot_det` > `bd_init` > `random` (the order verified
  in #94) holds in the ratings. The table also states whether each adjacent
  pair's *direct* CI excludes 0.5; ISMCTS50 against the snapshot is worth only
  about 7 points, which needs a few hundred search games to resolve.

## Cost

Search time is 99.9% of an ISMCTS game, so a pairing costs about
`games x (seconds per game of each seat)`. Per seat, with early stop on:

| Player | `--plan` estimate | Measured, first run (12 workers on 14 threads) |
| --- | --- | --- |
| `random`, `bd_init`, `snapshot_*` | 0.05 s | 0.05-0.15 s |
| `ismcts10` | 12 s | 17-28 s |
| `ismcts25` | 30 s | 43-63 s |
| `ismcts50` | 60 s | 92-121 s |
| `ismcts100` | 120 s | not run |
| `guided50_heur` | 25 s (0.5 s per iteration) | about 26 s in #122 Stage 2 |

The estimate is the single-process figure from
`docs/phase-ismcts-speed-results.md` (about 1.2 s per iteration); the
measured column is wall time per game of each ISMCTS pairing against a cheap
player under a loaded machine. An ISMCTS v ISMCTS game costs the sum of both
seats (`ismcts25` v `ismcts50`: 160 s measured). `--plan` prints the estimate,
so plan for roughly 1.5-2x on a shared box.

Both columns predate #128. ISMCTS games now take about 0.4 times as long and
guided games about 0.55 times ([speed.md](speed.md)), so `--plan`, which still
prints the old figures, overestimates.

Default budget (`--games 100 --search-games 8`, five conditions, seven
players): 10 cheap pairings x 500 games (about 1 CPU-minute each) and 15
ISMCTS pairings x 40 games. The estimate is 7.0 CPU-hours, dominated by
`ismcts50` (3.4 h) and `ismcts25` (1.7 h); the first run played 12.2 hours of
game time in 63 minutes on 12 workers. Keep the 10/25-iteration rows small and
add 100 iterations only if the order needs it. To tighten one pairing, raise
`--search-games` for it (for example `--players ismcts50 snapshot_det
--search-games 40` adds 160 games to that pairing only, about 22 minutes);
cached games are kept.

## Adding a player

1. **Freeze it.** The policy must implement `choose_index(env, seat)` and
   `observe_outcome(reward)`, must not train, and must act only on what its seat
   can see. A new weights file goes in `learning/weights/` (its hash is part of
   the player's version).
2. **Register it** in `learning/ladder.py`:

   ```python
   REGISTRY["my_player"] = Player(
       "my_player",
       "linear_q",
       sub_decisions="heuristic",
       weights="my_weights.json",
       arm="cards",
       mirror=True,
       note="what it is",
   )
   ```

   For a new kind of policy (#24 CPU agent, #122 network, #17 / #98 LLM probe),
   add a factory first:

   ```python
   @register_kind("network")
   def _network_policy(player, seed):
       return MyPolicy(load(player.weights), seed)
   ```

   Extra constructor arguments belong in new `Player` fields so they enter the
   version hash. A player that takes more than a second per game (an LLM
   probe, a network on CPU) sets `seconds=` (its estimate per game); it is then
   "costly" like ISMCTS: its pairings use `--search-games`, play one game per
   task, and show up with that estimate in `--plan`.
3. **Run** with the id in `--players` (add it to `DEFAULT_PLAYERS` if the pool
   should always include it). `--plan` first shows exactly the pairings that
   will be played; nothing else is replayed.
4. **Read the table's calibration row** for the new player: add `mirror=True`
   when it is cheap enough.

## Claims come from the held-out block

The ladder has two named seed blocks. `dev` is for building and tuning a
player, smoke runs and the ladder's own bring-up; `heldout` is reserved for
claims. The rule:

* Choose, tune and select players and settings on `dev` (or any integer block
  of your own).
* A claim in an issue, PR or results document ("X beats Y", "X is rated N")
  quotes a `--block heldout` table built *after* the choice is frozen, with the
  commit and the CIs, and says which block it came from.
* Do not tune on the held-out block, and do not re-run it to pick a better
  outcome. If a claim needs fresh games, add a new block id rather than reusing
  `heldout`.
* The table's header says `HELD-OUT (claim-eligible)` or
  `development (not claim-eligible)`.

Tuning against any fixed set of opponents overfits that set; the ladder's pool
is a benchmark, not a training target.

## Limits

* Bradley-Terry assumes transitivity. The matrix and the cycle list are the
  check; publish both.
* A rating is only as wide as the pool: it says nothing about players that
  exploit a weakness no pool member has.
* Win rates against the pool depend on the sub-decision mode. Compare
  `snapshot_det` with `snapshot_heur` rows, not with pre-#119 numbers measured
  under a different mode.
* Results are specific to the five conditions and to Opus I decks.

Related: #24 (CPU agent), #17 / #98 (LLM player), #78, #94, #119, #121, #122,
#123. First run: [benchmark-ladder-results.md](benchmark-ladder-results.md).
