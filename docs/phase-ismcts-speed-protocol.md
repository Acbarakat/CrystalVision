# SO-ISMCTS speed paths: protocol

**Status: pre-registered before any formal speed run.** This follow-up to
PR #94 (item 53, issue #93) adds speed paths that must not change any game.
It fixes the inventory, claims, runs, analysis, acceptance and stop rules
below before any formal run. The exploratory measurements made while
building the paths are disclosed in §9 and are not evidence.

## 0. What does not change

- **The verified result is not rerun, reset or rewritten.** G_ismcts .5727
  vs `td_lambda_random_cards` .4475, +12.52 points, paired CI95 [+9.57,
  +15.47], 15/15, 5/5. Its outputs (`protocol500`, 623 files) are
  read-only, and a sha256 manifest of them (manifest hash `056b2882…`) is
  checked after every run below.
- **The algorithm and every registered setting stay as they are:** 50
  iterations, c = 0.7, random rollouts, `max_sim_steps` 5000,
  reveal=forget, verify on. There is no `checkpoint_ema`, no `alpha_decay`
  and no change to any claim.
- **Reading of the task's stop list:**
  - Engine/rules changes are made only for the listed behavior-identical
    fast paths, each verified bit-identical, and nothing unrelated.
  - The runner gains one opt-in flag (`--early-stop`, off by default), so
    its registered defaults and replay stage are unchanged.
  - Tests are only added (`tests/test_simulation_speed_paths.py`). No
    existing test or test data changes.

## 1. Inventory of the listed speedups

Each listed item was checked against the code at b4fadb1, the PR #94 head
before this follow-up. Numbers come from the exploratory instrumentation
in §9.

| # | Listed item | State at b4fadb1 | This follow-up |
|---|---|---|---|
| 1 | "Only Pass?": stop at the first legal non-Pass | Not done | **Rejected** (see below). Only E4, the same test without building a `Pass` for each check |
| 2 | Playability: find one valid payment | **Already done** (`limit=1` in `_hand_play_actions`, `activated_actions`) | Not duplicated |
| 3 | Skip early when available CP < cost | Partly done: the loops were skipped, but setup still ran | P2: return before any setup; P1: per-Backup Element options read lazily |
| 4 | Cache power and continuous effects within one round of rule checks | Partly done: grant sources were looked up once per side per round | E1: power floor (see below) and lazy grant sources |
| 5 | Reuse payment lists within a decision | **Already done** for the decision's legal actions (`take_settled_actions`) | P3: spend options cached per generated-CP sequence within one enumeration. P4: `isdisjoint` and a plain count instead of `Counter` |
| 6 | Early search stop | Not done | S1: opt-in exact early stop |
| 7 | Lighter cloning by sharing static structures | Not done | S2: exact cheaper copy of `random.Random`. Sharing static structures is **rejected** (see below) |
| 8 | Truncated playouts, subtree reuse, any λ/c/iteration/budget/rollout/heuristic/teacher change | Not done | **Not implemented.** These are algorithm changes: each needs owner permission and its own pre-registration with fresh seeds, and this follow-up has neither (`PARTIAL_needs_owner_permission_and_own_preregistration`) |

An extra path found while profiling: **E5**, the registry's ability index.
`activated_by_id` scanned every script on each call. It is now a dict built
at load, keeping the first match in load order. Ids are unique anyway,
since each is derived from a unique card code.

**Why "only Pass?" is rejected.** On 5 dev games, `_run_priority` made
123,582 only-Pass checks (39 µs each) and 40,026 other checks (233 µs
each). An only-Pass answer needs the full scan, to know nothing else is
legal. A non-Pass answer is already kept as the decision's legal-action
list. Stopping at the first non-Pass would therefore only move the work to
the environment's next `legal_actions` call. Skipping the legality check
in `apply` for a chosen payment (about 4%) was also considered and
rejected: it is the engine's legality check for every caller.

**E1, the power floor.** The registry checks on load that no power grant
is negative. All 20 grants in the 209 shipped scripts are +1000 or more.
- In that case, current power is at least printed (or overriding) power
  plus the temporary bonus. A permanent whose `power` exceeds
  `max(damage, 0)` cannot be broken, and its grants need not be read.
- A registry that does not report the check, or reports a negative grant,
  turns the floor off.
- On 5 dev games there were 1.94 M `_is_broken` cases. 1,030,473 were
  undamaged non-Forwards (already skipped at b4fadb1), 905,588 are settled
  by the floor, and 6,843 need exact power.

**S2, and why sharing is rejected.** Each iteration's clone deep-copied
three `random.Random` objects element by element: the game RNG, the
payment agent and the selectors. That was about 40% of clone time.
- The new copy builds what `deepcopy` builds (`Random()` plus `setstate`),
  but it reuses the immutable state tuple instead of visiting its 625
  integers. It applies to that exact class only; subclasses keep the
  default path.
- Sharing the gymnasium spaces, about 25% of the remaining clone time or
  about 0.9% of game time, is rejected. The spaces are mutable (`seed` and
  `sample` move their `np_random`), and they lie outside the live-game
  fingerprint, so a shared mutation would go undetected.

**S1, the early stop.** Each iteration adds exactly one visit to one root
child, and the move chosen is the live key with the most visits.
- Once the leader's visits exceed the runner-up's by more than the
  remaining iterations, no remaining iteration can change the choice.
- The search then stops and draws the one `getrandbits(64)` that each
  skipped iteration would have taken. The policy RNG, and so every later
  search, is unchanged.
- It is opt-in because it changes the recorded `iterations` and
  `sim_steps`, which the registered replay stage compares.

## 2. Claims

- **C1 (exactness).** NEW, with early stop off (the default), plays every
  game exactly as BASE does. That covers:
  - outcomes, steps and turns;
  - every search counter (iterations, sim_steps, rollout truncations,
    verified searches, contamination);
  - `card_log`;
  - the baseline checkpoint selections, under PYTHONHASHSEED 0 and 2.
- **C2 (early-stop exactness).** NEW with `--early-stop` chooses the same
  move at every decision, so:
  - outcome fields, `decisions`, `searches`, `single_action`,
    `verified_searches`, `contamination` and `card_log` are identical;
  - `iterations + iterations_skipped` equals BASE's `iterations`;
  - `sim_steps` is no larger.
- **C3 (speed).** NEW takes less time per ISMCTS game than BASE at the
  registered settings, and NEW+ES less than NEW. Each is a paired ratio
  with a 95% CI.
- **C4 (no effect on the verified result).** This follows from C1: the
  verified protocol games replay exactly, so every number in
  `docs/phase-ismcts-results.md` stands unchanged without a rerun.

## 3. Arms, control and baseline

- **BASE (control):** b4fadb1, the code that produced the verified
  result, in a clean detached worktree.
- **NEW:** the commit that adds this document, in a clean detached
  worktree, with early stop off.
- **NEW+ES:** NEW with `early_stop` on.
- **Baseline result:** the verified protocol outputs, read-only.

## 4. Evidence runs

All runs are fixed here. The four harness scripts (`fresh_games.py`,
`replay_recorded.py`, `frozen_replay.py`, `ablation.py`, plus
`provenance.py`) are thin loops over committed runner functions. They run
with `PYTHONPATH` set to the checkout under test, and each writes a
`.meta.json` with the commit, a dirty flag, PYTHONHASHSEED, the Python and
lupa versions, and the platform. `analyze_speed.py` computes §5 and §6.
The scripts are fixed by these sha256 hashes (first 16 hex digits); any
later change to them is a disclosed deviation:

| Script | sha256 |
|---|---|
| `provenance.py` | `542a2821f1fd1578` |
| `fresh_games.py` | `f16a6332978dde6c` |
| `replay_recorded.py` | `68a3ca707ec1e1b3` |
| `frozen_replay.py` | `6af233da9a7159ab` |
| `ablation.py` | `4736e92efc878742` |
| `analyze_speed.py` | `9e0947afc0ee36a9` |

- **R1, the registered replay, unchanged.** The runner's own replay stage
  with NEW code, on a writable copy of the original outputs:
  `phase_ismcts --out <copy> --stages replay --workers 12`, under
  PYTHONHASHSEED=0 and again under PYTHONHASHSEED=2. It replays 15
  recorded ISMCTS games (`--replay-per-job 1`) and all 180 baseline
  checkpoint selections. **Pass:** `all_match` for both hash seeds.
- **R2, a stratified replay.** 300 recorded games: the `g == 1` game of
  every opponent × opp × order in each of the 15 jobs (150 vs the snapshot,
  150 vs `RandomPolicy`). NEW code, PYTHONHASHSEED=0, 12 workers.
  - **Pass:** the whole record is equal, except `seconds`, `search_seconds`
    and `maxrss_mb`.
  - **R2-ES:** the same games with `--early-stop`. **Pass:** C2 holds for
    each.
- **R3, the frozen linear-Q controls.** `frozen_job` for `snapshot_mirror`
  and `init` on all five conditions at seed 22: 10 jobs, 5,500 games. BASE
  and NEW run concurrently, two processes each.
  - **Pass:** each output equals the recorded protocol output, every
    `seconds` field aside.
  - This run also gives the linear-Q cost per game.
- **R4, fresh-seed games (exactness and the primary timing).**
  - **Workload:** 40 games at the registered settings. Game `i` has
    - condition `CONDITIONS[i % 5]`;
    - seed `(25, 26, 27)[i % 3]`;
    - opponent `RandomPolicy` if `i % 4 == 3`, else the snapshot (30 vs
      the snapshot, 10 vs random);
    - opp `(i // 5) % 5`;
    - order first if `(i // 2) % 2 == 0`, else second;
    - `g = i`;
    - game seed `62,000,000 + i`.
  - **Seed space:** disjoint from the protocol's held-out space
    (9,000,000+), the tests (41 M, 43 M) and the exploratory runs (61 M).
  - **Execution:** BASE, NEW and NEW+ES each run as two single-threaded
    shards (even and odd `i`). All six processes start together on an
    otherwise idle machine, and the load is recorded.
  - **Exactness:** NEW vs BASE (C1), comparing whole records except
    `seconds`, `search_seconds` and `maxrss_mb`; NEW+ES vs BASE (C2).
- **R5, per-item attribution (secondary).**
  - NEW runs with one item reverted to its b4fadb1 code, patched in from
    `git show`: `break_scan` (E1), `payment` (P1–P4), `only_pass` (E4),
    `registry_index` (E5) and `clone_random` (S2, deepcopy's own path), plus
    `none`.
  - Each arm plays 10 games at 20 iterations, game seeds `64,000,000 + i`,
    with the R4 task formula otherwise. The six processes run concurrently.
  - Every arm must match `none` exactly. Each item's attribution is
    time(revert)/time(none).

**Order:** R4, R5, R3, R1, then R2 and R2-ES.

## 5. Metrics and analysis

- **Speedup:** Σ BASE seconds / Σ NEW seconds over the paired R4 games,
  with a 95% CI from 10,000 bootstrap resamples of games (RNG seed 0). The
  same is computed for NEW+ES vs NEW, NEW+ES vs BASE, and for search
  seconds.
- **Throughput and memory:** per single-threaded process, s/game, s/search,
  s/decision, games/s and games/min (60 / mean s/game), and max RSS.
- **Recomputed figures:**
  - 83.3 s per game becomes 83.3 / S for the protocol run's conditions.
  - 3.2 s per search becomes 3.2 / S_search.
  - The ~1,100× ratio becomes ISMCTS s/game divided by linear-Q s/game,
    measured on each code. Projected to the protocol run, it is
    1,111 × S_linear / S_ismcts.
- **Earlier estimates, each set against its measurement:**
  - 1.4–1.7× combined;
  - 15–25% (only-Pass, one payment, CP < cost);
  - 10–15% (power cache);
  - 5–10% (payment reuse);
  - early stop 10–30%;
  - lighter cloning ≤ 5%;
  - truncated playouts ~3×, which is not implemented and is only bounded
    from step counts.

## 6. Acceptance (all required to ship)

- **A1 (C1).** All of the following must hold:
  - R1: `all_match` under both hash seeds;
  - R2: 300/300;
  - R3: 10/10 jobs equal;
  - R4: NEW 40/40 identical to BASE;
  - R5: every arm identical to `none`.

  Any mismatch falsifies C1. The responsible item, isolated with R5's
  patching, is then removed from the PR.
- **A2 (C2).** R2-ES 300/300 and R4 NEW+ES 40/40. Otherwise the early stop
  is removed.
- **A3 (speed).**
  - The engine and clone paths ship only if R4's NEW/BASE CI lower bound is
    above 1.00.
  - An item whose R5 ratio is below 0.98 (its revert measurably faster) is
    removed.
  - An item between 0.98 and 1.02 is kept, as exact and not slower, but no
    separate speed is claimed for it.
  - The early stop ships (opt-in) only if NEW+ES/NEW has a CI lower bound
    above 1.00.
- **A4 (memory).** NEW's max RSS is at most 1.05 × BASE's.
- **A5 (hygiene).** All of the following must hold:
  - the full test suite passes;
  - `ruff check` is clean;
  - `ruff format --check` flags only the 14 files already flagged before
    this follow-up;
  - `git diff --check` is clean;
  - the originals' manifest verifies after all runs.

## 7. Stop and falsification

- **Stop** and report at once if any exactness check fails, contamination
  is above 0, or NEW crashes where BASE does not.
- **Falsification:** C1 by any single A1 mismatch; C2 by any A2 mismatch; C3
  by a CI lower bound at or below 1.00.
- **No tuning** after seeing a formal result, and no rerun for a better
  number. An interrupted run is rerun in full and disclosed.

## 8. Scope

- **Speed numbers:** this machine only (i7-5960X, 7 cores / 14 threads,
  WSL2), Python 3.12, lupa 2.8, and these settings.
- **Exactness:** shown on the paths these runs exercise (five conditions,
  both opponents, both seats, the linear-Q controls and the baseline
  selections), and backed by the full test suite elsewhere.
- **No strength claim.** The verified result is neither strengthened nor
  broadened.

## 9. Exploratory measurements (disclosed; not evidence)

These were made before this protocol, in a separate seed space (seed 901,
game seeds 61,000,000 + i):

- **Dev bench, 10 games × 10 iterations:**
  - BASE took 81.4–83.4 s.
  - With E1, E4 and P1–P4, 71.3 s; with E5 added, 68.5 s (1.19×). Both had
    0 mismatches.
  - With S2 added, 65.9 s vs BASE 82.5 s (1.25×, 0 mismatches), run
    concurrently with a third process.
- **4 games × 50 iterations, early stop off vs on:** 146.9 vs 124.3 s
  (1.18×). 15.7% of iterations and 15.2% of simulated steps were skipped,
  with 0 mismatches.
- **Early-stop potential, with no behavior change:** 15.16% of 5,500
  iterations were skippable over 110 searches.
- **Clone cost:** 1,814 → 1,091 µs per clone, and 5.6% → 3.5% of game time
  (3 games × 10 iterations).
- **Sampling profiles and per-call instrumentation on 5 dev games:** the
  numbers in §1. At BASE:
  - `_run_priority` was 61% of inclusive time;
  - `_legal_actions` 37%;
  - `payment_options_for_spec` 20.7%;
  - `_apply_rule_processes` 17.6% (8.8% after E1);
  - clone 5.3%.
