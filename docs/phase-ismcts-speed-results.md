# SO-ISMCTS speed paths: verified results

> **Sub-decision mode.** Every result in this document was measured with
> `SeededSelectors(mode="deterministic")` (first legal target, which is the
> chooser's own permanent whenever both sides are legal; EX Burst and "you
> may" always yes; effect discards take Hand index 0) and the env's seeded
> random payment agent. Heuristic sub-decisions (#119) are opt-in and were not
> used; see
> [simulation.md](simulation.md#sub-decision-selectors-deterministic-random-heuristic-issue-119).

**Answer first: the speed paths are exact and faster.** The protocol is
`docs/phase-ismcts-speed-protocol.md`. Its code, tests and text were
committed and pushed as `a24d9c7` before any formal run.

- **Exactness (C1).** With early stop off (the default), the new code
  plays every checked game exactly as `b4fadb1`, the code behind the
  verified result:
  - 15/15 recorded ISMCTS games and 180/180 baseline checkpoint selections
    in the registered replay stage, under PYTHONHASHSEED 0 and 2;
  - 300/300 more recorded protocol games;
  - all 10 recorded frozen linear-Q jobs (5,500 games);
  - 40/40 fresh-seed games, field for field, including all 3,448,203
    simulated steps.
- **Early-stop exactness (C2).** With `--early-stop`, the moves and games
  are the same: 300/300 recorded protocol games and 40/40 fresh games.
  Only the recorded iteration counts shrink.
- **Speed (C3).** On 40 fresh games at the registered settings:
  - The new code is **1.206×** as fast as `b4fadb1` per ISMCTS game,
    paired 95% CI **[1.181, 1.229]**.
  - With early stop it is **1.378×**, CI **[1.344, 1.410]**: 1.143×
    [1.119, 1.167] on top of the new code.
  - Frozen linear-Q games run **1.094×** faster, CI [1.081, 1.106].
- **The verified result stands unchanged (C4).** The protocol's recorded
  games and selections replay exactly on the new code. So every number in
  `docs/phase-ismcts-results.md`, including G_ismcts .5727 vs
  `td_lambda_random_cards` .4475, +12.52 points, CI [+9.57, +15.47], 15/15
  and 5/5, holds as recorded. It was not rerun, reset or rewritten.
- **Recomputed costs, for the protocol run's conditions:**
  - 83.3 s per game becomes about **69.1 s**, or **60.5 s** with early
    stop.
  - 3.19 s per search becomes **2.65 s**, or **2.32 s**.
  - The ~1,111× cost relative to linear-Q becomes about **1,009×**, or
    **882×**.

The earlier estimate of 1.4–1.7× for the engine fast paths was too high;
§5 corrects each estimate. No algorithm change was made, and no strength
is claimed (§7).

## 1. What was run

- **Code:**
  - BASE is `b4fadb1`. Its code is exactly that of `00936fe`, the commit
    the protocol ran from, since `b4fadb1` adds only the results doc.
  - NEW is `a24d9c7`.
  - Each ran from a clean detached worktree. Every harness run's
    `.meta.json` records `dirty: false`, and R1's `run_meta.json` records
    `a24d9c7`.
  - The six harness scripts matched their registered sha256 hashes.
- **Environment:** `PYTHONHASHSEED=0`, except R1, which ran under both 0
  and 2. `SDL_VIDEODRIVER=dummy`, Python 3.12.3, lupa 2.8.
- **Machine:** i7-5960X under WSL2 (7 cores / 14 threads, 47 GB).
  During the timed runs (R4, R5, R3) only background services ran besides
  them. During R2, which is not timed, the test suite and the merge
  preview ran too.
- **Runs, in the registered order (all on 2026-12-11, PST):**
  - **R4:** 13:34–13:54. Six single-threaded processes, load 5–6.
  - **R5:** 13:55–13:59. Six processes.
  - **R3:** 13:59–14:01. Four processes.
  - **R1:** 14:01–14:05 (hash seed 0) and 14:05–14:08 (hash seed 2), 12
    workers. The replay stage ran on a writable copy of the original
    outputs. Each seed's copied evidence file was deleted before its run,
    so the file read afterwards could only come from that run.
  - **R2 and R2-ES:** 14:08–15:11, six workers each, concurrently.
- **Originals:** the protocol outputs stayed read-only. Their sha256
  manifest (623 files) verified after all runs.

## 2. Exactness evidence

| Run | What | Result |
|---|---|---|
| R1, hash seed 0 | registered replay stage on NEW: 15 recorded ISMCTS games + 180 baseline checkpoint selections | **15/15 and 180/180 match** |
| R1, hash seed 2 | the same, under PYTHONHASHSEED=2 | **15/15 and 180/180 match** |
| R2 | 300 recorded protocol games (each job's `g == 1` game of every opponent × opp × order; 150 vs the snapshot, 150 vs `RandomPolicy`), whole record and every search counter | **300/300 identical**: all 399,600 iterations and 26,809,296 simulated steps |
| R2-ES | the same games with `--early-stop` | **300/300**: same record and moves; 352,752 + 46,848 skipped = 399,600 recorded iterations; simulated steps 13.8% fewer |
| R3 | 10 recorded frozen jobs (`snapshot_mirror`, `init`; 5 conditions; seed 22; 5,500 linear-Q games) on BASE and on NEW | **10/10 equal** to the recorded output on both |
| R4 | 40 fresh games (seeds 25–27, game seeds 62,000,000+), NEW vs BASE, whole record | **40/40 identical** |
| R4 | NEW+ES vs BASE | **40/40**: same games and moves; 45,627 + 6,523 skipped = 52,150 iterations |
| R5 | each item reverted to its `b4fadb1` code vs all items, 10 games each | **0 mismatches** in all five arms |

In every R2, R4 and R5 game, every search was verified against the live
game, with 0 contamination, 0 crashes and 0 aborted games.

The new tests (`tests/test_simulation_speed_paths.py`, 16 tests) check each
path against the code it replaced:
- the break scan against the original scan, in played games, with the
  floor forced off as well;
- the floor property at every rule-process entry, in real games with
  scripted grants;
- payments against the exhaustive reference, including 100+ cases with
  too few sources;
- the spend cache against the inline loop;
- the ability index against the linear scan;
- the `random.Random` copy (state, independence, subclasses, shared
  references, a whole env);
- the early stop: its bound, the same moves and RNG over consecutive
  searches, the same held-out game, and off by default in the registered
  protocol.

## 3. Speed

**R4, the primary timing workload.** 40 fresh games at the registered
settings (50 iterations, c = 0.7, `max_sim_steps` 5000, verify on): 30
against the snapshot and 10 against `RandomPolicy`, both seats, all five
conditions. Each arm ran as two single-threaded processes, and all six
processes ran at once:

| Arm | s/game | games/min | s/search | s/decision | iterations | skipped | simulated steps | max RSS MB |
|---|---|---|---|---|---|---|---|---|
| BASE `b4fadb1` | 55.51 | 1.081 | 2.126 | 1.435 | 52,150 | 0 | 3,448,203 | 136 |
| NEW `a24d9c7` | 46.05 | 1.303 | 1.763 | 1.190 | 52,150 | 0 | 3,448,203 | 135 |
| NEW + early stop | 40.27 | 1.490 | 1.542 | 1.041 | 45,627 | 6,523 | 2,958,734 | 136 |

- **Speedup per game** (Σ seconds ratio, 10,000-game bootstrap):
  - NEW vs BASE: **1.206 [1.181, 1.229]**;
  - NEW+ES vs NEW: **1.143 [1.119, 1.167]**;
  - NEW+ES vs BASE: **1.378 [1.344, 1.410]**.

  Search time alone gives the same ratios: 1.206 and 1.379.
- **Throughput:** games/s per process is 0.0180, 0.0217 and 0.0248.
- **Memory:** unchanged, 135–136 MB, which passes A4 (≤ 1.05×).
- **Early stop:** it skipped 12.5% of iterations. Simulated steps fell
  14.2%.

**R3, frozen linear-Q games.** 5,500 games per arm, with four processes at
once. BASE took 0.0439 s per game and NEW 0.0401 s, so NEW is **1.094×**
faster, CI [1.081, 1.106] (bootstrap over the 10 jobs).

**R5, per-item attribution.** These are secondary results: 10 games at 20
iterations per arm, all six arms at once. The ratio is the time with the
item reverted to its `b4fadb1` code divided by the time with every item,
so above 1 means the item saves time:

| Item | Ratio | 95% CI | Verdict (A3) |
|---|---|---|---|
| E1 break scan: power floor + lazy grant sources | **1.122** | [1.104, 1.140] | ships |
| P1–P4 payments: early return, lazy Backup Elements, spend cache, `isdisjoint` / plain count | **1.057** | [1.046, 1.067] | ships |
| S2 clone: `random.Random` copied by state | 1.009 | [1.002, 1.019] | ships; inside the ±2% band, so no separate speed is claimed |
| E4 only-Pass test without building a `Pass` | 1.003 | [0.995, 1.010] | ships; no separate speed claimed |
| E5 registry ability index | 1.000 | [0.990, 1.011] | ships; no separate speed claimed |

No item is slower (A3's removal threshold was 0.98). The product of the
ratios, about 1.20, agrees with R4's 1.206.

## 4. Recomputed figures

The verified results quote 83.3 s per game, about 3.2 s "per decision",
and about 1,100× the cost of linear-Q. Those were measured in the protocol
run, on 12 workers on a partly shared machine. Their exact values from the
recorded games are:
- 83.33 s per game;
- 3.193 s per **search**. Per decision, single-action decisions included,
  it is 2.136 s, so "3.2 s per decision" in the verified results means per
  search;
- 0.0750 s per frozen linear-Q game (`snapshot_mirror` and `init`), so
  ISMCTS cost 1,111.6× a linear-Q game.

Under the same conditions, scaled by the measured paired speedups:

| Figure | Recorded (BASE) | NEW | NEW + early stop |
|---|---|---|---|
| s per ISMCTS game | 83.3 | **69.1** | **60.5** |
| s per search | 3.19 | **2.65** | **2.32** |
| s per decision | 2.14 | **1.77** | **1.55** |
| ISMCTS / linear-Q cost per game | 1,111.6× | **1,009×** | **882×** |
| protocol-run throughput, 12 workers | ~500 games/h | ~603 games/h | ~689 games/h |

- **The cost ratio falls less than the ISMCTS time,** because the engine
  paths also make linear-Q games 1.094× faster.
- **In this run's own measurements,** ISMCTS cost 1,264× (BASE), 1,147×
  (NEW) and 1,003× (NEW+ES) a linear-Q game. R4 ran six processes at once
  and R3 four, so these ratios are approximate.
- **The projections assume** the speedup measured on this machine carries
  over to the protocol run's 12-worker load.

## 5. Earlier estimates vs measured

The earlier estimates, made before any of these paths existed, are
corrected here:

| Earlier estimate | Measured | Verdict |
|---|---|---|
| Engine fast paths combined 1.4–1.7× | **1.206×** for ISMCTS (engine and clone paths), 1.094× for linear-Q | **too high**: the round's power sources, one-payment checks and settled legal actions were already in place |
| "Only Pass?", one payment, CP < cost: 15–25% | only-Pass is rejected (no saving possible) and one payment was already done; the CP < cost paths fall inside the 5.7% payment group | **too high**: under 6% |
| Power cache within a round: 10–15% | E1 power floor: time ratio 1.122, saving 10.9% | **confirmed** |
| Reuse payment lists within a decision: 5–10% | already in place for the legal actions; the new within-call spend cache is part of the 5.7% payment group | **too high as a new saving** |
| Early stop: 10–30%, unmeasured | 12.5% of iterations skipped in R4 (11.7% on the 300 recorded games); 1.143× (saving 12.5%) | **low end confirmed** |
| Lighter cloning: ≤ 5% | the clone was 5.6% of game time (exploratory, protocol §9); the `Random` copy saves about 1% (1.009); sharing spaces would add at most about 0.9% and is rejected | **bound correct; about 1% realized** |
| Truncated playouts: ~3× fewer engine steps | not implemented. Exploratory step counts (§8): truncating at 20 steps would cut 68% of simulated steps (3.2× fewer), and at 15 steps 76% (4.1×), before the cost of evaluating the cut-off position | **plausible as an upper bound**, unverified, and it changes play |

## 6. Per-item status

| Listed item | Status | Implemented | Tested | Exact (verified) | Measured | Speed |
|---|---|---|---|---|---|---|
| "Only Pass?": stop at the first legal non-Pass | `PARTIAL_rejected_only_pass_needs_full_scan`. E4, an exact micro-path, ships | E4 only | yes | yes (R1–R5) | R5 | 1.003, no claim |
| Playability: find one valid payment | `ALREADY_IMPLEMENTED` before this follow-up (`limit=1`) | — | existing | — | — | — |
| Skip early when CP < cost | `IMPLEMENTED_VERIFIED` (P2 early return, P1 lazy setup) | yes | yes | yes | R5 payment group | 1.057 with P3/P4 |
| Cache power and continuous effects within a round | `IMPLEMENTED_VERIFIED` as the E1 power floor (the round cache existed) | yes | yes | yes | R5 | **1.122** |
| Reuse payment lists within a decision | `ALREADY_IMPLEMENTED` for the legal list. P3 and P4 within one enumeration ship. Skipping `apply`'s validation: `PARTIAL_rejected_unsafe_validation_skip` | P3, P4 | yes | yes | R5 payment group | in 1.057 |
| Early search stop | `IMPLEMENTED_VERIFIED_OPT_IN` (`--early-stop`; off in the registered protocol) | yes | yes | yes (C2) | R4 | **1.143** over NEW |
| Lighter cloning by sharing static structures | S2 `Random` copy: `IMPLEMENTED_VERIFIED`. Sharing: `PARTIAL_rejected_mutable_spaces_outside_fingerprint` | S2 | yes | yes | R5, clone timing | 1.009, no claim |
| Registry ability index (E5; found while profiling) | `IMPLEMENTED_VERIFIED` | yes | yes | yes | R5 | 1.000, no claim |
| Truncated playouts (15–20 steps) with a heuristic or linear-Q eval | `PARTIAL_needs_owner_permission_and_own_preregistration` | no | — | — | step-count bound only | not claimed |
| Subtree reuse | `PARTIAL_needs_owner_permission_and_own_preregistration` | no | — | — | no | not claimed |
| λ / c / iteration / budget / rollout / heuristic / teacher changes | `PARTIAL_needs_owner_permission_and_own_preregistration` | no | — | — | no | not claimed |

Every algorithm change changes what ISMCTS plays. Each would need the
owner's permission and its own pre-registered strength test on fresh seeds
(25 or later), and this follow-up has neither, so none was made.

## 7. Scope and what is not claimed

- **Exactness** is shown on the paths these runs exercise: five
  conditions, both opponents, both seats, the linear-Q controls and the 180
  baseline selections. It holds under PYTHONHASHSEED 0 and 2, and the full
  test suite backs it elsewhere. The early stop's exactness rests on its
  bound (§1 of the protocol) and is checked on 340 games.
- **Speed numbers** hold for this machine, Python 3.12.3, lupa 2.8 and
  these settings, under the loads described in §1. Other hardware will
  differ.
- **Not claimed:** any strength change (the algorithm and every setting
  are unchanged), any broadening of the verified result, or a separate
  speed for S2, E4 or E5.

## 8. Deviations and exploratory notes

- **One execution deviation; the specification did not change.** R2 and
  R2-ES ran concurrently on six workers each, where the protocol names 12
  workers. Each game is a pure function of its task, so the worker count
  cannot change any result; it only spread the 600 games over the
  machine's threads.
- **A failed launch.** One launch command (R5's) failed before starting
  anything: a `pkill` pattern matched its own shell. It was relaunched
  unchanged. No run was interrupted or repeated.
- **Exploratory, not evidence: rollout lengths.** One extra process ran
  alongside R2, on game seeds 62,000,040–62,000,043 at the registered
  settings. It counted the simulated steps of each iteration without
  changing play. Over 4,200 iterations it found a mean of 57.5 steps per
  iteration (median 49, 90th percentile 121). Truncating at 20 steps would
  cut 68% of simulated steps, and at 15 steps 76%. That bounds an
  unimplemented, play-changing item and is not a measured speedup.
- **Smoke tests, before the protocol commit:** each harness script ran
  once on tiny inputs (two recorded games replayed with and without early
  stop, one frozen job, one fresh game, one ablation game). All matched.
  They are disclosed here and are not counted as evidence.
