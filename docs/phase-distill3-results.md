# Search distillation Stage 3 (iteration / DAgger): verified results (#122)

> **Sub-decision mode.** Every result here was measured with the heuristic
> sub-decisions of #119 Stage A for both seats, as in Stages 1 and 2
> ([phase-distill-results.md](phase-distill-results.md)). The numbers are
> **not comparable** with results under the deterministic defaults.

**Answer first: Stage 3 passes. Both registered iterations improved the
network, on fresh held-out games against the snapshot and head to head on the
ladder's held-out block. The expert's own improvement was significant in
iteration 1 only.** Every gate item has its evidence, so nothing is
`PARTIAL`. Each iteration's expert was the guided search at 50 iterations
with the previous network. It labelled ExIt games and the states reached by
the previous network (DAgger).

| Pre-registered test | Result | Verdict |
| --- | --- | --- |
| Iteration 1 primary, `net1 − net0` (seeds 28–30 vs 25–27, 7,500 games each v snapshot) | 0.8445 vs 0.7245, **+12.00 points**, paired CI95 [+9.65, +14.35], 15/15 pairs, 5/5 conditions | **PASS** |
| Iteration 1 expert improvement, `guided50(net1) − guided50(net0)` (500 games) | 0.918 vs 0.862, +5.60 [+2.35, +8.85], 5/5 conditions positive | **PASS** |
| Iteration 2 primary, `net2 − net1` (seeds 31–33 vs 28–30) | 0.8739 vs 0.8445, **+2.93 points**, paired CI95 [+1.46, +4.41], 11/15 pairs, 5/5 conditions | **PASS** |
| Iteration 2 expert improvement, `guided50(net2) − guided50(net1)` | 0.928 vs 0.918, +1.00 [−1.51, +3.51] | **FAIL** (not claimed) |
| Ladder gain, iteration 1: `network3_heur` v `network_heur` (500 held-out ladder games) | 0.634, Wilson CI95 [0.591, 0.675] | **gain** |
| Ladder gain, iteration 2: `network3_it2_heur` v `network3_heur` | 0.606 [0.563, 0.648] | **gain** |
| Stop rule | iteration 2 still gained | **further iterations open, not run** |

- **Ladder ratings** (first `heldout` table; Elo, `random` = 0):
  - `network3_it2_heur` is first at +910 [+878, +947], above the Stage 2
    guided search `guided50_heur` (+880).
  - `network3_heur` is at +831.
  - `network_heur`, rated for the first time, is at **+733 [+705, +769]**:
    above `ismcts50_heur` (+664) and `snapshot_heur` (+535).
  - Calibration and the order check pass; no significant cycles.
- **The gains shrink:** +12.0 points, then +2.9.
  - The expert's own gain fell from +5.6 to +1.0 points.
  - In iteration 1 the student matched its expert. In iteration 2 it ended
    4–5 points below.
  - Against the snapshot both experts already win over 90% of games.
- **Safety and reproducibility:** 0 aborted, 0 draws, 0 truncated, 0
  contamination in every stage. 146,771/146,771 expert searches verified.
  Every registered replay matched under `PYTHONHASHSEED` 0 and 2.

The protocol is [phase-distill3-protocol.md](phase-distill3-protocol.md). Its
code, tests and text were committed as `c066799` before any Stage 3 protocol
game, and pushed to PR #127. The plan was posted on #122 first
([plan](https://github.com/Acbarakat/CrystalVision/issues/122#issuecomment-8021153629),
[pre-registration note](https://github.com/Acbarakat/CrystalVision/issues/122#issuecomment-8023831695)).

## 1. What was run

- **Commit and environment:**
  - Commit `c066799`, from a clean detached checkout, as a systemd user unit
    (`/tmp/opencode/distill-runs/run_stage3.sh`).
  - `PYTHONHASHSEED=0` (replays also under 2), `PYTHONPATH=.`,
    `SDL_VIDEODRIVER=dummy`, 12 workers on 14 hardware threads.
  - Python 3.12.3, torch 2.11.0+cu128, numpy 2.5.5 (the same versions at
    start and end; `venv-freeze-*.txt`).
  - Training on an RTX 4090; every game on the CPU, one thread,
    deterministic.
- **Command:**

  ```
  python -m crystalvision.simulation.learning.phase_distill3 \
    --out /tmp/opencode/distill-runs/stage3 \
    --net0-dir /tmp/opencode/distill-runs/protocol/networks --workers 12 \
    --iteration {1,2}
  ```

  - Per iteration: stages `data`, `encode`, `train`, `eval`, `search` and
    `replay`; `replay` again under `PYTHONHASHSEED=2`; then `analyze`.
  - Iteration 2 was started by the script only after `analysis-iter1.json`
    reported a passing gate (the stop rule).
- **Stage 1 networks (`net0`):** seeds 25, 26 and 27, copied from the Stage 1
  run. On install, their weights SHA-256 values were checked against the
  registered ones (`2c1ec5d2…`, `7f2b5312…`, `d18c6243…`).
- **Wall time:**
  - Iteration 1: 22:40–02:17 PST, 2026-12-23/24. Data 2 h 27 min,
    encoding 1 min, training 28 min (three networks), evaluation 7 min, guided
    subset 33 min, replays 2 min.
  - Iteration 2: 02:17–05:29 PST, 2026-12-24. Data 1 h 48 min, encoding
    2 min, training 59 min, evaluation 3 min, guided subset 17 min, replays
    2 min. No host slowdown occurred; 0.95 s per expert search.
- **Host slowdowns (timing only).** Twice during iteration 1's data stage,
  something outside the WSL VM took most of the host CPU:
  - The VM reported idle CPU, but a fixed 2M-step Python loop took 3.6–4.3 s
    under load instead of 0.35–0.65 s. With the workers paused it ran at full
    speed, so the CPU was not throttled.
  - `hostmon.log` (every 5 minutes) has the timeline.
  - Mean seconds per expert search over the data were 1.47, against 0.99 in
    the pilot. Games are pure functions of their inputs, so only timing
    changed. Nothing claimed here depends on time.

## 2. Iteration 1: data and training

- **Data:**
  - **Games:** 1,920, all completed (0 aborted, 0 engine crashes, 0 draws, 0
    truncated).
  - **Blocks:** block 10 (ExIt, the expert `guided50(net0 seed 25)` playing
    itself and the snapshot) and block 11 (DAgger, `net0` seed 25 playing and
    the expert labelling), each 96 self-play + 96 vs-snapshot games per
    condition.
  - **Decisions:** 68,768 labelled, 36,267 from block 10 and 32,501 from
    block 11.
  - **Search safety:** every one of the 68,768 expert searches verified the
    live game unchanged, with 0 contamination and 0 known opponent Hand cards
    kept.
  - **Records:** every `GameRecorder` file replays to its digest.
  - **Dataset:** `iter1.npz`, SHA-256 `bcdeee34…`.
- **DAgger label agreement:** `net0`'s own move was the expert's label at
  20,304 of 32,501 roll-in decisions (0.625); the pilot showed 0.627. So 37%
  of the states `net0` reaches were relabelled to a different move.
- **Training** (the registered settings; value target `chosen_q`; RTX 4090):

  | Seed | Best epoch | Val policy CE | Val top-1 (expert's move) | Refit val outcome BCE | Val value accuracy | Seconds |
  | --- | --- | --- | --- | --- | --- | --- |
  | 28 | 14 | 0.761 | 0.661 | 0.473 | 0.761 | 549 |
  | 29 | 15 | 0.754 | 0.665 | 0.469 | 0.766 | 550 |
  | 30 | 13 | 0.757 | 0.667 | 0.469 | 0.768 | 500 |

  - **Comparison with Stage 1.** The Stage 1 networks reached a top-1 of
    only 0.49 on their ISMCTS labels (validation CE 1.05).
  - **Why the guided labels are easier to clone.** The expert's moves come
    from a policy close to the network's own prior plus a search correction.
    They are not the near-flat 50-iteration ISMCTS visit counts.

## 3. Iteration 1 primary result: `net1 − net0`: **PASS**

On the same 7,500 fresh held-out games against the committed snapshot
(`STAGE3_SPACE` 400,000,000+, never played before this run):

| | `net1` (seeds 28–30) | `net0` (seeds 25–27) |
| --- | --- | --- |
| Wins | 6334 / 7500 = **0.8445** | 5434 / 7500 = **0.7245** |
| Wilson CI95 | [0.836, 0.853] | [0.714, 0.735] |

- **Pooled difference: +12.00 points.** Paired 95% t-CI (15 pairs, 14 df):
  **[+9.65, +14.35]**. Unpaired Newcombe CI: [+10.70, +13.30].
- **`net1` was ahead in 15/15 pairs,** and in all three seed pairs of each of
  the **5/5** conditions.

| Condition | Seed pairs 28−25, 29−26, 30−27 (points) | Ahead | Mean | `net1` | `net0` |
| --- | --- | --- | --- | --- | --- |
| `starter_mix` | +3.8, +13.0, +13.4 | 3/3 | +10.07 | 0.853 | 0.752 |
| `random_opus1` | +10.4, +19.0, +11.6 | 3/3 | +13.67 | 0.775 | 0.638 |
| `same_FFVII` | +5.6, +11.2, +11.8 | 3/3 | +9.53 | 0.861 | 0.766 |
| `same_FFX` | +6.4, +17.0, +12.4 | 3/3 | +11.93 | 0.909 | 0.790 |
| `same_FFXIII` | +13.0, +17.0, +14.4 | 3/3 | +14.80 | 0.825 | 0.677 |

| Seed | Wins / games | Rate | Wilson CI95 | Went first | Went second |
| --- | --- | --- | --- | --- | --- |
| 25 | 1871 / 2500 | 0.748 | [0.731, 0.765] | 0.770 | 0.727 |
| 26 | 1724 / 2500 | 0.690 | [0.671, 0.707] | 0.718 | 0.662 |
| 27 | 1839 / 2500 | 0.736 | [0.718, 0.753] | 0.752 | 0.719 |
| 28 | 2067 / 2500 | 0.827 | [0.811, 0.841] | 0.856 | 0.798 |
| 29 | 2110 / 2500 | 0.844 | [0.829, 0.858] | 0.866 | 0.822 |
| 30 | 2157 / 2500 | 0.863 | [0.849, 0.876] | 0.895 | 0.830 |

**Gate:**

| # | Gate item | Result |
| --- | --- | --- |
| 1 | Paired CI95 low > 0 and pooled difference > 0 | +9.65 > 0 and +12.00 > 0: **pass** |
| 2 | ≥ 3/5 conditions ahead in ≥ 2/3 seed pairs | 5/5: **pass** |
| 3 | Safety (§6) | **pass** |
| 4 | Replays match under `PYTHONHASHSEED` 0 and 2 | **pass** |
| 5 | Full suite, `ruff check`, formatting | **pass** (§6) |

`net0` scored 0.7245 on these fresh games against 0.7177 on the Stage 1
held-out games, so the fresh block reproduces the Stage 1 measurement.

## 4. Iteration 1 secondary results

- **Expert improvement (claimed): PASS.**
  - On the 500-game subset (the first 10 games of each opponent seed and
    seat order), the guided search with `net1` seed 28 won 459/500 =
    **0.918**. With `net0` seed 25, the iteration's expert, it won 431/500 =
    0.862.
  - That is **+5.60 points, paired CI95 [+2.35, +8.85]** (49 games won only
    by the new expert, 21 only by the old), positive in **5/5** conditions:
    `starter_mix` +6.0, `random_opus1` +6.0, `same_FFVII` +5.0, `same_FFX`
    +3.0, `same_FFXIII` +8.0.
  - Both arms used the same search seeds and the same 50 iterations: 0.90
    and 0.93 s per search, 22.5 and 23.8 s per game.
- **Mirror-only primary (claimed): PASS.** +12.09 points (0.8651 against
  0.7442), paired CI [+8.99, +15.19], 9/9 pairs, 3/3 conditions.
- **Absolute strength (reported):** `net1` pools 0.8445 against the snapshot,
  Wilson CI95 [0.836, 0.853].
- **Descriptive:**
  - **The student matches its expert.** On the subset, `net1` seeds 28, 29
    and 30 won 416, 426 and 431 of the 500 games where `guided50(net0)` won
    431. The differences are −3.0 [−7.0, +1.0], −1.0 [−4.7, +2.7] and
    0.0 [−3.8, +3.8] points.
  - **It does so at about 1/75 of the cost:** 0.30 s per game against 22.5 s
    for `guided50(net0)`, and 25 network calls per game against about 1,700.
  - **Game-level pairs** on all 2,500 games:
    - 28−25: +7.84 [+5.97, +9.71];
    - 29−26: +15.44 [+13.50, +17.38];
    - 30−27: +12.72 [+10.85, +14.59].
  - **Snapshot-mirror control:** 1250/2500 = 0.500 [0.480, 0.520].
  - **Cost per game:** `net1` 0.296 s, `net0` 0.286 s, snapshot mirror
    0.091 s.

## 5. Iteration 2 and the stop rule

Iteration 1 passed, so the run script started iteration 2 under the
registered stop rule:
- **Expert and roll-in:** `net1` seed 28.
- **New blocks:** 12 (ExIt) and 13 (DAgger), at the same sizes.
- **Training:** the aggregate of blocks 10–13 (DAgger dataset
  aggregation), seeds 31, 32 and 33 (`net2`).

- **Data:**
  - 1,920 games, with 0 aborted, 0 crashes, 0 draws and 0 truncated.
  - 78,003 labelled decisions, 39,220 from block 12 and 38,783 from
    block 13: 78,003/78,003 searches verified, 0 contamination, 0 known cards
    kept, 0 record replay failures.
  - **DAgger label agreement:** 27,935 / 38,783 = 0.720. That is higher
    than `net0`'s 0.625, because `net1` already plays more like its expert.
  - **Training set:** 146,771 decisions from 3,840 games (`iter2.npz`,
    SHA-256 `a3fe3dc4…`).
- **Training:**

  | Seed | Best epoch | Val policy CE | Val top-1 | Refit val outcome BCE | Val value accuracy | Seconds |
  | --- | --- | --- | --- | --- | --- | --- |
  | 31 | 16 | 0.678 | 0.711 | 0.448 | 0.792 | 1198 |
  | 32 | 14 | 0.677 | 0.701 | 0.447 | 0.791 | 1131 |
  | 33 | 13 | 0.675 | 0.707 | 0.449 | 0.790 | 1071 |

  The validation games differ between the iterations' datasets, so these
  metrics are not comparable with iteration 1's.

### Iteration 2 primary result: `net2 − net1`: **PASS**

On the same 7,500 held-out games:

| | `net2` (seeds 31–33) | `net1` (seeds 28–30) |
| --- | --- | --- |
| Wins | 6554 / 7500 = **0.8739** | 6334 / 7500 = **0.8445** |
| Wilson CI95 | [0.866, 0.881] | [0.836, 0.853] |

- **Pooled difference: +2.93 points.** Paired 95% t-CI (15 pairs):
  **[+1.46, +4.41]**. Newcombe CI: [+1.82, +4.05].
- **Pairs:** `net2` was ahead in 11/15 pairs.
- **Conditions:** ahead in at least 2 of 3 seed pairs in **5/5**
  conditions.

| Condition | Seed pairs 31−28, 32−29, 33−30 (points) | Ahead | Mean | `net2` | `net1` |
| --- | --- | --- | --- | --- | --- |
| `starter_mix` | +7.2, +2.4, −0.2 | 2/3 | +3.13 | 0.884 | 0.853 |
| `random_opus1` | +4.8, +3.2, +2.8 | 3/3 | +3.60 | 0.811 | 0.775 |
| `same_FFVII` | +5.4, +4.6, −1.6 | 2/3 | +2.80 | 0.889 | 0.861 |
| `same_FFX` | +5.0, −0.4, +1.6 | 2/3 | +2.07 | 0.930 | 0.909 |
| `same_FFXIII` | +4.2, +5.6, −0.6 | 2/3 | +3.07 | 0.855 | 0.825 |

| Seed | Wins / games | Rate | Wilson CI95 | Went first | Went second |
| --- | --- | --- | --- | --- | --- |
| 31 | 2200 / 2500 | 0.880 | [0.867, 0.892] | 0.899 | 0.861 |
| 32 | 2187 / 2500 | 0.875 | [0.861, 0.887] | 0.892 | 0.858 |
| 33 | 2167 / 2500 | 0.867 | [0.853, 0.880] | 0.889 | 0.845 |

**Gate:**

| # | Gate item | Result |
| --- | --- | --- |
| 1 | Paired CI95 low > 0 and pooled difference > 0 | +1.46 > 0 and +2.93 > 0: **pass** |
| 2 | ≥ 3/5 conditions ahead in ≥ 2/3 seed pairs | 5/5: **pass** |
| 3 | Safety | **pass** |
| 4 | Replays match under `PYTHONHASHSEED` 0 and 2 | **pass** |
| 5 | Full suite, `ruff check`, formatting | **pass** |

### Iteration 2 secondary results

- **Expert improvement: FAIL (not claimed).**
  - Guided search with `net2` seed 31 won 464/500 = 0.928 on the subset.
    With `net1` seed 28 it won 459/500 = 0.918.
  - That is +1.00 point, paired CI95 [−1.51, +3.51] (23 games won only by
    the new expert, 18 only by the old). Per condition: `starter_mix`
    +2.0, `random_opus1` 0.0, `same_FFVII` +2.0, `same_FFX` +2.0,
    `same_FFXIII` −1.0.
  - The CI includes 0, so this claim fails, even though 3/5 conditions are
    positive.
  - Both experts are near the snapshot's ceiling on this subset: 41 of the
    500 games differ between them.
- **Mirror-only primary: PASS.** +2.64 points (0.8916 against 0.8651),
  paired CI [+0.42, +4.87], 6/9 pairs, 3/3 conditions ahead in 2/3 seed
  pairs.
- **Absolute strength (reported):** `net2` pools 0.8739 against the snapshot,
  Wilson CI95 [0.866, 0.881].
- **Descriptive:**
  - **The student no longer matches its expert.** On the subset, `net2`
    seeds 31, 32 and 33 won 0.882, 0.864 and 0.866, where `guided50(net1)`
    won 0.918. The differences are −3.6 [−6.7, −0.5], −5.4 [−8.6, −2.2] and
    −5.2 [−8.2, −2.3] points.
  - **Game-level pairs** on all 2,500 games:
    - 31−28: +5.32 [+3.79, +6.85];
    - 32−29: +3.08 [+1.61, +4.55];
    - 33−30: +0.40 [−0.98, +1.78].
  - **Snapshot-mirror control:** 0.500. **Cost:** 0.277 s per `net2` game,
    23.7 s per guided game.

### The stop rule and the trend

- **Iteration 2 still gained** (its primary passed), so by §6 of the protocol
  further iterations are **open, not run**. The protocol does not allow a
  third under this registration.
- **The gains shrink.** Against the snapshot, on the same games:

  | Network | Win rate | Gain over previous | Paired CI95 |
  | --- | --- | --- | --- |
  | `net0` | 0.725 | — | — |
  | `net1` | 0.845 | +12.0 points | [+9.7, +14.4] |
  | `net2` | 0.874 | +2.9 points | [+1.5, +4.4] |

  - The expert's gain fell from +5.6 points (significant) to +1.0 (not
    significant).
  - The student fell from matching its expert to 4–5 points below it.
- **The snapshot ceiling.** It is the only held-out opponent, and the
  strongest players already win about 90% against it. Distinguishing them
  increasingly depends on the ladder (§6).

## 6. Ladder re-rating (#120 held-out block)

This is the first table of the ladder's claim block (`heldout`, id 1). It was
played after both Stage 3 networks were frozen and committed, as registered in
§7 of the protocol.

- **Run:**
  - `ladder --block heldout --workers 12 --players <the 12 registered ids>`,
    `--plan` printed first.
  - Commit `4ffe43e` (the commit that registers the Stage 3 players), from a
    clean detached checkout, `PYTHONHASHSEED=0`.
  - 05:32–09:24 PST, 2026-12-24 (3 h 52 min).
  - 14,300 games and 44.4 h of summed game time; the `--plan` estimate was
    23.2 CPU-h, and 12 busy workers on 14 shared threads run each game
    slower. One host slowdown, 06:33–06:40, affected timing only.
  - The venv was the same at start and end.
- **Table:**
  - Header `HELD-OUT (claim-eligible)`, `table_dirty: false`,
    `LADDER_SCHEMA` 1.
  - Recorded as
    [`benchmark-ladder-results/heldout-table.json`](benchmark-ladder-results/heldout-table.json),
    with the full matrix, per-condition ratings, seat splits and pairings.
- **Checks:**
  - **Calibration: PASS.** All four mirrors fall within their Wilson CIs
    (0.472–0.512).
  - **Order `ismcts50` > `snapshot_det` > `bd_init` > `random`: PASS.**
    Bootstrap P(ordered) is 0.970, 1.000 and 1.000. As on the dev block, the
    direct `ismcts50` v `snapshot_det` score (21/40) is not resolved at 40
    games.
  - **Significant 3-cycles:** none.
  - **Safety:** 0 aborted, 0 truncated, 0 draws, 52,747/52,747 ISMCTS and
    guided searches verified, 0 contaminated.

**Ratings** (Bradley-Terry, Elo scale, `random` = 0, bootstrap CI95):

| Rank | Player | Rating | CI95 | Rated games |
| --- | --- | --- | --- | --- |
| 1 | `network3_it2_heur` (`net2` seed 31) | **+910** | [+878, +947] | 3200 |
| 2 | `guided50_heur` (guided search, `net0` seed 25, 50 it) | +880 | [+830, +936] | 440 |
| 3 | `network3_heur` (`net1` seed 28) | **+831** | [+800, +868] | 3200 |
| 4 | `network_heur` (`net0` seed 25) | **+733** | [+705, +769] | 3200 |
| 5 | `ismcts50_heur` | +664 | [+622, +711] | 440 |
| 6 | `snapshot_heur` | +535 | [+508, +568] | 3200 |
| 7 | `ismcts50` | +485 | [+439, +533] | 440 |
| 8 | `snapshot_det` | +443 | [+412, +478] | 3200 |
| 9 | `ismcts25` | +402 | [+353, +452] | 440 |
| 10 | `bd_init` | +358 | [+327, +390] | 3200 |
| 11 | `ismcts10` | +346 | [+298, +394] | 440 |
| 12 | `random` | 0 | — | 3200 |

**Registered ladder gain** (`phase_distill3.ladder_gain`, 500 head-to-head
held-out games, Wilson CI95 low above 0.5):

| Iteration | Pairing | Score | Wilson CI95 | Result |
| --- | --- | --- | --- | --- |
| 1 | `network3_heur` v `network_heur` | 317/500 = **0.634** | [0.591, 0.675] | **gain** |
| 2 | `network3_it2_heur` v `network3_heur` | 303/500 = **0.606** | [0.563, 0.648] | **gain** |

- **`network_heur`'s first ladder rating is +733 [+705, +769].** Stages 1
  and 2 claimed no ladder rating. That puts it above every pure-search row,
  including `ismcts50_heur` (+664; head to head 20/40 = 0.500), and +198 Elo
  above `snapshot_heur`.
- **Each Stage 3 iteration moved the rating up:** +98 Elo for `net1`, then
  +79 for `net2`. Both registered head-to-head gains hold.
- **Head to head, the ceiling compresses less.** Against the snapshot,
  iteration 2 gained only +2.9 points (§5). Head to head, `net2` beats `net1`
  0.606.
  - Caveat: the ladder plays one registered seed per iteration (28 and 31,
    the first seed of each, named in the protocol before any run).
  - Seed 31 had the largest of the three iteration-2 game-level pairs (31−28
    +5.3 points, against +3.1 and +0.4).
  - Seed 28 had the smallest of the three iteration-1 pairs (28−25 +7.8,
    against +15.4 and +12.7).
  - So the ladder rows are single networks, not seed averages.
- **The raw iteration-2 network beats the Stage 2 guided search.**
  `network3_it2_heur` won 28/40 = 0.700 [0.546, 0.819] against
  `guided50_heur`, at about 0.3 s per game against about 25 s.
  - That search uses `net0`; a guided row with `net1` or `net2` was not
    registered.
  - `guided50_heur` still beats `network3_heur` (27/40 = 0.675
    [0.520, 0.799]), `network_heur` (0.725) and `ismcts50_heur` (34/40 =
    0.850 [0.709, 0.929]).
  - Its 440 games give it the widest CI of the top four.
- **The ladder agrees with the Stage 3 held-out evaluation:**

  | Network | Ladder v `snapshot_heur` | Stage 3 v snapshot (same seed) |
  | --- | --- | --- |
  | seed 25 | 0.770 [0.731, 0.805] | 0.748 [0.731, 0.765] |
  | seed 28 | 0.838 [0.803, 0.868] | 0.827 [0.811, 0.841] |
  | seed 31 | 0.876 [0.844, 0.902] | 0.880 [0.867, 0.892] |

  The ladder uses different seeds (block `heldout`, 201,000,000+).
- **`LADDER_SCHEMA` was not bumped** (protocol §7). The engine merge replays
  the sampled dev cache field for field. The `guided` kind changes no
  existing version hash. The held-out block had no cached games.

## 7. Safety, reproducibility, tests, artifacts

- **Safety:**

  | | Iteration 1 | Iteration 2 |
  | --- | --- | --- |
  | Data games completed | 1,920 / 1,920 | 1,920 / 1,920 |
  | Expert searches verified | 68,768 / 68,768 | 78,003 / 78,003 |
  | Contamination / known cards kept / record replay failures | 0 / 0 / 0 | 0 / 0 / 0 |
  | Held-out games (aborted, draws, truncated: 0) | 17,500 / 17,500 | 17,500 / 17,500 |
  | Guided-subset games (all searches verified, 0 contamination) | 1,000 (25,166 searches) | 1,000 (25,453 searches) |

  The held-out counts include games of networks evaluated in both
  iterations (seeds 28–30 and the mirror), which were played once and reused
  (same task ids).
- **Reproducibility (each iteration).** Under `PYTHONHASHSEED` 0 and 2, in
  fresh processes, every check matched:
  - 35 network and mirror games (the first game of every job, field for
    field, including the network call counts);
  - 10 guided-subset games (including searches, iterations, simulated steps
    and card choices);
  - 4 data games (moves, labels, `played`, visit counts, winner, record
    digest);
  - 6 checkpoints.
- **Stage 1/2 compatibility.** Under the Stage 3 code, the Stage 1/2 protocol
  output replays (`phase_distill --stages replay`, `PYTHONHASHSEED=0`): every
  eval, search, baseline-selection, data-game and checkpoint check matches.
- **Ladder compatibility.** On the merged tree (#126), 275/275 games sampled
  from the #120 dev cache replay field for field. Adding the `guided` kind
  changed no other player's version hash. `LADDER_SCHEMA` stays 1.
- **Tests:**
  - **Full suite:** green at the ladder commit `4ffe43e`: 2632 passed and 53
    skipped (the 7 warnings are pre-existing, in `test_models_*`).
  - **New tests:** `tests/test_simulation_distill3.py` has 15. The existing
    distillation and ladder tests (68) pass unchanged.
  - **Lint:** `ruff check .` is clean, the changed files are `black`-clean,
    and `git diff --check` is clean.
  - **CodeQL** passed on every pushed head.
- **Artifacts:**
  - **Committed:** `docs/phase-distill3-results/analysis-iter1.json`
    and `analysis-iter2.json`, `pilot.json`, the seed-28 checkpoint
    (`weights/distill_net_stage3_seed28.pt` + `.json`, SHA-256
    `0c679aef…`) and the seed-31 checkpoint
    (`weights/distill_net_stage3_seed31.pt` + `.json`, SHA-256 `e6bb08dc…`).
    Both are registered as ladder players, and the held-out ladder table
    (`docs/benchmark-ladder-results/heldout-table.json`).
  - **Scratch** (`/tmp/opencode/distill-runs/stage3`): game files and
    records, datasets, checkpoints, evaluation and search records, replays,
    `run_meta.json`.

## 8. Scope, what was not done, and what remains open

**What these results do not show:**

- **Which part of the recipe did the work.** Several things changed at once
  in iteration 1: a new expert (guided search instead of plain ISMCTS), the
  DAgger roll-in, the `chosen_q` value target and a fresh data block.
  Iteration 2 also trained on twice the data (blocks 10–13). No ablation
  separates them, so the gains belong to the whole registered recipe.
- **Strength beyond the snapshot.**
  - The only held-out opponent in §3–5 is the committed snapshot, and the
    strongest players win 87–93% against it.
  - The ladder adds a pool, but its strongest members are these networks
    and the guided search built on them.
- **Equal-time strength.** The ladder compares players at fixed budgets,
  not equal time. A network game costs about 0.3 s; a guided or ISMCTS50
  game costs 20–30 s.
- **Seed averages on the ladder.** The ladder rows are the registered first
  seeds (28, 31). Search rows have 40 games per pairing.
- **The deterministic sub-decision mode.** Everything here used heuristic
  sub-decisions.
- **Any game-rule or engine change.** There were none; the merged engine
  (#126) replays the dev cache unchanged.

**Open (not run under this registration):**

- **Iteration 3.** The stop rule leaves it open.
  - It needs a new pre-registration with fresh seeds (34 or later) and fresh
    blocks, disclosing this run.
  - The expert no longer improved in iteration 2, so repeating the same
    recipe is unlikely to gain much. A stronger or costlier expert (more
    iterations, batched network calls) is the more promising change.
- **Ablations:** ExIt-only against ExIt + DAgger, data size, and the value
  target.
- **A held-out opponent stronger than the snapshot,** for example
  `network3_it2_heur`, so that later gains are not compressed by the
  ceiling.
- **A guided ladder row with `net1` or `net2`.** The strongest expert seen
  here, guided50 with `net2` seed 31 at 0.928 on the subset, is not on the
  ladder.
- **Batched network calls in the guided search.** It makes about 1,700
  single-position calls per game.
- **The held-out ladder block is no longer unseen.** Its first table is
  this one. By the ladder's rule, nothing may be tuned against it, and a
  claim that needs fresh games needs a new block id.

**Recommendation:**

- Use `network3_it2_heur` (`weights/distill_net_stage3_seed31.pt`) as the
  fast strong baseline. It is rated first on the held-out ladder and costs
  about 0.3 s per game on one CPU thread.
- Keep `network_heur` and `network3_heur` as fixed reference rows.
