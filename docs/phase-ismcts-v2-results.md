# ISMCTS v2: heuristic sub-decisions, informed or truncated rollouts and a budget curve: results (#121)

> **Amended run: every claim is `PARTIAL`.** The run was pre-registered at
> n=500 games per job ([phase-ismcts-v2-protocol.md](phase-ismcts-v2-protocol.md)).
> During the run, after two disclosed interim looks (§1.2), the owner cut the
> analysis to the complete n=300 subset so that the result could be merged
> sooner (protocol §12, committed before any subset analysis).
>
> - Protocol §7 makes every claim of an amended run `PARTIAL`, however strong.
> - On that subset every gate item holds for every claim: paired CI, seed
>   rule, safety, replay, tests and lint. The runner's own gate says `PASS`
>   for each.
> - Nothing else was changed.

> **Later (2027-01-01).** The deferred ladder rows (§7) and a rerun at n=500 on
> fresh seeds are in
> [phase-ismcts-v2-rerun-results.md](phase-ismcts-v2-rerun-results.md).

> **Sub-decision mode.** The opponent is the committed snapshot with its #94
> sub-decisions (deterministic targets, random payments) in every arm. A1–A3
> use the heuristic sub-decisions of #119 Stage A for the searcher's real
> moves and for both seats inside its simulations.

**Answer first: all three changes make SO-ISMCTS much stronger against the
snapshot, and the two rollout changes also make it cheaper.** Each primary
comparison is ahead in 15 of 15 pairs and 5 of 5 conditions, on the same
held-out games.

- **Heuristic sub-decisions:** +18 points.
- **Informed rollouts:** +12 points over A1.
- **Truncated rollouts with the leaf evaluator:** +15 points over A1, at a
  third of A1's time per search.
- **At A1's time per search:** the truncated search wins 0.956 against the
  snapshot, against 0.567 for the #94 settings.

| Pre-registered test (n=300 per job, 4,500 games per arm) | Result | Gate | Verdict (§12) |
| --- | --- | --- | --- |
| **A1 − A0**, heuristic sub-decisions | 0.7484 vs 0.5667, **+18.18 points**, paired CI95 [+15.51, +20.84], 15/15 pairs, 5/5 conditions | all items hold | **PARTIAL** (amended) |
| **A2 − A1**, ε-greedy snapshot rollouts (ε 0.1) | 0.8707 vs 0.7484, **+12.22**, [+9.89, +14.56], 15/15, 5/5 | all items hold | **PARTIAL** (amended) |
| **A3 − A1**, rollouts cut at T = 20 + leaf evaluator | 0.9007 vs 0.7484, **+15.22**, [+13.41, +17.04], 15/15, 5/5 | all items hold | **PARTIAL** (amended) |
| Mirror-only repeats (9 pairs) | +20.44 [+17.68, +23.20]; +12.96 [+9.37, +16.56]; +16.04 [+13.33, +18.74]; each 9/9, 3/3 | all items hold | **PARTIAL** (amended) |
| **A2_time − A1**, equal time (73 iterations) | 0.8949 vs 0.7484, **+14.64**, [+12.54, +16.75], 15/15, 5/5; seconds per search 0.958× A1 | all items hold, ratio ≤ 1.10 | **PARTIAL** (amended) |
| **A3_time − A1**, equal time (159 iterations) | 0.9562 vs 0.7484, **+20.78**, [+18.96, +22.59], 15/15, 5/5; seconds per search 1.035× A1 | all items hold, ratio ≤ 1.10 | **PARTIAL** (amended) |

- **Strength per second** (seconds per search, relative to A1):

  | Arm | Seconds per search | Relative to A1 | Win rate |
  | --- | --- | --- | --- |
  | A0 | 1.64 | 0.93 | 0.567 |
  | A1 | 1.77 | 1.00 | 0.748 |
  | A2 | 1.27 | 0.72 | 0.871 |
  | A3 | 0.60 | 0.34 | 0.901 |

  - **A3 against A2 (descriptive):** A3 beats A2 by 3.0 points [+1.6, +4.4]
    at under half the cost.
  - **A3 against A2_time:** A3 matches A2_time (+0.6 [−0.7, +1.8]) at a
    third of its time.
- **Budget curve (A4, calibration):**

  | Iterations | 10 | 25 | 50 | 100 |
  | --- | --- | --- | --- | --- |
  | Win rate (subset) | 0.262 | 0.411 | 0.576 | 0.699 |

  Each step is significant. Doubling A0's budget to 100 iterations (2.96 s
  per search) gains less than the heuristic sub-decisions at 50, and far less
  than A3 at a fifth of the time.
- **Safety and reproducibility:**
  - 0 aborted, crashed, overflowed, drawn or truncated games, in the subset
    and in the 487 excluded games.
  - 0 contamination; 868,883/868,883 searches verified; 0 known opponent
    cards kept.
  - All 300 registered replays matched under `PYTHONHASHSEED` 0 and 2.
- **Ladder rows (#120 held-out block):** deferred by the owner (§7). The
  players are registered and can be rated later with one command.
- **For a rerun on the faster engine:** what this run suggests is in §10.
  - Smaller n or a sequential design.
  - A3 as the baseline.
  - Next arms: A2 + A3, T, and a budget curve for A3.
  - An evaluator refit, deadline-based equal time, and run hygiene.

## 1. What was run

- **Code.**
  - **Games:** played at commit `355012f`, the pre-registration. Before any
    protocol game it was committed and pushed, and the plan and
    pre-registration were posted on #121.
  - **Replays and analysis:** run at `b6b8463`, which adds only the
    amendment (§12) to the protocol document.
  - **Environment:** both from a clean detached checkout (`git status`
    empty), with `PYTHONPATH=.`, `SDL_VIDEODRIVER=dummy` and 12 workers on 14
    threads. Games ran under `PYTHONHASHSEED=0`.
- **Schedule (registered).** 57,000 games.
  - Six full arms (A0, A1, A2, A3, A2_time, A3_time) and the snapshot-mirror
    control: 7,500 games each, 500 per job.
  - Three A4 arms on the subset: 1,500 games each.
  - Every arm and the control played the same held-out games
    (`600,000,000 + seed·1,000,000 + opp·10,000 + g`, job seeds 34–36). They
    were interleaved game index by game index in one pool, so every arm met
    the same machine load.
- **Timeline (PST).**

  | When | What |
  | --- | --- |
  | 2026-12-24 14:54 | Games start. |
  | 2026-12-25 ~06:40 | Interim look 1 (§1.2). |
  | 2026-12-25 ~06:59 | Host restart at 18,847 recorded games (§1.1). |
  | 2026-12-25 07:08 | Resumed. |
  | 2026-12-25 ~21:57 | Interim look 2. |
  | 2026-12-25 23:20 | The owner decides to cut to n=300. |
  | 2026-12-25 23:23 | Run stopped at 36,487 recorded games. |
  | 2026-12-25 23:24 | Amendment committed (`b6b8463`). |
  | 2026-12-25 23:25–2026-12-26 00:25 | Registered replays under `PYTHONHASHSEED` 0 and 2, then the analysis. |

- **Venv.** The shared poetry venv's `pip freeze` was identical for every
  third-party package at the start, at the resume and after the analysis.
  - Only the editable `crystalvision` line changed. It records the commit of
    the owner's checkout that the editable install points to (`/mnt/d/...`).
  - The run imported `crystalvision` from its own clean checkout
    (`PYTHONPATH=.`), so that line does not affect it.
- **Load.** From 2026-12-25 a separate worker (the compiled-core speedup) ran
  on at most 2 threads alongside the run.
  - The host also slowed the VM at times.
  - The arms are interleaved, so both hit every arm alike. They inflate
    absolute seconds, not the comparisons or the equal-time ratios.

### 1.1 Host restart and resume (disclosed)

The Windows host restarted at about 06:59 PST on 25 December and killed the
run. By then 18,847 of the 57,000 games were recorded. Each finished game is
one JSON line in its arm's job file.

- **Lost writes.** The VM reset left a NUL-filled last line in 5 files (each
  had lost the write of one game), in A2_time `random_opus1`/`same_FFXIII`
  seed 35 and A3_time `same_FFVII` seeds 34–36.
  - The runner's loader skips unreadable lines. Those 5 games, and 3 A2_time
    games that were in flight, were played again on resume.
  - No game is counted twice: the safety check found 4,500 unique games of
    4,500 expected in every full arm.
- **Checks before resuming.**
  - All raw output was archived.
  - 50 finished games, 5 per arm, replayed field for field, 50/50, under
    `PYTHONHASHSEED=0`. They included the last 3 games each arm finished
    before the restart
    ([phase-ismcts-v2-results/resume-check.json](phase-ismcts-v2-results/resume-check.json)).
  - The venv was unchanged.
- **Resume.** The run resumed at 07:08 with the same command and checkout.
  The games stage skips every recorded game.
  - **Nothing registered changed.**
  - Every game is a pure function of its seeded task, so the resumed run plays
    the games it would have played without the restart.
- **Replay coverage.** The registered replays use the first game of each
  (arm, job) (`g = 0`), all played before the restart.
  - **Post-resume sample:** 35 games played after the resume (5 per full arm
    and the control, `g ≥ 15`) were replayed in addition: 35/35 matched under `PYTHONHASHSEED=0`
    ([phase-ismcts-v2-results/post-resume-replay.json](phase-ismcts-v2-results/post-resume-replay.json)).

### 1.2 Interim looks and the amendment (disclosed)

- **Interim look 1.** At about 06:40 PST on 25 December, at 18,534 recorded
  games, I computed per-arm win rates and game-level paired differences on
  the games recorded so far. I reported them in my working session, at the
  owner's request.
- **Interim look 2.** At about 21:57 PST, at 34,729 recorded games, the same
  summaries were computed and reported, again at the owner's request.
- **Neither look changed anything by itself.**
- **The amendment.** Between and after the looks, the owner weighed cutting
  the run to n=250–300 per job to finish sooner. The owner was told twice
  that a cut would be a deviation that makes every claim `PARTIAL` (§7).
  - The owner first decided to finish n=500.
  - At about 23:20, because other work needed a formal result and a merge
    soon, the owner decided to cut to the complete n=300 subset instead.
- **How the cut was made.** The run plays game index by game index, so that
  subset (`g < 30`: all 5 opponent seeds, both seat orders, 300 games per
  job) was already complete for every arm and job.
  - The run was stopped.
  - The amendment was committed, protocol §12.
  - The subset's game lines were copied unchanged to a new output directory,
    and the registered `replay` (hash seeds 0 and 2) and `analyze` stages ran
    there with `--games-per-order 30`.
  - The raw run directory is intact.
  - The 487 recorded games with `g ≥ 30` are excluded from every analysis.
    Their safety counters are all 0
    ([phase-ismcts-v2-results/subset-filter.json](phase-ismcts-v2-results/subset-filter.json)).
- **Interim numbers.** They are not reported here; only the analysis below
  is evidence.

## 2. Primary results

All comparisons are paired by (condition, seed), with 15 pairs, each the
difference of two 300-game win rates on identical games.
`phase2g.paired_analysis` gives the paired t-interval (14 df) and the
unpaired Newcombe interval.

| Comparison | A | B | Pooled diff | Paired CI95 | Newcombe CI95 | Pairs ahead | Conditions ≥2/3 seeds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 − A0 | 0.7484 | 0.5667 | **+18.18** | [+15.51, +20.84] | [+16.24, +20.09] | 15/15 | 5/5 |
| A2 − A1 | 0.8707 | 0.7484 | **+12.22** | [+9.89, +14.56] | [+10.62, +13.82] | 15/15 | 5/5 |
| A3 − A1 | 0.9007 | 0.7484 | **+15.22** | [+13.41, +17.04] | [+13.68, +16.76] | 15/15 | 5/5 |

Per condition, the cells give the mean difference in points, then the seeds
ahead and the per-seed differences for seeds 34, 35 and 36:

| Comparison | `starter_mix` | `random_opus1` | `same_FFVII` | `same_FFX` | `same_FFXIII` |
| --- | --- | --- | --- | --- | --- |
| A1 − A0 | +17.9 (3/3; +21.7, +17.0, +15.0) | +11.7 (3/3; +7.7, +13.3, +14.0) | +20.0 (3/3; +21.7, +20.7, +17.7) | +23.2 (3/3; +28.7, +20.3, +20.7) | +18.1 (3/3; +16.7, +17.0, +20.7) |
| A2 − A1 | +11.6 (3/3; +6.7, +16.3, +11.7) | +10.7 (3/3; +10.7, +13.3, +8.0) | +9.4 (3/3; +7.3, +6.0, +15.0) | +12.2 (3/3; +13.0, +14.3, +9.3) | +17.2 (3/3; +13.7, +20.0, +18.0) |
| A3 − A1 | +14.0 (3/3; +12.0, +16.7, +13.3) | +14.0 (3/3; +17.3, +14.3, +10.3) | +12.9 (3/3; +11.0, +13.0, +14.7) | +15.6 (3/3; +12.7, +18.3, +15.7) | +19.7 (3/3; +17.7, +21.0, +20.3) |

What the three results show:

- **A1 − A0.** The #94 searcher's sub-decisions were a large handicap.
  - In #119 the default targets aimed removal at the player's own Forward in
    100% of contested choices. A0 plays that way in its real moves and in
    every simulation.
  - Replacing them with the #119 heuristics, in play and in both seats'
    simulations, is worth more than #94's whole ISMCTS-vs-linear gain
    (+12.5).
  - A0 itself, 0.5667 [0.5521, 0.5811], reproduces #94's 0.5727 on new games.
- **A2 − A1.** With ε-greedy snapshot rollouts, both seats in a rollout play
  like the snapshot. That gives better leaf values and 31% fewer simulated
  steps per iteration (44.8 against 64.9).
- **A3 − A1.** Cutting at 20 rollout steps and scoring with the leaf
  evaluator gives a better leaf than playing out randomly. It also simulates
  68% fewer steps per iteration (20.8 against 64.9). That is the upper bound
  the issue quoted from #94's note §8, now realised.

## 3. Mirror-only repeat

The repeat uses `same_FFVII`, `same_FFX` and `same_FFXIII`, 9 pairs. A claim
needs at least 2 of the 3 conditions ahead in at least 2 of 3 seeds.

| Comparison | A | B | Pooled diff | Paired CI95 | Pairs ahead | Conditions | Gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 − A0 | 0.7400 | 0.5356 | +20.44 | [+17.68, +23.20] | 9/9 | 3/3 | all items hold |
| A2 − A1 | 0.8696 | 0.7400 | +12.96 | [+9.37, +16.56] | 9/9 | 3/3 | all items hold |
| A3 − A1 | 0.9004 | 0.7400 | +16.04 | [+13.33, +18.74] | 9/9 | 3/3 | all items hold |
| A2_time − A1 | 0.8919 | 0.7400 | +15.19 | [+12.02, +18.35] | 9/9 | 3/3 | all items hold |
| A3_time − A1 | 0.9544 | 0.7400 | +21.44 | [+18.60, +24.29] | 9/9 | 3/3 | all items hold |

Each is `PARTIAL` (amended). The gains on mirrors match the gains overall, so
they are not an artefact of deck asymmetry, which the open decklist could
otherwise exploit.

## 4. Strength per second and equal wall-clock

These are measured on the protocol games under the same interleaved load
(the subset's games):

| Arm | Iterations | Seconds per search | Seconds per game | Searches per game | Iterations run per search | Simulated steps per iteration | Rollout steps per iteration | Leaf evaluations per iteration | ms per iteration | Win rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | 50 | 1.639 | 42.1 | 25.6 | 43.5 | 64.4 | – | – | 37.6 | 0.567 |
| A1 | 50 | 1.768 | 48.6 | 27.4 | 44.3 | 64.9 | – | – | 39.9 | 0.748 |
| A2 | 50 | 1.267 | 36.0 | 28.3 | 45.2 | 44.8 | 41.6 | – | 28.0 | 0.871 |
| A3 | 50 | 0.595 | 16.0 | 26.8 | 46.8 | 20.8 | 17.6 | 0.78 | 12.7 | 0.901 |
| A2_time | 73 | 1.695 | 59.9 | 35.2 | 66.7 | 40.1 | 36.6 | – | 25.4 | 0.895 |
| A3_time | 159 | 1.830 | 45.2 | 24.6 | 145.5 | 21.3 | 17.1 | 0.75 | 12.6 | 0.956 |

How to read the table:
- "Iterations run" is below the budget because the exact early stop skips
  iterations that cannot change the move.
- A3's leaf evaluations are 0.78 per iteration because the other iterations
  end the game in the tree or within 20 rollout steps.
- Peak RSS was 92 MB per worker for every arm.

**Equal wall-clock comparisons**, at the registered counts, which were fixed
before the run from the pilot calibration
([phase-ismcts-v2-results/calibration.json](phase-ismcts-v2-results/calibration.json)):

| Comparison | Pooled diff | Paired CI95 | Pairs | Conditions | Seconds per search, arm / A1 | Gate |
| --- | --- | --- | --- | --- | --- | --- |
| A2_time − A1 | **+14.64** | [+12.54, +16.75] | 15/15 | 5/5 | **0.958** | all items hold; at equal time (≤ 1.10) |
| A3_time − A1 | **+20.78** | [+18.96, +22.59] | 15/15 | 5/5 | **1.035** | all items hold; at equal time (≤ 1.10) |

Each is `PARTIAL` (amended).

- **Per-game time is not per-search time.** A2_time's games take more seconds
  per game than A1's (59.9 against 48.6) because they have more searches per
  game (35.2 against 27.4). The ε-greedy rollouts make it play longer games.
  The registered equal-time measure is seconds per search, as calibrated.
- **What the spend buys.** At a third of A1's time per search, A3 is already
  15 points stronger. Spending A1's whole time on truncated rollouts (A3_time)
  adds another 5.6 points ([+4.4, +6.7], descriptive).

## 5. Budget curve (A4, calibration only)

The curve uses A0's settings on the subset (100 games per job, 1,500 per
point). The 50-iteration point is A0's own subset games.

| Iterations | Win rate [Wilson CI95] | Seconds per search | Seconds per game |
| --- | --- | --- | --- |
| 10 | 0.2620 [0.2404, 0.2848] | 0.330 | 7.3 |
| 25 | 0.4107 [0.3860, 0.4358] | 0.744 | 19.9 |
| 50 | 0.5760 [0.5508, 0.6008] | 1.629 | 41.9 |
| 100 | 0.6993 [0.6756, 0.7220] | 2.963 | 79.0 |

| Step | Paired mean | Paired CI95 | Pairs ahead |
| --- | --- | --- | --- |
| 25 − 10 | +14.87 | [+12.35, +17.39] | 15/15 |
| 50 − 25 | +16.53 | [+13.17, +19.89] | 15/15 |
| 100 − 50 | +12.33 | [+8.41, +16.25] | 14/15 |

- **The budget still pays.** Strength still grows by 12–17 points per
  doubling at these budgets: 50 iterations is not saturated.
- **Better simulations pay more.** Doubling A0 to 100 iterations costs 1.8×
  the time for +12 points. Better simulations at the same 50 iterations give
  +18 (A1), +30 (A2) or +33 (A3) points over A0, and A2 and A3 cost less.
- **#120 ladder rows.** The curve maps onto the `ismcts10`, `ismcts25` and
  `ismcts50` rows; there is no held-out `ismcts100` row.

## 6. Absolute strength, control and descriptive pairs

Against the committed snapshot, 4,500 games per full arm:

| Arm | Win rate [Wilson CI95] | `starter_mix` | `random_opus1` | `same_FFVII` | `same_FFX` | `same_FFXIII` |
| --- | --- | --- | --- | --- | --- | --- |
| A0 | 0.5667 [0.5521, 0.5811] | 0.590 | 0.637 | 0.563 | 0.519 | 0.524 |
| A1 | 0.7484 [0.7356, 0.7609] | 0.769 | 0.753 | 0.763 | 0.751 | 0.706 |
| A2 | 0.8707 [0.8605, 0.8802] | 0.884 | 0.860 | 0.858 | 0.873 | 0.878 |
| A3 | 0.9007 [0.8916, 0.9091] | 0.909 | 0.893 | 0.892 | 0.907 | 0.902 |
| A2_time | 0.8949 [0.8856, 0.9035] | 0.906 | 0.893 | 0.879 | 0.894 | 0.902 |
| A3_time | 0.9562 [0.9498, 0.9618] | 0.956 | 0.962 | 0.941 | 0.967 | 0.956 |
| snapshot mirror (control) | 0.4996 [0.4850, 0.5142] | 0.496 | 0.503 | 0.494 | 0.499 | 0.506 |

The control scores 0.500 on the same games, so the schedule has no seat or
deck bias.

Descriptive pairs (no gate; paired CI95 over 15 pairs):

| Pair | Pooled diff | Paired CI95 | Pairs ahead |
| --- | --- | --- | --- |
| A3 − A2 | +3.00 | [+1.61, +4.39] | 13/15 |
| A3 − A2_time | +0.58 | [−0.68, +1.83] | 11/15 |
| A2_time − A2 | +2.42 | [+0.48, +4.37] | 10/15 (2 ties) |
| A3_time − A3 | +5.56 | [+4.44, +6.67] | 15/15 |
| A3_time − A2_time | +6.13 | [+4.87, +7.39] | 15/15 |

`analysis.json` also has the per-match (deck v deck) tables and every
remaining pair.

## 7. Ladder rows (#120 held-out block): deferred

Protocol §10 planned descriptive ladder rows after the run: `ismcts50_v2_a1`,
`_a2` and `_a3` added to the held-out block with the 12 players of the #122
table, playing only their 39 new pairings (1,560 games). They are not part of
any claim.

- **Deferred.** The run started at 00:28 PST on 26 December on a copy of the
  #122 held-out cache. The owner then deferred it so that the result could be
  merged sooner, and a rerun on the faster engine is expected later.
  - It was stopped at 163 of 1,560 games, and the copied cache was deleted.
  - No ladder number is reported. The canonical #122 held-out cache
    (`heldout-table.json`) was never modified.
- **A slip, disclosed.** During the ladder run I ran a stray
  `git checkout origin/main` in the run's checkout. It was restored to
  `b6b8463` 16 seconds later (00:44:44–00:45:00 PST, from the reflog).
  - Only the deferred ladder copy was running then, and it was discarded.
  - The protocol games, replays and analysis had finished before it, so no
    reported number is affected.
- **To rate them later.** The players are registered in `ladder.PLAYERS`.
  From a clean checkout, add them to the #122 command:

  ```bash
  PYTHONHASHSEED=0 PYTHONPATH=. SDL_VIDEODRIVER=dummy \
    python -m crystalvision.simulation.learning.ladder --out runs/heldout \
    --block heldout --workers 12 --players random bd_init snapshot_det \
    snapshot_heur ismcts10 ismcts25 ismcts50 ismcts50_heur network_heur \
    network3_heur network3_it2_heur guided50_heur \
    ismcts50_v2_a1 ismcts50_v2_a2 ismcts50_v2_a3
  ```

  The ladder plays only the uncached pairings. If the engine changes outcomes
  (a `LADDER_SCHEMA` bump), the whole table is replayed, as it should be.

## 8. Safety, reproducibility, tests and artifacts

- **Safety** (subset, all arms):
  - 0 aborted, 0 crashes, 0 overflows, 0 draws, 0 truncated games;
  - 0 contamination; 868,883/868,883 searches verified;
  - 0 known opponent cards kept;
  - 0 rollouts hitting the 5,000-step cap.
  - Every arm has exactly its expected games (4,500 / 1,500), each once.
  - The 487 excluded games also have every counter at 0.
- **Registered replays.** The first game of every (arm, job), 150 games per
  hash seed, replayed field for field in fresh processes: 150/150 under
  `PYTHONHASHSEED=0` and 150/150 under `PYTHONHASHSEED=2`.
- **Extra replays (not registered).**
  - 50/50 before the resume (§1.1).
  - Post-resume sample: 35/35 (§1.1).
- **Tests and lint** (gate item 5), on the code of the run (`b6b8463`):
  - the full suite passes, 2,689 passed and 53 skipped;
  - `ruff check .` is clean;
  - every changed file is formatted. `ruff format --check .` lists the same
    20 files as on `main`.
- **Artifacts** in [phase-ismcts-v2-results/](phase-ismcts-v2-results/):
  - `analysis.json`: the runner's full analysis output;
  - `calibration.json`: the equal-time calibration;
  - `resume-check.json`: the pre-resume gaps and sample replays;
  - `subset-filter.json`: kept and excluded counts, and the excluded games'
    safety counters;
  - `post-resume-replay.json`: the post-resume sample replays.

  The raw per-game JSONL files (36,487 games) and the logs stay on the run
  machine.

## 9. Scope, deviations and what remains open

- **Deviations (all disclosed):**
  - the host restart and resume (§1.1);
  - two interim looks (§1.2);
  - the cut from n=500 to the complete n=300 subset (protocol §12), which
    makes every claim `PARTIAL`;
  - the deferred ladder rows (§7), which belong to no claim.

  No setting, arm, seed, evaluator or analysis changed.
- **Scope.** These results cover:
  - 50 iterations (73 / 159 for the equal-time arms);
  - the committed snapshot as the opponent, with its #94 sub-decisions;
  - the five conditions, Opus I decks;
  - `reveal=forget` open-decklist information.

  They say nothing about other opponents (the deferred ladder rows would add
  some), about hidden-decklist determinization, or about other evaluators or
  T.
- **Open:**
  - **Leaf transfer.** The leaf evaluator was fitted on ε-greedy snapshot
    states, but A3 scores states after uniform-random rollout steps. Its
    calibration on A3's own leaves was not measured; a descriptive check on
    pilot-space games remains open.
  - **Combination.** A2's rollout policy and A3's truncation were not
    combined (snapshot rollouts cut at T with the evaluator). Neither were
    other T or ε values.
  - **Next steps.** A larger budget for A3 (the curve is not saturated),
    multiple-observer ISMCTS and belief-weighted determinization stay
    candidates for a new pre-registration (issue "Not in this
    pre-registration").

## 10. For a rerun (new engine, bug fixes)

A rerun on the faster engine and its bug fixes is expected. Its game outcomes
can differ, so it needs a new pre-registration. It also needs a new evaluator
fit and a new equal-time calibration. What this run suggests for it:

- **Is it worth rerunning?** Yes, for the open questions below, not to
  re-confirm these three.
  - Every effect is 12–21 points, ahead in 15/15 pairs. The settled
    comparisons (A1 − A0, A2 − A1, A3 − A1) only need a smaller confirmation
    on the new engine.
  - A0 also reproduced #94 (0.567 against 0.573).
- **Much smaller n for large effects.** At n=300 the paired SD per job was
  3.3–4.8 points, and the CI half-widths 1.8–2.7.
  - **Large effects:** for effects of this size, 100–150 games per job is
    enough (half-width about 3–4 points).
  - **Small effects:** follow-ups of 2–5 points, such as A3 − A2 at +3.0
    [+1.6, +4.4] here, still need about 300.
  - **Sequential design:** an interim analysis at half the games with a
    stopping boundary (for example O'Brien–Fleming) makes stopping early part
    of the registered rules. This run's interim looks and n=300 cut would then
    not have been deviations.
- **Drop the settled arms.**
  - Make A3 (or A3_time) the baseline. A0 and A1 are settled.
  - A4 only needs repeating if the engine changes costs. It showed that 50
    iterations is not saturated (+12 points from 50 to 100).
- **Arms worth asking about next:**
  - snapshot rollouts *and* truncation (A2 + A3);
  - T = 10 / 20 / 40;
  - a budget curve for A3 (100 / 200 iterations), since it is cheap;
  - A3 against the #122 guided search and networks on the ladder.
- **Leaf evaluator.** Refit it on the new engine. Also measure, or refit on,
  its calibration on A3's own leaves. It was fitted on ε-greedy snapshot
  states, and A3 scores states after random rollout steps; that transfer is
  untested.
- **Equal time.** The calibrated ratios drifted under the run's load: A3_time
  was 0.93× A1 in calibration and 1.035× in the run. Two fixes:
  - calibrate on more games under the run's own load;
  - or give each search a time budget (a deadline) instead of an iteration
    count, if exact reproducibility can be kept by recording the iterations
    each search used.
- **Run hygiene.**
  - Keep run outputs and scripts out of `/tmp`. A host restart wiped `/tmp`
    here.
  - Write game records so that a VM reset cannot leave a NUL-filled line
    (flush and fsync per record, or write and rename).
  - Record a timestamp per game. Protocol records have only a pid, and
    ladder rows have neither, so games cannot be placed in time.
  - Make the run checkout read-only during a run (`chmod -R a-w`), so that a
    stray command like the §7 slip cannot change it.

