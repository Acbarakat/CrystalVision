# ISMCTS v2 rerun on the faster engine: results (#121)

**Verdicts: all three primary claims `PASS`, and both equal-time comparisons
`PASS`.** The run followed
[phase-ismcts-v2-rerun-protocol.md](phase-ismcts-v2-rerun-protocol.md) at the
full n=500 on fresh seeds: 57,000 games, no interim looks, nothing cut.

| Pre-registered test (7,500 games per arm) | Result | Verdict |
| --- | --- | --- |
| **A1 − A0**, heuristic sub-decisions | 0.7461 vs 0.5657, **+18.04 points**, paired CI95 [+16.51, +19.57], 15/15 pairs, 5/5 conditions | **PASS** |
| **A2 − A1**, ε-greedy snapshot rollouts (ε 0.1) | 0.8605 vs 0.7461, **+11.44**, [+9.48, +13.40], 15/15, 5/5 | **PASS** |
| **A3 − A1**, rollouts cut at T = 20 + leaf evaluator | 0.8960 vs 0.7461, **+14.99**, [+13.44, +16.54], 15/15, 5/5 | **PASS** |
| **A2_time − A1**, equal time (32 iterations) | 0.8073 vs 0.7461, **+6.12**, [+4.39, +7.85], 15/15, 5/5; seconds per search 1.045× A1 | **PASS** |
| **A3_time − A1**, equal time (60 iterations) | 0.9117 vs 0.7461, **+16.56**, [+14.86, +18.26], 15/15, 5/5; seconds per search 1.005× A1 | **PASS** |

- **The [first run](phase-ismcts-v2-results.md) replicates.** It found +18.2,
  +12.2 and +15.2 on its n=300 subset, every claim `PARTIAL`.
- **What changed is the cost of the arms.** A2 now costs 1.58× A1 per search
  (it cost 0.72×), so at equal time it gains 6 points over A1, not 15, and does
  less well than A2 at 50 iterations. The likely reason is that the engine
  speed-up helped random play much more than the snapshot's scoring of each
  decision ([speed.md](speed.md)).
- **Truncation is the better rollout change at equal time.** A3_time beats
  A2_time by 10.4 points [+9.4, +11.4] (descriptive).
- **Ladder rows (deferred by #121, now done):** `ismcts50_v2_a1` +674, `_a2`
  +763, `_a3` +811 Elo on the held-out block (descriptive, §7).

> **Sub-decision mode.** The opponent is the committed snapshot with its #94
> sub-decisions (deterministic targets, random payments) in every arm. A1–A3
> use the heuristic sub-decisions of #119 Stage A for the searcher's real moves
> and for both seats inside its simulations.

## 1. What was run

- **Code.** `main` at `ac76fb9` plus this rerun's commits. The checks and the
  calibration ran at `c313614`; the protocol games, replays and analysis at
  `733a733`, which adds only the two calibrated counts, their test and §9 of
  the protocol. Both from a clean detached checkout, made read-only while
  games were played.
- **Engine.** The tuned compiled build `969ff4839d0e9d65aaa4`,
  `CRYSTALVISION_ENGINE=compiled`, exact play, no batching.
- **Machine.** 14 threads, 12 workers, `PYTHONHASHSEED=0`. `pip freeze` was the
  same before and after for every third-party package.
- **Timeline (2027-01-01, PST).**

  | When | What |
  | --- | --- |
  | 18:34–18:36 | Old records replayed (protocol §6, items 1 and 2). |
  | 18:38–18:47 | Ladder rows and their replays. |
  | 18:47–18:51 | Equal-time calibration: 32 and 60 iterations, then committed. |
  | 18:52–21:04 | 57,000 protocol games. |
  | 21:04–21:12 | Replays under hash seeds 0 and 2, and on the Python engine. |
  | 21:12 | Analysis. |

- **Before the run** the pre-registration was amended twice, both times before
  any rerun game (protocol §10 and §11). The check of old records found that
  since #153 a reused simulation copy kept the live game's target choosers, so
  the searches of A1–A3 did not simulate as registered.
  [PR #157](https://github.com/Acbarakat/CrystalVision/pull/157) fixed it on
  `main`, and the run is pinned to the fixed code.

## 2. Primary results

All comparisons are paired by (condition, seed): 15 pairs, each the difference
of two 500-game win rates on identical games.

| Comparison | A | B | Pooled diff | Paired CI95 | Newcombe CI95 | Pairs ahead | Conditions ≥2/3 seeds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 − A0 | 0.7461 | 0.5657 | **+18.04** | [+16.51, +19.57] | [+16.54, +19.53] | 15/15 | 5/5 |
| A2 − A1 | 0.8605 | 0.7461 | **+11.44** | [+9.48, +13.40] | [+10.18, +12.70] | 15/15 | 5/5 |
| A3 − A1 | 0.8960 | 0.7461 | **+14.99** | [+13.44, +16.54] | [+13.78, +16.19] | 15/15 | 5/5 |

Per condition: the mean difference in points, then the differences for seeds
37, 38 and 39. Every seed is ahead in every condition.

| Comparison | `starter_mix` | `random_opus1` | `same_FFVII` | `same_FFX` | `same_FFXIII` |
| --- | --- | --- | --- | --- | --- |
| A1 − A0 | +16.7 (+21.2, +13.4, +15.6) | +15.6 (+15.6, +15.2, +16.0) | +17.9 (+16.0, +18.2, +19.6) | +21.1 (+19.6, +21.8, +22.0) | +18.8 (+20.6, +19.6, +16.2) |
| A2 − A1 | +12.3 (+9.0, +14.6, +13.4) | +8.5 (+10.2, +8.0, +7.4) | +9.1 (+11.0, +7.8, +8.6) | +10.1 (+11.0, +10.4, +9.0) | +17.1 (+16.2, +16.8, +18.2) |
| A3 − A1 | +16.4 (+13.2, +19.8, +16.2) | +12.8 (+15.0, +11.4, +12.0) | +13.7 (+14.8, +12.8, +13.6) | +13.7 (+15.0, +11.4, +14.6) | +18.3 (+17.0, +17.6, +20.4) |

## 3. Mirror-only repeat

`same_FFVII`, `same_FFX` and `same_FFXIII`, 9 pairs. All five are `PASS`.

| Comparison | A | B | Pooled diff | Paired CI95 | Pairs ahead | Conditions |
| --- | --- | --- | --- | --- | --- | --- |
| A1 − A0 | 0.7420 | 0.5491 | +19.29 | [+17.63, +20.95] | 9/9 | 3/3 |
| A2 − A1 | 0.8631 | 0.7420 | +12.11 | [+9.11, +15.11] | 9/9 | 3/3 |
| A3 − A1 | 0.8944 | 0.7420 | +15.24 | [+13.15, +17.34] | 9/9 | 3/3 |
| A2_time − A1 | 0.8073 | 0.7420 | +6.53 | [+4.18, +8.89] | 9/9 | 3/3 |
| A3_time − A1 | 0.9102 | 0.7420 | +16.82 | [+14.35, +19.29] | 9/9 | 3/3 |

## 4. Strength per second

Measured on the protocol games, all arms interleaved in one pool. The last two
columns are the first run (Python engine, n=300).

| Arm | Iterations | ms per search | Relative to A1 | ms per iteration | Simulated steps per iteration | Win rate | First run: relative to A1 | First run: win rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | 50 | 60.7 | 0.90 | 1.4 | 64.1 | 0.566 | 0.93 | 0.567 |
| A1 | 50 | 67.5 | 1.00 | 1.5 | 64.9 | 0.746 | 1.00 | 0.748 |
| A2 | 50 | 106.9 | 1.58 | 2.4 | 44.7 | 0.861 | 0.72 | 0.871 |
| A3 | 50 | 57.5 | 0.85 | 1.2 | 20.8 | 0.896 | 0.34 | 0.901 |
| A2_time | 32 (was 73) | 70.6 | 1.05 | 2.4 | 45.5 | 0.807 | 0.96 | 0.895 |
| A3_time | 60 (was 159) | 67.9 | 1.01 | 1.2 | 21.0 | 0.912 | 1.04 | 0.956 |

- **Speed-up.** A search takes about 26× less time than in the first run for A1,
  12× for A2 and 10× for A3. The two runs had different loads, so these are
  indications, not a benchmark ([speed.md](speed.md) has those).
- **Equal time held.** Calibrated on 200 games per round, the ratios on the
  protocol games were 1.045 and 1.005, within the 1.10 rule.

Descriptive pairs (no gate; paired CI95 over 15 pairs):

| Pair | Pooled diff | Paired CI95 | Pairs ahead |
| --- | --- | --- | --- |
| A3 − A2 | +3.55 | [+2.63, +4.47] | 15/15 |
| A3 − A2_time | +8.87 | [+7.97, +9.77] | 15/15 |
| A2 − A2_time | +5.32 | [+4.20, +6.44] | 15/15 |
| A3_time − A3 | +1.57 | [+0.68, +2.47] | 13/15 |
| A3_time − A2_time | +10.44 | [+9.44, +11.44] | 15/15 |

## 5. Budget curve (A4, calibration only)

A0's settings on the subset (100 games per job, 1,500 per point).

| Iterations | Win rate [Wilson CI95] | ms per search | Step, paired CI95 | Pairs ahead |
| --- | --- | --- | --- | --- |
| 10 | 0.3067 [0.2839, 0.3305] | 14 | – | – |
| 25 | 0.4027 [0.3781, 0.4277] | 31 | +9.60 [+3.91, +15.29] | 11/15 |
| 50 | 0.5700 [0.5448, 0.5948] | 61 | +16.73 [+13.64, +19.83] | 15/15 |
| 100 | 0.7067 [0.6831, 0.7292] | 118 | +13.67 [+9.41, +17.92] | 15/15 |

## 6. Absolute strength and control

Against the committed snapshot:

| Arm | Games | Win rate [Wilson CI95] | `starter_mix` | `random_opus1` | `same_FFVII` | `same_FFX` | `same_FFXIII` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | 7,500 | 0.5657 [0.5545, 0.5769] | 0.575 | 0.606 | 0.583 | 0.543 | 0.521 |
| A1 | 7,500 | 0.7461 [0.7362, 0.7559] | 0.743 | 0.762 | 0.762 | 0.755 | 0.709 |
| A2 | 7,500 | 0.8605 [0.8525, 0.8682] | 0.866 | 0.847 | 0.853 | 0.856 | 0.880 |
| A3 | 7,500 | 0.8960 [0.8889, 0.9027] | 0.907 | 0.890 | 0.899 | 0.891 | 0.893 |
| A2_time | 7,500 | 0.8073 [0.7983, 0.8161] | 0.811 | 0.803 | 0.810 | 0.805 | 0.807 |
| A3_time | 7,500 | 0.9117 [0.9051, 0.9179] | 0.921 | 0.907 | 0.897 | 0.925 | 0.908 |
| snapshot mirror (control) | 7,500 | 0.5012 [0.4899, 0.5125] | 0.500 | 0.498 | 0.502 | 0.503 | 0.503 |

## 7. Ladder rows (#120 held-out block)

Descriptive: no claim, gate or verdict. The 350 cached cells of the #122 table
each replayed exactly, so only the 39 new pairings (1,560 games) were played.
Full table: [heldout-table.md](phase-ismcts-v2-rerun-results/heldout-table.md).

| Rank | Player | Rating | CI95 | Games |
| --- | --- | --- | --- | --- |
| 1 | `network3_it2_heur` | +911 | [+879, +947] | 3,320 |
| 2 | `guided50_heur` | +896 | [+852, +941] | 560 |
| 3 | `network3_heur` | +833 | [+801, +869] | 3,320 |
| 4 | **`ismcts50_v2_a3`** | **+811** | [+766, +859] | 560 |
| 5 | **`ismcts50_v2_a2`** | **+763** | [+720, +806] | 560 |
| 6 | `network_heur` | +733 | [+701, +766] | 3,320 |
| 7 | **`ismcts50_v2_a1`** | **+674** | [+629, +721] | 560 |
| 8 | `ismcts50_heur` | +666 | [+623, +712] | 560 |
| 9 | `snapshot_heur` | +534 | [+502, +565] | 3,320 |
| 10 | `ismcts50` | +484 | [+440, +528] | 560 |
| 11 | `snapshot_det` | +444 | [+413, +477] | 3,320 |
| 12 | `ismcts25` | +406 | [+360, +451] | 560 |
| 13 | `bd_init` | +358 | [+324, +389] | 3,320 |
| 14 | `ismcts10` | +338 | [+289, +383] | 560 |
| 15 | `random` | 0 | anchor | 3,320 |

Direct scores of the new players (row against column, 40 games each, so the
intervals are about ±15 points):

| | `ismcts50_heur` | `network_heur` | `network3_it2_heur` | `guided50_heur` | `a1` | `a2` | `a3` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ismcts50_v2_a1` | 0.525 | 0.500 | 0.150 | 0.150 | – | 0.375 | 0.300 |
| `ismcts50_v2_a2` | 0.625 | 0.650 | 0.375 | 0.250 | 0.625 | – | 0.350 |
| `ismcts50_v2_a3` | 0.700 | 0.500 | 0.300 | 0.400 | 0.700 | 0.650 | – |

- The table's calibration and order checks pass, with no 3-cycle and 0
  aborted games.
- Ratings of the 12 earlier players move by at most 16 points from the
  recorded #122 table, which is not overwritten.
- `ismcts50_v2_a1` rates close to `ismcts50_heur`, which is expected. Reading
  the code, `ismcts50_heur` simulates each seat with that seat's sub-decision
  mode in the live game, and `a1` simulates both seats heuristically. Against a
  heuristic opponent they are the same search with different random draws. So
  this ladder row does not measure what A1 − A0 measures.

## 8. Safety, reproducibility, tests and artifacts

- **Safety** (all arms): 57,000 of 57,000 games, each once; 0 aborted,
  crashes, overflows, draws, truncated games or contamination; 1,324,550 of
  1,324,550 searches verified; 0 known opponent cards kept; 0 rollouts at the
  step cap.
- **Replays** of the first game of every (arm, job), 150 games, field for
  field: 150/150 under `PYTHONHASHSEED=0`, 150/150 under `PYTHONHASHSEED=2`,
  and 150/150 on the **Python engine**.
- **Ladder replays:** 195/195 new cells under each hash seed.
- **Old records:** 150/150 registered picks of the first run replay on the run
  commit. Of 1,500 further games checked for PR #157, one differs from its
  record through a tie broken by a different draw since #131 (protocol §10.4).
- **Tests and lint** (gate item 5): at `733a733`, 3874 passed and 76
  skipped; `ruff check .` is clean; every changed Python file is formatted.
  `ruff format --check .` lists the same 23 files as on `main` at `ac76fb9`.
- **Artifacts** in
  [phase-ismcts-v2-rerun-results/](phase-ismcts-v2-rerun-results/):
  `analysis.json`, `calibration.json`, `replay-checks.json`,
  `heldout-table.json` and `.md`. Local paths are removed; nothing else is
  edited. The raw per-game files stay on the run machine.

## 9. Deviations, scope and what remains open

- **Deviations from the pre-registration.**
  - The ladder rows were played before calibration, not after the protocol
    games (recorded in protocol §9 before any held-out game). Nothing is chosen
    from them.
  - The games stage was started, stopped within seconds before any game was
    recorded, and started again as a detached process, because the run is
    longer than the time limit of the shell that first held it.
  - A printed preview of `calibration.json` showed the outcomes of a few single
    pilot games. No rate was computed, and the counts follow the rule of §5
    with no judgement.
  - None of these touches a claim's games, settings or analysis.
- **Changes on `main` during the run:** none after `ac76fb9`.
- **Scope.** 50 iterations (32 / 60 for the equal-time arms), the committed
  snapshot as the opponent, Opus I decks, `reveal=forget` open-decklist
  information. The leaf evaluator was fitted before #128 and not refitted. The
  equal-time results hold for this engine's costs: they moved a lot once
  already, and faster feature scoring would move A2's again.
- **Open**, each needing a new pre-registration:
  - cheaper snapshot scoring inside rollouts, which would give A2 back its
    iterations;
  - snapshot rollouts and truncation together (A2 + A3), other T and ε, and a
    budget curve for A3;
  - the leaf evaluator's calibration on A3's own leaves.
