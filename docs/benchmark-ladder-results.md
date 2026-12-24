# Benchmark ladder: first run (#120)

**Answer first: the ladder reproduces the verified order and its mirrors
calibrate, on the `dev` block.** This is the bring-up run of
[benchmark-ladder.md](benchmark-ladder.md): seven frozen players, all 25
pairings, 5,600 games at the default budget (about 1 hour on 12 workers), plus
one focused extension. It was played on the **development block**
(`--block dev`), so nothing here is a claim in the sense of the
[held-out rule](benchmark-ladder.md#claims-come-from-the-held-out-block): the
`heldout` block has not been opened.

> **Update (2026-12-24): the `heldout` block has since been opened** for the
> #122 Stage 3 re-rating; see [the held-out table](#held-out-table-122-stage-3)
> at the end. The dev-block record above and below is unchanged.

* **Order:** `ismcts50` > `snapshot_det` > `bd_init` > `random` holds in the
  ratings (+504 > +448 > +363 > 0 Elo; bootstrap P(ordered) 0.993, 1.000,
  1.000).
* **Direct ISMCTS50 against the snapshot is not resolved at the default
  budget:** 19/40 = 0.475 [0.329, 0.625], so its place above the snapshot rests
  on the chain through the other players at that size. Extending that one
  pairing to 200 games (the cache keeps the first 40) gives **117/200 = 0.585,
  Wilson CI [0.516, 0.651]**, in line with #94's 0.573 on 7,500 games. That
  extension was chosen after seeing the 40-game result, on the dev block; it is
  a bring-up check, not a pre-registered one.
* **Calibration:** the `random` and `snapshot_det` mirrors score 0.496 and 0.536
  and sit inside their Wilson CIs; all four mirrors do (0.496-0.536).
* **Safety:** 0 aborted, 0 truncated and 0 draws in 5,600 games;
  18,805/18,805 ISMCTS searches verified, 0 contaminated.
* **Heuristic sub-decisions move a rating a lot:**
  `snapshot_heur` is rated above every ISMCTS row (all of which run the
  deterministic mode), +88 Elo over `snapshot_det`, and beats it 0.616
  [0.573, 0.658] head to head. Compare that with #119's +12.7 points for the same
  snapshot. An `ismcts50_heur` row is registered but was not run.

## What was run

* **Commit:** `ac6db85` (games and the first table; run from a clean detached
  checkout, so later edits could not reach it). The table in this document was
  rebuilt from the cache at `c343ecd` with `--report-only` (it adds the bootstrap
  CI on the order check; no game was replayed).
* **Environment:** `PYTHONHASHSEED=0`, `SDL_VIDEODRIVER=dummy`, 12 workers,
  Python 3.12.3, numpy 2.5.5, 14 hardware threads shared with other sessions.
* **Commands:**

  ```bash
  PYTHONHASHSEED=0 PYTHONPATH=. SDL_VIDEODRIVER=dummy \
    python -m crystalvision.simulation.learning.ladder --out runs/ladder --workers 12
  # focused extension of one pairing (same cache):
  python -m crystalvision.simulation.learning.ladder --out runs/focus \
    --cache runs/ladder/cache --players ismcts50 snapshot_det --search-games 40
  ```

* **Budget:** `--games 100` per condition for the 10 pairings with no ISMCTS
  player (500 games each), `--search-games 8` for the 15 with one (40 games
  each); the extension added 160 games to `ismcts50` v `snapshot_det`. Seed
  block `dev`: game seeds 200,000,000 + condition x 20,000 + game // 2 (mirrors
  +10,000 + game), five conditions, identical seeds, decks, seats and first
  player for every pairing.
* **Wall time:** the main run took 07:55-08:58 PST on 2026-12-23 (63 minutes);
  the extension about 22 minutes. 12.2 hours of summed game time were played in
  the main run (the `--plan` estimate was 7.0 CPU-hours: 12 busy workers on 14
  threads ran each game about 1.7x slower than the speed-protocol figures behind that estimate).
* **Sub-decision and payment modes** are in the player table below and recorded
  per game; the ISMCTS rows and `snapshot_det` use the deterministic selectors
  with the env's random payment agent, `snapshot_heur` the heuristic selectors
  and payment agent.
* **Recorded:** [`benchmark-ladder-results/dev-table.json`](benchmark-ladder-results/dev-table.json)
  (the table: players with version and weights hashes, every pairing x
  condition count, matrix, ratings, checks, provenance) and
  [`dev-focus-ismcts50-vs-snapshot.json`](benchmark-ladder-results/dev-focus-ismcts50-vs-snapshot.json).
  The per-game cache (3 MB) is scratch and is not committed; the commands
  rebuild it.

## Players

| Player | Policy | Targets / payments | Version |
| --- | --- | --- | --- |
| `random` | `RandomPolicy` | deterministic / random | `a6427f3ef6aa` |
| `bd_init` | Phase 0 BD init, `weights_avg` | deterministic / random | `4ca70bba9c30` |
| `snapshot_det` | committed snapshot, `weights_avg` | deterministic / random | `d9eaeab6eca9` |
| `snapshot_heur` | committed snapshot, `weights_avg` | heuristic / heuristic | `f2dddefa1324` |
| `ismcts10` | SO-ISMCTS 10 it, verify and early stop on | deterministic / random | `88285d3f5a0e` |
| `ismcts25` | SO-ISMCTS 25 it | deterministic / random | `9248523ea4e7` |
| `ismcts50` | SO-ISMCTS 50 it | deterministic / random | `097f0a89295d` |

## Results (main table, `dev` block)

### Ratings (Bradley-Terry, Elo scale)

| Rank | Player | Rating | CI95 | Games |
| --- | --- | --- | --- | --- |
| 1 | `snapshot_heur` | +536 | [+502, +574] | 1620 |
| 2 | `ismcts50` | +504 | [+456, +558] | 240 |
| 3 | `snapshot_det` | +448 | [+417, +483] | 1620 |
| 4 | `ismcts25` | +428 | [+374, +481] | 240 |
| 5 | `bd_init` | +363 | [+331, +398] | 1620 |
| 6 | `ismcts10` | +305 | [+250, +360] | 240 |
| 7 | `random` | +0 | [+0, +0] | 1620 |

### Checks

**Calibration (mirrors at 0.5 within Wilson CI): PASS**

| Mirror | Score | CI95 | Within |
| --- | --- | --- | --- |
| `bd_init` | 267/500 = 0.534 | [0.490, 0.577] | yes |
| `random` (required) | 248/500 = 0.496 | [0.452, 0.540] | yes |
| `snapshot_det` (required) | 268/500 = 0.536 | [0.492, 0.579] | yes |
| `snapshot_heur` | 266/500 = 0.532 | [0.488, 0.575] | yes |

**Order `ismcts50` > `snapshot_det` > `bd_init` > `random`: PASS**

| Higher | Lower | Rating gap | Bootstrap CI95 | P(ordered) | Direct score | Direct CI95 | Direct CI above 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ismcts50` | `snapshot_det` | +55 | [+12, +103] | 0.993 | 19/40 = 0.475 | [0.329, 0.625] | no |
| `snapshot_det` | `bd_init` | +85 | [+60, +110] | 1.000 | 304/500 = 0.608 | [0.565, 0.650] | yes |
| `bd_init` | `random` | +363 | [+331, +398] | 1.000 | 441/500 = 0.882 | [0.851, 0.907] | yes |

**Significant 3-cycles (non-transitivity): none**

Safety: 0 aborted games (0 crashes, 0 action-space overflows), 0 truncated, 18805/18805 ISMCTS searches verified, 0 contaminated.

### Pairwise score matrix (row player's score against the column)

Each cell: score, then Wilson CI95 and games.

| | `random` | `bd_init` | `snapshot_det` | `snapshot_heur` | `ismcts10` | `ismcts25` | `ismcts50` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `random` | 0.496 [0.452, 0.540] n=500 | 0.118 [0.093, 0.149] n=500 | 0.064 [0.046, 0.089] n=500 | 0.044 [0.029, 0.066] n=500 | 0.125 [0.055, 0.261] n=40 | 0.075 [0.026, 0.199] n=40 | 0.025 [0.004, 0.129] n=40 |
| `bd_init` | 0.882 [0.851, 0.907] n=500 | 0.534 [0.490, 0.577] n=500 | 0.392 [0.350, 0.435] n=500 | 0.274 [0.237, 0.315] n=500 | 0.550 [0.398, 0.693] n=40 | 0.400 [0.263, 0.554] n=40 | 0.225 [0.123, 0.375] n=40 |
| `snapshot_det` | 0.936 [0.911, 0.954] n=500 | 0.608 [0.565, 0.650] n=500 | 0.536 [0.492, 0.579] n=500 | 0.384 [0.342, 0.427] n=500 | 0.700 [0.546, 0.819] n=40 | 0.400 [0.263, 0.554] n=40 | 0.525 [0.375, 0.671] n=40 |
| `snapshot_heur` | 0.956 [0.934, 0.971] n=500 | 0.726 [0.685, 0.763] n=500 | 0.616 [0.573, 0.658] n=500 | 0.532 [0.488, 0.575] n=500 | 0.875 [0.739, 0.945] n=40 | 0.650 [0.495, 0.779] n=40 | 0.650 [0.495, 0.779] n=40 |
| `ismcts10` | 0.875 [0.739, 0.945] n=40 | 0.450 [0.307, 0.602] n=40 | 0.300 [0.181, 0.454] n=40 | 0.125 [0.055, 0.261] n=40 |  | 0.425 [0.285, 0.578] n=40 | 0.175 [0.087, 0.319] n=40 |
| `ismcts25` | 0.925 [0.801, 0.974] n=40 | 0.600 [0.446, 0.737] n=40 | 0.600 [0.446, 0.737] n=40 | 0.350 [0.221, 0.505] n=40 | 0.575 [0.422, 0.715] n=40 |  | 0.350 [0.221, 0.505] n=40 |
| `ismcts50` | 0.975 [0.871, 0.996] n=40 | 0.775 [0.625, 0.877] n=40 | 0.475 [0.329, 0.625] n=40 | 0.350 [0.221, 0.505] n=40 | 0.825 [0.681, 0.913] n=40 | 0.650 [0.495, 0.779] n=40 |  |

### Seat split (wins by going first or second, non-mirror games)

| Player | Went first | Went second | Seat 0 | Seat 1 |
| --- | --- | --- | --- | --- |
| `random` | 0.081 (n=810) | 0.069 (n=810) | 0.067 (n=810) | 0.084 (n=810) |
| `bd_init` | 0.540 (n=810) | 0.474 (n=810) | 0.490 (n=810) | 0.523 (n=810) |
| `snapshot_det` | 0.667 (n=810) | 0.604 (n=810) | 0.623 (n=810) | 0.647 (n=810) |
| `snapshot_heur` | 0.780 (n=810) | 0.746 (n=810) | 0.746 (n=810) | 0.780 (n=810) |
| `ismcts10` | 0.400 (n=120) | 0.383 (n=120) | 0.350 (n=120) | 0.433 (n=120) |
| `ismcts25` | 0.625 (n=120) | 0.508 (n=120) | 0.500 (n=120) | 0.633 (n=120) |
| `ismcts50` | 0.717 (n=120) | 0.633 (n=120) | 0.650 (n=120) | 0.700 (n=120) |

### Per-condition ratings (Bradley-Terry fit on that condition)

| Player | `starter_mix` | `random_opus1` | `same_FFVII` | `same_FFX` | `same_FFXIII` |
| --- | --- | --- | --- | --- | --- |
| `snapshot_heur` | +552 | +403 | +568 | +552 | +619 |
| `ismcts50` | +497 | +439 | +455 | +548 | +567 |
| `snapshot_det` | +464 | +351 | +483 | +448 | +507 |
| `ismcts25` | +484 | +354 | +469 | +360 | +469 |
| `bd_init` | +397 | +243 | +411 | +351 | +429 |
| `ismcts10` | +403 | +175 | +315 | +288 | +369 |
| `random` | +0 | +0 | +0 | +0 | +0 |

### Per-pairing totals

Summed over the five conditions; the per-condition counts are in
`dev-table.json` (`pairings`). "A" is the pairing's first player in the order
shown.

| Pairing (A v B) | Games | A wins | Draws | B wins | Seconds per game |
| --- | --- | --- | --- | --- | --- |
| `random` v `random` | 500 | 248 | 0 | 252 | 0.16 |
| `random` v `bd_init` | 500 | 59 | 0 | 441 | 0.12 |
| `random` v `snapshot_det` | 500 | 32 | 0 | 468 | 0.10 |
| `random` v `snapshot_heur` | 500 | 22 | 0 | 478 | 0.09 |
| `random` v `ismcts10` | 40 | 5 | 0 | 35 | 27.63 |
| `random` v `ismcts25` | 40 | 3 | 0 | 37 | 62.64 |
| `random` v `ismcts50` | 40 | 1 | 0 | 39 | 121.19 |
| `bd_init` v `bd_init` | 500 | 267 | 0 | 233 | 0.12 |
| `bd_init` v `snapshot_det` | 500 | 196 | 0 | 304 | 0.10 |
| `bd_init` v `snapshot_heur` | 500 | 137 | 0 | 363 | 0.10 |
| `bd_init` v `ismcts10` | 40 | 22 | 0 | 18 | 20.40 |
| `bd_init` v `ismcts25` | 40 | 16 | 0 | 24 | 52.93 |
| `bd_init` v `ismcts50` | 40 | 9 | 0 | 31 | 100.91 |
| `snapshot_det` v `snapshot_det` | 500 | 268 | 0 | 232 | 0.09 |
| `snapshot_det` v `snapshot_heur` | 500 | 192 | 0 | 308 | 0.09 |
| `snapshot_det` v `ismcts10` | 40 | 28 | 0 | 12 | 16.97 |
| `snapshot_det` v `ismcts25` | 40 | 16 | 0 | 24 | 58.37 |
| `snapshot_det` v `ismcts50` | 40 | 21 | 0 | 19 | 100.64 |
| `snapshot_heur` v `snapshot_heur` | 500 | 266 | 0 | 234 | 0.09 |
| `snapshot_heur` v `ismcts10` | 40 | 35 | 0 | 5 | 18.02 |
| `snapshot_heur` v `ismcts25` | 40 | 26 | 0 | 14 | 42.73 |
| `snapshot_heur` v `ismcts50` | 40 | 26 | 0 | 14 | 92.36 |
| `ismcts10` v `ismcts25` | 40 | 17 | 0 | 23 | 83.14 |
| `ismcts10` v `ismcts50` | 40 | 7 | 0 | 33 | 130.23 |
| `ismcts25` v `ismcts50` | 40 | 14 | 0 | 26 | 159.62 |

## Focused extension: `ismcts50` v `snapshot_det`, 40 games per condition

### Checks

**Calibration (mirrors at 0.5 within Wilson CI): INCOMPLETE**

| Mirror | Score | CI95 | Within |
| --- | --- | --- | --- |
| `snapshot_det` (required) | 268/500 = 0.536 | [0.492, 0.579] | yes |

**Order `ismcts50` > `snapshot_det` > `bd_init` > `random`: INCOMPLETE**
(some of these players were not rated in this table)

| Higher | Lower | Rating gap | Bootstrap CI95 | P(ordered) | Direct score | Direct CI95 | Direct CI above 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ismcts50` | `snapshot_det` | +59 | [+14, +111] | 0.997 | 117/200 = 0.585 | [0.516, 0.651] | yes |

**Significant 3-cycles (non-transitivity): none**

Safety: 0 aborted games (0 crashes, 0 action-space overflows), 0 truncated, 5139/5139 ISMCTS searches verified, 0 contaminated.

Per condition (ISMCTS50 wins out of 40): `starter_mix` 26, `random_opus1` 27,
`same_FFVII` 21, `same_FFX` 18, `same_FFXIII` 25. The Calibration and Order
rows say `INCOMPLETE` because this two-player table does not contain the other
players; the main table above carries those checks.

## Reading it

* **Ratings are wide for the search rows.** Each ISMCTS player has 240 rated
  games (40 per pairing) against about 1,600 for the cheap players, so
  `ismcts50` +504 [+456, +558] overlaps `snapshot_heur` +536 [+502, +574]. The
  order claim that was asked for is supported; the placement of ISMCTS relative
  to `snapshot_heur` is not settled (0.35 for ISMCTS50 in 40 games).
* **ISMCTS strength rises with iterations** (`ismcts10` +305, `ismcts25` +428,
  `ismcts50` +504), and `ismcts10` is below `bd_init`.
* **No significant 3-cycle appeared.** At this budget that is weak evidence of
  transitivity, not proof; the matrix is the thing to read.
* **Going first** is worth about 3-7 points to the three linear-Q players,
  pooled over the non-mirror games (seat split above).
* **The three greedy mirrors share their game seeds**, so their 0.53 scores are
  one correlated deviation, not three independent ones. The `random` mirror (0.496)
  is the unpaired check.
* **Caveat for ISMCTS against `snapshot_heur`:** the search's simulations use the
  live game's per-seat selectors, so it models the opponent's heuristic
  targeting (knowledge of the opponent's policy, not of hidden cards).

## What this does not show

* No held-out claim: the `heldout` block is unused.
* Nothing about ISMCTS in heuristic mode, 100 iterations or players trained after
  the snapshot; those are one registry line and one command each.
* Small samples for the search rows; the pairing extension above shows how much
  a few hundred games change the picture.

## Held-out table (#122 Stage 3)

**The first claim-eligible table:** block `heldout` (id 1), 12 players, 14,300
games. It was played after the #122 Stage 3 networks were frozen, as
pre-registered in
[phase-distill3-protocol.md §7](phase-distill3-protocol.md#7-ladder-re-rating-120-the-first-use-of-its-heldout-block).
The analysis is in
[phase-distill3-results.md §6](phase-distill3-results.md#6-ladder-re-rating-120-held-out-block).

* **Run:**
  * Commit `4ffe43e`, from a clean detached checkout; `PYTHONHASHSEED=0`,
    12 workers.
  * 05:32–09:24 PST on 2026-12-24 (3 h 52 min), 44.4 h of summed game time
    (the `--plan` estimate was 23.2 CPU-h).
  * The default budget: 100 games per condition without a costly player,
    8 with one. Seeds 201,000,000 + condition x 20,000 + game // 2.
  * The command:

    ```bash
    PYTHONHASHSEED=0 PYTHONPATH=. SDL_VIDEODRIVER=dummy \
      python -m crystalvision.simulation.learning.ladder --out runs/heldout \
      --block heldout --workers 12 --players random bd_init snapshot_det \
      snapshot_heur ismcts10 ismcts25 ismcts50 ismcts50_heur network_heur \
      network3_heur network3_it2_heur guided50_heur
    ```

* **Recorded:**
  [`benchmark-ladder-results/heldout-table.json`](benchmark-ladder-results/heldout-table.json).
  `LADDER_SCHEMA` is 1 and `table_dirty` is false.
* **Checks:**
  * Calibration passes: the mirrors score 0.472–0.512, all within their CIs.
  * The order `ismcts50` > `snapshot_det` > `bd_init` > `random` passes,
    with P(ordered) 0.970, 1.000 and 1.000. The direct `ismcts50` v
    `snapshot_det` score is 21/40, unresolved at 40 games, as on dev.
  * No significant 3-cycles.
  * Safety: 0 aborted, 0 truncated, 0 draws; 52,747/52,747 searches
    verified (10,434 of them by the guided player), 0 contaminated.

| Rank | Player | Rating | CI95 | Games |
| --- | --- | --- | --- | --- |
| 1 | `network3_it2_heur` | +910 | [+878, +947] | 3200 |
| 2 | `guided50_heur` | +880 | [+830, +936] | 440 |
| 3 | `network3_heur` | +831 | [+800, +868] | 3200 |
| 4 | `network_heur` | +733 | [+705, +769] | 3200 |
| 5 | `ismcts50_heur` | +664 | [+622, +711] | 440 |
| 6 | `snapshot_heur` | +535 | [+508, +568] | 3200 |
| 7 | `ismcts50` | +485 | [+439, +533] | 440 |
| 8 | `snapshot_det` | +443 | [+412, +478] | 3200 |
| 9 | `ismcts25` | +402 | [+353, +452] | 440 |
| 10 | `bd_init` | +358 | [+327, +390] | 3200 |
| 11 | `ismcts10` | +346 | [+298, +394] | 440 |
| 12 | `random` | +0 | [+0, +0] | 3200 |

* **Rows shared with the dev table agree within their CIs** (dev ratings in
  brackets): `snapshot_heur` +535 [+536], `ismcts50` +485 [+504],
  `snapshot_det` +443 [+448], `ismcts25` +402 [+428], `bd_init` +358 [+363],
  `ismcts10` +346 [+305].
* **Heuristic sub-decisions lift the search too:** `ismcts50_heur` beats
  `ismcts50` 26/40 = 0.650 [0.495, 0.779] and is rated +179 above it.
* **The #122 networks are the strongest cheap players.** Each costs about
  0.3 s per game against 20–30 s for a search row.
  * `network_heur` beats `snapshot_heur` 0.770 [0.731, 0.805].
  * Each Stage 3 iteration beats its predecessor head to head: 0.634
    [0.591, 0.675], then 0.606 [0.563, 0.648].
