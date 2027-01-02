# Benchmark ladder: block `heldout` (HELD-OUT (claim-eligible))

- Commit(s) that played the cached games: 4ffe43e657f11d9dcecf013ad852430c18d00c15, c31361408e2d2b3c20edb0738bc5cf75c366ef24; table built at `c31361408e2d2b3c20edb0738bc5cf75c366ef24`.
- `PYTHONHASHSEED`: 0.
- Seed block: `heldout` id 1; ladder seeds 201,000,000 + condition x 20,000 + game // 2 (seat-swapped duplicates; mirrors + 10,000 + game). Every pairing of the block plays the same seeds, decks, seats and first player.
- Bootstrap: 1000 resamples, seed 0. Rating anchor: `random` = 0.

## Players

| Player | Policy | Targets | Payments | Version | Note |
| --- | --- | --- | --- | --- | --- |
| `random` | random | deterministic | random | `a6427f3ef6aa` | RandomPolicy |
| `bd_init` | linear_q `phase0_linear_q_select.json` | deterministic | random | `4ca70bba9c30` | Phase 0 BD init (weights_avg), 21 features |
| `snapshot_det` | linear_q `phase1_cards_random_opus1_select.json` | deterministic | random | `d9eaeab6eca9` | committed snapshot, deterministic sub-decisions |
| `snapshot_heur` | linear_q `phase1_cards_random_opus1_select.json` | heuristic | heuristic | `f2dddefa1324` | committed snapshot, heuristic sub-decisions (#119) |
| `ismcts10` | ismcts (10 it, verify on, early stop on) | deterministic | random | `88285d3f5a0e` | SO-ISMCTS, 10 iterations |
| `ismcts25` | ismcts (25 it, verify on, early stop on) | deterministic | random | `9248523ea4e7` | SO-ISMCTS, 25 iterations |
| `ismcts50` | ismcts (50 it, verify on, early stop on) | deterministic | random | `097f0a89295d` | SO-ISMCTS, 50 iterations |
| `ismcts50_heur` | ismcts (50 it, verify on, early stop on) | heuristic | heuristic | `3443d33d3f7c` | SO-ISMCTS, 50 iterations, heuristic sub-decisions |
| `network_heur` | network `distill_net_seed25.pt` | heuristic | heuristic | `5116f3d54eb8` | #122 distilled network (seed 25), raw argmax, heuristic sub-decisions |
| `network3_heur` | network `distill_net_stage3_seed28.pt` | heuristic | heuristic | `5fa347549385` | #122 Stage 3 iteration-1 network (seed 28), raw argmax, heuristic sub-decisions |
| `network3_it2_heur` | network `distill_net_stage3_seed31.pt` | heuristic | heuristic | `14ab22cc7a8b` | #122 Stage 3 iteration-2 network (seed 31), raw argmax, heuristic sub-decisions |
| `guided50_heur` | guided (50 it, verify on, early stop on) `distill_net_seed25.pt` | heuristic | heuristic | `e41f1ff4fa6f` | #122 Stage 2 guided search with network seed 25, 50 iterations, heuristic sub-decisions |
| `ismcts50_v2_a1` | ismcts_v2 (50 it, verify on, early stop on) | heuristic | heuristic | `f54925f91a1c` | #121 arm A1: SO-ISMCTS 50 it, heuristic sub-decisions in play and in both seats' simulations, random rollouts |
| `ismcts50_v2_a2` | ismcts_v2 (50 it, verify on, early stop on) | heuristic | heuristic | `ca93a54c9941` | #121 arm A2: A1 with snapshot epsilon-greedy (0.1) rollouts |
| `ismcts50_v2_a3` | ismcts_v2 (50 it, verify on, early stop on) | heuristic | heuristic | `c734b485b221` | #121 arm A3: A1 with rollouts cut at 20 steps and the leaf evaluator |

## Ratings (Bradley-Terry, Elo scale)

| Rank | Player | Rating | CI95 | Games |
| --- | --- | --- | --- | --- |
| 1 | `network3_it2_heur` | +911 | [+879, +947] | 3320 |
| 2 | `guided50_heur` | +896 | [+852, +941] | 560 |
| 3 | `network3_heur` | +833 | [+801, +869] | 3320 |
| 4 | `ismcts50_v2_a3` | +811 | [+766, +859] | 560 |
| 5 | `ismcts50_v2_a2` | +763 | [+720, +806] | 560 |
| 6 | `network_heur` | +733 | [+701, +766] | 3320 |
| 7 | `ismcts50_v2_a1` | +674 | [+629, +721] | 560 |
| 8 | `ismcts50_heur` | +666 | [+623, +712] | 560 |
| 9 | `snapshot_heur` | +534 | [+502, +565] | 3320 |
| 10 | `ismcts50` | +484 | [+440, +528] | 560 |
| 11 | `snapshot_det` | +444 | [+413, +477] | 3320 |
| 12 | `ismcts25` | +406 | [+360, +451] | 560 |
| 13 | `bd_init` | +358 | [+324, +389] | 3320 |
| 14 | `ismcts10` | +338 | [+289, +383] | 560 |
| 15 | `random` | +0 | [+0, +0] | 3320 |

## Checks

**Calibration (mirrors at 0.5 within Wilson CI): PASS**

| Mirror | Score | CI95 | Within |
| --- | --- | --- | --- |
| `bd_init` | 256/500 = 0.512 | [0.468, 0.556] | yes |
| `random` (required) | 236/500 = 0.472 | [0.429, 0.516] | yes |
| `snapshot_det` (required) | 242/500 = 0.484 | [0.440, 0.528] | yes |
| `snapshot_heur` | 237/500 = 0.474 | [0.431, 0.518] | yes |

**Order `ismcts50` > `snapshot_det` > `bd_init` > `random`: PASS**

| Higher | Lower | Rating gap | Bootstrap CI95 | P(ordered) | Direct score | Direct CI95 | Direct CI above 0.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ismcts50` | `snapshot_det` | +40 | [+1, +76] | 0.979 | 21/40 = 0.525 | [0.375, 0.671] | no |
| `snapshot_det` | `bd_init` | +86 | [+67, +106] | 1.000 | 304/500 = 0.608 | [0.565, 0.650] | yes |
| `bd_init` | `random` | +358 | [+324, +389] | 1.000 | 438/500 = 0.876 | [0.844, 0.902] | yes |

**Significant 3-cycles (non-transitivity): none**

Safety: 0 aborted games (0 crashes, 0 action-space overflows), 0 truncated, 112608/112608 ISMCTS searches verified, 0 contaminated.

## Pairwise score matrix (row player's score against the column)

Each cell: score, then Wilson CI95 and games.

| | `random` | `bd_init` | `snapshot_det` | `snapshot_heur` | `ismcts10` | `ismcts25` | `ismcts50` | `ismcts50_heur` | `network_heur` | `network3_heur` | `network3_it2_heur` | `guided50_heur` | `ismcts50_v2_a1` | `ismcts50_v2_a2` | `ismcts50_v2_a3` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `random` | 0.472 [0.429, 0.516] n=500 | 0.124 [0.098, 0.156] n=500 | 0.082 [0.061, 0.109] n=500 | 0.028 [0.017, 0.046] n=500 | 0.225 [0.123, 0.375] n=40 | 0.150 [0.071, 0.291] n=40 | 0.050 [0.014, 0.165] n=40 | 0.000 [0.000, 0.088] n=40 | 0.006 [0.002, 0.017] n=500 | 0.000 [0.000, 0.008] n=500 | 0.002 [0.000, 0.011] n=500 | 0.000 [0.000, 0.088] n=40 | 0.025 [0.004, 0.129] n=40 | 0.000 [0.000, 0.088] n=40 | 0.000 [0.000, 0.088] n=40 |
| `bd_init` | 0.876 [0.844, 0.902] n=500 | 0.512 [0.468, 0.556] n=500 | 0.392 [0.350, 0.435] n=500 | 0.292 [0.254, 0.333] n=500 | 0.500 [0.352, 0.648] n=40 | 0.300 [0.181, 0.454] n=40 | 0.325 [0.201, 0.480] n=40 | 0.125 [0.055, 0.261] n=40 | 0.100 [0.077, 0.129] n=500 | 0.048 [0.032, 0.070] n=500 | 0.040 [0.026, 0.061] n=500 | 0.050 [0.014, 0.165] n=40 | 0.150 [0.071, 0.291] n=40 | 0.025 [0.004, 0.129] n=40 | 0.075 [0.026, 0.199] n=40 |
| `snapshot_det` | 0.918 [0.891, 0.939] n=500 | 0.608 [0.565, 0.650] n=500 | 0.484 [0.440, 0.528] n=500 | 0.390 [0.348, 0.433] n=500 | 0.500 [0.352, 0.648] n=40 | 0.575 [0.422, 0.715] n=40 | 0.475 [0.329, 0.625] n=40 | 0.300 [0.181, 0.454] n=40 | 0.164 [0.134, 0.199] n=500 | 0.102 [0.078, 0.132] n=500 | 0.058 [0.041, 0.082] n=500 | 0.050 [0.014, 0.165] n=40 | 0.225 [0.123, 0.375] n=40 | 0.150 [0.071, 0.291] n=40 | 0.100 [0.040, 0.231] n=40 |
| `snapshot_heur` | 0.972 [0.954, 0.983] n=500 | 0.708 [0.667, 0.746] n=500 | 0.610 [0.567, 0.652] n=500 | 0.474 [0.431, 0.518] n=500 | 0.850 [0.709, 0.929] n=40 | 0.675 [0.520, 0.799] n=40 | 0.525 [0.375, 0.671] n=40 | 0.375 [0.242, 0.530] n=40 | 0.230 [0.195, 0.269] n=500 | 0.162 [0.132, 0.197] n=500 | 0.124 [0.098, 0.156] n=500 | 0.175 [0.087, 0.319] n=40 | 0.375 [0.242, 0.530] n=40 | 0.125 [0.055, 0.261] n=40 | 0.100 [0.040, 0.231] n=40 |
| `ismcts10` | 0.775 [0.625, 0.877] n=40 | 0.500 [0.352, 0.648] n=40 | 0.500 [0.352, 0.648] n=40 | 0.150 [0.071, 0.291] n=40 |  | 0.475 [0.329, 0.625] n=40 | 0.425 [0.285, 0.578] n=40 | 0.100 [0.040, 0.231] n=40 | 0.075 [0.026, 0.199] n=40 | 0.025 [0.004, 0.129] n=40 | 0.025 [0.004, 0.129] n=40 | 0.000 [0.000, 0.088] n=40 | 0.100 [0.040, 0.231] n=40 | 0.075 [0.026, 0.199] n=40 | 0.000 [0.000, 0.088] n=40 |
| `ismcts25` | 0.850 [0.709, 0.929] n=40 | 0.700 [0.546, 0.819] n=40 | 0.425 [0.285, 0.578] n=40 | 0.325 [0.201, 0.480] n=40 | 0.525 [0.375, 0.671] n=40 |  | 0.400 [0.263, 0.554] n=40 | 0.125 [0.055, 0.261] n=40 | 0.200 [0.105, 0.348] n=40 | 0.025 [0.004, 0.129] n=40 | 0.050 [0.014, 0.165] n=40 | 0.050 [0.014, 0.165] n=40 | 0.200 [0.105, 0.348] n=40 | 0.100 [0.040, 0.231] n=40 | 0.100 [0.040, 0.231] n=40 |
| `ismcts50` | 0.950 [0.835, 0.986] n=40 | 0.675 [0.520, 0.799] n=40 | 0.525 [0.375, 0.671] n=40 | 0.475 [0.329, 0.625] n=40 | 0.575 [0.422, 0.715] n=40 | 0.600 [0.446, 0.737] n=40 |  | 0.350 [0.221, 0.505] n=40 | 0.225 [0.123, 0.375] n=40 | 0.075 [0.026, 0.199] n=40 | 0.075 [0.026, 0.199] n=40 | 0.125 [0.055, 0.261] n=40 | 0.225 [0.123, 0.375] n=40 | 0.200 [0.105, 0.348] n=40 | 0.100 [0.040, 0.231] n=40 |
| `ismcts50_heur` | 1.000 [0.912, 1.000] n=40 | 0.875 [0.739, 0.945] n=40 | 0.700 [0.546, 0.819] n=40 | 0.625 [0.470, 0.758] n=40 | 0.900 [0.769, 0.960] n=40 | 0.875 [0.739, 0.945] n=40 | 0.650 [0.495, 0.779] n=40 |  | 0.500 [0.352, 0.648] n=40 | 0.400 [0.263, 0.554] n=40 | 0.150 [0.071, 0.291] n=40 | 0.150 [0.071, 0.291] n=40 | 0.475 [0.329, 0.625] n=40 | 0.375 [0.242, 0.530] n=40 | 0.300 [0.181, 0.454] n=40 |
| `network_heur` | 0.994 [0.983, 0.998] n=500 | 0.900 [0.871, 0.923] n=500 | 0.836 [0.801, 0.866] n=500 | 0.770 [0.731, 0.805] n=500 | 0.925 [0.801, 0.974] n=40 | 0.800 [0.652, 0.895] n=40 | 0.775 [0.625, 0.877] n=40 | 0.500 [0.352, 0.648] n=40 |  | 0.366 [0.325, 0.409] n=500 | 0.264 [0.227, 0.304] n=500 | 0.275 [0.161, 0.428] n=40 | 0.500 [0.352, 0.648] n=40 | 0.350 [0.221, 0.505] n=40 | 0.500 [0.352, 0.648] n=40 |
| `network3_heur` | 1.000 [0.992, 1.000] n=500 | 0.952 [0.930, 0.968] n=500 | 0.898 [0.868, 0.922] n=500 | 0.838 [0.803, 0.868] n=500 | 0.975 [0.871, 0.996] n=40 | 0.975 [0.871, 0.996] n=40 | 0.925 [0.801, 0.974] n=40 | 0.600 [0.446, 0.737] n=40 | 0.634 [0.591, 0.675] n=500 |  | 0.394 [0.352, 0.437] n=500 | 0.325 [0.201, 0.480] n=40 | 0.600 [0.446, 0.737] n=40 | 0.725 [0.572, 0.839] n=40 | 0.600 [0.446, 0.737] n=40 |
| `network3_it2_heur` | 0.998 [0.989, 1.000] n=500 | 0.960 [0.939, 0.974] n=500 | 0.942 [0.918, 0.959] n=500 | 0.876 [0.844, 0.902] n=500 | 0.975 [0.871, 0.996] n=40 | 0.950 [0.835, 0.986] n=40 | 0.925 [0.801, 0.974] n=40 | 0.850 [0.709, 0.929] n=40 | 0.736 [0.696, 0.773] n=500 | 0.606 [0.563, 0.648] n=500 |  | 0.700 [0.546, 0.819] n=40 | 0.850 [0.709, 0.929] n=40 | 0.625 [0.470, 0.758] n=40 | 0.700 [0.546, 0.819] n=40 |
| `guided50_heur` | 1.000 [0.912, 1.000] n=40 | 0.950 [0.835, 0.986] n=40 | 0.950 [0.835, 0.986] n=40 | 0.825 [0.681, 0.913] n=40 | 1.000 [0.912, 1.000] n=40 | 0.950 [0.835, 0.986] n=40 | 0.875 [0.739, 0.945] n=40 | 0.850 [0.709, 0.929] n=40 | 0.725 [0.572, 0.839] n=40 | 0.675 [0.520, 0.799] n=40 | 0.300 [0.181, 0.454] n=40 |  | 0.850 [0.709, 0.929] n=40 | 0.750 [0.598, 0.858] n=40 | 0.600 [0.446, 0.737] n=40 |
| `ismcts50_v2_a1` | 0.975 [0.871, 0.996] n=40 | 0.850 [0.709, 0.929] n=40 | 0.775 [0.625, 0.877] n=40 | 0.625 [0.470, 0.758] n=40 | 0.900 [0.769, 0.960] n=40 | 0.800 [0.652, 0.895] n=40 | 0.775 [0.625, 0.877] n=40 | 0.525 [0.375, 0.671] n=40 | 0.500 [0.352, 0.648] n=40 | 0.400 [0.263, 0.554] n=40 | 0.150 [0.071, 0.291] n=40 | 0.150 [0.071, 0.291] n=40 |  | 0.375 [0.242, 0.530] n=40 | 0.300 [0.181, 0.454] n=40 |
| `ismcts50_v2_a2` | 1.000 [0.912, 1.000] n=40 | 0.975 [0.871, 0.996] n=40 | 0.850 [0.709, 0.929] n=40 | 0.875 [0.739, 0.945] n=40 | 0.925 [0.801, 0.974] n=40 | 0.900 [0.769, 0.960] n=40 | 0.800 [0.652, 0.895] n=40 | 0.625 [0.470, 0.758] n=40 | 0.650 [0.495, 0.779] n=40 | 0.275 [0.161, 0.428] n=40 | 0.375 [0.242, 0.530] n=40 | 0.250 [0.142, 0.402] n=40 | 0.625 [0.470, 0.758] n=40 |  | 0.350 [0.221, 0.505] n=40 |
| `ismcts50_v2_a3` | 1.000 [0.912, 1.000] n=40 | 0.925 [0.801, 0.974] n=40 | 0.900 [0.769, 0.960] n=40 | 0.900 [0.769, 0.960] n=40 | 1.000 [0.912, 1.000] n=40 | 0.900 [0.769, 0.960] n=40 | 0.900 [0.769, 0.960] n=40 | 0.700 [0.546, 0.819] n=40 | 0.500 [0.352, 0.648] n=40 | 0.400 [0.263, 0.554] n=40 | 0.300 [0.181, 0.454] n=40 | 0.400 [0.263, 0.554] n=40 | 0.700 [0.546, 0.819] n=40 | 0.650 [0.495, 0.779] n=40 |  |

## Seat split (wins by going first or second, non-mirror games)

| Player | Went first | Went second | Seat 0 | Seat 1 |
| --- | --- | --- | --- | --- |
| `random` | 0.043 (n=1660) | 0.041 (n=1660) | 0.046 (n=1660) | 0.037 (n=1660) |
| `bd_init` | 0.299 (n=1660) | 0.264 (n=1660) | 0.301 (n=1660) | 0.263 (n=1660) |
| `snapshot_det` | 0.390 (n=1660) | 0.342 (n=1660) | 0.390 (n=1660) | 0.342 (n=1660) |
| `snapshot_heur` | 0.492 (n=1660) | 0.431 (n=1660) | 0.479 (n=1660) | 0.443 (n=1660) |
| `ismcts10` | 0.239 (n=280) | 0.221 (n=280) | 0.261 (n=280) | 0.200 (n=280) |
| `ismcts25` | 0.325 (n=280) | 0.257 (n=280) | 0.296 (n=280) | 0.286 (n=280) |
| `ismcts50` | 0.400 (n=280) | 0.339 (n=280) | 0.396 (n=280) | 0.343 (n=280) |
| `ismcts50_heur` | 0.593 (n=280) | 0.546 (n=280) | 0.611 (n=280) | 0.529 (n=280) |
| `network_heur` | 0.672 (n=1660) | 0.683 (n=1660) | 0.697 (n=1660) | 0.658 (n=1660) |
| `network3_heur` | 0.794 (n=1660) | 0.764 (n=1660) | 0.780 (n=1660) | 0.778 (n=1660) |
| `network3_it2_heur` | 0.861 (n=1660) | 0.839 (n=1660) | 0.845 (n=1660) | 0.855 (n=1660) |
| `guided50_heur` | 0.811 (n=280) | 0.804 (n=280) | 0.818 (n=280) | 0.796 (n=280) |
| `ismcts50_v2_a1` | 0.600 (n=280) | 0.557 (n=280) | 0.629 (n=280) | 0.529 (n=280) |
| `ismcts50_v2_a2` | 0.693 (n=280) | 0.661 (n=280) | 0.675 (n=280) | 0.679 (n=280) |
| `ismcts50_v2_a3` | 0.746 (n=280) | 0.707 (n=280) | 0.796 (n=280) | 0.657 (n=280) |

## Per-condition ratings (Bradley-Terry fit on that condition)

| Player | `starter_mix` | `random_opus1` | `same_FFVII` | `same_FFX` | `same_FFXIII` |
| --- | --- | --- | --- | --- | --- |
| `network3_it2_heur` | +862 | +752 | +976 | +991 | +921 |
| `guided50_heur` | +855 | +784 | +901 | +929 | +865 |
| `network3_heur` | +807 | +679 | +881 | +907 | +841 |
| `ismcts50_v2_a3` | +697 | +767 | +795 | +795 | +883 |
| `ismcts50_v2_a2` | +658 | +727 | +812 | +730 | +782 |
| `network_heur` | +693 | +610 | +754 | +829 | +733 |
| `ismcts50_v2_a1` | +613 | +569 | +722 | +698 | +691 |
| `ismcts50_heur` | +590 | +583 | +690 | +722 | +668 |
| `snapshot_heur` | +492 | +457 | +536 | +538 | +594 |
| `ismcts50` | +431 | +541 | +529 | +420 | +449 |
| `snapshot_det` | +390 | +388 | +432 | +443 | +516 |
| `ismcts25` | +398 | +419 | +376 | +429 | +386 |
| `bd_init` | +306 | +290 | +367 | +353 | +432 |
| `ismcts10` | +240 | +372 | +267 | +447 | +356 |
| `random` | +0 | +0 | +0 | +0 | +0 |

## Per-pairing counts

| Pairing | Condition | Games | A wins | Draws | B wins | Seconds/game |
| --- | --- | --- | --- | --- | --- | --- |
| `bd_init` v `bd_init` | random_opus1 | 100 | 39 | 0 | 61 | 0.12 |
| `bd_init` v `bd_init` | same_FFVII | 100 | 55 | 0 | 45 | 0.13 |
| `bd_init` v `bd_init` | same_FFX | 100 | 59 | 0 | 41 | 0.13 |
| `bd_init` v `bd_init` | same_FFXIII | 100 | 53 | 0 | 47 | 0.10 |
| `bd_init` v `bd_init` | starter_mix | 100 | 50 | 0 | 50 | 0.12 |
| `bd_init` v `guided50_heur` | random_opus1 | 8 | 0 | 0 | 8 | 27.74 |
| `bd_init` v `guided50_heur` | same_FFVII | 8 | 0 | 0 | 8 | 27.69 |
| `bd_init` v `guided50_heur` | same_FFX | 8 | 0 | 0 | 8 | 31.88 |
| `bd_init` v `guided50_heur` | same_FFXIII | 8 | 2 | 0 | 6 | 17.26 |
| `bd_init` v `guided50_heur` | starter_mix | 8 | 0 | 0 | 8 | 24.51 |
| `bd_init` v `ismcts10` | random_opus1 | 8 | 2 | 0 | 6 | 26.22 |
| `bd_init` v `ismcts10` | same_FFVII | 8 | 6 | 0 | 2 | 25.00 |
| `bd_init` v `ismcts10` | same_FFX | 8 | 3 | 0 | 5 | 28.28 |
| `bd_init` v `ismcts10` | same_FFXIII | 8 | 3 | 0 | 5 | 19.43 |
| `bd_init` v `ismcts10` | starter_mix | 8 | 6 | 0 | 2 | 17.56 |
| `bd_init` v `ismcts25` | random_opus1 | 8 | 3 | 0 | 5 | 71.04 |
| `bd_init` v `ismcts25` | same_FFVII | 8 | 2 | 0 | 6 | 57.76 |
| `bd_init` v `ismcts25` | same_FFX | 8 | 3 | 0 | 5 | 69.79 |
| `bd_init` v `ismcts25` | same_FFXIII | 8 | 2 | 0 | 6 | 66.28 |
| `bd_init` v `ismcts25` | starter_mix | 8 | 2 | 0 | 6 | 58.54 |
| `bd_init` v `ismcts50` | random_opus1 | 8 | 2 | 0 | 6 | 109.64 |
| `bd_init` v `ismcts50` | same_FFVII | 8 | 2 | 0 | 6 | 106.15 |
| `bd_init` v `ismcts50` | same_FFX | 8 | 3 | 0 | 5 | 128.60 |
| `bd_init` v `ismcts50` | same_FFXIII | 8 | 4 | 0 | 4 | 100.23 |
| `bd_init` v `ismcts50` | starter_mix | 8 | 2 | 0 | 6 | 133.51 |
| `bd_init` v `ismcts50_heur` | random_opus1 | 8 | 0 | 0 | 8 | 129.40 |
| `bd_init` v `ismcts50_heur` | same_FFVII | 8 | 1 | 0 | 7 | 109.14 |
| `bd_init` v `ismcts50_heur` | same_FFX | 8 | 1 | 0 | 7 | 152.96 |
| `bd_init` v `ismcts50_heur` | same_FFXIII | 8 | 2 | 0 | 6 | 108.62 |
| `bd_init` v `ismcts50_heur` | starter_mix | 8 | 1 | 0 | 7 | 128.09 |
| `bd_init` v `ismcts50_v2_a1` | random_opus1 | 8 | 0 | 0 | 8 | 3.96 |
| `bd_init` v `ismcts50_v2_a1` | same_FFVII | 8 | 2 | 0 | 6 | 1.06 |
| `bd_init` v `ismcts50_v2_a1` | same_FFX | 8 | 1 | 0 | 7 | 1.74 |
| `bd_init` v `ismcts50_v2_a1` | same_FFXIII | 8 | 2 | 0 | 6 | 1.32 |
| `bd_init` v `ismcts50_v2_a1` | starter_mix | 8 | 1 | 0 | 7 | 1.42 |
| `bd_init` v `ismcts50_v2_a2` | random_opus1 | 8 | 0 | 0 | 8 | 4.79 |
| `bd_init` v `ismcts50_v2_a2` | same_FFVII | 8 | 0 | 0 | 8 | 2.66 |
| `bd_init` v `ismcts50_v2_a2` | same_FFX | 8 | 0 | 0 | 8 | 3.04 |
| `bd_init` v `ismcts50_v2_a2` | same_FFXIII | 8 | 0 | 0 | 8 | 2.68 |
| `bd_init` v `ismcts50_v2_a2` | starter_mix | 8 | 1 | 0 | 7 | 2.16 |
| `bd_init` v `ismcts50_v2_a3` | random_opus1 | 8 | 0 | 0 | 8 | 2.13 |
| `bd_init` v `ismcts50_v2_a3` | same_FFVII | 8 | 2 | 0 | 6 | 1.40 |
| `bd_init` v `ismcts50_v2_a3` | same_FFX | 8 | 0 | 0 | 8 | 1.72 |
| `bd_init` v `ismcts50_v2_a3` | same_FFXIII | 8 | 0 | 0 | 8 | 1.17 |
| `bd_init` v `ismcts50_v2_a3` | starter_mix | 8 | 1 | 0 | 7 | 1.19 |
| `bd_init` v `network3_heur` | random_opus1 | 100 | 9 | 0 | 91 | 0.32 |
| `bd_init` v `network3_heur` | same_FFVII | 100 | 2 | 0 | 98 | 0.31 |
| `bd_init` v `network3_heur` | same_FFX | 100 | 4 | 0 | 96 | 0.34 |
| `bd_init` v `network3_heur` | same_FFXIII | 100 | 5 | 0 | 95 | 0.28 |
| `bd_init` v `network3_heur` | starter_mix | 100 | 4 | 0 | 96 | 0.30 |
| `bd_init` v `network3_it2_heur` | random_opus1 | 100 | 7 | 0 | 93 | 0.32 |
| `bd_init` v `network3_it2_heur` | same_FFVII | 100 | 1 | 0 | 99 | 0.32 |
| `bd_init` v `network3_it2_heur` | same_FFX | 100 | 4 | 0 | 96 | 0.34 |
| `bd_init` v `network3_it2_heur` | same_FFXIII | 100 | 4 | 0 | 96 | 0.28 |
| `bd_init` v `network3_it2_heur` | starter_mix | 100 | 4 | 0 | 96 | 0.31 |
| `bd_init` v `network_heur` | random_opus1 | 100 | 13 | 0 | 87 | 0.31 |
| `bd_init` v `network_heur` | same_FFVII | 100 | 7 | 0 | 93 | 0.31 |
| `bd_init` v `network_heur` | same_FFX | 100 | 4 | 0 | 96 | 0.35 |
| `bd_init` v `network_heur` | same_FFXIII | 100 | 16 | 0 | 84 | 0.29 |
| `bd_init` v `network_heur` | starter_mix | 100 | 10 | 0 | 90 | 0.30 |
| `random` v `bd_init` | random_opus1 | 100 | 18 | 0 | 82 | 0.15 |
| `random` v `bd_init` | same_FFVII | 100 | 10 | 0 | 90 | 0.14 |
| `random` v `bd_init` | same_FFX | 100 | 10 | 0 | 90 | 0.14 |
| `random` v `bd_init` | same_FFXIII | 100 | 7 | 0 | 93 | 0.12 |
| `random` v `bd_init` | starter_mix | 100 | 17 | 0 | 83 | 0.12 |
| `bd_init` v `snapshot_det` | random_opus1 | 100 | 42 | 0 | 58 | 0.12 |
| `bd_init` v `snapshot_det` | same_FFVII | 100 | 43 | 0 | 57 | 0.12 |
| `bd_init` v `snapshot_det` | same_FFX | 100 | 30 | 0 | 70 | 0.12 |
| `bd_init` v `snapshot_det` | same_FFXIII | 100 | 41 | 0 | 59 | 0.11 |
| `bd_init` v `snapshot_det` | starter_mix | 100 | 40 | 0 | 60 | 0.11 |
| `bd_init` v `snapshot_heur` | random_opus1 | 100 | 27 | 0 | 73 | 0.12 |
| `bd_init` v `snapshot_heur` | same_FFVII | 100 | 30 | 0 | 70 | 0.13 |
| `bd_init` v `snapshot_heur` | same_FFX | 100 | 32 | 0 | 68 | 0.12 |
| `bd_init` v `snapshot_heur` | same_FFXIII | 100 | 31 | 0 | 69 | 0.11 |
| `bd_init` v `snapshot_heur` | starter_mix | 100 | 26 | 0 | 74 | 0.11 |
| `ismcts10` v `guided50_heur` | random_opus1 | 8 | 0 | 0 | 8 | 42.83 |
| `ismcts10` v `guided50_heur` | same_FFVII | 8 | 0 | 0 | 8 | 40.07 |
| `ismcts10` v `guided50_heur` | same_FFX | 8 | 0 | 0 | 8 | 46.15 |
| `ismcts10` v `guided50_heur` | same_FFXIII | 8 | 0 | 0 | 8 | 37.86 |
| `ismcts10` v `guided50_heur` | starter_mix | 8 | 0 | 0 | 8 | 32.44 |
| `ismcts25` v `guided50_heur` | random_opus1 | 8 | 0 | 0 | 8 | 71.57 |
| `ismcts25` v `guided50_heur` | same_FFVII | 8 | 0 | 0 | 8 | 64.14 |
| `ismcts25` v `guided50_heur` | same_FFX | 8 | 0 | 0 | 8 | 63.18 |
| `ismcts25` v `guided50_heur` | same_FFXIII | 8 | 1 | 0 | 7 | 57.74 |
| `ismcts25` v `guided50_heur` | starter_mix | 8 | 1 | 0 | 7 | 58.24 |
| `ismcts50` v `guided50_heur` | random_opus1 | 8 | 3 | 0 | 5 | 159.77 |
| `ismcts50` v `guided50_heur` | same_FFVII | 8 | 1 | 0 | 7 | 113.58 |
| `ismcts50` v `guided50_heur` | same_FFX | 8 | 1 | 0 | 7 | 126.72 |
| `ismcts50` v `guided50_heur` | same_FFXIII | 8 | 0 | 0 | 8 | 105.53 |
| `ismcts50` v `guided50_heur` | starter_mix | 8 | 0 | 0 | 8 | 89.64 |
| `ismcts50_heur` v `guided50_heur` | random_opus1 | 8 | 1 | 0 | 7 | 147.42 |
| `ismcts50_heur` v `guided50_heur` | same_FFVII | 8 | 1 | 0 | 7 | 140.45 |
| `ismcts50_heur` v `guided50_heur` | same_FFX | 8 | 1 | 0 | 7 | 178.16 |
| `ismcts50_heur` v `guided50_heur` | same_FFXIII | 8 | 2 | 0 | 6 | 133.27 |
| `ismcts50_heur` v `guided50_heur` | starter_mix | 8 | 1 | 0 | 7 | 154.29 |
| `guided50_heur` v `ismcts50_v2_a1` | random_opus1 | 8 | 7 | 0 | 1 | 4.95 |
| `guided50_heur` v `ismcts50_v2_a1` | same_FFVII | 8 | 7 | 0 | 1 | 2.15 |
| `guided50_heur` v `ismcts50_v2_a1` | same_FFX | 8 | 7 | 0 | 1 | 2.89 |
| `guided50_heur` v `ismcts50_v2_a1` | same_FFXIII | 8 | 6 | 0 | 2 | 2.06 |
| `guided50_heur` v `ismcts50_v2_a1` | starter_mix | 8 | 7 | 0 | 1 | 2.25 |
| `guided50_heur` v `ismcts50_v2_a2` | random_opus1 | 8 | 5 | 0 | 3 | 9.20 |
| `guided50_heur` v `ismcts50_v2_a2` | same_FFVII | 8 | 5 | 0 | 3 | 3.04 |
| `guided50_heur` v `ismcts50_v2_a2` | same_FFX | 8 | 6 | 0 | 2 | 4.29 |
| `guided50_heur` v `ismcts50_v2_a2` | same_FFXIII | 8 | 7 | 0 | 1 | 3.32 |
| `guided50_heur` v `ismcts50_v2_a2` | starter_mix | 8 | 7 | 0 | 1 | 3.03 |
| `guided50_heur` v `ismcts50_v2_a3` | random_opus1 | 8 | 2 | 0 | 6 | 5.78 |
| `guided50_heur` v `ismcts50_v2_a3` | same_FFVII | 8 | 6 | 0 | 2 | 1.95 |
| `guided50_heur` v `ismcts50_v2_a3` | same_FFX | 8 | 6 | 0 | 2 | 3.43 |
| `guided50_heur` v `ismcts50_v2_a3` | same_FFXIII | 8 | 5 | 0 | 3 | 2.72 |
| `guided50_heur` v `ismcts50_v2_a3` | starter_mix | 8 | 5 | 0 | 3 | 1.99 |
| `network3_heur` v `guided50_heur` | random_opus1 | 8 | 2 | 0 | 6 | 32.95 |
| `network3_heur` v `guided50_heur` | same_FFVII | 8 | 4 | 0 | 4 | 19.12 |
| `network3_heur` v `guided50_heur` | same_FFX | 8 | 2 | 0 | 6 | 37.90 |
| `network3_heur` v `guided50_heur` | same_FFXIII | 8 | 4 | 0 | 4 | 23.67 |
| `network3_heur` v `guided50_heur` | starter_mix | 8 | 1 | 0 | 7 | 20.75 |
| `network3_it2_heur` v `guided50_heur` | random_opus1 | 8 | 3 | 0 | 5 | 29.46 |
| `network3_it2_heur` v `guided50_heur` | same_FFVII | 8 | 7 | 0 | 1 | 20.45 |
| `network3_it2_heur` v `guided50_heur` | same_FFX | 8 | 5 | 0 | 3 | 32.81 |
| `network3_it2_heur` v `guided50_heur` | same_FFXIII | 8 | 6 | 0 | 2 | 20.08 |
| `network3_it2_heur` v `guided50_heur` | starter_mix | 8 | 7 | 0 | 1 | 23.67 |
| `network_heur` v `guided50_heur` | random_opus1 | 8 | 3 | 0 | 5 | 25.49 |
| `network_heur` v `guided50_heur` | same_FFVII | 8 | 2 | 0 | 6 | 25.62 |
| `network_heur` v `guided50_heur` | same_FFX | 8 | 4 | 0 | 4 | 27.04 |
| `network_heur` v `guided50_heur` | same_FFXIII | 8 | 1 | 0 | 7 | 23.62 |
| `network_heur` v `guided50_heur` | starter_mix | 8 | 1 | 0 | 7 | 28.75 |
| `random` v `guided50_heur` | random_opus1 | 8 | 0 | 0 | 8 | 23.42 |
| `random` v `guided50_heur` | same_FFVII | 8 | 0 | 0 | 8 | 21.57 |
| `random` v `guided50_heur` | same_FFX | 8 | 0 | 0 | 8 | 21.34 |
| `random` v `guided50_heur` | same_FFXIII | 8 | 0 | 0 | 8 | 22.36 |
| `random` v `guided50_heur` | starter_mix | 8 | 0 | 0 | 8 | 18.51 |
| `snapshot_det` v `guided50_heur` | random_opus1 | 8 | 0 | 0 | 8 | 26.63 |
| `snapshot_det` v `guided50_heur` | same_FFVII | 8 | 0 | 0 | 8 | 22.52 |
| `snapshot_det` v `guided50_heur` | same_FFX | 8 | 1 | 0 | 7 | 22.14 |
| `snapshot_det` v `guided50_heur` | same_FFXIII | 8 | 0 | 0 | 8 | 24.39 |
| `snapshot_det` v `guided50_heur` | starter_mix | 8 | 1 | 0 | 7 | 24.09 |
| `snapshot_heur` v `guided50_heur` | random_opus1 | 8 | 1 | 0 | 7 | 28.24 |
| `snapshot_heur` v `guided50_heur` | same_FFVII | 8 | 1 | 0 | 7 | 23.39 |
| `snapshot_heur` v `guided50_heur` | same_FFX | 8 | 1 | 0 | 7 | 30.91 |
| `snapshot_heur` v `guided50_heur` | same_FFXIII | 8 | 3 | 0 | 5 | 18.43 |
| `snapshot_heur` v `guided50_heur` | starter_mix | 8 | 1 | 0 | 7 | 21.50 |
| `ismcts10` v `ismcts25` | random_opus1 | 8 | 4 | 0 | 4 | 99.29 |
| `ismcts10` v `ismcts25` | same_FFVII | 8 | 4 | 0 | 4 | 97.56 |
| `ismcts10` v `ismcts25` | same_FFX | 8 | 5 | 0 | 3 | 136.89 |
| `ismcts10` v `ismcts25` | same_FFXIII | 8 | 4 | 0 | 4 | 104.57 |
| `ismcts10` v `ismcts25` | starter_mix | 8 | 2 | 0 | 6 | 101.72 |
| `ismcts10` v `ismcts50` | random_opus1 | 8 | 4 | 0 | 4 | 274.34 |
| `ismcts10` v `ismcts50` | same_FFVII | 8 | 2 | 0 | 6 | 244.62 |
| `ismcts10` v `ismcts50` | same_FFX | 8 | 6 | 0 | 2 | 660.27 |
| `ismcts10` v `ismcts50` | same_FFXIII | 8 | 2 | 0 | 6 | 399.35 |
| `ismcts10` v `ismcts50` | starter_mix | 8 | 3 | 0 | 5 | 170.36 |
| `ismcts10` v `ismcts50_heur` | random_opus1 | 8 | 0 | 0 | 8 | 171.99 |
| `ismcts10` v `ismcts50_heur` | same_FFVII | 8 | 0 | 0 | 8 | 166.43 |
| `ismcts10` v `ismcts50_heur` | same_FFX | 8 | 1 | 0 | 7 | 166.60 |
| `ismcts10` v `ismcts50_heur` | same_FFXIII | 8 | 1 | 0 | 7 | 168.34 |
| `ismcts10` v `ismcts50_heur` | starter_mix | 8 | 2 | 0 | 6 | 146.17 |
| `ismcts10` v `ismcts50_v2_a1` | random_opus1 | 8 | 1 | 0 | 7 | 4.63 |
| `ismcts10` v `ismcts50_v2_a1` | same_FFVII | 8 | 0 | 0 | 8 | 1.55 |
| `ismcts10` v `ismcts50_v2_a1` | same_FFX | 8 | 1 | 0 | 7 | 2.11 |
| `ismcts10` v `ismcts50_v2_a1` | same_FFXIII | 8 | 1 | 0 | 7 | 1.46 |
| `ismcts10` v `ismcts50_v2_a1` | starter_mix | 8 | 1 | 0 | 7 | 2.03 |
| `ismcts10` v `ismcts50_v2_a2` | random_opus1 | 8 | 1 | 0 | 7 | 5.30 |
| `ismcts10` v `ismcts50_v2_a2` | same_FFVII | 8 | 1 | 0 | 7 | 1.91 |
| `ismcts10` v `ismcts50_v2_a2` | same_FFX | 8 | 0 | 0 | 8 | 3.30 |
| `ismcts10` v `ismcts50_v2_a2` | same_FFXIII | 8 | 1 | 0 | 7 | 4.07 |
| `ismcts10` v `ismcts50_v2_a2` | starter_mix | 8 | 0 | 0 | 8 | 2.65 |
| `ismcts10` v `ismcts50_v2_a3` | random_opus1 | 8 | 0 | 0 | 8 | 2.69 |
| `ismcts10` v `ismcts50_v2_a3` | same_FFVII | 8 | 0 | 0 | 8 | 1.45 |
| `ismcts10` v `ismcts50_v2_a3` | same_FFX | 8 | 0 | 0 | 8 | 2.10 |
| `ismcts10` v `ismcts50_v2_a3` | same_FFXIII | 8 | 0 | 0 | 8 | 1.59 |
| `ismcts10` v `ismcts50_v2_a3` | starter_mix | 8 | 0 | 0 | 8 | 1.46 |
| `ismcts10` v `network3_heur` | random_opus1 | 8 | 1 | 0 | 7 | 16.51 |
| `ismcts10` v `network3_heur` | same_FFVII | 8 | 0 | 0 | 8 | 15.86 |
| `ismcts10` v `network3_heur` | same_FFX | 8 | 0 | 0 | 8 | 17.13 |
| `ismcts10` v `network3_heur` | same_FFXIII | 8 | 0 | 0 | 8 | 14.10 |
| `ismcts10` v `network3_heur` | starter_mix | 8 | 0 | 0 | 8 | 14.40 |
| `ismcts10` v `network3_it2_heur` | random_opus1 | 8 | 1 | 0 | 7 | 16.05 |
| `ismcts10` v `network3_it2_heur` | same_FFVII | 8 | 0 | 0 | 8 | 13.48 |
| `ismcts10` v `network3_it2_heur` | same_FFX | 8 | 0 | 0 | 8 | 15.70 |
| `ismcts10` v `network3_it2_heur` | same_FFXIII | 8 | 0 | 0 | 8 | 11.84 |
| `ismcts10` v `network3_it2_heur` | starter_mix | 8 | 0 | 0 | 8 | 12.04 |
| `ismcts10` v `network_heur` | random_opus1 | 8 | 2 | 0 | 6 | 22.13 |
| `ismcts10` v `network_heur` | same_FFVII | 8 | 0 | 0 | 8 | 15.61 |
| `ismcts10` v `network_heur` | same_FFX | 8 | 1 | 0 | 7 | 15.62 |
| `ismcts10` v `network_heur` | same_FFXIII | 8 | 0 | 0 | 8 | 15.79 |
| `ismcts10` v `network_heur` | starter_mix | 8 | 0 | 0 | 8 | 17.68 |
| `random` v `ismcts10` | random_opus1 | 8 | 1 | 0 | 7 | 33.36 |
| `random` v `ismcts10` | same_FFVII | 8 | 2 | 0 | 6 | 30.74 |
| `random` v `ismcts10` | same_FFX | 8 | 1 | 0 | 7 | 32.69 |
| `random` v `ismcts10` | same_FFXIII | 8 | 2 | 0 | 6 | 28.21 |
| `random` v `ismcts10` | starter_mix | 8 | 3 | 0 | 5 | 32.80 |
| `snapshot_det` v `ismcts10` | random_opus1 | 8 | 4 | 0 | 4 | 22.31 |
| `snapshot_det` v `ismcts10` | same_FFVII | 8 | 5 | 0 | 3 | 20.75 |
| `snapshot_det` v `ismcts10` | same_FFX | 8 | 2 | 0 | 6 | 32.73 |
| `snapshot_det` v `ismcts10` | same_FFXIII | 8 | 4 | 0 | 4 | 24.29 |
| `snapshot_det` v `ismcts10` | starter_mix | 8 | 5 | 0 | 3 | 23.74 |
| `snapshot_heur` v `ismcts10` | random_opus1 | 8 | 6 | 0 | 2 | 24.83 |
| `snapshot_heur` v `ismcts10` | same_FFVII | 8 | 8 | 0 | 0 | 23.86 |
| `snapshot_heur` v `ismcts10` | same_FFX | 8 | 6 | 0 | 2 | 24.68 |
| `snapshot_heur` v `ismcts10` | same_FFXIII | 8 | 8 | 0 | 0 | 18.48 |
| `snapshot_heur` v `ismcts10` | starter_mix | 8 | 6 | 0 | 2 | 16.36 |
| `ismcts25` v `ismcts50` | random_opus1 | 8 | 2 | 0 | 6 | 200.25 |
| `ismcts25` v `ismcts50` | same_FFVII | 8 | 2 | 0 | 6 | 142.57 |
| `ismcts25` v `ismcts50` | same_FFX | 8 | 3 | 0 | 5 | 201.18 |
| `ismcts25` v `ismcts50` | same_FFXIII | 8 | 4 | 0 | 4 | 152.84 |
| `ismcts25` v `ismcts50` | starter_mix | 8 | 5 | 0 | 3 | 159.47 |
| `ismcts25` v `ismcts50_heur` | random_opus1 | 8 | 2 | 0 | 6 | 219.44 |
| `ismcts25` v `ismcts50_heur` | same_FFVII | 8 | 0 | 0 | 8 | 184.94 |
| `ismcts25` v `ismcts50_heur` | same_FFX | 8 | 0 | 0 | 8 | 257.55 |
| `ismcts25` v `ismcts50_heur` | same_FFXIII | 8 | 1 | 0 | 7 | 145.26 |
| `ismcts25` v `ismcts50_heur` | starter_mix | 8 | 2 | 0 | 6 | 154.06 |
| `ismcts25` v `ismcts50_v2_a1` | random_opus1 | 8 | 4 | 0 | 4 | 5.82 |
| `ismcts25` v `ismcts50_v2_a1` | same_FFVII | 8 | 0 | 0 | 8 | 1.90 |
| `ismcts25` v `ismcts50_v2_a1` | same_FFX | 8 | 1 | 0 | 7 | 2.61 |
| `ismcts25` v `ismcts50_v2_a1` | same_FFXIII | 8 | 1 | 0 | 7 | 1.73 |
| `ismcts25` v `ismcts50_v2_a1` | starter_mix | 8 | 2 | 0 | 6 | 2.41 |
| `ismcts25` v `ismcts50_v2_a2` | random_opus1 | 8 | 2 | 0 | 6 | 7.21 |
| `ismcts25` v `ismcts50_v2_a2` | same_FFVII | 8 | 1 | 0 | 7 | 3.36 |
| `ismcts25` v `ismcts50_v2_a2` | same_FFX | 8 | 1 | 0 | 7 | 3.63 |
| `ismcts25` v `ismcts50_v2_a2` | same_FFXIII | 8 | 0 | 0 | 8 | 4.06 |
| `ismcts25` v `ismcts50_v2_a2` | starter_mix | 8 | 0 | 0 | 8 | 2.80 |
| `ismcts25` v `ismcts50_v2_a3` | random_opus1 | 8 | 2 | 0 | 6 | 4.42 |
| `ismcts25` v `ismcts50_v2_a3` | same_FFVII | 8 | 0 | 0 | 8 | 1.76 |
| `ismcts25` v `ismcts50_v2_a3` | same_FFX | 8 | 2 | 0 | 6 | 2.58 |
| `ismcts25` v `ismcts50_v2_a3` | same_FFXIII | 8 | 0 | 0 | 8 | 1.83 |
| `ismcts25` v `ismcts50_v2_a3` | starter_mix | 8 | 0 | 0 | 8 | 2.09 |
| `ismcts25` v `network3_heur` | random_opus1 | 8 | 1 | 0 | 7 | 45.48 |
| `ismcts25` v `network3_heur` | same_FFVII | 8 | 0 | 0 | 8 | 42.95 |
| `ismcts25` v `network3_heur` | same_FFX | 8 | 0 | 0 | 8 | 53.04 |
| `ismcts25` v `network3_heur` | same_FFXIII | 8 | 0 | 0 | 8 | 34.00 |
| `ismcts25` v `network3_heur` | starter_mix | 8 | 0 | 0 | 8 | 38.68 |
| `ismcts25` v `network3_it2_heur` | random_opus1 | 8 | 1 | 0 | 7 | 48.86 |
| `ismcts25` v `network3_it2_heur` | same_FFVII | 8 | 0 | 0 | 8 | 40.68 |
| `ismcts25` v `network3_it2_heur` | same_FFX | 8 | 1 | 0 | 7 | 47.50 |
| `ismcts25` v `network3_it2_heur` | same_FFXIII | 8 | 0 | 0 | 8 | 29.86 |
| `ismcts25` v `network3_it2_heur` | starter_mix | 8 | 0 | 0 | 8 | 33.39 |
| `ismcts25` v `network_heur` | random_opus1 | 8 | 2 | 0 | 6 | 50.26 |
| `ismcts25` v `network_heur` | same_FFVII | 8 | 2 | 0 | 6 | 53.33 |
| `ismcts25` v `network_heur` | same_FFX | 8 | 1 | 0 | 7 | 64.93 |
| `ismcts25` v `network_heur` | same_FFXIII | 8 | 0 | 0 | 8 | 44.96 |
| `ismcts25` v `network_heur` | starter_mix | 8 | 3 | 0 | 5 | 51.64 |
| `random` v `ismcts25` | random_opus1 | 8 | 0 | 0 | 8 | 78.46 |
| `random` v `ismcts25` | same_FFVII | 8 | 2 | 0 | 6 | 57.88 |
| `random` v `ismcts25` | same_FFX | 8 | 3 | 0 | 5 | 70.41 |
| `random` v `ismcts25` | same_FFXIII | 8 | 1 | 0 | 7 | 78.44 |
| `random` v `ismcts25` | starter_mix | 8 | 0 | 0 | 8 | 77.82 |
| `snapshot_det` v `ismcts25` | random_opus1 | 8 | 5 | 0 | 3 | 60.86 |
| `snapshot_det` v `ismcts25` | same_FFVII | 8 | 4 | 0 | 4 | 53.90 |
| `snapshot_det` v `ismcts25` | same_FFX | 8 | 3 | 0 | 5 | 70.12 |
| `snapshot_det` v `ismcts25` | same_FFXIII | 8 | 6 | 0 | 2 | 54.45 |
| `snapshot_det` v `ismcts25` | starter_mix | 8 | 5 | 0 | 3 | 63.76 |
| `snapshot_heur` v `ismcts25` | random_opus1 | 8 | 5 | 0 | 3 | 45.79 |
| `snapshot_heur` v `ismcts25` | same_FFVII | 8 | 5 | 0 | 3 | 54.81 |
| `snapshot_heur` v `ismcts25` | same_FFX | 8 | 3 | 0 | 5 | 65.35 |
| `snapshot_heur` v `ismcts25` | same_FFXIII | 8 | 7 | 0 | 1 | 39.85 |
| `snapshot_heur` v `ismcts25` | starter_mix | 8 | 7 | 0 | 1 | 49.30 |
| `ismcts50` v `ismcts50_heur` | random_opus1 | 8 | 6 | 0 | 2 | 346.65 |
| `ismcts50` v `ismcts50_heur` | same_FFVII | 8 | 3 | 0 | 5 | 210.12 |
| `ismcts50` v `ismcts50_heur` | same_FFX | 8 | 1 | 0 | 7 | 268.60 |
| `ismcts50` v `ismcts50_heur` | same_FFXIII | 8 | 1 | 0 | 7 | 192.76 |
| `ismcts50` v `ismcts50_heur` | starter_mix | 8 | 3 | 0 | 5 | 231.00 |
| `ismcts50` v `ismcts50_v2_a1` | random_opus1 | 8 | 3 | 0 | 5 | 11.49 |
| `ismcts50` v `ismcts50_v2_a1` | same_FFVII | 8 | 1 | 0 | 7 | 2.43 |
| `ismcts50` v `ismcts50_v2_a1` | same_FFX | 8 | 1 | 0 | 7 | 3.98 |
| `ismcts50` v `ismcts50_v2_a1` | same_FFXIII | 8 | 2 | 0 | 6 | 2.45 |
| `ismcts50` v `ismcts50_v2_a1` | starter_mix | 8 | 2 | 0 | 6 | 2.44 |
| `ismcts50` v `ismcts50_v2_a2` | random_opus1 | 8 | 2 | 0 | 6 | 7.52 |
| `ismcts50` v `ismcts50_v2_a2` | same_FFVII | 8 | 2 | 0 | 6 | 2.90 |
| `ismcts50` v `ismcts50_v2_a2` | same_FFX | 8 | 1 | 0 | 7 | 4.76 |
| `ismcts50` v `ismcts50_v2_a2` | same_FFXIII | 8 | 1 | 0 | 7 | 4.87 |
| `ismcts50` v `ismcts50_v2_a2` | starter_mix | 8 | 2 | 0 | 6 | 3.16 |
| `ismcts50` v `ismcts50_v2_a3` | random_opus1 | 8 | 2 | 0 | 6 | 4.95 |
| `ismcts50` v `ismcts50_v2_a3` | same_FFVII | 8 | 0 | 0 | 8 | 2.22 |
| `ismcts50` v `ismcts50_v2_a3` | same_FFX | 8 | 1 | 0 | 7 | 2.83 |
| `ismcts50` v `ismcts50_v2_a3` | same_FFXIII | 8 | 0 | 0 | 8 | 1.90 |
| `ismcts50` v `ismcts50_v2_a3` | starter_mix | 8 | 1 | 0 | 7 | 2.27 |
| `ismcts50` v `network3_heur` | random_opus1 | 8 | 1 | 0 | 7 | 99.67 |
| `ismcts50` v `network3_heur` | same_FFVII | 8 | 1 | 0 | 7 | 66.23 |
| `ismcts50` v `network3_heur` | same_FFX | 8 | 0 | 0 | 8 | 76.88 |
| `ismcts50` v `network3_heur` | same_FFXIII | 8 | 1 | 0 | 7 | 90.78 |
| `ismcts50` v `network3_heur` | starter_mix | 8 | 0 | 0 | 8 | 77.62 |
| `ismcts50` v `network3_it2_heur` | random_opus1 | 8 | 2 | 0 | 6 | 91.63 |
| `ismcts50` v `network3_it2_heur` | same_FFVII | 8 | 0 | 0 | 8 | 63.23 |
| `ismcts50` v `network3_it2_heur` | same_FFX | 8 | 0 | 0 | 8 | 83.35 |
| `ismcts50` v `network3_it2_heur` | same_FFXIII | 8 | 0 | 0 | 8 | 62.26 |
| `ismcts50` v `network3_it2_heur` | starter_mix | 8 | 1 | 0 | 7 | 75.58 |
| `ismcts50` v `network_heur` | random_opus1 | 8 | 4 | 0 | 4 | 161.45 |
| `ismcts50` v `network_heur` | same_FFVII | 8 | 0 | 0 | 8 | 86.69 |
| `ismcts50` v `network_heur` | same_FFX | 8 | 1 | 0 | 7 | 94.14 |
| `ismcts50` v `network_heur` | same_FFXIII | 8 | 1 | 0 | 7 | 102.81 |
| `ismcts50` v `network_heur` | starter_mix | 8 | 3 | 0 | 5 | 87.79 |
| `random` v `ismcts50` | random_opus1 | 8 | 0 | 0 | 8 | 122.18 |
| `random` v `ismcts50` | same_FFVII | 8 | 0 | 0 | 8 | 132.52 |
| `random` v `ismcts50` | same_FFX | 8 | 1 | 0 | 7 | 157.91 |
| `random` v `ismcts50` | same_FFXIII | 8 | 1 | 0 | 7 | 121.84 |
| `random` v `ismcts50` | starter_mix | 8 | 0 | 0 | 8 | 127.02 |
| `snapshot_det` v `ismcts50` | random_opus1 | 8 | 4 | 0 | 4 | 110.19 |
| `snapshot_det` v `ismcts50` | same_FFVII | 8 | 1 | 0 | 7 | 116.73 |
| `snapshot_det` v `ismcts50` | same_FFX | 8 | 6 | 0 | 2 | 126.76 |
| `snapshot_det` v `ismcts50` | same_FFXIII | 8 | 5 | 0 | 3 | 84.69 |
| `snapshot_det` v `ismcts50` | starter_mix | 8 | 3 | 0 | 5 | 126.45 |
| `snapshot_heur` v `ismcts50` | random_opus1 | 8 | 3 | 0 | 5 | 121.80 |
| `snapshot_heur` v `ismcts50` | same_FFVII | 8 | 4 | 0 | 4 | 105.48 |
| `snapshot_heur` v `ismcts50` | same_FFX | 8 | 4 | 0 | 4 | 149.57 |
| `snapshot_heur` v `ismcts50` | same_FFXIII | 8 | 4 | 0 | 4 | 106.27 |
| `snapshot_heur` v `ismcts50` | starter_mix | 8 | 6 | 0 | 2 | 95.74 |
| `ismcts50_heur` v `ismcts50_v2_a1` | random_opus1 | 8 | 5 | 0 | 3 | 12.20 |
| `ismcts50_heur` v `ismcts50_v2_a1` | same_FFVII | 8 | 3 | 0 | 5 | 3.28 |
| `ismcts50_heur` v `ismcts50_v2_a1` | same_FFX | 8 | 4 | 0 | 4 | 4.40 |
| `ismcts50_heur` v `ismcts50_v2_a1` | same_FFXIII | 8 | 3 | 0 | 5 | 2.97 |
| `ismcts50_heur` v `ismcts50_v2_a1` | starter_mix | 8 | 4 | 0 | 4 | 3.22 |
| `ismcts50_heur` v `ismcts50_v2_a2` | random_opus1 | 8 | 2 | 0 | 6 | 13.92 |
| `ismcts50_heur` v `ismcts50_v2_a2` | same_FFVII | 8 | 3 | 0 | 5 | 3.90 |
| `ismcts50_heur` v `ismcts50_v2_a2` | same_FFX | 8 | 4 | 0 | 4 | 5.00 |
| `ismcts50_heur` v `ismcts50_v2_a2` | same_FFXIII | 8 | 2 | 0 | 6 | 3.71 |
| `ismcts50_heur` v `ismcts50_v2_a2` | starter_mix | 8 | 4 | 0 | 4 | 3.82 |
| `ismcts50_heur` v `ismcts50_v2_a3` | random_opus1 | 8 | 2 | 0 | 6 | 6.12 |
| `ismcts50_heur` v `ismcts50_v2_a3` | same_FFVII | 8 | 3 | 0 | 5 | 2.49 |
| `ismcts50_heur` v `ismcts50_v2_a3` | same_FFX | 8 | 2 | 0 | 6 | 3.31 |
| `ismcts50_heur` v `ismcts50_v2_a3` | same_FFXIII | 8 | 2 | 0 | 6 | 2.59 |
| `ismcts50_heur` v `ismcts50_v2_a3` | starter_mix | 8 | 3 | 0 | 5 | 3.47 |
| `ismcts50_heur` v `network3_heur` | random_opus1 | 8 | 4 | 0 | 4 | 128.70 |
| `ismcts50_heur` v `network3_heur` | same_FFVII | 8 | 3 | 0 | 5 | 106.55 |
| `ismcts50_heur` v `network3_heur` | same_FFX | 8 | 4 | 0 | 4 | 126.07 |
| `ismcts50_heur` v `network3_heur` | same_FFXIII | 8 | 3 | 0 | 5 | 121.53 |
| `ismcts50_heur` v `network3_heur` | starter_mix | 8 | 2 | 0 | 6 | 115.36 |
| `ismcts50_heur` v `network3_it2_heur` | random_opus1 | 8 | 3 | 0 | 5 | 114.95 |
| `ismcts50_heur` v `network3_it2_heur` | same_FFVII | 8 | 1 | 0 | 7 | 104.17 |
| `ismcts50_heur` v `network3_it2_heur` | same_FFX | 8 | 0 | 0 | 8 | 95.59 |
| `ismcts50_heur` v `network3_it2_heur` | same_FFXIII | 8 | 2 | 0 | 6 | 89.08 |
| `ismcts50_heur` v `network3_it2_heur` | starter_mix | 8 | 0 | 0 | 8 | 98.86 |
| `ismcts50_heur` v `network_heur` | random_opus1 | 8 | 4 | 0 | 4 | 152.68 |
| `ismcts50_heur` v `network_heur` | same_FFVII | 8 | 4 | 0 | 4 | 95.76 |
| `ismcts50_heur` v `network_heur` | same_FFX | 8 | 2 | 0 | 6 | 113.19 |
| `ismcts50_heur` v `network_heur` | same_FFXIII | 8 | 5 | 0 | 3 | 114.99 |
| `ismcts50_heur` v `network_heur` | starter_mix | 8 | 5 | 0 | 3 | 108.21 |
| `random` v `ismcts50_heur` | random_opus1 | 8 | 0 | 0 | 8 | 168.69 |
| `random` v `ismcts50_heur` | same_FFVII | 8 | 0 | 0 | 8 | 99.75 |
| `random` v `ismcts50_heur` | same_FFX | 8 | 0 | 0 | 8 | 149.81 |
| `random` v `ismcts50_heur` | same_FFXIII | 8 | 0 | 0 | 8 | 138.58 |
| `random` v `ismcts50_heur` | starter_mix | 8 | 0 | 0 | 8 | 148.52 |
| `snapshot_det` v `ismcts50_heur` | random_opus1 | 8 | 2 | 0 | 6 | 136.34 |
| `snapshot_det` v `ismcts50_heur` | same_FFVII | 8 | 3 | 0 | 5 | 131.55 |
| `snapshot_det` v `ismcts50_heur` | same_FFX | 8 | 0 | 0 | 8 | 144.56 |
| `snapshot_det` v `ismcts50_heur` | same_FFXIII | 8 | 4 | 0 | 4 | 124.14 |
| `snapshot_det` v `ismcts50_heur` | starter_mix | 8 | 3 | 0 | 5 | 126.31 |
| `snapshot_heur` v `ismcts50_heur` | random_opus1 | 8 | 5 | 0 | 3 | 126.36 |
| `snapshot_heur` v `ismcts50_heur` | same_FFVII | 8 | 2 | 0 | 6 | 120.28 |
| `snapshot_heur` v `ismcts50_heur` | same_FFX | 8 | 2 | 0 | 6 | 144.80 |
| `snapshot_heur` v `ismcts50_heur` | same_FFXIII | 8 | 4 | 0 | 4 | 108.78 |
| `snapshot_heur` v `ismcts50_heur` | starter_mix | 8 | 2 | 0 | 6 | 119.06 |
| `ismcts50_v2_a1` v `ismcts50_v2_a2` | random_opus1 | 8 | 2 | 0 | 6 | 14.07 |
| `ismcts50_v2_a1` v `ismcts50_v2_a2` | same_FFVII | 8 | 3 | 0 | 5 | 3.90 |
| `ismcts50_v2_a1` v `ismcts50_v2_a2` | same_FFX | 8 | 4 | 0 | 4 | 5.07 |
| `ismcts50_v2_a1` v `ismcts50_v2_a2` | same_FFXIII | 8 | 2 | 0 | 6 | 3.94 |
| `ismcts50_v2_a1` v `ismcts50_v2_a2` | starter_mix | 8 | 4 | 0 | 4 | 3.92 |
| `ismcts50_v2_a1` v `ismcts50_v2_a3` | random_opus1 | 8 | 2 | 0 | 6 | 6.26 |
| `ismcts50_v2_a1` v `ismcts50_v2_a3` | same_FFVII | 8 | 3 | 0 | 5 | 2.61 |
| `ismcts50_v2_a1` v `ismcts50_v2_a3` | same_FFX | 8 | 2 | 0 | 6 | 3.41 |
| `ismcts50_v2_a1` v `ismcts50_v2_a3` | same_FFXIII | 8 | 2 | 0 | 6 | 2.66 |
| `ismcts50_v2_a1` v `ismcts50_v2_a3` | starter_mix | 8 | 3 | 0 | 5 | 3.60 |
| `network3_heur` v `ismcts50_v2_a1` | random_opus1 | 8 | 4 | 0 | 4 | 3.89 |
| `network3_heur` v `ismcts50_v2_a1` | same_FFVII | 8 | 5 | 0 | 3 | 1.10 |
| `network3_heur` v `ismcts50_v2_a1` | same_FFX | 8 | 4 | 0 | 4 | 1.46 |
| `network3_heur` v `ismcts50_v2_a1` | same_FFXIII | 8 | 5 | 0 | 3 | 1.20 |
| `network3_heur` v `ismcts50_v2_a1` | starter_mix | 8 | 6 | 0 | 2 | 1.39 |
| `network3_it2_heur` v `ismcts50_v2_a1` | random_opus1 | 8 | 5 | 0 | 3 | 2.99 |
| `network3_it2_heur` v `ismcts50_v2_a1` | same_FFVII | 8 | 7 | 0 | 1 | 1.14 |
| `network3_it2_heur` v `ismcts50_v2_a1` | same_FFX | 8 | 8 | 0 | 0 | 1.05 |
| `network3_it2_heur` v `ismcts50_v2_a1` | same_FFXIII | 8 | 6 | 0 | 2 | 0.90 |
| `network3_it2_heur` v `ismcts50_v2_a1` | starter_mix | 8 | 8 | 0 | 0 | 1.05 |
| `network_heur` v `ismcts50_v2_a1` | random_opus1 | 8 | 4 | 0 | 4 | 4.31 |
| `network_heur` v `ismcts50_v2_a1` | same_FFVII | 8 | 4 | 0 | 4 | 1.02 |
| `network_heur` v `ismcts50_v2_a1` | same_FFX | 8 | 6 | 0 | 2 | 1.31 |
| `network_heur` v `ismcts50_v2_a1` | same_FFXIII | 8 | 3 | 0 | 5 | 1.22 |
| `network_heur` v `ismcts50_v2_a1` | starter_mix | 8 | 3 | 0 | 5 | 1.26 |
| `random` v `ismcts50_v2_a1` | random_opus1 | 8 | 0 | 0 | 8 | 3.86 |
| `random` v `ismcts50_v2_a1` | same_FFVII | 8 | 0 | 0 | 8 | 1.19 |
| `random` v `ismcts50_v2_a1` | same_FFX | 8 | 0 | 0 | 8 | 1.75 |
| `random` v `ismcts50_v2_a1` | same_FFXIII | 8 | 0 | 0 | 8 | 1.53 |
| `random` v `ismcts50_v2_a1` | starter_mix | 8 | 1 | 0 | 7 | 1.30 |
| `snapshot_det` v `ismcts50_v2_a1` | random_opus1 | 8 | 2 | 0 | 6 | 3.20 |
| `snapshot_det` v `ismcts50_v2_a1` | same_FFVII | 8 | 2 | 0 | 6 | 1.45 |
| `snapshot_det` v `ismcts50_v2_a1` | same_FFX | 8 | 2 | 0 | 6 | 1.56 |
| `snapshot_det` v `ismcts50_v2_a1` | same_FFXIII | 8 | 2 | 0 | 6 | 1.36 |
| `snapshot_det` v `ismcts50_v2_a1` | starter_mix | 8 | 1 | 0 | 7 | 1.44 |
| `snapshot_heur` v `ismcts50_v2_a1` | random_opus1 | 8 | 5 | 0 | 3 | 3.85 |
| `snapshot_heur` v `ismcts50_v2_a1` | same_FFVII | 8 | 2 | 0 | 6 | 1.37 |
| `snapshot_heur` v `ismcts50_v2_a1` | same_FFX | 8 | 2 | 0 | 6 | 2.23 |
| `snapshot_heur` v `ismcts50_v2_a1` | same_FFXIII | 8 | 4 | 0 | 4 | 1.44 |
| `snapshot_heur` v `ismcts50_v2_a1` | starter_mix | 8 | 2 | 0 | 6 | 1.46 |
| `ismcts50_v2_a2` v `ismcts50_v2_a3` | random_opus1 | 8 | 4 | 0 | 4 | 11.41 |
| `ismcts50_v2_a2` v `ismcts50_v2_a3` | same_FFVII | 8 | 2 | 0 | 6 | 3.27 |
| `ismcts50_v2_a2` v `ismcts50_v2_a3` | same_FFX | 8 | 3 | 0 | 5 | 5.69 |
| `ismcts50_v2_a2` v `ismcts50_v2_a3` | same_FFXIII | 8 | 2 | 0 | 6 | 4.30 |
| `ismcts50_v2_a2` v `ismcts50_v2_a3` | starter_mix | 8 | 3 | 0 | 5 | 3.53 |
| `network3_heur` v `ismcts50_v2_a2` | random_opus1 | 8 | 5 | 0 | 3 | 6.37 |
| `network3_heur` v `ismcts50_v2_a2` | same_FFVII | 8 | 5 | 0 | 3 | 1.57 |
| `network3_heur` v `ismcts50_v2_a2` | same_FFX | 8 | 8 | 0 | 0 | 3.00 |
| `network3_heur` v `ismcts50_v2_a2` | same_FFXIII | 8 | 5 | 0 | 3 | 2.32 |
| `network3_heur` v `ismcts50_v2_a2` | starter_mix | 8 | 6 | 0 | 2 | 2.17 |
| `network3_it2_heur` v `ismcts50_v2_a2` | random_opus1 | 8 | 3 | 0 | 5 | 5.38 |
| `network3_it2_heur` v `ismcts50_v2_a2` | same_FFVII | 8 | 5 | 0 | 3 | 1.67 |
| `network3_it2_heur` v `ismcts50_v2_a2` | same_FFX | 8 | 6 | 0 | 2 | 2.41 |
| `network3_it2_heur` v `ismcts50_v2_a2` | same_FFXIII | 8 | 6 | 0 | 2 | 2.26 |
| `network3_it2_heur` v `ismcts50_v2_a2` | starter_mix | 8 | 5 | 0 | 3 | 1.96 |
| `network_heur` v `ismcts50_v2_a2` | random_opus1 | 8 | 2 | 0 | 6 | 4.66 |
| `network_heur` v `ismcts50_v2_a2` | same_FFVII | 8 | 0 | 0 | 8 | 1.99 |
| `network_heur` v `ismcts50_v2_a2` | same_FFX | 8 | 5 | 0 | 3 | 3.77 |
| `network_heur` v `ismcts50_v2_a2` | same_FFXIII | 8 | 3 | 0 | 5 | 1.82 |
| `network_heur` v `ismcts50_v2_a2` | starter_mix | 8 | 4 | 0 | 4 | 2.12 |
| `random` v `ismcts50_v2_a2` | random_opus1 | 8 | 0 | 0 | 8 | 5.97 |
| `random` v `ismcts50_v2_a2` | same_FFVII | 8 | 0 | 0 | 8 | 1.70 |
| `random` v `ismcts50_v2_a2` | same_FFX | 8 | 0 | 0 | 8 | 2.71 |
| `random` v `ismcts50_v2_a2` | same_FFXIII | 8 | 0 | 0 | 8 | 2.30 |
| `random` v `ismcts50_v2_a2` | starter_mix | 8 | 0 | 0 | 8 | 2.56 |
| `snapshot_det` v `ismcts50_v2_a2` | random_opus1 | 8 | 1 | 0 | 7 | 5.69 |
| `snapshot_det` v `ismcts50_v2_a2` | same_FFVII | 8 | 1 | 0 | 7 | 2.79 |
| `snapshot_det` v `ismcts50_v2_a2` | same_FFX | 8 | 2 | 0 | 6 | 2.32 |
| `snapshot_det` v `ismcts50_v2_a2` | same_FFXIII | 8 | 1 | 0 | 7 | 2.50 |
| `snapshot_det` v `ismcts50_v2_a2` | starter_mix | 8 | 1 | 0 | 7 | 2.82 |
| `snapshot_heur` v `ismcts50_v2_a2` | random_opus1 | 8 | 1 | 0 | 7 | 7.52 |
| `snapshot_heur` v `ismcts50_v2_a2` | same_FFVII | 8 | 0 | 0 | 8 | 2.34 |
| `snapshot_heur` v `ismcts50_v2_a2` | same_FFX | 8 | 1 | 0 | 7 | 4.45 |
| `snapshot_heur` v `ismcts50_v2_a2` | same_FFXIII | 8 | 1 | 0 | 7 | 2.84 |
| `snapshot_heur` v `ismcts50_v2_a2` | starter_mix | 8 | 2 | 0 | 6 | 2.01 |
| `network3_heur` v `ismcts50_v2_a3` | random_opus1 | 8 | 4 | 0 | 4 | 1.86 |
| `network3_heur` v `ismcts50_v2_a3` | same_FFVII | 8 | 5 | 0 | 3 | 0.79 |
| `network3_heur` v `ismcts50_v2_a3` | same_FFX | 8 | 5 | 0 | 3 | 1.36 |
| `network3_heur` v `ismcts50_v2_a3` | same_FFXIII | 8 | 4 | 0 | 4 | 1.05 |
| `network3_heur` v `ismcts50_v2_a3` | starter_mix | 8 | 6 | 0 | 2 | 1.22 |
| `network3_it2_heur` v `ismcts50_v2_a3` | random_opus1 | 8 | 4 | 0 | 4 | 2.16 |
| `network3_it2_heur` v `ismcts50_v2_a3` | same_FFVII | 8 | 7 | 0 | 1 | 0.99 |
| `network3_it2_heur` v `ismcts50_v2_a3` | same_FFX | 8 | 5 | 0 | 3 | 1.30 |
| `network3_it2_heur` v `ismcts50_v2_a3` | same_FFXIII | 8 | 5 | 0 | 3 | 0.86 |
| `network3_it2_heur` v `ismcts50_v2_a3` | starter_mix | 8 | 7 | 0 | 1 | 1.05 |
| `network_heur` v `ismcts50_v2_a3` | random_opus1 | 8 | 2 | 0 | 6 | 2.24 |
| `network_heur` v `ismcts50_v2_a3` | same_FFVII | 8 | 4 | 0 | 4 | 1.27 |
| `network_heur` v `ismcts50_v2_a3` | same_FFX | 8 | 8 | 0 | 0 | 1.46 |
| `network_heur` v `ismcts50_v2_a3` | same_FFXIII | 8 | 2 | 0 | 6 | 1.14 |
| `network_heur` v `ismcts50_v2_a3` | starter_mix | 8 | 4 | 0 | 4 | 1.50 |
| `random` v `ismcts50_v2_a3` | random_opus1 | 8 | 0 | 0 | 8 | 2.05 |
| `random` v `ismcts50_v2_a3` | same_FFVII | 8 | 0 | 0 | 8 | 1.26 |
| `random` v `ismcts50_v2_a3` | same_FFX | 8 | 0 | 0 | 8 | 1.46 |
| `random` v `ismcts50_v2_a3` | same_FFXIII | 8 | 0 | 0 | 8 | 1.06 |
| `random` v `ismcts50_v2_a3` | starter_mix | 8 | 0 | 0 | 8 | 1.30 |
| `snapshot_det` v `ismcts50_v2_a3` | random_opus1 | 8 | 1 | 0 | 7 | 1.77 |
| `snapshot_det` v `ismcts50_v2_a3` | same_FFVII | 8 | 1 | 0 | 7 | 1.13 |
| `snapshot_det` v `ismcts50_v2_a3` | same_FFX | 8 | 0 | 0 | 8 | 2.20 |
| `snapshot_det` v `ismcts50_v2_a3` | same_FFXIII | 8 | 1 | 0 | 7 | 1.45 |
| `snapshot_det` v `ismcts50_v2_a3` | starter_mix | 8 | 1 | 0 | 7 | 1.49 |
| `snapshot_heur` v `ismcts50_v2_a3` | random_opus1 | 8 | 0 | 0 | 8 | 2.73 |
| `snapshot_heur` v `ismcts50_v2_a3` | same_FFVII | 8 | 1 | 0 | 7 | 1.06 |
| `snapshot_heur` v `ismcts50_v2_a3` | same_FFX | 8 | 1 | 0 | 7 | 1.67 |
| `snapshot_heur` v `ismcts50_v2_a3` | same_FFXIII | 8 | 0 | 0 | 8 | 1.26 |
| `snapshot_heur` v `ismcts50_v2_a3` | starter_mix | 8 | 2 | 0 | 6 | 1.25 |
| `network3_heur` v `network3_it2_heur` | random_opus1 | 100 | 36 | 0 | 64 | 0.53 |
| `network3_heur` v `network3_it2_heur` | same_FFVII | 100 | 37 | 0 | 63 | 0.58 |
| `network3_heur` v `network3_it2_heur` | same_FFX | 100 | 45 | 0 | 55 | 0.62 |
| `network3_heur` v `network3_it2_heur` | same_FFXIII | 100 | 39 | 0 | 61 | 0.48 |
| `network3_heur` v `network3_it2_heur` | starter_mix | 100 | 40 | 0 | 60 | 0.61 |
| `network_heur` v `network3_heur` | random_opus1 | 100 | 38 | 0 | 62 | 0.50 |
| `network_heur` v `network3_heur` | same_FFVII | 100 | 37 | 0 | 63 | 0.52 |
| `network_heur` v `network3_heur` | same_FFX | 100 | 37 | 0 | 63 | 0.61 |
| `network_heur` v `network3_heur` | same_FFXIII | 100 | 37 | 0 | 63 | 0.45 |
| `network_heur` v `network3_heur` | starter_mix | 100 | 34 | 0 | 66 | 0.51 |
| `random` v `network3_heur` | random_opus1 | 100 | 0 | 0 | 100 | 0.28 |
| `random` v `network3_heur` | same_FFVII | 100 | 0 | 0 | 100 | 0.26 |
| `random` v `network3_heur` | same_FFX | 100 | 0 | 0 | 100 | 0.31 |
| `random` v `network3_heur` | same_FFXIII | 100 | 0 | 0 | 100 | 0.27 |
| `random` v `network3_heur` | starter_mix | 100 | 0 | 0 | 100 | 0.28 |
| `snapshot_det` v `network3_heur` | random_opus1 | 100 | 16 | 0 | 84 | 0.35 |
| `snapshot_det` v `network3_heur` | same_FFVII | 100 | 5 | 0 | 95 | 0.35 |
| `snapshot_det` v `network3_heur` | same_FFX | 100 | 10 | 0 | 90 | 0.34 |
| `snapshot_det` v `network3_heur` | same_FFXIII | 100 | 12 | 0 | 88 | 0.28 |
| `snapshot_det` v `network3_heur` | starter_mix | 100 | 8 | 0 | 92 | 0.31 |
| `snapshot_heur` v `network3_heur` | random_opus1 | 100 | 23 | 0 | 77 | 0.33 |
| `snapshot_heur` v `network3_heur` | same_FFVII | 100 | 11 | 0 | 89 | 0.33 |
| `snapshot_heur` v `network3_heur` | same_FFX | 100 | 12 | 0 | 88 | 0.37 |
| `snapshot_heur` v `network3_heur` | same_FFXIII | 100 | 22 | 0 | 78 | 0.29 |
| `snapshot_heur` v `network3_heur` | starter_mix | 100 | 13 | 0 | 87 | 0.33 |
| `network_heur` v `network3_it2_heur` | random_opus1 | 100 | 27 | 0 | 73 | 0.53 |
| `network_heur` v `network3_it2_heur` | same_FFVII | 100 | 22 | 0 | 78 | 0.49 |
| `network_heur` v `network3_it2_heur` | same_FFX | 100 | 21 | 0 | 79 | 0.59 |
| `network_heur` v `network3_it2_heur` | same_FFXIII | 100 | 25 | 0 | 75 | 0.47 |
| `network_heur` v `network3_it2_heur` | starter_mix | 100 | 37 | 0 | 63 | 0.51 |
| `random` v `network3_it2_heur` | random_opus1 | 100 | 1 | 0 | 99 | 0.31 |
| `random` v `network3_it2_heur` | same_FFVII | 100 | 0 | 0 | 100 | 0.28 |
| `random` v `network3_it2_heur` | same_FFX | 100 | 0 | 0 | 100 | 0.29 |
| `random` v `network3_it2_heur` | same_FFXIII | 100 | 0 | 0 | 100 | 0.26 |
| `random` v `network3_it2_heur` | starter_mix | 100 | 0 | 0 | 100 | 0.29 |
| `snapshot_det` v `network3_it2_heur` | random_opus1 | 100 | 12 | 0 | 88 | 0.32 |
| `snapshot_det` v `network3_it2_heur` | same_FFVII | 100 | 6 | 0 | 94 | 0.30 |
| `snapshot_det` v `network3_it2_heur` | same_FFX | 100 | 2 | 0 | 98 | 0.35 |
| `snapshot_det` v `network3_it2_heur` | same_FFXIII | 100 | 7 | 0 | 93 | 0.28 |
| `snapshot_det` v `network3_it2_heur` | starter_mix | 100 | 2 | 0 | 98 | 0.32 |
| `snapshot_heur` v `network3_it2_heur` | random_opus1 | 100 | 16 | 0 | 84 | 0.35 |
| `snapshot_heur` v `network3_it2_heur` | same_FFVII | 100 | 9 | 0 | 91 | 0.31 |
| `snapshot_heur` v `network3_it2_heur` | same_FFX | 100 | 7 | 0 | 93 | 0.36 |
| `snapshot_heur` v `network3_it2_heur` | same_FFXIII | 100 | 18 | 0 | 82 | 0.29 |
| `snapshot_heur` v `network3_it2_heur` | starter_mix | 100 | 12 | 0 | 88 | 0.33 |
| `random` v `network_heur` | random_opus1 | 100 | 2 | 0 | 98 | 0.27 |
| `random` v `network_heur` | same_FFVII | 100 | 0 | 0 | 100 | 0.25 |
| `random` v `network_heur` | same_FFX | 100 | 0 | 0 | 100 | 0.28 |
| `random` v `network_heur` | same_FFXIII | 100 | 0 | 0 | 100 | 0.25 |
| `random` v `network_heur` | starter_mix | 100 | 1 | 0 | 99 | 0.27 |
| `snapshot_det` v `network_heur` | random_opus1 | 100 | 22 | 0 | 78 | 0.27 |
| `snapshot_det` v `network_heur` | same_FFVII | 100 | 15 | 0 | 85 | 0.30 |
| `snapshot_det` v `network_heur` | same_FFX | 100 | 5 | 0 | 95 | 0.35 |
| `snapshot_det` v `network_heur` | same_FFXIII | 100 | 23 | 0 | 77 | 0.28 |
| `snapshot_det` v `network_heur` | starter_mix | 100 | 17 | 0 | 83 | 0.27 |
| `snapshot_heur` v `network_heur` | random_opus1 | 100 | 22 | 0 | 78 | 0.30 |
| `snapshot_heur` v `network_heur` | same_FFVII | 100 | 25 | 0 | 75 | 0.30 |
| `snapshot_heur` v `network_heur` | same_FFX | 100 | 18 | 0 | 82 | 0.35 |
| `snapshot_heur` v `network_heur` | same_FFXIII | 100 | 28 | 0 | 72 | 0.27 |
| `snapshot_heur` v `network_heur` | starter_mix | 100 | 22 | 0 | 78 | 0.30 |
| `random` v `random` | random_opus1 | 100 | 47 | 0 | 53 | 0.17 |
| `random` v `random` | same_FFVII | 100 | 47 | 0 | 53 | 0.18 |
| `random` v `random` | same_FFX | 100 | 48 | 0 | 52 | 0.20 |
| `random` v `random` | same_FFXIII | 100 | 46 | 0 | 54 | 0.18 |
| `random` v `random` | starter_mix | 100 | 48 | 0 | 52 | 0.17 |
| `random` v `snapshot_det` | random_opus1 | 100 | 10 | 0 | 90 | 0.11 |
| `random` v `snapshot_det` | same_FFVII | 100 | 9 | 0 | 91 | 0.11 |
| `random` v `snapshot_det` | same_FFX | 100 | 9 | 0 | 91 | 0.13 |
| `random` v `snapshot_det` | same_FFXIII | 100 | 4 | 0 | 96 | 0.10 |
| `random` v `snapshot_det` | starter_mix | 100 | 9 | 0 | 91 | 0.12 |
| `random` v `snapshot_heur` | random_opus1 | 100 | 6 | 0 | 94 | 0.10 |
| `random` v `snapshot_heur` | same_FFVII | 100 | 2 | 0 | 98 | 0.10 |
| `random` v `snapshot_heur` | same_FFX | 100 | 0 | 0 | 100 | 0.10 |
| `random` v `snapshot_heur` | same_FFXIII | 100 | 3 | 0 | 97 | 0.10 |
| `random` v `snapshot_heur` | starter_mix | 100 | 3 | 0 | 97 | 0.11 |
| `snapshot_det` v `snapshot_det` | random_opus1 | 100 | 43 | 0 | 57 | 0.11 |
| `snapshot_det` v `snapshot_det` | same_FFVII | 100 | 48 | 0 | 52 | 0.13 |
| `snapshot_det` v `snapshot_det` | same_FFX | 100 | 54 | 0 | 46 | 0.13 |
| `snapshot_det` v `snapshot_det` | same_FFXIII | 100 | 50 | 0 | 50 | 0.11 |
| `snapshot_det` v `snapshot_det` | starter_mix | 100 | 47 | 0 | 53 | 0.12 |
| `snapshot_det` v `snapshot_heur` | random_opus1 | 100 | 41 | 0 | 59 | 0.12 |
| `snapshot_det` v `snapshot_heur` | same_FFVII | 100 | 38 | 0 | 62 | 0.13 |
| `snapshot_det` v `snapshot_heur` | same_FFX | 100 | 35 | 0 | 65 | 0.14 |
| `snapshot_det` v `snapshot_heur` | same_FFXIII | 100 | 43 | 0 | 57 | 0.10 |
| `snapshot_det` v `snapshot_heur` | starter_mix | 100 | 38 | 0 | 62 | 0.14 |
| `snapshot_heur` v `snapshot_heur` | random_opus1 | 100 | 44 | 0 | 56 | 0.10 |
| `snapshot_heur` v `snapshot_heur` | same_FFVII | 100 | 43 | 0 | 57 | 0.13 |
| `snapshot_heur` v `snapshot_heur` | same_FFX | 100 | 51 | 0 | 49 | 0.13 |
| `snapshot_heur` v `snapshot_heur` | same_FFXIII | 100 | 50 | 0 | 50 | 0.11 |
| `snapshot_heur` v `snapshot_heur` | starter_mix | 100 | 49 | 0 | 51 | 0.12 |
