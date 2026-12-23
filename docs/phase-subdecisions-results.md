# Sub-decision heuristics A/B: results (#119, Stage A)

**Answer first: the exploratory effect reproduces on fresh seeds.** Under the
pre-registered protocol in [phase-subdecisions-protocol.md](phase-subdecisions-protocol.md)
(committed in `bd88577` before any game of this A/B), a seat with heuristic
sub-decisions beats the same policy with the harness defaults, for both
`RandomPolicy` and the committed snapshot, in all five conditions. Every
pre-registered criterion passes for both policies.

* 40,000 games (2 policies x 5 conditions x 4 arms x 1,000), 0 aborted, 0
  draws, 0 truncated. Game seeds 94,000,000+ (`RandomPolicy`) and 95,000,000+
  (snapshot).
* Pooled over the five conditions (5,000 paired games per policy and arm),
  paired difference in seat A's win rate vs control:

| Policy | targets | payments | both |
| --- | --- | --- | --- |
| `RandomPolicy` | +17.0 points [+15.6, +18.3] | +12.6 [+10.9, +14.3] | **+29.1 [+27.4, +30.7]** |
| committed snapshot | +8.0 [+7.1, +8.9] | +5.1 [+3.8, +6.5] | **+12.7 [+11.3, +14.1]** |

* The `control` arm (seat A also on the defaults) pools to 0.495 and 0.494, so
  the schedule is symmetric.
* Every `targets` / `both` / `payments` pooled effect is positive in 5/5
  conditions. The one per-condition cell whose CI includes 0 is
  snapshot / random_opus1 / payments (+1.2 points [-1.9, +4.3]).

## Against the exploratory numbers

The exploratory audit (scratch scripts, seeds 90,000,000 to 93,000,000, 1,000
games per cell, not pre-registered) and this run agree within sampling noise
(each cell has a Wilson half-width of about 3 points):

| Policy / condition | Arm | Exploratory | This A/B |
| --- | --- | --- | --- |
| `RandomPolicy` starter_mix | targets | 0.687 | 0.656 |
| `RandomPolicy` starter_mix | payments | 0.609 | 0.605 |
| `RandomPolicy` starter_mix | both | 0.783 | 0.806 |
| `RandomPolicy` random_opus1 | targets | 0.608 | 0.613 |
| snapshot starter_mix | targets | 0.582 | 0.559 |
| snapshot starter_mix | payments | 0.517 | 0.528 |
| snapshot starter_mix | both | 0.608 | 0.618 |
| snapshot random_opus1 | targets | 0.573 | 0.589 |
| snapshot random_opus1 | payments | 0.534 | 0.534 |
| snapshot random_opus1 | both | 0.574 | 0.593 |

The shipped selectors (a reviewed polarity table, not the scratch regex) are
slightly weaker on `RandomPolicy` targets in starter_mix (0.656 against 0.687)
and otherwise within noise.

## Tables

### random

Seat A win rate (Wilson 95% CI); paired difference vs control (95% CI).

| Condition | control | targets | payments | both |
| --- | --- | --- | --- | --- |
| starter_mix | 0.473 [0.442, 0.504] | 0.656 [0.626, 0.685]<br>+0.183 [+0.152, +0.214] | 0.605 [0.574, 0.635]<br>+0.132 [+0.092, +0.172] | 0.806 [0.780, 0.829]<br>+0.333 [+0.296, +0.370] |
| random_opus1 | 0.496 [0.465, 0.527] | 0.613 [0.582, 0.643]<br>+0.117 [+0.090, +0.144] | 0.573 [0.542, 0.603]<br>+0.077 [+0.039, +0.115] | 0.695 [0.666, 0.723]<br>+0.199 [+0.162, +0.236] |
| same_FFVII | 0.487 [0.456, 0.518] | 0.654 [0.624, 0.683]<br>+0.167 [+0.136, +0.198] | 0.656 [0.626, 0.685]<br>+0.169 [+0.130, +0.208] | 0.817 [0.792, 0.840]<br>+0.330 [+0.294, +0.366] |
| same_FFX | 0.523 [0.492, 0.554] | 0.666 [0.636, 0.695]<br>+0.143 [+0.115, +0.171] | 0.647 [0.617, 0.676]<br>+0.124 [+0.086, +0.162] | 0.789 [0.763, 0.813]<br>+0.266 [+0.229, +0.303] |
| same_FFXIII | 0.497 [0.466, 0.528] | 0.736 [0.708, 0.762]<br>+0.239 [+0.208, +0.270] | 0.625 [0.595, 0.654]<br>+0.128 [+0.091, +0.165] | 0.823 [0.798, 0.845]<br>+0.326 [+0.291, +0.361] |
| **pooled** | 0.495 [0.481, 0.509] | **0.665 [0.652, 0.678]**<br>+0.170 [+0.156, +0.183] | **0.621 [0.608, 0.635]**<br>+0.126 [+0.109, +0.143] | **0.786 [0.774, 0.797]**<br>+0.291 [+0.274, +0.307] |

### snapshot

Seat A win rate (Wilson 95% CI); paired difference vs control (95% CI).

| Condition | control | targets | payments | both |
| --- | --- | --- | --- | --- |
| starter_mix | 0.474 [0.443, 0.505] | 0.559 [0.528, 0.589]<br>+0.085 [+0.065, +0.105] | 0.528 [0.497, 0.559]<br>+0.054 [+0.024, +0.084] | 0.618 [0.587, 0.648]<br>+0.144 [+0.114, +0.174] |
| random_opus1 | 0.522 [0.491, 0.553] | 0.589 [0.558, 0.619]<br>+0.067 [+0.050, +0.084] | 0.534 [0.503, 0.565]<br>+0.012 [-0.019, +0.043] | 0.593 [0.562, 0.623]<br>+0.071 [+0.039, +0.103] |
| same_FFVII | 0.477 [0.446, 0.508] | 0.562 [0.531, 0.592]<br>+0.085 [+0.063, +0.107] | 0.563 [0.532, 0.593]<br>+0.086 [+0.056, +0.116] | 0.636 [0.606, 0.665]<br>+0.159 [+0.129, +0.189] |
| same_FFX | 0.511 [0.480, 0.542] | 0.570 [0.539, 0.600]<br>+0.059 [+0.042, +0.076] | 0.560 [0.529, 0.590]<br>+0.049 [+0.018, +0.080] | 0.622 [0.592, 0.652]<br>+0.111 [+0.081, +0.141] |
| same_FFXIII | 0.487 [0.456, 0.518] | 0.592 [0.561, 0.622]<br>+0.105 [+0.081, +0.129] | 0.542 [0.511, 0.573]<br>+0.055 [+0.025, +0.085] | 0.636 [0.606, 0.665]<br>+0.149 [+0.116, +0.182] |
| **pooled** | 0.494 [0.480, 0.508] | **0.574 [0.561, 0.588]**<br>+0.080 [+0.071, +0.089] | **0.545 [0.532, 0.559]**<br>+0.051 [+0.038, +0.065] | **0.621 [0.607, 0.634]**<br>+0.127 [+0.113, +0.141] |

### Verdict

| Policy | Criterion | Result |
| --- | --- | --- |
| random | both_effect_at_least_0.05_and_ci_above_0 | yes |
| random | targets_ci_above_0 | yes |
| random | both_positive_in_4_of_5_conditions | yes |
| random | control_ci_contains_half | yes |
| random | reproduced | yes |
| snapshot | both_effect_at_least_0.05_and_ci_above_0 | yes |
| snapshot | targets_ci_above_0 | yes |
| snapshot | both_positive_in_4_of_5_conditions | yes |
| snapshot | control_ci_contains_half | yes |
| snapshot | reproduced | yes |

## Provenance and reproduction

* Code: commit `bd88577` (the working tree differed only by docs and one extra
  test, not by any code the A/B runs; the run's provenance records
  `dirty: true` for that reason). `PYTHONHASHSEED=0`.
* Command: `PYTHONHASHSEED=0 python -m crystalvision.simulation.learning.phase_subdecisions --out OUT --workers 12`
  (450 s with 12 workers). `--analyze-only` re-summarizes `OUT/raw.json`.
* `raw.json` sha256 `a18298eb254a1845f0ba21c6856a03db20a1fab3001686539a6ca2651bdbe25e`;
  `summary.json` sha256 `1c0e0cb1ed70a483f1d480ca75f8439846fe77a6638075b8aa83a72fcf7fee40`.
  The protocol document's sha256 (recorded in `raw.json`) is
  `debb1c5913d36a5acb32382087848d8f46b6c6548c78f04e3ebc322273405e07`.
* Snapshot: `weights/phase1_cards_random_opus1_select.json`, `weights_avg`,
  `cards` arm.

## What this does and does not show

* It shows that the default sub-decisions (a contested target is the
  chooser's own permanent; random payments) cost a lot, for a random policy and
  for the strongest committed learner snapshot. It is evidence about the
  sub-decision defaults, not a strength claim about a learner.
* Both seats play the same policy; the heuristics are the only difference.
  The effect sizes are not comparable with older numbers, which were all
  measured under the defaults.
* Out of scope (Stage B of #119, and #120/#121): targets as a decision the
  agent owns, and re-rating the ladder under both modes.
