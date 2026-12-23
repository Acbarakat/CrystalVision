# Sub-decision heuristics A/B: pre-registered protocol (#119, Stage A)

Written and committed **before** any game of this A/B was run on the fresh
seeds below. The runner is `crystalvision.simulation.learning.phase_subdecisions`.
Its constants (conditions, arms, seed spaces, games per cell) are this
document; `tests/test_simulation_heuristic_selectors.py` pins them.

## Question

The exploratory audit in #119 (scratch scripts, seeds 90,000,000 to
93,000,000, not pre-registered) found that a seat which aims harmful effects
at the opponent and pays cheaply beats the same policy with the harness
defaults by 7 to 19 points. Does the shipped implementation
(`SeededSelectors(mode="heuristic")` + `HeuristicPaymentAgent`) reproduce that
on fresh seeds?

## Design

* **Policies (both seats play the same policy):** `RandomPolicy`, and the
  committed snapshot `weights/phase1_cards_random_opus1_select.json`
  (`weights_avg`, `cards` arm, frozen, greedy).
* **Conditions (5):** `starter_mix` (all nine ordered starter-deck pairings,
  cycling), `same_FFVII`, `same_FFX`, `same_FFXIII` (mirror matches), and
  `random_opus1` (two random Opus I decks per game).
* **Arms (seat A only; seat B always keeps the harness defaults):**
  * `control`: seat A also uses the defaults (a symmetry check: it must not
    win more than about half).
  * `targets`: `heuristic-targets` (heuristic selectors, random payments).
  * `payments`: `heuristic-payments` (default selectors, heuristic payments).
  * `both`: `heuristic` (heuristic selectors and payments).
* **Paired schedule:** game `g` of a cell uses the same game seed, decks,
  first player and policy seeds in every arm; only seat A's sub-decision mode
  differs. Seat A is seat `g % 2` and seat 0 takes the first turn for
  `(g // 2) % 2 == 0`, so both seat orders and both turn orders occur equally
  (250 games each per 1,000).
* **Games:** 1,000 per (policy, condition, arm): 40,000 games in total.
* **Fresh seeds:** game seed = `94,000,000 + 100,000 * condition_index + g`
  for `RandomPolicy` and `95,000,000 + ...` for the snapshot (condition order
  as listed above). Exploratory runs used 90,000,000 to 93,000,000; every
  recorded protocol space is below 90,000,000 or far above 95,000,000.
* `PYTHONHASHSEED=0`, the base-action env (`harness.play_game`), `reveal=forget`.
  A game that overflows the action space or crashes is excluded from every
  arm of its pair and counted.

## Outcomes and decision rule

The outcome is seat A's win (a draw or a step-cap truncation counts as not won).
The effect is the paired difference in seat A's win rate between an arm and
`control` over the same games, with a normal-approximation 95% CI on the
per-game paired differences. Per-cell exact McNemar p-values are reported
for information only.

The A/B **reproduces the exploratory effect** if, for **both** policies:

1. `both`, pooled over the five conditions: paired difference **at least
   +0.05** and the CI lower bound above 0;
2. `targets`, pooled: paired difference above 0 with the CI lower bound above 0;
3. `both` has a positive paired difference in at least 4 of the 5 conditions.

The `control` arm must pool to a seat A win rate whose Wilson 95% CI contains
0.5 (if not, the schedule or harness is asymmetric and no effect is claimed).

Everything else (per-condition effects, `payments` arm, comparison with the
exploratory numbers) is reported as exploratory and carries no claim. The
exploratory reference numbers (seat A win rate, 1,000 games each) are:
`RandomPolicy` starter_mix targets 0.687, payments 0.609, both 0.783;
random_opus1 targets 0.608. Snapshot starter_mix targets 0.582, payments
0.517, both 0.608; random_opus1 targets 0.573, payments 0.534, both 0.574.

A fail on any criterion is reported as such; the heuristics are not tuned
afterwards on these seeds.
