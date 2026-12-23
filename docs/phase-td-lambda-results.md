# Separate new learner TD(λ): verified results

> **Sub-decision mode.** Every result in this document was measured with
> `SeededSelectors(mode="deterministic")` (first legal target, which is the
> chooser's own permanent whenever both sides are legal; EX Burst and "you
> may" always yes; effect discards take Hand index 0) and the env's seeded
> random payment agent. Heuristic sub-decisions (#119) are opt-in and were not
> used; see
> [simulation.md](simulation.md#sub-decision-selectors-deterministic-random-heuristic-issue-119).

**Answer first: no verified primary TD(λ) benefit.** Under the
pre-registered protocol in `docs/phase-td-lambda-protocol.md` (code,
tests, and protocol committed as `38cef4c` before any protocol run),
offline λ-return targets (λ = 0.8) did **not** improve on the freshly
paired Monte Carlo learner in the primary cell: checkpoint-selected
`cards` policies trained against the fixed committed snapshot and
scored held-out vs that snapshot were **0.4009 (TDλ) vs 0.3969 (MC)**,
pooled `G_td_lambda − G_mc` = **+0.40 points**, paired 95% CI
**[−2.06, +2.86] — includes 0**. The primary gate therefore fails on
its first criterion (the ≥2/3-seeds-in-≥3/5-conditions rule passes:
10/15 pairs ahead, 5/5 conditions), and the primary claim is rejected
under this protocol. Two pre-registered *secondary* comparisons pass
their own gate criteria in their subcells only — snapshot-trained
`base21` (+4.12 points, paired CI [+2.33, +5.91]) and random-trained
`cards` scored vs the snapshot (+2.23 points, paired CI [+1.01,
+3.44]) — and per the protocol neither upgrades the failed primary
claim. Safety (selected policies), reproducibility, and test criteria
pass, so this is a successful verification with a negative primary
result — not a partial deliverable. Scope: offline λ-return TD(λ) as
implemented, λ = 0.8 fixed, BD settings, `checkpoint_select`,
`reveal=forget`, five conditions, seeds 19–21, training opponents
{fixed committed snapshot, `RandomPolicy`, G2 mixed schedule} and
evaluation vs this snapshot and vs `RandomPolicy` only (§6).

## 1. What was run

- Runner: `crystalvision.simulation.learning.phase_td` (new;
  `docs/phase-td-lambda-protocol.md` §3–§4), run commit
  `38cef4c5360fe35dbd7b8d15e0b2c1d84b4215e3` (clean tree),
  `PYTHONHASHSEED=0`, `SDL_VIDEODRIVER=dummy`, scratch output outside
  the repo (`/tmp/opencode/td-lambda-runs/protocol500`, not
  committed).
- Learner change (the only one): `LinearQAgent` gains an opt-in
  `td_lambda` (default `None` = the verified Monte Carlo learner,
  bit-identical; λ = 1 reproduces Monte Carlo exactly, λ = 0 is
  one-step TD — both tested). `td_lambda = 0.8` replaces each
  episode's Monte Carlo targets with offline λ-return targets
  computed once at game end from the pre-update weights, then applies
  the same normalised LMS steps and `w_avg` EMA in the same order.
  `phase1.make_learner`/`snapshot` pass `td_lambda` through only when
  set, so Phase 1/G/G2 callers are unchanged.
- Cells: algorithm {`mc`, `td_lambda`} × training opponent
  {`snapshot`, `random`, `mixed`} × arm {`cards`, `base21`} ×
  condition {`same_FFVII`, `same_FFXIII`, `same_FFX`, `starter_mix`,
  `random_opus1`} × seed {19, 20, 21} = **180 jobs**; 500 training
  games, checkpoint eval every 50 (100 games vs the cell's selection
  opponent), held-out final evals of 500 games vs committed snapshot
  (primary yardstick) and vs random (secondary) for both the last
  policy and the checkpoint-selected policy (≈3,600 games/job,
  ≈648,000 total). The `snapshot` cells are the primary matchup
  `fixed_committed_snapshot`: every block vs the committed snapshot
  (`weights/phase1_cards_random_opus1_select.json`, `weights_avg`,
  SHA-256 `05521585…`, recorded `final_eval` 0.928 vs random; strength
  over random already verified by PR #91's diagnostic on this file).
  `mixed` cells reproduce the G2 alternating-block schedule (with
  periodic best-checkpoint updates in `cards` only) fresh on seeds
  19–21 as secondary context. Learner init: BD checkpoint-selected
  `weights/phase0_linear_q_select.json` `weights_avg` (same as
  A1/G/G2). BD settings (`alpha=0.01`, `avg_beta=0.0001`,
  `gamma=0.995`, `epsilon=0.1`, `weight_average`), `checkpoint_select`
  on, `checkpoint_ema`/`alpha_decay` absent, `reveal=forget`.
- Delivered policies below are checkpoint-selected `w_avg`
  (`weights_avg`), selected on checkpoint games vs the cell's
  selection opponent and scored held-out vs the committed snapshot
  (primary yardstick) and vs `RandomPolicy` (secondary). Paired
  schedules (game seeds, decks, seats, first player) are identical
  across algorithm cells; cells differ only in the learner target
  and/or training opponent object, each seeded identically per game.

## 2. Primary result: G_td_lambda − G_mc (snapshot-trained cards)

Checkpoint-selected `cards`, trained vs the fixed committed snapshot,
held-out vs that snapshot (500 games/job):

| Algorithm | Pooled | Win rate | 95% CI | CI low >50% |
| --- | --- | --- | --- | --- |
| G_td_lambda (λ=0.8) | 3007/7500 | 0.4009 | [0.3899, 0.4121] | no |
| G_mc (Monte Carlo) | 2977/7500 | 0.3969 | [0.3859, 0.4081] | no |

**Headline comparison.** Pooled `G_td_lambda − G_mc` =
**+0.40 points**, paired 95% CI **[−2.06, +2.86] points** (15 pairs,
paired t) — includes 0; the unpaired Newcombe 95% CI [−1.17, +1.97]
also includes 0. TD(λ) is ahead in **10/15** pairs and **5/5**
conditions have TD(λ) ahead in ≥2/3 seeds. Gate criterion 1 (paired
CI95 excludes 0 positively) fails; criterion 2 (seed rule) passes;
criteria 3–5 (§5) pass for the selected policies. **Verdict: no
verified primary TD(λ) benefit.**

Per condition (selected, vs snapshot, pooled seeds 19–21; diff is
TD(λ) cards − MC cards):

| Condition | TD(λ) cards | MC cards | Diff (pts) | Seeds TD ahead |
| --- | --- | --- | --- | --- |
| same_FFVII | 670/1500 = 0.447 | 650/1500 = 0.433 | +1.33 | 2/3 |
| same_FFXIII | 619/1500 = 0.413 | 590/1500 = 0.393 | +1.93 | 2/3 |
| same_FFX | 543/1500 = 0.362 | 530/1500 = 0.353 | +0.87 | 2/3 |
| starter_mix | 582/1500 = 0.388 | 587/1500 = 0.391 | −0.33 | 2/3 |
| random_opus1 | 593/1500 = 0.395 | 620/1500 = 0.413 | −1.80 | 2/3 |

(`pass_gate` = pooled CI low > 0.5 is false vs the snapshot for every
cell because the snapshot is a strong opponent — PR #91 diagnostic
— and the gate never depended on it. Last policies vs snapshot:
TD(λ) `cards` 2837/7500 = 0.3783, MC `cards` 2719/7500 = 0.3625;
selected − last (cards, pooled wins): TD(λ) +170, MC +258.)

Seat split (selected vs snapshot, primary cell pooled): TD(λ) first
1667/3750 = 0.4445 / second 1340/3750 = 0.3573; MC first 1659/3750 =
0.4424 / second 1318/3750 = 0.3515. Average selected-vs-snapshot game
length (primary cell): TD(λ) 80.28 steps, MC 80.89 steps.

## 3. Secondary comparisons (pre-registered; scoped)

All checkpoint-selected, TD(λ) − MC within (training opponent, arm),
vs committed snapshot unless stated; paired CI95 (15 pairs) governs
every benefit claim, and no secondary result upgrades the failed
primary gate:

| Comparison (vs snapshot) | Pooled diff (pts) | Paired CI95 (pts) | Pairs ahead | Conditions ≥2/3 |
| --- | --- | --- | --- | --- |
| Snapshot-trained `base21` | +4.12 | [+2.33, +5.91] | 13/15 | 5/5 |
| Random-trained `cards` | +2.23 | [+1.01, +3.44] | 14/15 | 5/5 |
| Mixed-trained `cards` | +1.15 | [−0.83, +3.12] | 11/15 | 5/5 |
| Mixed-trained `base21` | +1.20 | [−1.83, +4.23] | 11/15 | 3/5 |
| Random-trained `base21` | +0.81 | [−0.79, +2.42] | 9/15 | 4/5 |
| Primary cell vs random (transfer) | +0.63 | [−0.71, +1.97] | 8/15 | 3/5 |

- **Snapshot-trained `base21` (+4.12, CI excludes 0 positively; 5/5
  conditions):** passes the pre-registered secondary criteria
  (TD(λ) 3218/7500 = 0.4291 vs MC 2909/7500 = 0.3879). This is a
  verified secondary benefit in that subcell only — `base21`,
  snapshot training, vs this snapshot, λ = 0.8, seeds 19–21. It does
  not verify the primary (`cards`) claim.
- **Random-trained `cards` (+2.23, CI excludes 0 positively; 5/5
  conditions):** passes the pre-registered secondary criteria
  (TD(λ) 3418/7500 = 0.4557 vs MC 3251/7500 = 0.4335, held-out vs the
  snapshot). Verified in that subcell only (random training, cards,
  vs this snapshot). It does not verify learning *against* the
  snapshot, which is the primary claim.
- **Mixed cells and random-trained `base21`:** paired CIs include 0 —
  no secondary benefit claimed.
- **Transfer (primary cell vs `RandomPolicy`):** +0.63 points, paired
  CI includes 0 (TD(λ) 6741/7500 = 0.8988 vs MC 6694/7500 = 0.8925) —
  no transfer benefit claimed.
- `cards − base21` within an algorithm was not a pre-registered
  comparison in this protocol and no claim is made from it.

**Per match.** `starter_mix` (primary cell, selected vs snapshot,
pooled seeds 19–21; TD(λ) ahead in 5 of 9 ordered deck matches):
FFVII mirror 0.417 v 0.400 (+1.67), FFVII v FFX 0.628 v 0.561
(+6.67), FFVII v FFXIII 0.412 v 0.455 (−4.24), FFX v FFVII 0.222 v
0.300 (−7.78), FFX mirror 0.422 v 0.411 (+1.11), FFX v FFXIII 0.447 v
0.420 (+2.67), FFXIII v FFVII 0.255 v 0.267 (−1.21), FFXIII v FFX
0.240 v 0.280 (−4.00), FFXIII mirror 0.433 v 0.413 (+2.00). Mirror
conditions are single matches (the per-condition table in §2).
`random_opus1` produced 390 distinct element-pair matches for the
primary TD(λ) cell over 1,500 games, so its per-match rates are too
sparse to interpret and none is claimed. This is per-matchup
*evaluation* only; no per-match fine-tuning exists or was tested.

**Per card.** Descriptive only (final-eval PlayCard counts over both
last-policy final evals, snapshot-trained `cards` cells pooled;
TD(λ) plays 113,906 vs MC 117,145; DiscardOne counts in final evals
are tiny, 50 v 299): TD(λ) plays more `1-078C`
(+312: 2064 v 1752), `1-208S` (+261) and `1-203S` (+250), and less
`1-206S` (−482: 767 v 1249), `1-200S` (−298) and `1-120C` (−288).
Mean selected `hand_<code>` weights over the 15 snapshot-trained
TD(λ) `cards` jobs are of order ±0.002 (largest `hand_1-195S`
+0.0017, smallest `hand_1-038R` −0.0020; the base feature `hand_diff`
is not a card code): under BD (`avg_beta=0.0001`) the 219 card
weights barely moved from 0 in 500 games, again consistent with no
measurable card-identity effect in the primary cell. Counts/weights
are frequencies, not causal per-card win attribution.

## 4. Convergence

Checkpoint curves (selection opponent differs by training-opponent
group — within-group readings only; 30 jobs per algorithm×opponent
group, both arms): mean checkpoint win rate after game 300 is 0.414
for snapshot-trained TD(λ) jobs (min over post-100 checkpoints
0.280; 8/270 post-100 evals ≤0.30) vs 0.365 for snapshot-trained MC
jobs (min 0.210; 40/270 dips) — TD(λ) snapshot training is
descriptively more stable than MC snapshot training on its own
selection yardstick, but its selected policy does not reach paired
significance on the held-out yardstick (§2). Mixed jobs: TD(λ) mean
0.444 (0 dips) vs MC 0.414 (3 dips). Random jobs (vs-random selection
yardstick): TD(λ) 0.916 (0 dips) vs MC 0.907 (0 dips). Selected −
last vs snapshot (pooled wins, both arms): TD(λ) snapshot +509, MC
snapshot +609; TD(λ) mixed +46, MC mixed +451; TD(λ) random −122, MC
random −14 — selection remains insurance against destabilisation in
snapshot-side training for both learners. Training win rates
(`cards`, pooled): TD(λ) 0.3433 vs snapshot / 0.8937 vs random /
0.6591 mixed; MC 0.3279 / 0.8924 / 0.6500.

## 5. Safety, reproducibility, tests, artifacts

Counted from the 180 saved job JSONs (≈648,000 games):

- Crashes **0**, action-space overflows **0**, `remedy_aborted`
  games **0**, non-finite values **0** (recursive scan).
- Draws **0** and truncated **0** in all selected-policy final evals
  (180,000 games, both yardsticks), all checkpoint evals (198,000
  games), and `train_draws` **0** (90,000 training games). The last
  (unselected) policies produced **1** draw/truncated game:
  `random_opus1` `base21` snapshot-trained MC seed 19 vs random
  (`max_steps=5000`) — the same disclosed exception shape as
  PR #87/#91; no global no-draws claim is made beyond the selected
  policies above.
- `reveal_log` across all jobs: **0** known opponent-Hand cards
  (as required under `reveal=forget`).
- Reproducibility: all **180/180** selected checkpoints replay their
  selection score exactly from the saved selection RNG states
  (verified by re-running every checkpoint eval); all 180 selected
  weights files load via the arm's `load`, restore the recorded
  `td_lambda`/`algorithm`, and carry `weights_avg` identical to the
  selected checkpoint's `eval_weights`.
- Tests on this tree: full suite **1080 passed, 53 skipped,
  2 xfailed** (1068 baseline on `31d57a0` + 12 new TD(λ) tests
  covering λ-return targets and limits, MC-equivalence at λ=1,
  sequential-update wiring, save/load and old-file compatibility,
  invalid-λ rejection, `make_learner` passthrough, CLI protocol
  defaults, unregistered-setting guards, tiny TD/MC paired jobs
  including `checkpoint_select`/`w_avg` source, selected-file
  `td_lambda`, replay, same-seed reproduction, reveal no-leak,
  match/card/safety outputs, and the paired-analysis helper);
  `ruff check .` clean; `ruff format --check .` at the pre-existing
  baseline (14 files to reformat unchanged; 128 formatted = 126
  baseline + 2 new files; no repo-wide reformat); `git diff --check`
  clean.
- Artifacts (scratch, outside the repo, not committed): 180
  per-job JSONs, 180 last + 180 selected weights files (each loads
  via the arm's `load`, carries `weights`/`weights_avg`,
  `scored_with: weights_avg`, `algorithm`, `td_lambda`, and
  provenance: track, matchup, condition, arm, seed, training
  opponent, `opponent_schedule`, snapshot provenance/SHA-256, init,
  commit `38cef4c…`, `final_eval`, `final_eval_vs_snapshot`,
  `final_eval_vs_random`), `raw.json`, `run_meta.json`, plus the
  analysis and replay summaries. No checkpoint from this run is
  committed, and no pre-existing repo output/checkpoint was touched.

## 6. Scope, recommendation, and what remains unverified

Verified here, and only here: offline λ-return TD(λ) (λ = 0.8, as
implemented in `LinearQAgent._lambda_return_targets`) vs the verified
Monte Carlo learner, BD settings, 500 games, `checkpoint_select`,
`reveal=forget`, init `phase0_linear_q_select` `weights_avg`, seeds
19–21, against `RandomPolicy`, the G2 mixed schedule, and the fixed
committed snapshot (primary training matchup and held-out
yardstick). The verified results are: **no primary benefit**
(snapshot-trained `cards` vs snapshot), and two scoped secondary
benefits (snapshot-trained `base21`, and random-trained `cards`
scored vs the snapshot), each under its §3 criteria. Not verified /
not claimed: λ = 1 or λ = 0 endpoints as products, online
eligibility-trace TD(λ)/SARSA(λ)/Q(λ) variants, any other λ value or
λ tuning, advantage baselines, masked PPO, ISMCTS, live co-training
self-play, match-specific fine-tuning, nearest-match learning, deck
conditioning / general learning, blends, reveal curricula
(`persist`/`all` remain unused — `forget` only), knowledge-graph
edges, or any opponent other than `RandomPolicy`, the G2 mixed
schedule, and this snapshot.

**Recommendation: do not claim a TD(λ) improvement for the primary
question, and do not expand this track by tuning λ or pivoting to
another learner under this protocol.** Retain the verified baseline
(Phase 0 BD + `checkpoint_select` PR #87; Phase 1 PR #86; A1's
no-benefit result PR #89; G's verified negative PR #90; G2's verified
negative PR #91). The two secondary passes are recorded exactly as
scoped above; whether they justify a follow-up is a new owner choice
needing its own pre-registered protocol — none of that is authorised
or evidenced here. This PR (code + protocol + tests + this results
doc) is **ready for the owner's review and merge decision**; merging
keeps the negative primary verification (and the scoped secondary
verifications) on record, and the owner may instead request-close
it — no merge is performed by this change.
