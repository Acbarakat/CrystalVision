# Phase 2 Option G: verified results (frozen snapshot self-play)

> **Sub-decision mode.** Every result in this document was measured with
> `SeededSelectors(mode="deterministic")` (first legal target, which is the
> chooser's own permanent whenever both sides are legal; EX Burst and "you
> may" always yes; effect discards take Hand index 0) and the env's seeded
> random payment agent. Heuristic sub-decisions (#119) are opt-in and were not
> used; see
> [simulation.md](simulation.md#sub-decision-selectors-deterministic-random-heuristic-issue-119).

**Answer first: no verified Option G benefit.** Under the
pre-registered protocol in `docs/phase2-g-protocol.md` (written before
any run, committed as `494e3fc`), training against the frozen
snapshot opponent made the delivered checkpoint-selected `cards`
policy **worse**, not better, on the common held-out snapshot
yardstick: **0.3908 vs 0.4347** for the freshly paired
`RandomPolicy`-trained baseline, pooled difference **−4.39 points**,
paired 95% CI **[−7.01, −1.76] — excludes 0 on the negative side** —
with G ahead in only **1/15** (condition, seed) pairs and **0/5**
conditions. Both statistical criteria of the pre-registered gate
fail, so the primary claim is rejected under this protocol (this is
evidence of harm in this exact setting, not merely absence of
evidence). The secondary `cards − base21` claim under G also fails
(−2.77 points, paired CI includes 0). Safety, reproducibility, and
test criteria pass, so this is a successful verification with a
negative result — not a partial deliverable. Scope: one frozen
snapshot, BD settings, `reveal=forget`, five conditions, seeds
13–15, vs this snapshot and vs `RandomPolicy` only (§6).

## 1. What was run

- Runner: `crystalvision.simulation.learning.phase2g` (new;
  `docs/phase2-g-protocol.md` §3–§4), commit
  `494e3fce005d355e1257f0fcba7d30547302a14b`,
  `PYTHONHASHSEED=0`, `SDL_VIDEODRIVER=dummy`, scratch output outside
  the repo (`/tmp/opencode/phase2g-runs/protocol500`, not committed).
- Cells: training opponent {`snapshot`, `random`} × arm
  {`cards`, `base21`} × condition {`same_FFVII`, `same_FFXIII`,
  `same_FFX`, `starter_mix`, `random_opus1`} × seed {13, 14, 15}
  = **60 jobs**; 500 training games, checkpoint eval every 50 (100
  games vs the training opponent), held-out final evals of 500 games
  vs snapshot (primary) and vs random (secondary) for both the last
  policy and the checkpoint-selected policy (≈3,600 games/job,
  216,000 total).
- Snapshot opponent: fresh frozen greedy agent per game from the
  committed checkpoint-selected Phase 1 cards policy
  `weights/phase1_cards_random_opus1_select.json` (`weights_avg`,
  SHA-256 recorded in every job's `eval_spec`; recorded held-out
  0.928 vs `RandomPolicy`). It never trains and its source file is
  only read. Learner init: BD checkpoint-selected
  `weights/phase0_linear_q_select.json` `weights_avg` (same as A1).
  BD settings (`alpha=0.01`, `avg_beta=0.0001`, `gamma=0.995`,
  `epsilon=0.1`, `alpha_decay=None`, `weight_average=True`),
  `checkpoint_select` on, `checkpoint_ema` absent, `reveal=forget`.
- Delivered policies below are checkpoint-selected `w_avg`
  (`weights_avg`), selected on checkpoint games vs the *training*
  opponent and scored held-out vs the snapshot (primary yardstick).

## 2. Primary result: G vs freshly paired baseline

Checkpoint-selected `cards`, held-out vs the frozen snapshot
(500 games/job):

| Training | Pooled | Win rate | 95% CI | CI low >50% |
| --- | --- | --- | --- | --- |
| G (snapshot) | 2931/7500 | 0.3908 | [0.3798, 0.4019] | no |
| Baseline (random) | 3260/7500 | 0.4347 | [0.4235, 0.4459] | no |

**Headline comparison.** Pooled `G − baseline` = **−4.39 points**,
paired 95% CI **[−7.01, −1.76] points** (15 pairs, paired t) and
unpaired Newcombe 95% CI [−5.96, −2.81] — both exclude 0, in the
negative direction. G is ahead in **1/15** pairs and **0/5**
conditions have G ahead in ≥2/3 seeds. Gate criteria 1 (positive
paired CI) and 2 (seed rule) both fail; criteria 3–5 (§5) pass.
**Verdict: no verified Option G benefit; under this protocol,
snapshot training significantly underperformed random training.**

Per condition (selected, vs snapshot, pooled seeds 13–15; diff is
G cards − baseline cards):

| Condition | G cards | Baseline cards | Diff (pts) | Seeds G ahead |
| --- | --- | --- | --- | --- |
| same_FFVII | 674/1500 = 0.449 | 681/1500 = 0.454 | −0.46 | 0/3 |
| same_FFXIII | 596/1500 = 0.397 | 721/1500 = 0.481 | −8.33 | 0/3 |
| same_FFX | 509/1500 = 0.339 | 567/1500 = 0.378 | −3.87 | 0/3 |
| starter_mix | 565/1500 = 0.377 | 609/1500 = 0.406 | −2.93 | 0/3 |
| random_opus1 | 587/1500 = 0.391 | 682/1500 = 0.455 | −6.33 | 1/3 |

Robustness (descriptive, same yardstick): last policies are worse
still (G cards 2566/7500 = 0.3421 vs baseline cards
3388/7500 = 0.4517), and on the secondary vs-random yardstick G
cards also trail (6680/7500 = 0.8907, CI [0.8834, 0.8975], vs
baseline 6862/7500 = 0.9149, CI [0.9084, 0.9210]; paired diff
−2.43 points, CI [−3.86, −0.99]). (`pass_gate` = CI low > 0.5;
it is false vs the snapshot for every cell because the snapshot is
a strong opponent — the untouched init pools 0.430 against it
(checkpoint 0, §5) — and true vs random; the gate never depended
on it.)

## 3. Secondary: card identity under self-play

G-trained, selected, vs snapshot: `cards − base21` = **−2.77
points** (cards 2931/7500 = 0.3908, CI [0.3798, 0.4019]; base21
3139/7500 = 0.4185, CI [0.4074, 0.4297]), paired 95% CI
**[−6.87, +1.33] — includes 0**; cards ahead in 7/15 pairs, 2/5
conditions at ≥2/3 seeds. No secondary benefit is claimed. (The
unpaired Newcombe CI, [−4.34, −1.20], excludes 0 negatively; the
pre-registered paired criterion governs, and either way the point
estimate is negative, so no card-identity benefit under G is
supported.) The descriptive random-trained `cards − base21` on
the same yardstick is +0.73 points, paired CI [−1.51, +2.97] —
includes 0, consistent with A1's vs-random null.

Descriptive heterogeneity, not a claim: the one positive cell is
`same_FFXIII` base21 trained vs snapshot (794/1500 = 0.529 vs
snapshot; seeds 0.636/0.554/0.398 selected), while `same_FFXIII`
cards trained vs snapshot is the worst cell (0.397). No
condition-level benefit was pre-registered, this pattern does not
cohere as a card effect, and the primary gate fails regardless.

**Per match.** `starter_mix` (selected vs snapshot, pooled seeds;
G cards behind baseline cards in 8 of 9 ordered deck matches,
games 150–180 each): FFVII mirror 0.406 v 0.417, FFVII v FFX
0.594 v 0.633, FFVII v FFXIII 0.412 v 0.442, FFX v FFVII 0.244 v
0.250, FFX mirror 0.400 v 0.411, FFX v FFXIII 0.427 v 0.493,
FFXIII v FFVII 0.261 v 0.255, FFXIII v FFX 0.227 v 0.280, FFXIII
mirror 0.400 v 0.467. Mirror conditions are single matches (the
per-condition table in §2). `random_opus1` produced 381 distinct
element-pair matches over 1,500 games (3–6 games each), so its
per-match rates are too sparse to interpret and none is claimed.
This is per-matchup *evaluation* only; no per-match fine-tuning
exists or was tested.

**Per card.** Descriptive only (final-eval PlayCard counts over
both last-policy final evals, G cells pooled; cards arm plays
117,962 vs base21 119,618 — the arms differ in *which* cards they
play, not how many): cards plays much more `1-038R` (+1043:
2143 v 1100) and `1-123R` (+888: 1759 v 871), and less `1-214S`
(−312), `1-194S` (−300), `1-201S` (−291). DiscardOne counts in
final evals are tiny (148 v 191 total). Mean selected
`hand_<code>` weights over the 15 G-cards jobs are of order
±0.002 (largest `hand_1-192S` +0.0026, smallest `hand_1-197S`
−0.0023): under BD (`avg_beta=0.0001`) the 219 card weights barely
moved from 0 in 500 games, consistent with no measurable
card-identity effect. Counts/weights are frequencies, not causal
per-card win attribution.

Seat split (selected vs snapshot, pooled): G cards first 0.4323 /
second 0.3493; baseline cards first 0.4739 / second 0.3955.

## 4. Convergence

Snapshot-trained checkpoint curves (vs the snapshot) are unstable:
mean checkpoint win rate after game 300 is 0.377 (min over jobs'
post-100 checkpoints 0.25; 43 checkpoint evals ≤0.30 after game
100 across the 30 snapshot jobs), and 14/30 snapshot jobs select
the game-50 checkpoint — training against the snapshot usually
made the checkpoint-eval policy worse, and selection salvages the
early checkpoint (selected − last vs snapshot: +4.87 points pooled
for G cards; +1.94 points mean over all 60 jobs). Random-trained
curves (vs random) show no such dips (0 checkpoint evals ≤0.30
after game 100; min post-100 checkpoint 0.71; mean after 300
0.899). Training win rates: 0.330 vs the snapshot, 0.888 vs
random (15,000 games each). Training for 500 games at BD rates
against a strong frozen opponent destabilises the init policy
faster than it relearns; checkpoint selection remains insurance,
not a gain source, exactly as in A1.

## 5. Safety, reproducibility, tests, artifacts

Counted from the 60 saved job JSONs (216,000 games):

- Crashes **0**, action-space overflows **0**, `remedy_aborted`
  games **0**, non-finite values **0** (recursive scan).
- Draws **0** and truncated **0** in all selected-vs-snapshot
  (30,000 games), selected-vs-random (30,000), and last-policy
  final evals; `train_draws` **0** (30,000 training games).
  Selected-vs-snapshot average game length: G cards 80.60 steps /
  17.10 turns (max 258 steps), baseline cards 75.38 / 16.26
  (max 258). For scale, the untouched init (checkpoint 0) pools
645/1500 = 0.430 vs the snapshot. No global no-draws claim is made beyond this run;
  the PR #87 `random_opus1` exception (draws=1, truncated=1,
  max_steps=5000) remains the disclosed counterexample in this
  line of work.
- `reveal_log` across all jobs: **0** known opponent-Hand cards
  (as required under `reveal=forget`).
- Reproducibility: all **60/60** selected checkpoints replay their
  selection score exactly from the saved selection RNG states
  (this runner records them, fixing the Phase 1 gap noted in A1
  §4), verified by re-running every checkpoint eval.
- Tests on this tree: full suite **1057 passed, 53 skipped,
  2 xfailed** (1044 baseline + 13 new Option G tests covering
  snapshot immutability/source, `w_avg` sourcing, no-mutation,
  `checkpoint_select`, same-seed reproduction, paired schedules,
  replay, reveal no-leak, match/card outputs, safety fields, and
  the unregistered-setting guards); `ruff check .` clean;
  `ruff format --check .` at the pre-existing baseline (14 files
  to reformat unchanged; 124 formatted = 122 baseline + 2 new
  files; no repo-wide reformat); `git diff --check` clean.
- Artifacts (scratch, outside the repo, not committed): 60 per-job
  JSONs, 60 last + 60 selected weights files (each loads via the
  arm's `load`, carries `weights`/`weights_avg`, `scored_with:
  weights_avg`, and provenance: condition, arm, seed, training
  opponent, snapshot SHA-256/provenance, init, commit
  `494e3fc…`, `final_eval`, `final_eval_vs_snapshot`,
  `final_eval_vs_random`), `raw.json`, `run_meta.json`, plus the
  analysis summary. No checkpoint from this run is committed, and
  no pre-existing repo output/checkpoint was touched.

## 6. Scope, recommendation, and what remains unverified

Verified here, and only here: frozen-snapshot self-play as
implemented (one fixed cards snapshot, fresh frozen agent per
game), BD learner, 500 games, `checkpoint_select`, `reveal=forget`,
init `phase0_linear_q_select` `weights_avg`, against
`RandomPolicy` (baseline training) and the snapshot (primary
evaluation). The verified result is negative on both pre-registered
claims.

Not verified / not claimed: live co-training self-play or periodic
re-snapshotting; a different snapshot (e.g. arm-matched base21);
other hyper-parameters or longer training (the snapshot curves
suggest instability, but a different regime is a new protocol);
match-specific fine-tuning; nearest-match learning; deck
conditioning / general learning; blends; reveal curricula
(`persist`/`all` remain unused — `forget` only); knowledge-graph
edges; ISMCTS/PPO or any new ML model; any opponent other than
`RandomPolicy` and this snapshot.

**Recommendation: do not expand frozen-snapshot training in this
form.** Retain the verified baseline (Phase 0 BD + `checkpoint_select`
PR #87; Phase 1 PR #86; A1's no-benefit result PR #89). If the owner
wants to revisit stronger-opponent learning, the next choice needs
its own pre-registered protocol (e.g. live self-play with a snapshot
cadence tied to selection, or a curriculum that first stabilises
vs-snapshot checkpoint curves) — none of that is authorised or
evidenced here. This PR (code + protocol + tests + this results
doc) is **ready for the owner's review and merge decision**; merging
keeps the negative verification on record, and the owner may instead
request-close it — no merge is performed by this change.
