# Phase 2 Option G2: verified results (mixed-opponent self-play)

> **Sub-decision mode.** Every result in this document was measured with
> `SeededSelectors(mode="deterministic")` (first legal target, which is the
> chooser's own permanent whenever both sides are legal; EX Burst and "you
> may" always yes; effect discards take Hand index 0) and the env's seeded
> random payment agent. Heuristic sub-decisions (#119) are opt-in and were not
> used; see
> [simulation.md](simulation.md#sub-decision-selectors-deterministic-random-heuristic-issue-119).

**Answer first: no verified Option G2 benefit.** Under the
pre-registered protocol in `docs/phase2-g2-protocol.md` (written and
committed as `f0330c3` before any run), alternating `RandomPolicy`
blocks with snapshot blocks (with periodic best-checkpoint snapshot
updates in the `cards` arm) did **not** improve on the freshly paired
`RandomPolicy`-trained baseline: checkpoint-selected `cards` policies
scored **0.4116 vs 0.4290** held-out vs the committed snapshot,
pooled `G_mixed − baseline` = **−1.72 points**, paired 95% CI
**[−4.95, +1.51] — includes 0, point estimate negative** — with
G_mixed ahead in only **4/15** (condition, seed) pairs and **1/5**
conditions. Both statistical criteria of the pre-registered gate
fail, so the primary claim is rejected under this protocol. Mixing
was descriptively less harmful than pure frozen training
(`G_mixed − G_frozen` +2.21 points, but its paired CI
[−0.26, +4.69] includes 0, so no secondary benefit is claimed
either), and pure frozen training again significantly
underperformed random training on fresh seeds (−3.93 points, paired
CI excludes 0 negatively), replicating the direction of PR #90.
Safety, reproducibility, and test criteria pass, so this is a
successful verification with a negative result — not a partial
deliverable. Scope: one committed snapshot, this one mixing ratio
and update cadence, BD settings, `reveal=forget`, five conditions,
seeds 16–18, vs this snapshot and vs `RandomPolicy` only (§6).

Separately, the pre-registered opponent-strength diagnostic passes:
the committed snapshot beats `RandomPolicy` 2365/2500 = 0.946 pooled
(CI95 [0.936, 0.954], `pass_gate` true; §1), so the snapshot may be
described as stronger than random *under that diagnostic criterion*.
A stronger training opponent still did not help as a mixed schedule.

## 1. What was run

- Runner: `crystalvision.simulation.learning.phase2g2` (new;
  `docs/phase2-g2-protocol.md` §3–§4), run commit
  `20f7043b703b6cf7748f557fe1c694c7396e87c3` (clean tree),
  `PYTHONHASHSEED=0`, `SDL_VIDEODRIVER=dummy`, scratch output outside
  the repo (`/tmp/opencode/phase2g2-runs/protocol500`, not
  committed).
- Cells: training opponent {`mixed`, `random`, `snapshot`} × arm
  {`cards`, `base21`} × condition {`same_FFVII`, `same_FFXIII`,
  `same_FFX`, `starter_mix`, `random_opus1`} × seed {16, 17, 18}
  = **90 jobs**; 500 training games, checkpoint eval every 50 (100
  games vs the cell's selection opponent), held-out final evals of
  500 games vs committed snapshot (primary) and vs random
  (secondary) for both the last policy and the checkpoint-selected
  policy (≈3,600 games/job, ≈324,000 total).
- Mixed schedule: 10 blocks of 50; even blocks vs `RandomPolicy`,
  odd blocks vs the snapshot (250 games each). Block 1 uses the
  committed snapshot
  (`weights/phase1_cards_random_opus1_select.json`, `weights_avg`,
  SHA-256 `05521585…`, recorded `final_eval` 0.928 vs random). In
  the `cards` arm, snapshot blocks 3/5/7/9 use an immutable copy of
  the learner's best-so-far checkpoint `w_avg` (60 updated blocks
  across the 15 mixed-`cards` jobs, each recorded in
  `opponent_schedule` with source checkpoint, selection score, and
  weight SHA-256); `base21` mixed cells reuse the committed
  snapshot (no cards-schema vector exists to update from — recorded
  per block). Selection and the held-out yardstick always use the
  committed snapshot. Learner init: BD checkpoint-selected
  `weights/phase0_linear_q_select.json` `weights_avg` (same as
  A1/G). BD settings, `checkpoint_select` on, `checkpoint_ema`
  absent, `reveal=forget`.
- **Opponent-strength diagnostic:** fresh frozen snapshot learner
  (tie-break seed 3) vs `RandomPolicy`, FINAL_SPACE opponent seeds
  5–9 (disjoint from held-out seeds 0–4 and from checkpoint games),
  500 games/condition: `same_FFVII` 470/500 = 0.940,
  `same_FFXIII` 484/500 = 0.968, `same_FFX` 476/500 = 0.952,
  `starter_mix` 473/500 = 0.946, `random_opus1` 462/500 = 0.924;
  pooled **2365/2500 = 0.946, CI95 [0.936, 0.954],
  `pass_gate` (CI low > 0.5) true**. The diagnostic claim holds;
  it is not part of the §2 gate.
- Delivered policies below are checkpoint-selected `w_avg`
  (`weights_avg`), selected on checkpoint games vs the cell's
  selection opponent and scored held-out vs the committed snapshot
  (primary yardstick).

## 2. Primary result: G_mixed vs freshly paired baseline

Checkpoint-selected `cards`, held-out vs the committed snapshot
(500 games/job):

| Training | Pooled | Win rate | 95% CI | CI low >50% |
| --- | --- | --- | --- | --- |
| G_mixed | 3087/7500 | 0.4116 | [0.4005, 0.4228] | no |
| Baseline (random) | 3216/7500 | 0.4288 | [0.4176, 0.4400] | no |
| G_frozen (snapshot) | 2921/7500 | 0.3895 | [0.3785, 0.4006] | no |

**Headline comparison.** Pooled `G_mixed − baseline` =
**−1.72 points**, paired 95% CI **[−4.95, +1.51] points** (15
pairs, paired t) — includes 0 with a negative point estimate; the
unpaired Newcombe 95% CI [−3.30, −0.14] is negative but the
pre-registered paired criterion governs. G_mixed is ahead in
**4/15** pairs and **1/5** conditions have G_mixed ahead in ≥2/3
seeds. Gate criteria 1 (positive paired CI) and 2 (seed rule) both
fail; criteria 3–5 (§5) pass. **Verdict: no verified G2 benefit.**

Per condition (selected, vs snapshot, pooled seeds 16–18; diff is
G_mixed cards − baseline cards):

| Condition | G_mixed cards | Baseline cards | Diff (pts) | Seeds G_mixed ahead |
| --- | --- | --- | --- | --- |
| same_FFVII | 706/1500 = 0.471 | 704/1500 = 0.469 | +0.13 | 1/3 |
| same_FFXIII | 664/1500 = 0.443 | 674/1500 = 0.449 | −0.67 | 1/3 |
| same_FFX | 496/1500 = 0.331 | 552/1500 = 0.368 | −3.73 | 0/3 |
| starter_mix | 619/1500 = 0.413 | 641/1500 = 0.427 | −1.47 | 0/3 |
| random_opus1 | 602/1500 = 0.401 | 645/1500 = 0.430 | −2.87 | 2/3 |

Robustness (descriptive, same yardstick): on the secondary
vs-random yardstick G_mixed `cards` also trails the baseline
(6721/7500 = 0.8961, CI [0.8890, 0.9028], vs 6833/7500 = 0.9111,
CI [0.9044, 0.9173]; paired diff −1.49 points, CI [−3.19, +0.20]).
Last policies vs snapshot: G_mixed `cards` 2912/7500 = 0.3883,
baseline `cards` 3305/7500 = 0.4407, G_frozen `cards`
2668/7500 = 0.3557. (`pass_gate` = CI low > 0.5; it is false vs
the snapshot for every cell because the snapshot is a strong
opponent — the diagnostic in §1 — and true vs random; the gate
never depended on it.)

## 3. Secondary comparisons

All checkpoint-selected, vs committed snapshot unless stated;
paired CI95 (15 pairs) governs every benefit claim:

| Comparison | Pooled diff (pts) | Paired CI95 (pts) | Pairs ahead | Conditions ≥2/3 |
| --- | --- | --- | --- | --- |
| G_mixed − G_frozen (`cards`) | +2.21 | [−0.26, +4.69] | 11/15 | 4/5 |
| G_frozen − G_random (`cards`) | −3.93 | [−6.09, −1.77] | 2/15 | 0/5 |
| G_mixed `cards` − `base21` | −1.72 | [−4.21, +0.77] | 3/15 | 0/5 |
| G_mixed − G_random (`base21`) | −0.52 | [−2.44, +1.40] | 5/15 | 1/5 |

- **Mixed vs frozen (+2.21, CI includes 0):** no secondary benefit
  is claimed. Descriptively, mixing halved the frozen-training
  deficit relative to random on these seeds, but the paired CI
  includes 0 and the primary gate already fails.
- **Frozen vs random (−3.93, paired CI excludes 0 negatively):**
  on fresh seeds 16–18 pure frozen training again significantly
  underperformed random training, consistent in direction and
  magnitude with PR #90's −4.39. This is a replication estimate on
  the same scope/settings, not a new benefit claim.
- **Card identity under mixed training (−1.72, CI includes 0):**
  no secondary card benefit. Mixed `base21` (3216/7500 = 0.4288)
  pooled exactly the baseline `cards` win total by coincidence;
  their per-condition diffs differ.
- Newcombe CIs agree in sign with the paired estimates
  (mixed−frozen [+0.65, +3.78]; frozen−random [−5.50, −2.36];
  mixed cards−base21 [−3.30, −0.14]; mixed−random base21
  [−2.10, +1.06]) and change no verdict under the pre-registered
  paired criterion.

**Per match.** `starter_mix` (selected vs snapshot, pooled seeds;
G_mixed `cards` behind baseline `cards` in 7 of 9 ordered deck
matches, games 150–180 each): FFVII mirror 0.422 v 0.433, FFVII v
FFX 0.639 v 0.661, FFVII v FFXIII 0.455 v 0.467, FFX v FFVII 0.244
v 0.294, FFX mirror 0.428 v 0.433, FFX v FFXIII 0.493 v 0.553,
FFXIII v FFVII 0.261 v 0.236, FFXIII v FFX 0.293 v 0.280, FFXIII
mirror 0.473 v 0.480. Mirror conditions are single matches (the
per-condition table in §2). `random_opus1` produced 381 distinct
element-pair matches over 1,500 games, so its per-match rates are
too sparse to interpret and none is claimed. This is per-matchup
*evaluation* only; no per-match fine-tuning exists or was tested.

**Per card.** Descriptive only (final-eval PlayCard counts over
both last-policy final evals, mixed cells pooled; `cards` plays
112,866 vs `base21` 110,448 — the arms differ in *which* cards
they play, not materially how many): `cards` plays more `1-201S`
(+286: 3036 v 2750), `1-106C` (+263) and `1-190S` (+238), and less
`1-199S` (−515: 3197 v 3712). DiscardOne counts in final evals are
tiny (14 v 40 total). Mean selected `hand_<code>` weights over
the 15 mixed-`cards` jobs are of order ±0.003 (largest
`hand_1-211S` +0.0029, smallest `hand_1-140C` −0.0023): under BD
(`avg_beta=0.0001`) the 219 card weights barely moved from 0 in
500 games, again consistent with no measurable card-identity
effect. Counts/weights are frequencies, not causal per-card win
attribution.

Seat split (selected vs snapshot, pooled): G_mixed `cards` first
0.4491 / second 0.3741; baseline `cards` first 0.4683 / second
0.3893.

## 4. Convergence

Mixed checkpoint curves (vs the committed snapshot, the mixed
selection opponent) are more stable than pure frozen curves but
do not rise above the random-trained baseline's level on the
snapshot yardstick: mean checkpoint win rate after game 300 is
0.414 for mixed jobs (min over post-100 checkpoints 0.310; 0
checkpoint evals ≤0.30 after game 100 across the 30 mixed jobs),
vs 0.359 for frozen jobs (min 0.250; 33 evals ≤0.30) and 0.904 for
random jobs on their vs-random selection yardstick (min 0.690; 0
dips) — within-group readings only, since selection opponents
differ by group (§1). Frozen jobs select the game-50 checkpoint
in 17/30 jobs, mixed in 10/30, random in 4/30. Selected − last
vs snapshot (pooled, `cards`): mixed +2.33 points (3087 v 2912
wins), frozen +3.38, random −1.19 — selection remains insurance
against snapshot-side destabilisation, exactly as in A1/G, and
the periodic best-checkpoint updates did not convert that
insurance into a held-out gain. Training win rates: mixed jobs
0.8615 in random blocks and 0.4096 in snapshot blocks (7,500
games each; snapshot blocks mix committed and updated snapshots),
random jobs 0.8921 (15,000), frozen jobs 0.3359 (15,000).

## 5. Safety, reproducibility, tests, artifacts

Counted from the 90 saved job JSONs (≈324,000 games):

- Crashes **0**, action-space overflows **0**, `remedy_aborted`
  games **0**, non-finite values **0** (recursive scan).
- Draws **0** and truncated **0** in all selected-policy final
  evals (90,000 games, both yardsticks), all checkpoint evals
  (99,000 games), and `train_draws` **0** (45,000 training games).
  The last (unselected) policies produced **2** draws/truncated
  games, both `random_opus1` `base21` snapshot-trained jobs
  (seeds 16 and 18, vs random, `max_steps=5000` each) — the same
  disclosed exception shape as PR #87; no global no-draws claim
  is made beyond the selected policies above. Selected-vs-snapshot
  average game length: G_mixed `cards` 77.37 steps / 16.53 turns
  (max 258 steps), baseline `cards` 74.73 / 16.20 (max 258).
- `reveal_log` across all jobs: **0** known opponent-Hand cards
  (as required under `reveal=forget`).
- Reproducibility: all **90/90** selected checkpoints replay
  their selection score exactly from the saved selection RNG
  states (verified by re-running every checkpoint eval).
- Tests on this tree: full suite **1068 passed, 53 skipped,
  2 xfailed** (1057 baseline on `b5f65ef` + 11 new G2 tests
  covering the mixed block schedule, paired schedules, snapshot
  immutability, the periodic-update rule and provenance,
  no-update for `base21`, the committed-snapshot selection
  yardstick, `checkpoint_select`, same-seed reproduction, replay,
  reveal no-leak, match/card/safety outputs, the diagnostic
  helper, and the unregistered-setting guards); `ruff check .`
  clean; `ruff format --check .` at the pre-existing baseline
  (14 files to reformat unchanged; 126 formatted = 124 baseline
  + 2 new files; no repo-wide reformat); `git diff --check`
  clean.
- Artifacts (scratch, outside the repo, not committed): 90
  per-job JSONs, 90 last + 90 selected weights files (each loads
  via the arm's `load`, carries `weights`/`weights_avg`,
  `scored_with: weights_avg`, and provenance: condition, arm,
  seed, training opponent, `opponent_schedule`, snapshot
  provenance/SHA-256, init, commit `20f7043…`, `final_eval`,
  `final_eval_vs_snapshot`, `final_eval_vs_random`), `raw.json`,
  `run_meta.json`, `diagnostic.json`, plus the analysis and
  replay summaries. No checkpoint from this run is committed,
  and no pre-existing repo output/checkpoint was touched.

## 6. Scope, recommendation, and what remains unverified

Verified here, and only here: mixed-opponent training as
implemented (alternating 50-game blocks, 250/250,
periodic best-checkpoint snapshot updates in the `cards` arm
only, committed snapshot for `base21`), BD learner, 500 games,
`checkpoint_select`, `reveal=forget`, init
`phase0_linear_q_select` `weights_avg`, against `RandomPolicy`
(baseline training) and the committed snapshot (primary
evaluation). The verified result is negative on the primary
claim and on every secondary benefit claim; the snapshot's
strength over random is verified only by the §1 diagnostic.

Not verified / not claimed: any other mixing ratio, block size,
or update cadence (including per-game alternation); periodic
updates for `base21` or from a different snapshot; live
co-training; other hyper-parameters or longer training (the
mixed curves are stable but flat vs the snapshot — a different
regime is a new protocol); match-specific fine-tuning;
nearest-match learning; deck conditioning / general learning;
blends; reveal curricula (`persist`/`all` remain unused —
`forget` only); knowledge-graph edges; ISMCTS/PPO or any new ML
model; any opponent other than `RandomPolicy` and this
snapshot.

**Recommendation: do not expand mixed-opponent training in this
form.** Retain the verified baseline (Phase 0 BD +
`checkpoint_select` PR #87; Phase 1 PR #86; A1's no-benefit
result PR #89; G's verified negative PR #90). Mixing reduced the
frozen-training harm descriptively but did not beat random
training, and the `cards` arm gained nothing measurable on
either yardstick. If the owner wants to revisit opponent
mixtures, the next choice needs its own pre-registered protocol
— none of that is authorised or evidenced here. This PR (code +
protocol + tests + this results doc) is **ready for the owner's
review and merge decision**; merging keeps the negative
verification on record, and the owner may instead
request-close it — no merge is performed by this change.
