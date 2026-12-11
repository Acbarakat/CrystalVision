# Separate new learner: minimal TD(λ) protocol

**Status: pre-registered before any TD(λ) protocol run.** This document
fixes the claim, gate, scope, cells, and analysis below. No game under
this protocol has been played at the time of writing (tiny test jobs
excepted); nothing may be tuned after seeing results. Any deviation
makes the affected claim `PARTIAL` (see §7).

This is the separately scoped new-learner track chosen after
`DISCONTINUE_PHASE2` with the verified Phase 2 results retained
(PR #89 A1, PR #90 Option G, PR #91 Option G2 — all verified negative
for the then-current Monte Carlo learner). It is not a further
current-learner Phase 2 variant: the one change under test is the
learner's episode target. It tests whether reducing the temporal
credit-assignment problem — replacing sparse Monte Carlo returns over
a whole game with offline TD(λ) λ-return targets that bootstrap from
successive decisions — changes learning against the fixed stronger
committed-snapshot opponent, where the linear Monte Carlo learner and
both Option G/G2 opponent schedules failed the verified learner
capability check.

Matchup label for this track's primary yardstick:
`fixed_committed_snapshot`.

## 1. Primary claim and acceptance gate

Delivered policies are checkpoint-selected `w_avg` (saved as
`weights_avg`), as in the verified baseline.

- **Primary comparison (cards arm, snapshot training).** Paired
  difference `G_td_lambda_win_rate − G_mc_win_rate`, where both sides
  are the checkpoint-selected `cards` policy trained against the
  fixed committed snapshot (§3) and evaluated on the **same held-out
  games against the same committed frozen snapshot opponent** (§3):
  - `G_td_lambda` = TD(λ) learner, λ = 0.8 (§2);
  - `G_mc` = Monte Carlo learner (the verified baseline learner,
    freshly paired on the same seeds/schedules, not reused runs).
- **Pool.** Pooled across the five verified conditions and fresh
  learner seeds 19, 20, 21 (15 pairs). Each held-out eval is 500
  games, so each side pools 7,500 games before aborted games (none
  expected; aborted games are reported, never silently dropped from
  safety counts).
- **Primary statistic.** The 15 paired (condition, seed) differences
  in win rate. Report the pooled difference (total wins/total games
  on each side) and a paired 95% CI (paired t-interval on the 15
  differences, 14 df). Also report the unpaired pooled (Newcombe)
  95% CI as a secondary, conservative check, as in A1/G/G2.
- **Gate (all must hold to claim a verified TD(λ) benefit):**
  1. Paired CI95 excludes 0 with positive pooled difference
     (`CI low > 0`, positive pooled `G_td_lambda − G_mc` win rate);
  2. At least 3 of 5 conditions have `G_td_lambda` ahead in at least
     2 of 3 seeds (per-condition form of the earlier rules;
     `conditions_a_ahead_2_of_3 >= 3`; positive in at least 2/3 seeds
     in at least 3/5 conditions);
  3. Safety: 0 crashes, 0 action-space overflows, 0 non-finite
     weights/Q-values, 0 `remedy_aborted` games in every job; 0
     known opponent-Hand cards in `reveal_log` under
     `reveal=forget`; 0 draws/truncated in the selected policies'
     held-out and checkpoint evals and 0 `train_draws` (any such game
     anywhere is counted and reported even if nonzero, and then this
     gate item fails; last-policy-only exceptions are disclosed
     separately and are not claimed zero);
  4. Convergence, reproducibility, and checkpoint-replay evidence in
     §6 passes (all selected checkpoints replay their selection score
     exactly);
  5. Full test suite, `ruff check`, and formatting baseline (§6) green.
- **Secondary claims (each claimed only under the same paired-CI +
  seed-rule criteria as the primary; none upgrades a failed primary
  gate):**
  - TD(λ) vs MC under `random` training and under `mixed` training
    (`cards` arm, vs the committed snapshot held-out);
  - TD(λ) vs MC in the `base21` arm (`base21` secondary where
    supported) under each training opponent, vs the committed
    snapshot held-out;
  - Transfer: the primary cell's TD(λ) − MC difference on the
    vs-`RandomPolicy` held-out yardstick (reported per
    condition/seed/arm; claimed only if its paired CI95 excludes 0
    positively with ≥3/5 conditions ahead in ≥2/3 seeds).
- **Scope of any claim.** `RandomPolicy`, the fixed committed snapshot,
  and the G2 mixed schedule are the training opponents only.
  TD(λ)-trained policies are evaluated vs the committed snapshot
  (primary) and vs `RandomPolicy` (secondary transfer check). Nothing
  is claimed about online eligibility-trace TD(λ) variants, other
  λ values, advantage baselines, masked PPO, ISMCTS, self-play
  co-training, match-specific fine-tuning, nearest-match learning,
  deck conditioning/general learning, blends, knowledge graphs,
  reveal variants, or any other learner. Those remain separate owner
  choices; no post-hoc pivot is authorised by this protocol.

## 2. Learner, TD(λ) definition, init, and fixed settings

- Learner: linear-Q over the verified Phase 0/Phase 1 features,
  `weight_average=True`, `avg_beta=0.0001`, `alpha=0.01`,
  `gamma=0.995`, `epsilon=0.1`, `alpha_decay=None` (BD protocol,
  PR #87), `checkpoint_select` on (best checkpoint eval after game 0,
  latest on ties; delivered vector is that checkpoint's `w_avg`).
  `checkpoint_ema` off — there is no such option in this runner.
- **Monte Carlo target (`G_mc`, unchanged verified learner).** At
  game end, each recorded decision `k` of `T` targets
  `gamma ** (T - 1 - k) * reward` (reward +1 win, −1 loss, 0 draw);
  weights move by the existing normalised LMS step
  `alpha * error * phi / max(1, phi · phi)`, with the `w_avg` EMA
  (`avg_beta`) after each update. `LinearQAgent` with
  `td_lambda=None` reproduces this learner exactly (the runner's
  `mc` cells).
- **TD(λ) target (`G_td_lambda`, this track's only learner change).**
  Offline TD(λ) in λ-return form, λ = 0.8 fixed before any run. At
  game end, with `q_k = phi_k · w0` under the **pre-update** weights
  `w0` for every recorded decision, the target for decision `k` is

  `G_k^λ = (1−λ) · Σ_{n=1}^{m−1} λ^{n−1} γ^n q_{k+n} + λ^{m−1} γ^{m−1} reward`,

  where `m = T − k` is the number of recorded decisions from `k` to
  the end (intermediate rewards are 0; the terminal reward arrives
  after the last recorded decision). The weights sum to 1. λ = 1
  reduces exactly to the Monte Carlo target and λ = 0 to the one-step
  TD target `γ · q_{k+1}` (terminal `reward` for the last decision);
  both are covered by tests. The same normalised LMS steps and
  `w_avg` EMA updates are then applied in the same order as Monte
  Carlo. Action selection, epsilon exploration, tie-breaking,
  single-action-decision exclusion, and all checkpoint/scoring
  machinery are unchanged — only the episode target differs. This is
  the scoped claim: offline λ-return TD(λ) as implemented in
  `LinearQAgent._lambda_return_targets`; no online eligibility-trace
  variant is claimed.
- Reveal: `reveal=forget` for both seats in every game (training and
  eval). No `reveal=all`, no `reveal=persist`. The only
  opponent-Hand feature is `opp_hand_summons_x_attack`; under
  `forget` it is 0. `reveal_log` must show 0 known opponent-Hand cards
  for the learner.
- Init: committed BD checkpoint
  `crystalvision/simulation/learning/weights/phase0_linear_q_select.json`,
  `source: checkpoint_select`, vector `weights_avg` (the same init as
  A1/G/G2). `w` and `w_avg` both start from it; the 219 new card
  weights of the `cards` arm start at 0. A missing `weights_avg` is an
  error, not a fallback.
- Arms: `cards` (240 features: 21 + 216 `hand_<code>` + 3 deck) and
  `base21` (21 features), unchanged from Phase 1. `cards` is the
  primary arm; `base21` is secondary where supported (§1).

## 3. Opponents and matchup: fixed committed snapshot (primary)

Discovery (PR #90/#91): `RandomPolicy`
(`learning/policies.py`), a frozen-snapshot greedy opponent
(`learning/phase2g.py:FrozenSnapshotPolicy`, fresh frozen agent per
game, weights copied at construction, never trains), the G2 mixed
block schedule with periodic best-checkpoint snapshot updates in the
`cards` arm (`learning/phase2g2.py`), and paired
game-seed/deck/seat schedules all exist and are reused. There is no
live co-training machinery and none is added. This track adds only
the algorithm dimension (`mc` vs `td_lambda`) inside a new runner
(`learning/phase_td.py`) reusing the Phase 1/Option G/G2 learners,
featurizer, init loader, snapshot loader, checkpoint remedies, and
deck/condition schedules.

- **Committed snapshot (immutable training opponent for the primary
  matchup and the held-out yardstick for every cell).** Committed
  `weights/phase1_cards_random_opus1_select.json`: a
  `checkpoint_select` policy (`checkpoint: select`, `scored_with:
  weights_avg`, `reveal: forget`, condition `random_opus1`, seed 3,
  after 100 training games, commit `40633e6f…`), 240 features, with
  recorded held-out `final_eval` 464/500 = 0.928 vs `RandomPolicy`,
  file SHA-256
  `055215857232dfa4eca03804d7c01251f47d00ab4a67c4a6f0dd3678841e3708`.
  Its vector is its `weights_avg`, never its raw `weights`. No
  checkpoint file is mutated; the committed file is only read. Its
  strength over random is already verified by the PR #91
  opponent-strength diagnostic on this same file (pooled 0.946,
  `pass_gate` true; `docs/phase2-g2-results.md` §1); this protocol
  relies on that recorded evidence and runs no new diagnostic.
- **Training opponents (paired cells).**
  - `snapshot` (primary matchup `fixed_committed_snapshot`): every
    block vs a fresh frozen greedy agent scoring with the committed
    snapshot `weights_avg`, fixed for the whole run (no periodic
    re-snapshotting, no live self-play) — the Option G training
    opponent.
  - `random`: every block vs `RandomPolicy`, seeded identically per
    game (the verified baseline training opponent).
  - `mixed` (secondary context, the G2 schedule reproduced fresh):
    10 blocks of 50, even vs `RandomPolicy`, odd vs the snapshot;
    in the `cards` arm later snapshot blocks use an immutable copy
    of the learner's best-so-far checkpoint `w_avg` (recorded per
    block with provenance + SHA-256); `base21` mixed cells reuse the
    committed snapshot (no cards-schema vector exists to update
    from). Selection and the held-out yardstick always use the
    committed snapshot.
- **Frozen mechanics.** A fresh frozen snapshot agent is built per
  game (fresh tie-break RNG seeded from the game seed, exactly as
  `RandomPolicy(game_seed)`), never trains, and holds a copy of the
  block's snapshot weights made at construction.
- **Checkpoint selection.** Checkpoint evals score the learner against
  a fixed selection opponent per training opponent: `random` cells vs
  `RandomPolicy`; `snapshot` and `mixed` cells vs the **committed**
  snapshot (never a periodically updated training snapshot). The
  selected policy's held-out eval is scored vs the committed snapshot
  (primary yardstick) for every cell, and vs `RandomPolicy`
  secondarily.

## 4. Run specification (paired; no post-hoc changes)

- Runner: `crystalvision.simulation.learning.phase_td`, scratch output
  outside the repository (not committed, suggested
  `/tmp/opencode/td-lambda-runs/protocol500`), `--resume` only to
  continue the same specification after interruption (never to
  rewrite output).
- Cells: algorithm {`mc`, `td_lambda`} × training opponent
  {`snapshot`, `random`, `mixed`} × arm {`cards`, `base21`} ×
  condition {`same_FFVII`, `same_FFXIII`, `same_FFX`, `starter_mix`,
  `random_opus1`} × learner seed {19, 20, 21} = **180 jobs**. Seeds
  19–21 are fresh (1–9 earlier runs, 10–12 A1, 13–15 Option G, 16–18
  Option G2).
- Sizes (verified repo sizes from PR #87/#86/G/G2, fixed before runs):
  500 training games per job; block 50; checkpoint eval every block,
  50 games per seat order (100 total, opponent seed 0); held-out
  final evals 500 games each (5 opponent seeds × 2 seat orders × 50)
  vs committed snapshot (primary) and vs random (secondary), for both
  the last policy and the checkpoint-selected policy. ≈3,600
  games/job, ≈648,000 total, plus up to 18,000 checkpoint-replay
  games (§6).
- Paired schedules: game seeds, deck pairs, seats, and first player
  are derived exactly as in `phase1.py`/`phase2g.py`/`phase2g2.py`
  (spaces 0 / 7,000,000 / 9,000,000; training
  `game_seed = space + seed*100003 + g` with the block offset added to
  the space; eval `game_seed*31 + opp` for the opponent seed). Cells
  differ only in the learner target (`mc` vs `td_lambda`, §2) and/or
  the opponent policy object(s) for the block/kind, each seeded
  identically per game. Evaluation opponent seeds, matchups, and seat
  orders are identical across cells; only the evaluated policy and
  the eval opponent (§3) differ by design.
- Environment: `PYTHONPATH=.`, `SDL_VIDEODRIVER=dummy`,
  `PYTHONHASHSEED=0`. Commit recorded in `run_meta.json` and every
  job (via the runner's git stamp, `-dirty` if tracked files differ;
  the protocol commit below is the run commit).
- Every job JSON records: `track`, `algorithm`, `td_lambda`,
  `matchup` (the cell's training matchup), `eval_spec`
  (`matchup: fixed_committed_snapshot`, spaces, sizes, algorithm
  definitions, opponent kinds and seed derivations, mixed schedule
  and update rule, snapshot provenance + SHA-256, init provenance),
  `opponent_schedule`, `commit`, `pythonhashseed`, per-checkpoint
  `eval_weights` (`w_avg`) and raw `weights`,
  `weights`/`weights_avg`, `reveal_log`, `card_log`,
  overflows/crashes/`remedy_aborted_games`, and selection RNG state
  for the selected checkpoint (so its selection score replays
  exactly). Selected/last weights files carry `source`-equivalent
  provenance (`track`, `algorithm`, `td_lambda`, `checkpoint`:
  `select`/`final`, `scored_with: weights_avg`, `condition`, `seed`,
  `commit`, `after_games`, selection score) plus the snapshot/init
  provenance and held-out evals.

## 5. Secondary comparisons and per-match / per-card evaluation

Reported with the same paired-CI method (pooled difference, paired
CI95, Newcombe CI95, pairs ahead, conditions ahead ≥2/3 seeds),
per condition / seed / arm / opponent / matchup / checkpoint where
supported:

- **Secondary algorithms comparisons:** TD(λ) − MC within each
  (`cards`/`base21`, training opponent) group vs the committed
  snapshot (§1), and the primary group's vs-random transfer
  comparison. Each is claimed only under its §1 criteria.
- **Per match:** each final eval records `by_match` — learner-centric
  matchup label (mirror name for `same_*`; `learner_deck v opp_deck`
  for `starter_mix`; learner-element `v` opponent-element for
  `random_opus1`) with games/wins/win rate/CI95. Match tables pool
  the three seeds per (condition, arm, training opponent, algorithm,
  eval opponent). This is per-matchup *evaluation*, not per-match
  fine-tuning (no adapter machinery exists and none is added).
- **Per card:** (a) `card_log_final` — PlayCard/DiscardOne code counts
  by the learner during its last-policy final evals only (diff of the
  Phase 1 `card_log` around those evals), compared between algorithms
  and arms; (b) descriptive `hand_<code>` weight ranking: mean
  selected `weights_avg` per code over the 15 snapshot-trained
  TD(λ) `cards` jobs, highest/lowest. Card counts/weights are
  descriptive frequencies, not causal per-card win attribution; no
  per-game card-outcome logging is claimed. No match-specific,
  per-card, reveal, or knowledge claim is made unless separately
  pre-registered, corrected, and verified on fresh data; post-hoc
  scans of these outputs are hypothesis generation only.
- **Safety/length reporting:** per final eval — `draws`, `truncated`,
  `draw_rate`, `mean_steps`/`max_steps`, `mean_turns`/`max_turns`
  (aliases `avg_game_length_steps`/`avg_game_length_turns`), plus
  `train_draws`. Draws/truncated in selected policies' evals fail
  gate §1.3 (above); the separately verified Phase 0 exception shape
  (`random_opus1` policy, draws=1 truncated=1 max_steps=5000 in
  PR #87's scratch rerun; 2 last-policy games in PR #91) is context
  only and any occurrence here is disclosed, never hidden.

## 6. Required evidence (all before any claim)

1. Full test suite green (baseline on merged main `31d57a0`:
   1068 passed, 53 skipped, 2 xfailed) plus new TD(λ) tests (λ-return
   targets: λ=1 reproduces Monte Carlo exactly, λ=0 is one-step,
   hand-computed λ=0.8 targets, sequential-update wiring; save/load
   of `td_lambda` and old-file compatibility; invalid-λ rejection;
   CLI defaults are the registered protocol; unregistered-setting
   guards; tiny TD/MC paired jobs: `checkpoint_select` picks best,
   `w_avg` source, selected file carries `td_lambda`, held-out
   yardstick is the committed snapshot, reveal no-leak, match/card
   outputs, safety fields; same-seed reproduction; checkpoint
   replay; paired-analysis helper over algorithm groups).
2. `ruff check .` clean; `ruff format --check .` at the pre-existing
   baseline with any new files formatted and no repo-wide reformat;
   `git diff --check` clean.
3. Scratch run artifacts preserved outside the repo: 180 job JSONs,
   last + selected weights files, `raw.json`, `run_meta.json`,
   replay output, analysis summary.
4. Convergence: checkpoint curves reported (win rate after game 100,
   dips ≤0.30, plateau/mean after game 300, min checkpoint) per
   (algorithm, training opponent) group — checkpoint-eval opponent
   differs by training-opponent group as in §3, so readings are
   within-group only; selected-vs-last differences reported, not
   hidden. Convergence is evidenced by these reported curves plus
   the non-finite/safety checks; no post-hoc numeric convergence
   threshold is invented after seeing the curves.
5. Reproducibility: all selected checkpoints' selection scores
   replayed exactly from saved RNG states (180 jobs); one repeated
   tiny job bit-identical (test); selected weights files load via
   the arm's `load`, restore `td_lambda`, and reproduce the saved
   `weights_avg`/`final_eval` provenance fields.
6. Safety scan of every job JSON: crashes, overflows,
   `remedy_aborted`, non-finite values, draws/truncated, and
   reveal-log known cards counted and reported even if nonzero
   (then the §1 gate fails).

## 7. Failure handling

If discovery during implementation shows offline λ-return targets
cannot be played paired and reproducibly with the existing learners
without changing the verified machinery, or any gate item cannot be
evidenced, the deliverable is marked `PARTIAL_<reason>` with honest
unverified claims — never a widened claim. A failed primary gate
(CI includes 0, or seed rule fails, or safety nonzero) is a
*successful verification with a negative result*: report it as no
verified TD(λ) benefit, keep the code/protocol/results, and stop.
No seed, condition, size, opponent, λ value, algorithm definition, or
analysis change is permitted after the run to rescue a claim (in
particular no TD(λ) tuning, no λ sweep, and no pivot to masked PPO,
ISMCTS, advantage baselines, match-specific, nearest-match, general,
blend, reveal, knowledge, or self-play variants). This protocol does
not combine any other learner or Phase 2 direction with TD(λ).
