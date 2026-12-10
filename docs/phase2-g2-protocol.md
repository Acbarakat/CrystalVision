# Phase 2 Option G2: mixed-opponent self-play protocol

**Status: pre-registered before any Option G2 run.** This document fixes
the claim, gate, scope, opponent schedule, and analysis below. No G2 game
(tiny test jobs excepted) has been run under this protocol at the time of
writing; nothing may be tuned after seeing results. Any deviation makes
the affected claim `PARTIAL` (see §7).

Option G2 is the owner-chosen follow-up to the verified-negative Option G
(PR #90, `docs/phase2-g-results.md`): frozen-snapshot training made the
delivered checkpoint-selected `cards` policy worse on the common held-out
snapshot yardstick (G 0.3908 vs freshly paired `RandomPolicy` baseline
0.4347; paired difference −4.39 points, paired CI95 [−7.01, −1.76], G
ahead 1/15 pairs, 0/5 conditions; secondary `cards − base21` under G
−2.77 points, paired CI includes 0; no verified benefit). This protocol
does not reuse G's runs, seeds, or conclusions and does not alter any
PR #90 claim. It tests one narrower question only: whether *mixing* the
training opponent — alternating `RandomPolicy` blocks with snapshot
blocks, with periodic snapshot updates in the primary arm — avoids the
verified harm of pure frozen-snapshot training and improves on pure
random training.

Matchup label for this protocol: `mixed_opponent_self_play`.

## 1. Primary claim and acceptance gate

Delivered policies are checkpoint-selected `w_avg` (saved as
`weights_avg`), as in the verified baseline.

- **Primary comparison (cards arm).** Paired difference
  `G_mixed_win_rate − G_RandomPolicy_win_rate`, where both sides are the
  checkpoint-selected `cards` policy evaluated on the **same held-out
  games against the same committed frozen snapshot opponent** (§3):
  - `G_mixed` = trained under the mixed schedule (§3);
  - `G_RandomPolicy` = freshly paired run trained against `RandomPolicy`
    in every block (same seeds, conditions, arms, schedules, sizes,
    evaluation; §4).
- **Pool.** Pooled across the five verified conditions and fresh
  learner seeds 16, 17, 18 (15 pairs). Each held-out eval is 500 games,
  so each side pools 7,500 games before aborted games (none expected;
  aborted games are reported, never silently dropped from safety
  counts).
- **Primary statistic.** The 15 paired (condition, seed) differences
  in win rate. Report the pooled difference (total wins/total games on
  each side) and a paired 95% CI (paired t-interval on the 15
  differences, 14 df). Also report the unpaired pooled (Newcombe)
  95% CI as a secondary, conservative check, as in A1/G.
- **Gate (all must hold to claim a verified G2 benefit):**
  1. Paired CI95 excludes 0 with positive pooled difference
     (`CI low > 0`);
  2. At least 3 of 5 conditions have G_mixed ahead in at least 2 of 3
     seeds (the per-condition form of the A1/G rule;
     `conditions_a_ahead_2_of_3 >= 3`);
  3. Safety: 0 crashes, 0 action-space overflows, 0 non-finite
     weights/Q-values, 0 `remedy_aborted` games in every job;
  4. Convergence, reproducibility, checkpoint-replay, and
     `reveal_log` evidence in §6 passes;
  5. Full test suite, `ruff check`, and formatting baseline (§6) green.
- **Scope of any claim.** `RandomPolicy` and the committed snapshot are
  the baseline *training* opponents only. Mixed-trained policies are
  evaluated vs the committed snapshot (primary) and vs
  `RandomPolicy` (secondary transfer check). Nothing is claimed about
  other opponents, other mixing ratios or cadences, live co-training,
  match-specific fine-tuning, nearest-match learning, deck
  conditioning, blends, knowledge graphs, ISMCTS/PPO, reveal variants,
  or any other Phase 2 meaning in A1 §1. Those remain separate owner
  choices.

## 2. Learner, init, and fixed settings (verified baseline)

- Learner: linear-Q (Monte Carlo), `weight_average=True`,
  `avg_beta=0.0001`, `alpha=0.01`, `gamma=0.995`, `epsilon=0.1`,
  `alpha_decay=None` (BD protocol, PR #87).
- `checkpoint_select` on (best checkpoint eval after game 0, latest on
  ties; delivered vector is that checkpoint's `w_avg`).
  `checkpoint_ema` off — there is no such option in the G2 runner.
- Reveal: `reveal=forget` for both seats in every game (training and
  eval). No `reveal=all`, no `reveal=persist`. The only
  opponent-Hand feature is `opp_hand_summons_x_attack`; under
  `forget` it is 0. `reveal_log` must show 0 known opponent-Hand cards
  for the learner.
- Init: committed BD checkpoint
  `crystalvision/simulation/learning/weights/phase0_linear_q_select.json`,
  `source: checkpoint_select`, vector `weights_avg` (the same init as
  A1/G). `w` and `w_avg` both start from it; the 219 new card weights of
  the `cards` arm start at 0. A missing `weights_avg` is an error, not
  a fallback.
- Arms: `cards` (240 features: 21 + 216 `hand_<code>` + 3 deck) and
  `base21` (21 features), unchanged from Phase 1.

## 3. Opponents: mixed schedule with periodic snapshot updates

Discovery (from PR #90): the repository has `RandomPolicy`
(`learning/policies.py`), a frozen-snapshot greedy opponent
(`learning/phase2g.py:FrozenSnapshotPolicy`, fresh frozen agent per
game, weights copied at construction, never trains), and paired
game-seed/deck/seat schedules. There is no live co-training machinery.
G2 therefore implements the mixed schedule inside a new runner
(`learning/phase2g2.py`) reusing the Phase 1/Option G learners,
featurizer, init loader, checkpoint remedies, deck/condition schedules,
and `checkpoint_select` logic.

- **Committed snapshot (immutable yardstick and first snapshot
  opponent).** Committed
  `weights/phase1_cards_random_opus1_select.json`: a
  `checkpoint_select` policy (`checkpoint: select`, `scored_with:
  weights_avg`, `reveal: forget`, condition `random_opus1`, seed 3,
  after 100 training games, commit `40633e6f…`), 240 features, with
  recorded held-out `final_eval` 464/500 = 0.928 vs `RandomPolicy`,
  file SHA-256
  `055215857232dfa4eca03804d7c01251f47d00ab4a67c4a6f0dd3678841e3708`.
  Its vector is its `weights_avg`, never its raw `weights`. No
  checkpoint file is mutated; the committed file is only read. This
  same committed snapshot is the held-out primary evaluation opponent
  for **every** cell, regardless of training opponent or periodic
  updates, so the yardstick never moves.
- **Mixed schedule (`G_mixed`).** Training is 10 blocks of 50 games.
  Even blocks (0, 2, 4, 6, 8) play `RandomPolicy`; odd blocks
  (1, 3, 5, 7, 9) play the snapshot opponent: 250 games vs each. Block
  alternation (not per-game alternation) keeps seats, first player,
  and deck cycles balanced within every block under the repo schedule
  (per-game alternation by game index would confound opponent kind
  with learner seat). Every game, whichever kind, uses the identical
  paired seed derivation (§4).
- **Periodic snapshot updates (cards arm only).** The snapshot vector
  is immutable within a block. Block 1 uses the committed snapshot.
  Before each later snapshot block (3, 5, 7, 9), the snapshot updates
  to the learner's best-so-far checkpoint `w_avg` (best checkpoint
  eval after game 0, latest on ties — the repo's `checkpoint_select`
  rule), copied immutably for that block. This is the only periodic
  update; there is no per-game update and no update from raw `w`.
  Rationale/scope: the snapshot opponent is a 240-feature `cards`
  policy, so only the `cards` learner has a snapshot-shaped
  checkpoint vector. The `base21` arm has no cards vector to update
  from without inventing a mapping, so `base21` mixed cells use the
  immutable committed snapshot in every snapshot block (recorded per
  block; `base21` is secondary, §1/§5). No other arm-specific
  opponent is introduced.
- **Snapshot provenance per block.** Every job records an
  `opponent_schedule` entry per block: block index, games, opponent
  kind, and — for snapshot blocks — the snapshot used: for the
  committed snapshot, its file provenance + SHA-256 (above); for an
  updated snapshot, `kind: learner_best_checkpoint_w_avg`, source
  checkpoint index and `after_games`, its selection (checkpoint-eval)
  win rate/games vs the committed snapshot, condition, seed, arm,
  commit, and SHA-256 of the copied weight vector. Snapshots are
  constructed fresh per game from the block's immutable copy (fresh
  tie-break RNG seeded from the game seed, exactly as
  `phase2g.FrozenSnapshotPolicy`/`RandomPolicy(game_seed)`).
- **Frozen cells (`G_frozen`).** All 10 blocks vs the committed
  snapshot (the PR #90 training opponent), reproduced fresh on seeds
  16–18 as the secondary comparator — not a restart of Option G and
  not a reuse of its runs.
- **Checkpoint selection under G2.** Checkpoint evals score the
  learner against a fixed selection opponent per training opponent:
  `random` cells vs `RandomPolicy`; `snapshot` and `mixed` cells vs
  the **committed** snapshot (never the periodically updated training
  snapshot, so selection scores stay comparable across checkpoints
  within a job and replayable from the committed file alone). The
  selected policy's held-out `final_eval` is scored vs the committed
  snapshot (primary yardstick) for every cell, and vs `RandomPolicy`
  secondarily.

### Opponent-strength diagnostic (pre-registered)

The word "stronger" is claimed for the committed snapshot only if this
diagnostic passes; otherwise it is described neutrally as "the
committed checkpoint policy":

- Learner: fresh frozen greedy `cards` agent scoring with the
  committed snapshot `weights_avg`, tie-break seed 3 (the snapshot's
  own recorded seed), fresh per condition.
- Opponent: `RandomPolicy`. Games: FINAL_SPACE schedule, opponent
  seeds 5–9 (disjoint from the held-out final-eval opponent seeds
  0–4 and from CHECK_SPACE checkpoint-selection games), 50 games per
  seat order per opponent seed = 500 games per condition × 5
  conditions = 2,500 pooled; `reveal=forget`.
- Report per condition and pooled: wins/games, `win_rate`, CI95,
  `pass_gate` (CI low > 0.5). The diagnostic claim "snapshot beats
  random" requires pooled `pass_gate` true. It is a diagnostic, not
  part of the §1 gate. (The snapshot file's recorded 464/500 vs random
  is provenance/context, not this diagnostic.)

## 4. Run specification (paired; no post-hoc changes)

- Runner: `crystalvision.simulation.learning.phase2g2`, scratch output
  outside the repository (not committed, suggested
  `/tmp/opencode/phase2g2-runs/protocol500`), `--resume` only to
  continue the same specification after interruption (never to
  rewrite output).
- Cells: training opponent {`mixed`, `random`, `snapshot`} × arm
  {`cards`, `base21`} × condition {`same_FFVII`, `same_FFXIII`,
  `same_FFX`, `starter_mix`, `random_opus1`} × learner seed
  {16, 17, 18} = **90 jobs**. Seeds 16–18 are fresh (1–9 used by
  earlier runs, 10–12 by A1, 13–15 by Option G).
- Sizes (verified repo sizes from PR #87/#86/G, fixed before runs):
  500 training games per job; block 50; checkpoint eval every block,
  50 games per seat order (100 total, opponent seed 0 — the verified
  PR #87/#86/G size; no 500-game checkpoint eval is introduced);
  held-out final evals 500 games each (5 opponent seeds × 2 seat
  orders × 50) vs committed snapshot (primary) and vs random
  (secondary), for both the last policy and the checkpoint-selected
  policy. ≈3,600 games/job, ≈324,000 total, plus 2,500 diagnostic
  games and up to 9,000 checkpoint-replay games.
- Paired schedules: game seeds, deck pairs, seats, and first player
  are derived exactly as in `phase1.py`/`phase2g.py` (spaces
  0 / 7,000,000 / 9,000,000; training
  `game_seed = space + seed*100003 + g` with the block offset added to
  the space; eval `game_seed*31 + opp` for the opponent seed). Cells
  differ only in the opponent policy object(s) for the block/kind
  seeded identically per game. Evaluation opponent seeds, matchups,
  and seat orders are identical across cells; only the evaluated
  policy and the eval opponent (§3) differ by design.
- Environment: `PYTHONPATH=.`, `SDL_VIDEODRIVER=dummy`,
  `PYTHONHASHSEED=0`. Commit recorded in `run_meta.json` and every
  job (via the runner's git stamp, `-dirty` if tracked files differ).
- Every job JSON records: `eval_spec` (spaces, sizes, opponent kinds
  and seed derivations, mixed schedule and update rule, snapshot
  provenance + SHA-256, init provenance), `opponent_schedule`,
  `commit`, `pythonhashseed`, per-checkpoint `eval_weights`
  (`w_avg`) and raw `weights`, `weights`/`weights_avg`,
  `reveal_log`, `card_log`, overflows/crashes/`remedy_aborted_games`,
  and selection RNG state for the selected checkpoint (so its
  selection score replays exactly).

## 5. Secondary comparisons and per-match / per-card evaluation

Reported with the same paired-CI method (pooled difference, paired
CI95, Newcombe CI95, pairs ahead, conditions ahead ≥2/3 seeds),
per condition / seed / arm / opponent / checkpoint where supported:

- **Secondary (cards arm):** `G_mixed − G_frozen` (benefit claimed
  only if its paired CI95 excludes 0 positively; it never upgrades a
  failed primary gate).
- **Replication (descriptive unless positive-excluding-0):**
  `G_frozen − G_RandomPolicy` on fresh seeds 16–18.
- **Card identity under mixed training:** `G_mixed cards − G_mixed
  base21` (benefit claimed only if its paired CI95 excludes 0
  positively).
- **Base21 analogue (secondary):** `G_mixed base21 − G_RandomPolicy
  base21`, reported; a benefit is claimed only under the same
  paired-CI + seed-rule criteria as §1.
- **Transfer:** selected `G_mixed` (and every cell) vs `RandomPolicy`
  held-out evals, reported per condition/seed/arm.
- **Per match:** each final eval records `by_match` — learner-centric
  matchup label (mirror name for `same_*`; `learner_deck v opp_deck`
  for `starter_mix`; learner-element `v` opponent-element for
  `random_opus1`) with games/wins/win rate/CI95. Match tables pool
  the three seeds per (condition, arm, training opponent, eval
  opponent). This is per-matchup *evaluation*, not per-match
  fine-tuning (no adapter machinery exists and none is added).
- **Per card:** (a) `card_log_final` — PlayCard/DiscardOne code counts
  by the learner during its last-policy final evals only (diff of the
  Phase 1 `card_log` around those evals), compared between arms;
  (b) descriptive `hand_<code>` weight ranking: mean selected
  `weights_avg` per code over the 15 mixed-`cards` jobs,
  highest/lowest. Card counts/weights are descriptive frequencies,
  not causal per-card win attribution; no per-game card-outcome
  logging is claimed. No match-specific, per-card, reveal, or
  knowledge claim is made unless separately pre-registered,
  corrected, and verified on fresh data; post-hoc scans of G/G2
  outputs are hypothesis generation only.
- **Safety/length reporting:** per final eval — `draws`, `truncated`,
  `draw_rate`, `mean_steps`/`max_steps`, `mean_turns`/`max_turns`
  (aliases `avg_game_length_steps`/`avg_game_length_turns`), plus
  `train_draws`. The separately verified Phase 0 exception
  (`random_opus1` selected policy, draws=1 truncated=1 max_steps=5000
  in PR #87's scratch rerun) is context only; no global
  no-draws/no-truncation claim is made beyond this run.

## 6. Required evidence (all before any claim)

1. Full test suite green (baseline on merged main `b5f65ef`:
   1057 passed, 53 skipped, 2 xfailed) plus new G2 tests
   (mixed schedule block kinds/counts, paired schedules vs random/
   snapshot, snapshot immutability per block, periodic-update rule
   and provenance for `cards`, no-update rule for `base21`,
   committed-snapshot selection yardstick, `checkpoint_select`,
   same-seed reproducibility, checkpoint replay, reveal no-leak,
   match/card/safety outputs, opponent-strength diagnostic helper,
   unregistered-setting guards).
2. `ruff check .` clean; `ruff format --check .` at the pre-existing
   baseline with any new files formatted and no repo-wide reformat;
   `git diff --check` clean.
3. Scratch run artifacts preserved outside the repo: 90 job JSONs,
   last + selected weights files, `raw.json`, `run_meta.json`,
   diagnostic output, replay output, analysis summary.
4. Convergence: checkpoint curves reported (win rate after game 100,
   dips ≤0.30, plateau/mean after game 300, min checkpoint) per
   training-opponent group (checkpoint-eval opponent differs by
   group as in §3 — within-group reading only); selected-vs-last
   differences reported, not hidden.
5. Reproducibility: all selected checkpoints' selection scores
   replayed exactly from saved RNG states (90 jobs); one repeated
   tiny job bit-identical (test).
6. Safety scan of every job JSON: crashes, overflows,
   `remedy_aborted`, non-finite values counted and reported even if
   nonzero (then the §1 gate fails).

## 7. Failure handling

If discovery during implementation shows the mixed schedule or the
periodic update cannot be played paired and reproducibly with the
existing learners, or any gate item cannot be evidenced, the
deliverable is marked `PARTIAL_<reason>` with honest unverified
claims — never a widened claim. A failed primary gate is a
*successful verification with a negative result*: report it as no
verified G2 benefit, keep the code/protocol/results, and stop. No
seed, condition, size, opponent, mixing ratio, update cadence, or
analysis change is permitted after the run to rescue a claim. This
protocol does not combine any other Phase 2 direction (match-specific,
nearest-match, general/blend, reveal curricula, knowledge graphs,
ISMCTS/PPO, other hyper-parameters) with G2.
