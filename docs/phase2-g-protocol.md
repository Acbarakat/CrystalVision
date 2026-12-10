# Phase 2 Option G: stronger opponent / frozen self-play protocol

**Status: pre-registered before any Option G run.** This document fixes
the claim, gate, scope, and analysis below. No Option G game has been
played under this protocol yet; nothing may be tuned after seeing
results. Any deviation makes the affected claim `PARTIAL` (see §7).

Option G is the owner-chosen Phase 2 direction recorded in
`docs/phase2-a1-results.md` §1/§5(G): train/evaluate against a stronger
opponent or frozen self-play policy instead of only `RandomPolicy`, the
one setting the A1 verification left open — and the one where card
identity could plausibly pay off. A1 verified **no** card, reveal, or
Phase 2 benefit against `RandomPolicy` (selected `cards` 0.9137 vs
`base21` 0.9128, pooled difference +0.09 points, CI95 includes 0, cards
ahead in 7/15 pairs and 2/5 conditions) under BD + `reveal=forget` +
`checkpoint_select`. This protocol does not reuse A1's runs, seeds, or
conclusions; it tests the different opponent question only.

## 1. Primary claim and acceptance gate

Delivered policies are checkpoint-selected `w_avg` (saved as
`weights_avg`), as in the verified baseline.

- **Primary comparison (cards arm).** Paired difference
  `G_win_rate − baseline_win_rate`, where both sides are the
  checkpoint-selected `cards` policy evaluated on the **same held-out
  games against the same frozen snapshot opponent** (§3):
  - `G` = trained against the frozen snapshot opponent;
  - `baseline` = freshly paired run trained against `RandomPolicy`
    (same seeds, conditions, arms, schedules, sizes, evaluation; §4).
- **Pool.** Pooled across the five verified conditions and fresh
  learner seeds 13, 14, 15 (15 pairs). Each held-out eval is 500 games,
  so each side pools 7,500 games before aborted games (none expected;
  aborted games are reported, never silently dropped from safety
  counts).
- **Primary statistic.** The 15 paired (condition, seed) differences
  in win rate. Report the pooled difference (total wins/total games on
  each side) and a paired 95% CI (paired t-interval on the 15
  differences, 14 df). Also report the unpaired pooled (Newcombe)
  95% CI as a secondary, conservative check, as in A1.
- **Gate (all must hold to claim a verified G benefit):**
  1. Paired CI95 excludes 0 with positive pooled difference;
  2. At least 3 of 5 conditions have G ahead in at least 2 of 3 seeds
     (the per-condition form of the A1 rule);
  3. Safety: 0 crashes, 0 action-space overflows, 0 non-finite
     weights/Q-values, 0 `remedy_aborted` games in every job;
  4. Convergence, reproducibility, and test evidence in §6 passes;
  5. Full test suite, `ruff check`, and formatting baseline (§6) green.
- **Secondary claim (card identity under self-play).** Within G
  (snapshot-trained), paired `cards − base21` on the same held-out
  snapshot games, with the same paired-CI method, reported per
  condition, per match (§5), and per card (§5). A secondary benefit is
  claimed only if its paired CI95 excludes 0 in the same direction;
  otherwise it is reported as no verified secondary benefit. No
  secondary result upgrades a failed primary gate.
- **Scope of any claim.** `RandomPolicy` is the baseline *training*
  opponent only. Snapshot-trained policies are evaluated vs the
  frozen snapshot (primary) and vs `RandomPolicy` (secondary
  transfer check). Nothing is claimed about other opponents, live
  self-play co-training, match-specific fine-tuning, nearest-match
  learning, deck conditioning, blends, knowledge graphs, ISMCTS/PPO,
  or any other Phase 2 meaning in A1 §1. Those remain separate owner
  choices.

## 2. Learner, init, and fixed settings (verified baseline)

- Learner: linear-Q (Monte Carlo), `weight_average=True`,
  `avg_beta=0.0001`, `alpha=0.01`, `gamma=0.995`, `epsilon=0.1`,
  `alpha_decay=None` (BD protocol, PR #87).
- `checkpoint_select` on (best checkpoint eval after game 0, latest on
  ties; delivered vector is that checkpoint's `w_avg`).
  `checkpoint_ema` off — there is no such option in the Option G
  runner.
- Reveal: `reveal=forget` for both seats in every game (training and
  eval). No `reveal=all`, no `reveal=persist`. The only
  opponent-Hand feature is `opp_hand_summons_x_attack`; under
  `forget` it is 0. `reveal_log` must show 0 known opponent-Hand cards
  for the learner.
- Init: committed BD checkpoint
  `crystalvision/simulation/learning/weights/phase0_linear_q_select.json`,
  `source: checkpoint_select`, vector `weights_avg` (the same init as
  A1). `w` and `w_avg` both start from it; the 219 new card weights of
  the `cards` arm start at 0. A missing `weights_avg` is an error, not
  a fallback.
- Arms: `cards` (240 features: 21 + 216 `hand_<code>` + 3 deck) and
  `base21` (21 features), unchanged from Phase 1.

## 3. Stronger opponent: frozen snapshot self-play

Discovery: the only opponent in the repository today is
`RandomPolicy` (`learning/policies.py`); `phase1.py` hard-codes it in
training and eval. There is no snapshot-opponent wiring to reuse, so
Option G adds a frozen-snapshot opponent inside a new runner
(`learning/phase2g.py`) that reuses the Phase 1 learners, featurizer,
init loader, checkpoint remedies, and deck/condition schedules.

- **Snapshot source (immutable).** Committed
  `weights/phase1_cards_random_opus1_select.json`: a
  `checkpoint_select` policy (`checkpoint: select`, `scored_with:
  weights_avg`, `reveal: forget`, condition `random_opus1`, seed 3,
  after 100 training games, commit `40633e6f…`), 240 features, with
  recorded held-out `final_eval` 464/500 = 0.928 vs `RandomPolicy`.
  The snapshot vector is its `weights_avg`, never its raw `weights`.
  Its file SHA-256 and provenance are recorded in `eval_spec` and in
  every job output.
- **One common opponent for both arms.** Both the `cards` and
  `base21` G cells train against the same cards snapshot. This
  removes opponent-strength confounding from the `cards − base21`
  comparison. (An arm-matched base21 snapshot exists —
  `phase0_linear_q_select.json` `weights_avg`, 0.904 vs random — and
  is used as the learner *init*, not as a second opponent.)
- **Frozen mechanics.** A fresh frozen greedy snapshot agent is built
  per game (fresh tie-break RNG seeded from the game seed, exactly as
  `phase1.frozen` and the `RandomPolicy(game_seed)` convention do).
  It never trains: `training=False`, outcomes are ignored, and its
  weights are a copy made at construction. No checkpoint file is
  mutated; the committed file is only read.
- **Snapshot cadence.** Fixed: one snapshot for the whole run. No
  periodic re-snapshotting from the learner, no live self-play.
- **Checkpoint selection under G.** Checkpoint evals score the learner
  against its *training* opponent (snapshot for G cells, random for
  baseline cells), so selection stays paired with training. The
  selected policy's held-out `final_eval` in the remedy entry is
  scored vs the snapshot (the primary yardstick) for every cell.

## 4. Run specification (paired; no post-hoc changes)

- Runner: `crystalvision.simulation.learning.phase2g`, scratch output
  outside the repository (not committed), `--resume` only to continue
  the same specification after interruption (never to rewrite output).
- Cells: training opponent {`snapshot`, `random`} × arm
  {`cards`, `base21`} × condition {`same_FFVII`, `same_FFXIII`,
  `same_FFX`, `starter_mix`, `random_opus1`} × learner seed
  {13, 14, 15} = **60 jobs**. Seeds 13–15 are fresh (1–9 used by
  earlier runs, 10–12 by A1).
- Sizes (verified repo sizes, fixed before runs): 500 training games
  per job; checkpoint eval every 50 games, 100 games per checkpoint
  (50 per seat order, opponent seed 0 — the PR #87/#86 verified size,
  replacing a 500-game checkpoint eval before any run); held-out
  final evals 500 games each (5 opponent seeds × 2 seat orders × 50)
  vs snapshot (primary) and vs random (secondary/transfer), for both
  the last policy and the checkpoint-selected policy.
  Total ≈ 3,600 games per job.
- Paired schedules: game seeds, deck pairs, seats, and first player
  are derived exactly as in `phase1.py` (spaces 0 / 7,000,000 /
  9,000,000; training `game_seed = space + seed*100003 + g`; eval
  `game_seed*31 + opp` for the opponent seed). G and baseline cells
  differ **only** in the opponent policy object (snapshot vs random)
  seeded identically per game. Evaluation opponent seeds, matchups,
  and seat orders are identical across cells; only the evaluated
  policy and the eval opponent (§1) differ by design.
- Environment: `PYTHONPATH=.`, `SDL_VIDEODRIVER=dummy`,
  `PYTHONHASHSEED=0`. Commit recorded in `run_meta.json` and every
  job (via the runner's git stamp, `-dirty` if tracked files differ).
- Every job JSON records: `eval_spec` (spaces, sizes, opponent kinds
  and seed derivations, snapshot provenance + SHA-256, init
  provenance), `commit`, `pythonhashseed`, per-checkpoint
  `eval_weights` (`w_avg`) and raw `weights`, `weights`/`weights_avg`,
  `reveal_log`, `card_log`, overflows/crashes/`remedy_aborted_games`,
  and selection RNG state for the selected checkpoint (so its
  selection score replays exactly, fixing the Phase 1 provenance gap
  noted in A1 §4).

## 5. Match-specific and per-card evaluation

Supported by existing machinery, extended only in reporting:

- **Per condition / seed / arm / opponent:** final-eval tables as in
  A1 (pooled wins/games, win rate, CI95, `CI low`, `pass_gate` =
  CI low > 0.5, seat split, `by_opponent_seed`).
- **Per match:** each final eval records `by_match` — learner-centric
  matchup label (mirror name for `same_*`; `learner_deck v opp_deck`
  for `starter_mix`; learner-element `v` opponent-element for
  `random_opus1`) with games/wins/win rate/CI95. Match tables pool
  the three seeds per (condition, arm, training opponent, eval
  opponent). This is per-matchup *evaluation*, not per-match
  fine-tuning (no adapter machinery exists and none is added).
- **Per card:** (a) `card_log_final` — PlayCard/DiscardOne code counts
  by the learner during its two last-policy final evals only (diff of
  the Phase 1 `card_log` around those evals), compared between arms;
  (b) descriptive `hand_<code>` weight ranking: mean selected
  `weights_avg` per code over the 15 G-`cards` jobs, highest/lowest.
  Card counts/weights are descriptive frequencies, not causal
  per-card win attribution; no per-game card-outcome logging is
  claimed.
- **Safety/length reporting:** per final eval — `draws`, `truncated`,
  `draw_rate`, `mean_steps`/`max_steps`, `mean_turns`/`max_turns`
  (aliases `avg_game_length_steps`/`avg_game_length_turns`), plus
  `train_draws`. The separately verified Phase 0 exception
  (`random_opus1` selected policy, draws=1 truncated=1 max_steps=5000
  in PR #87's scratch rerun) is context only; no global
  no-draws/no-truncation claim is made.

## 6. Required evidence (all before any claim)

1. Full test suite green (baseline on `4369c90`:
   1044 passed, 53 skipped, 2 xfailed) plus new Option G tests (§8 of
   the implementation: snapshot immutability/source, `w_avg` source,
   no mutation, `checkpoint_select`, same-seed reproducibility,
   paired schedules, replay, reveal no-leak, match/card outputs,
   safety fields).
2. `ruff check .` clean; `ruff format --check .` at the pre-existing
   baseline (14 files to reformat / 122 formatted) with any new files
   formatted and no repo-wide reformat; `git diff --check` clean.
3. Scratch run artifacts preserved outside the repo: 60 job JSONs,
   last + selected weights files, `raw.json`, `run_meta.json`.
4. Convergence: checkpoint curves reported (win rate after game 100,
   dips, plateau) per training-opponent group; selected-vs-last
   differences reported, not hidden.
5. Reproducibility: selected checkpoints' selection scores replayed
   exactly from saved RNG states (all 60, checkpoint games are cheap);
   one repeated tiny job bit-identical (test).
6. Safety scan of every job JSON: crashes, overflows,
   `remedy_aborted`, non-finite values counted and reported even if
   nonzero (then the gate in §1 fails).

## 7. Failure handling

If discovery during implementation shows the frozen snapshot cannot be
played paired and reproducibly with the existing learners, or any gate
item cannot be evidenced, the deliverable is marked
`PARTIAL_<reason>` with honest unverified claims — never a widened
claim. A failed primary gate (CI includes 0, or seed rule fails, or
safety nonzero) is a *successful verification with a negative result*:
report it as no verified G benefit, keep the code/protocol/results,
and stop. No seed, condition, size, opponent, or analysis change is
permitted after the run to rescue a claim.
