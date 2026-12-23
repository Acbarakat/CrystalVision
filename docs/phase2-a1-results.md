# Phase 2 Option A1: verified results and stop recommendation

> **Sub-decision mode.** Every result in this document was measured with
> `SeededSelectors(mode="deterministic")` (first legal target, which is the
> chooser's own permanent whenever both sides are legal; EX Burst and "you
> may" always yes; effect discards take Hand index 0) and the env's seeded
> random payment agent. Heuristic sub-decisions (#119) are opt-in and were not
> used; see
> [simulation.md](simulation.md#sub-decision-selectors-deterministic-random-heuristic-issue-119).

**Recommendation: stop expanding Phase 2 on current evidence.** This
document records one verification rerun (Option A1) that was run to
de-confound the merged Phase 0 and Phase 1 protocols. It verified no
card-feature benefit, no reveal benefit, and no Phase 2 benefit against
`RandomPolicy`. No Phase 2 implementation exists or is proposed here; the
conditional follow-ups in the last section each need a separate owner
choice. This is a docs-only change: no code, tests, checkpoints, or run
outputs are part of it.

## 1. Answer: is Phase 2 just experiments?

No. "Phase 2" names several different possible next phases, each of which
would need its own protocol, scope, and verification before any claim:

- **Match-specific tuning:** fine-tune a shared policy per matchup (for
  the linear-Q learner, a per-matchup weight delta; no adapter machinery
  exists today).
- **Nearest-match learning:** reuse the shared policy with a nearby deck
  embedding; k-NN over deck embeddings for analysis/warm-start (no deck
  embedding, distance, or warm-start code exists today).
- **General game learning:** one shared policy across matchups,
  conditioned on deck identity (the current 21- and 240-feature vectors
  contain no deck-conditioning feature).
- **Blend:** the design in issue #78 is explicitly one deck-conditioned
  model plus per-matchup fine-tuning, ablated against a general baseline
  — not three separate systems.
- **Reveal curriculum:** issue #78 sequences `reveal=all` pre-training →
  `persist` transfer → `forget`; PR #86 instead recommends training
  Phase 2 with `reveal=forget`. These two orderings conflict and were
  never resolved by a run (see §2).
- **Knowledge graph:** static card features first (done in Phase 1 as raw
  card-code counts), then `searches_for`/`combos_with` edges in a later
  phase, checked by ablation (no such extraction exists today).
- **Stronger opponent / self-play:** the setting where PR #86 says card
  identity might finally matter (only `RandomPolicy` exists today).
- **New ML model:** ISMCTS or masked PPO (issue #78 options; no such code
  in the learning package).

Option A1 is one small verification rerun inside this space. It tested
whether the Phase 1 card features beat `base21` under the Phase 0 BD
learner with `reveal=forget`. It found no verified benefit (§3). A1
verifies nothing about the other meanings of Phase 2 above.

### Vocabulary used below

- `checkpoint_select`: deliver the checkpoint with the best checkpoint
  eval score; its `w_avg` (saved as `weights_avg`) is the scored policy.
- `checkpoint_ema`: an EMA across checkpoints' weights. Not used here;
  verified unsafe in Phase 1 (held-out drops up to 85 points).
- `checkpoint_remedies`: the shared post-training helper in
  `extended.py` that implements selection/EMA scoring without touching
  training.
- Reveal modes reach the learner only through
  `envs/pettingzoo.opponent_hand_known` feeding one feature,
  `opp_hand_summons_x_attack`; `reveal_log`/`card_log` in the outputs
  record what was shown/played.
- `CI low` is the lower bound of the 95% Wilson interval (`CI95`);
  `pass_gate` means CI low > 0.5. `pooled` means wins/games summed over
  jobs. Phase 1 `final_eval` reports `win_rate`, `ci95`, `pass_gate`,
  `draw_rate`, and average game length (`avg_game_length_steps`,
  `avg_game_length_turns`); it does not emit `draws`, `truncated`,
  `max_steps`, `mean_steps`, or `mean_turns`, so no truncation claim is
  made here.

## 2. Protocol, scope, and what was not verified

A1 crossed two previously separate verified protocols for the first
time. Neither half alone implies the combination:

- **Phase 0 BD protocol (PR #87):** `weight_average=True`,
  `alpha=0.01`, `avg_beta=0.0001`, `gamma=0.995`, `epsilon=0.1`,
  `alpha_decay=None`, `checkpoint_select` on, `checkpoint_ema` off.
  Verified STRICT (54/54 jobs) for the 21-feature learner vs
  `RandomPolicy`, with caveats disclosed in
  `docs/phase0-convergence.md`.
- **Phase 1 card features (PR #86):** 240 features (`FEATURE_NAMES` 21 +
  216 `hand_<code>` counts + 3 deck features), verified under the older
  learner (`alpha=0.05`, `avg_beta=0.001`) vs `RandomPolicy`: no verified
  card benefit, no verified reveal benefit, `checkpoint_select` robust,
  `checkpoint_ema` unsafe.
- **A1 combination (new, tested here):** BD hyper-parameters +
  `checkpoint_select` + `reveal=forget` + Phase 1 `cards`/`base21`
  arms, init from the committed BD Phase 0 checkpoint
  `weights/phase0_linear_q_select.json` (`source: checkpoint_select`,
  `starter_mix` seed 2), vector `weights_avg` — not raw `w`.

Run specification (from the saved `run_meta.json`):

- Runner: `crystalvision.simulation.learning.phase1`, scratch output
  outside the repository (not committed).
- Conditions: `same_FFVII`, `same_FFXIII`, `same_FFX`, `starter_mix`,
  `random_opus1`. Arms: `cards`, `base21`. Learner seeds: **10, 11, 12**
  (fresh; seeds 1–9 were already used by earlier runs).
- 500 training games per job, checkpoint eval every 50 games (100
  games, opponent seed 0), held-out final eval 500 games (5 opponent
  seeds × 2 seat orders × 50), `--initial-final-eval`, 12 workers.
- `PYTHONHASHSEED=0`, `SDL_VIDEODRIVER=dummy`. Code commit
  `28682719b743ac3689bdf1f50631e7521aa407d0` (tree
  `b9dca3be22e4c37f7711eeead4403ddeceb6ee63`), the merged `main` after
  PR #87 (`e4b94f3`) and PR #86 (`2868271`).
- Pre-registered decision rule (written before the run): a card benefit
  is claimed only if pooled checkpoint-selected `cards − base21` has a
  95% CI excluding 0 and the cards arm is ahead in at least 2 of 3 seeds
  per condition on average, with 0 crashes / 0 overflows / 0 non-finite
  values and green tests/lint. The seed for any delivered checkpoint
  would be picked by checkpoint `selection_win_rate`, never by the
  held-out score. No checkpoint from this run is committed.

Not verified by A1: `reveal=persist` under BD (never run; under PR #86
it was indistinguishable from `forget` for the single reveal feature),
init from a 240-feature checkpoint (Option A2; the Phase 1 init loader
accepts only 21-feature files), any non-`RandomPolicy` opponent, and
every other Phase 2 meaning in §1.

## 3. Verified results

Checkpoint-selected policies on the held-out final eval (500 games/job):

| Arm | Pooled | Win rate | 95% CI | CI low >50% | CI low >76.8% |
| --- | --- | --- | --- | --- | --- |
| cards | 6853/7500 | 0.9137 | [0.9072, 0.9199] | 15/15 | 15/15 |
| base21 | 6846/7500 | 0.9128 | [0.9062, 0.9190] | 15/15 | 15/15 |

Last policies are similar (cards 6874/7500 = 0.9165; base21 6887/7500 =
0.9183; CI low >76.8% in 15/15 each) but are not the deliverable under
the protocol. Selection vs last under BD is −0.28 points (cards) and
−0.55 points (base21) on average: insurance, not a gain.

**Headline comparison.** Pooled `cards − base21` (selected):
**+0.09 points**, 95% CI **[−0.81, +0.99] points — includes 0**
(unpaired, the conservative PR #86 method; the paired seed-level CI
[−1.09, +1.27] also includes 0). The cards arm is ahead in 7/15
(condition, seed) pairs, and only 2/5 conditions have it ahead in at
least 2/3 seeds. Both statistical criteria of the pre-registered rule
fail, so the verdict is **no verified card benefit** under
BD + `reveal=forget` + `checkpoint_select` vs `RandomPolicy`.

Per condition (selected, pooled over seeds 10–12):

| Condition | cards | base21 | Diff (pts) | Seeds cards ahead |
| --- | --- | --- | --- | --- |
| starter_mix | 0.9180 | 0.8953 | +2.27 | 3/3 |
| same_FFX | 0.9007 | 0.8847 | +1.60 | 2/3 |
| same_FFVII | 0.9227 | 0.9247 | −0.20 | 1/3 |
| same_FFXIII | 0.9313 | 0.9380 | −0.67 | 0/3 |
| random_opus1 | 0.8960 | 0.9213 | −2.53 | 1/3 |

Seat split (selected, pooled): cards first 0.9235 / second 0.9040;
base21 first 0.9216 / second 0.9040. Average game length (selected
final eval): cards 73.69 steps / 16.90 turns; base21 75.24 steps /
16.92 turns (Phase 1 reports averages only; no max is emitted).

Context, not a controlled comparison: PR #86's `forget500` run (old
learner, seeds 1–3, old-learner init, EMA also scored) gave cards −
base21 = −1.24 points under selection. A1 differs in learner
hyper-parameters, init, seeds, and remedies, so the change in the
difference is not an effect estimate. A1 is consistent with PR #86's
conclusion: against `RandomPolicy`, card features add nothing
measurable, now also under BD + `reveal=forget`.

## 4. Safety, reproducibility, tests, and artifacts

Counted from the saved job JSONs (30 jobs):

- Crashes **0**, action-space overflows **0**, remedy-aborted games
  **0**, non-finite values **0** (recursive scan of every job file).
- Training draws **0** (`train_draws`); final-eval and selected
  `draw_rate` **0.0** in every job. Phase 1 emits no `truncated`
  field, so nothing is claimed about truncation.
- Checkpoint curves are flat under BD: 0 dips ≤0.30 after game 100
  (minimum checkpoint win rate after game 100 is 0.74), plateau in
  30/30 jobs. The untouched init already pools 6747/7500 = 0.900, so
  these runs mostly confirm the BD Phase 0 policy transfers into the
  Phase 1 harness; they do not show new learning.
- `reveal_log` under `reveal=forget`: 0 known opponent-Hand cards for
  the cards arm, as expected.

Artifacts (scratch, outside the repo, not committed): 30 per-job JSON
files, 30 `.weights.json`, 30 `.select.weights.json` (each loads via
`Phase1LinearQAgent.load`/`Base21Agent.load`, carries `weights` and
`weights_avg`, `scored_with: weights_avg`, and provenance: `condition`,
`seed`, `arm`, `commit`, `selection_win_rate`, `after_games`,
`final_eval`, `init`), plus `raw.json` and `run_meta.json` recording
args, commit, and `PYTHONHASHSEED=0`. Each checkpoint also records its
`eval_weights` per checkpoint. Known Phase 1 provenance gaps remain:
job output has no `eval_spec`, and Phase 1 selection files carry no
`selection_rng_state`, so a Phase 1 checkpoint replays only to within
~1 game (as in PR #86), unlike Phase 0's exact replay.

An earlier interrupted attempt at this run (first a wrong CLI flag
`--avg_beta`, then a killed corrected invocation) left only a
`run_meta.json` matching this specification plus an empty log. It was
preserved and the directory was reused with `--resume`; no output was
reset, deleted, or rewritten.

Tests and lint on the same tree (`2868271`), before and after the run:
full suite **1044 passed, 53 skipped, 2 xfailed**; `ruff check .`
clean; `ruff format --check .` shows the pre-existing baseline of 14
files to reformat / 122 formatted (untouched); `git diff --check`
clean. For reference, the Phase 0 convergence evidence behind BD is
54/54 STRICT in PR #87, with one disclosed exception in the merged
scratch rerun: a checkpoint-selected `random_opus1` policy with
`draws=1, truncated=1, max_steps=5000` (last-policy evals there are
0/0), which is why no global no-draws/no-truncation claim is made
anywhere in this line of work.

## 5. Corrections and nomenclature

- The relevant merged PRs are **PR #87** (Phase 0 BD protocol,
  `e4b94f3`) and **PR #86** (Phase 1, `2868271`), merged in that order
  onto `main` at tree `b9dca3be…`. There is no PR #26 in this history;
  earlier shorthand mentioning it was wrong and is not relied on here.
- PR #86's Phase 1 learner was the old stabilised settings
  (`alpha=0.05`, `avg_beta=0.001`), not BD; BD was verified only for
  Phase 0. A1 is the first BD + Phase 1 cards run with
  `reveal=forget`, and it is reported here as scratch evidence, not as
  a merged protocol. Phase 1 CLI defaults remain the old learner.
- `checkpoint_ema` (0.25) stays off: verified unsafe in Phase 1. The
  delivered policy form, if one is ever committed from a future run, is
  the checkpoint-selected `weights_avg`, picked by selection score.

## Recommendation and conditional follow-ups

**Stop expanding Phase 2 on current evidence.** Retain the verified
baseline: Phase 0 BD + `checkpoint_select` (PR #87) and Phase 1 as
merged (PR #86), with `reveal=forget` as the no-cost default and card
features kept only for a setting that needs card identity.

Each item below is a separate owner choice requiring its own protocol,
tests, and run; none is authorised or claimed here:

- **A2:** continue training from the committed 240-feature Phase 1
  checkpoint `weights_avg` (needs a small init-loader extension plus
  tests).
- **B:** issue #78's `persist` transfer — expected to be a no-op without
  a richer reveal feature than the current single
  `opp_hand_summons_x_attack`.
- **C:** match-specific fine-tuning per matchup, ablated against the
  general A1 baseline.
- **D:** nearest-match learning (deck embedding + distance + warm-start
  rule + held-out decks).
- **E:** general deck-conditioned learning (new conditioning features +
  leave-one-condition-out evaluation).
- **F:** the issue #78 blend (E first, then C; D as analysis only).
- **G (conditional recommendation):** if the owner wants to find where
  card features matter, train/evaluate against a stronger opponent or
  frozen self-play policy instead of `RandomPolicy` — the one setting
  PR #86 and A1 both leave open, and the one where card identity could
  plausibly pay off.
- **H:** knowledge-graph edges (`searches_for`/`combos_with`) as new
  features, ablated against the 240-feature baseline.
- **I:** a new ML model (ISMCTS, masked PPO), gated on cloning and
  throughput work.

Until one of these is chosen and pre-registered, Phase 2 remains a
design space, not an experiment already run — and A1's verified answer
for its corner of that space is: no benefit.
