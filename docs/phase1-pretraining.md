# Phase 1: pre-training with hand/deck card features

> **Sub-decision mode.** Every result in this document was measured with
> `SeededSelectors(mode="deterministic")` (first legal target, which is the
> chooser's own permanent whenever both sides are legal; EX Burst and "you
> may" always yes; effect discards take Hand index 0) and the env's seeded
> random payment agent. Heuristic sub-decisions (#119) are opt-in and were not
> used; see
> [simulation.md](simulation.md#sub-decision-selectors-deterministic-random-heuristic-issue-119).

Phase 1 extends the Phase 0 linear-Q learner ([phase0-linear-q.md](phase0-linear-q.md))
with card-identity features and trains it with reveal modes, starting from Phase 0
weights.

**Status (2026-12-09, branch `Acbarakat/phase1-pretraining` on `505d8c4`).**
Re-verified with five full runs: 150 jobs of 500 training games each.

* **Pass gate (CI low > 50%):** met by 148 / 150 last policies and 150 / 150
  checkpoint-selected policies.
* **Card features: no verified benefit** against RandomPolicy. Under checkpoint
  selection, cards − base21 is −2.1 to −0.2 points in all five runs.
* **Reveal: no verified benefit.**
  * reveal=all vs forget: +0.4 points under selection (not significant), −7.3 points
    for the last policy.
  * The trained policy does not use the reveal feature: zeroing it changes 3 of 7,500
    held-out wins.
  * `persist` shows 3.8% of the opponent's Hand and is effectively `forget` for these
    features.
* **Checkpoint selection is the robust remedy:** 0.904–0.927 pooled, CI low > 76.8% in
  149 / 150 jobs. **Checkpoint EMA 0.25 is not safe here:** held-out drops of up to
  85 points.
* **Training convergence: PARTIAL**, as in Phase 0.
* **For Phase 2:** load the checkpoint-selected `weights_avg` and train with
  `reveal=forget`. The general-deck pick is committed as
  `weights/phase1_cards_random_opus1_select.json`.

## What Phase 1 runs

* **Learner.** `LinearQAgent` (every-visit Monte Carlo), with Phase 0's stabilised
  settings: α 0.05, γ 0.995, ε 0.1, `weight_average=True` with `avg_beta=0.001`,
  no `alpha_decay`. Greedy play scores with the EMA `w_avg`.
* **Arms.**
  * `cards`: 240 features. They are the 21 Phase 0 features, then 216 `hand_<code>`
    counts (one per Opus I code, /3), then 3 deck features.
  * `base21`: the same run with only the 21 Phase 0 features. It is the control for
    what the card features add.
* **Hand block.** The counts describe the Hand *after* the action. `PlayCard` and
  `DiscardOne` remove the chosen card, so this block is how a linear Q picks which card
  to play or keep. For every other action it equals the current Hand and only carries
  state value.
* **Deck features.**
  * `my_deck_frac` and `opp_deck_frac` (cards left / 50).
  * `opp_hand_summons_x_attack`: the number of Summons in the opponent's Hand that the
    seat may know under its reveal mode (`envs.pettingzoo.opponent_hand_known`), / 5.
    It is set on attack-type actions only (`Attack`, `PartyAttack`, `PartyStart`,
    `PartyAdd`, `PartyDeclare`), and it is the **only** feature through which
    opponent-Hand knowledge reaches the policy.
* **Reveal modes** (both seats use the same one):
  * `forget`: no opponent-Hand knowledge.
  * `persist`: the cards the engine records as legally seen and still in that Hand
    (`HiddenZone.known_to`, CR 7.4). Examples are searched cards (revealed to all) and
    "look at your opponent's hand" effects.
  * `all`: the whole opponent Hand.
* **Schedule.** 5 conditions (`same_FFVII`, `same_FFXIII`, `same_FFX`, `starter_mix`,
  `random_opus1`) × 2 arms × 3 learner seeds × 500 training games against
  `RandomPolicy`.
  * A greedy checkpoint eval every 50 games: 100 games, opponent seed 0, both seat
    orders.
  * A final eval: 500 games, 5 opponent seeds × 2 seat orders × 50 games.
  * The untouched init also gets the final eval (`--initial-final-eval`).
  * The game seeds are the same as Phase 0 `extended`, so evals are comparable across
    runs and modes.

## Which Phase 0 weights Phase 1 starts from

The 2026-12-09 Phase 1 run started from the **raw** `w` of the stale Phase 0 file
`run3/stabilized500_wa/same_FFXIII-seed1.json`. Phase 0 scored that job at 0.844, but
with `w_avg`, which the file did not save. The raw `w` scores only 0.63–0.65 as an
init, so that run did not start from the 0.844 policy.

`phase1.py` now reads a chosen vector, records where it came from and refuses a
silent fallback:

* `--init` defaults to the committed `weights/phase0_linear_q_w_avg.json`, and
  `--init-vector` defaults to `weights_avg`. A file without the requested vector is an
  error; `--init-vector weights` reads the raw `w`.
* `w` and `w_avg` both start from the chosen vector. The 219 card weights start at 0.
* Every result and saved weights file records the init `path`, `vector` and the
  source file's `source`, `condition`, `seed`, `commit` and `final_eval`.

Three candidate inits, all checked on the current code:

| Init | What it is | Evaluated policy? | Verified on this branch |
| --- | --- | --- | --- |
| `weights/phase0_linear_q_w_avg.json`, `weights_avg` (**default**) | Committed canonical checkpoint: `starter_mix` seed 1 of the Phase 0 final verification (`5bca246`), 377 / 500 = 0.754 | Yes | `starter_mix` base21 init eval 376 / 377 / 377 (tie-break seeds 1 / 2 / 3), as the Phase 0 doc reports |
| `phase0-final500/same_FFXIII-seed1.json`, `weights_avg` (not committed) | The same job as the original Phase 1 init: its raw `w`, final eval and checkpoint curve are identical to the run3 file, and it also saved the `w_avg` its final eval scored | Yes | `same_FFXIII` init eval 411 / 416 / 413 (seeds 1 / 2 / 3), not the saved 422 (0.844); see [Starting from the 0.844 policy](#starting-from-the-0844-policy) |
| `run3/.../same_FFXIII-seed1.json`, `weights` (original run) | Raw `w` only | **No** | Reproduction run below |

The default is the committed file because it lives in the repository, carries its own
provenance and reproduces its evaluated score. It is not the strongest Phase 0 job
(it is one of two jobs below the 76.8% bar). It also starts on a different deck
(`starter_mix`) than the original run (`same_FFXIII`).

## Code on this branch

* `learning/phase1_features.py`: the 240-entry featurizer. `ATTACK_ACTIONS` names
  the actions that carry `opp_hand_summons_x_attack`.
* `learning/phase1.py`: the runner. It was carried over from the 2026-12-09 run
  (first commit), then changed:
  * The init loader with provenance (see above).
  * Every checkpoint keeps the raw `w` (`weights`) and the weights its greedy eval
    scored with (`eval_weights`, which is `w_avg`).
  * `--checkpoint_select` and `--checkpoint_ema RATE` are Phase 0's opt-in remedies.
    The logic now lives in one helper, `extended.checkpoint_remedies`, which both
    runners call; `extended.job`'s output is unchanged (its test still passes). The
    remedies run after training and change neither training nor `final_eval`, which a
    unit test checks.
  * Saved weights files, all loadable with `Phase1LinearQAgent.load` (cards) or
    `LinearQAgent.load` (base21):
    * `<job>.weights.json` holds the final state.
    * `<job>.select.weights.json` holds the selected checkpoint's raw `w` and
      `w_avg`.
    * `<job>.ema.weights.json`: `weights_avg` is the scored checkpoint EMA, and
      `weights` is the same EMA over the checkpoints' raw `w`.
    * Each file records `checkpoint`, `after_games`, `scored_with: "weights_avg"`, its
      held-out `final_eval`, the condition, arm, seed, reveal mode, init provenance and
      the commit (with `-dirty` if tracked files had uncommitted changes).
  * `reveal_log` counts, per train or eval bucket:
    * how much of the opponent's Hand the seat's reveal mode shows;
    * how often a Summon is known;
    * how often `opp_hand_summons_x_attack` is *live*: a Summon is known and the legal
      actions mix attack-type and other actions. Only then can the feature change the
      cards arm's choice.
  * `run_meta.json` records the arguments, commit and `PYTHONHASHSEED`. The default
    seeds are now 1 2 3.
* `learning/linear_q.py`: `LinearQAgent.feature_names()` drives `weights_dict`,
  `weights_avg_dict`, `save` and `load`, so the 240-feature learner saves and restores
  both vectors through the same code. Phase 0 behaviour is unchanged.
* `weights/phase1_cards_random_opus1_select.json`: the Phase 1 checkpoint (see
  [Saved checkpoint](#saved-checkpoint)).
* `tests/test_simulation_phase1.py` (13 tests) covers:
  * the feature layout and played-card removal;
  * the Summon feature under `all` / `persist` (partial reveal, look at hand, a card
    leaving the Hand) / `forget`;
  * save / load and the schema checks;
  * the init choice, and that a missing vector is an error;
  * the checkpoint weights;
  * that the remedies leave training unchanged, and the select / EMA files;
  * that base21 is independent of the reveal mode, and the `reveal_log` invariants;
  * that the cards arm starts as exactly the Phase 0 policy;
  * that the committed Phase 1 checkpoint loads both vectors.

## Runs (2026-12-09, commit `40633e6`)

Every run uses 5 conditions × 2 arms × 3 seeds = 30 jobs and 500 training games, with
`--initial-final-eval --checkpoint_select --checkpoint_ema 0.25`, `PYTHONHASHSEED=0`
and 12 workers. Each job plays about 4,600 games (training, 11 checkpoint evals, final
eval, init eval and the two remedies), about 690,000 games in all. Across training,
evals and remedies there were 0 crashes and 0 action-space overflows. There were 0
draws in the 75,000 training games and 2 in the 75,000 final-eval games.

| Run | Init | Reveal | Wall time |
| --- | --- | --- | --- |
| `all500` | committed `weights_avg` | all | 19.7 min |
| `forget500` | committed `weights_avg` | forget | 19.4 min |
| `persist500` | committed `weights_avg` | persist | 22.1 min |
| `repro_original_all500` | run3 `same_FFXIII` seed 1, raw `w` (the original run's init) | all | 16.8 min |
| `ffxiii_wavg_all500` | `phase0-final500` `same_FFXIII` seed 1, `weights_avg` (Phase 0's evaluated policy, saved as 0.844) | all | 18.0 min |

### Re-verification on latest `main`

* **The port is faithful.** With the original init, 24 / 30 jobs reproduce the
  2026-12-09 run bit-for-bit: final eval and the whole checkpoint curve. Those 24 are
  every starter-deck job (`same_*`, `starter_mix`).
  * The 6 `random_opus1` jobs differ, as expected: Phase 0's payment-order fix
    (`f963932`, after the original run) changed which random-deck games are played.
  * Their init evals still match exactly.
* **The default init reproduces Phase 0.** `starter_mix` base21 init eval is 376 / 377
  / 377 for tie-break seeds 1 / 2 / 3. The Phase 0 doc reports 377, or 376 with seed 1.
* **The cards arm starts as exactly the Phase 0 policy.** Its init eval equals base21's
  in 15 / 15 pairs in every run.
* **base21 ignores the reveal mode.** Its 15 jobs are bit-identical across all,
  persist and forget (main path, weights included), which is the control that nothing
  but the reveal feature differs between modes. A unit test checks this too.
* Seat split: within 16 points in every job (the widest is base21 `same_FFX`), and
  within 8 points for the cards arm.

## Results

All numbers are held-out final evals: 500 games per job, means over 3 seeds or
15 jobs. "Last" is the end-of-training policy, scored with `w_avg`. "Select" and
"EMA" are the remedies, scored on the same held-out games.

| Run / arm | Init | Last | Select | EMA | CI low > 76.8% (last / select / EMA) | Jobs with a checkpoint ≤ 30% after game 100 | Mean checkpoint after game 100 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `all500` cards | 0.760 | 0.803 | 0.909 | 0.850 | 10 / 15 / 14 | 4 / 15 | 0.794 |
| `forget500` cards | 0.760 | 0.876 | 0.905 | 0.875 | 13 / 14 / 13 | 1 / 15 | 0.815 |
| `persist500` cards | 0.760 | 0.876 | 0.915 | 0.877 | 13 / 15 / 13 | 1 / 15 | 0.819 |
| base21, any mode (identical) | 0.760 | 0.883 | 0.917 | 0.887 | 14 / 15 / 15 | 3 / 15 | 0.792 |
| `repro_original_all500` cards | 0.642 | 0.848 | 0.922 | 0.898 | 12 / 15 / 15 | 2 / 15 | 0.839 |
| `repro_original_all500` base21 | 0.642 | 0.842 | 0.927 | 0.851 | 12 / 15 / 13 | 5 / 15 | 0.817 |
| `ffxiii_wavg_all500` cards | 0.807 | 0.864 | 0.904 | 0.891 | 12 / 15 / 15 | 4 / 15 | 0.803 |
| `ffxiii_wavg_all500` base21 | 0.807 | 0.813 | 0.925 | 0.901 | 12 / 15 / 14 | 8 / 15 | 0.763 |

Pass gate (CI low > 50%): every last policy passes except two, each after a late
collapse:

* `all500` cards `same_FFVII` seed 1, which ends at 0.382;
* `ffxiii_wavg_all500` base21 `same_FFX` seed 1, which ends at 0.032 (its selected
  checkpoint scores 0.938).

Every selected policy passes. The original run had 30 / 30.

Per condition, last policy (selected policy in brackets):

| Condition | `all500` cards | `forget500` cards | `persist500` cards | base21 | repro cards | repro base21 |
| --- | --- | --- | --- | --- | --- | --- |
| same_FFVII | 0.702 (0.910) | 0.883 (0.923) | 0.883 (0.923) | 0.881 (0.923) | 0.932 (0.941) | 0.877 (0.925) |
| same_FFXIII | 0.825 (0.946) | 0.929 (0.951) | 0.929 (0.951) | 0.928 (0.943) | 0.733 (0.952) | 0.896 (0.961) |
| same_FFX | 0.839 (0.881) | 0.811 (0.881) | 0.811 (0.881) | 0.814 (0.871) | 0.798 (0.921) | 0.797 (0.919) |
| starter_mix | 0.793 (0.903) | 0.885 (0.910) | 0.885 (0.910) | 0.896 (0.924) | 0.875 (0.895) | 0.797 (0.918) |
| random_opus1 | 0.858 (0.906) | 0.873 (0.858) | 0.872 (0.910) | 0.896 (0.925) | 0.902 (0.901) | 0.845 (0.913) |

### Card features (cards − base21, same run)

| Run | Last | Select | EMA |
| --- | --- | --- | --- |
| `all500` | −7.9 [−9.1, −6.8], 2 / 15 seeds positive | −0.8 [−1.7, +0.1], 7 / 15 | −3.7 |
| `forget500` | −0.7 [−1.7, +0.4], 6 / 15 | −1.2 [−2.2, −0.3], 6 / 15 | −1.2 |
| `persist500` | −0.7 [−1.7, +0.3], 6 / 15 | −0.2 [−1.1, +0.7], 6 / 15 | −1.1 |
| `repro_original_all500` | +0.6 [−0.6, +1.7], 8 / 15 | −0.5 [−1.4, +0.3], 6 / 15 | +4.7 |
| `ffxiii_wavg_all500` | +5.1 [+3.9, +6.3], 8 / 15 | −2.1 [−3.0, −1.2], 2 / 15 | −1.0 |

Points, pooled over 7,500 games per arm. The intervals are unpaired normal
approximations, which are conservative because both arms play the same eval games.

* **No verified benefit from the card features on latest `main`.** Under checkpoint
  selection the cards arm is level with or below base21 in all five runs (−2.1 to
  −0.2 points). Its last policy is ahead only where base21's run happened to end in a
  dip: `ffxiii_wavg_all500` +5.1, with base21 `same_FFX` seed 1 ending at 0.032.
* The original finding, that cards help on varied decks (`starter_mix`,
  `random_opus1`, `same_FFVII`), reproduces only for the **last policy from the
  original raw-`w` init**: in the repro, +7.8, +5.7 and +5.5 points. It goes away
  under selection (−2.3, −1.3 and +1.6), and with the `weights_avg` init the cards
  arm is below base21 on `starter_mix` and `random_opus1` in every mode.
* The cards arm wins in fewer turns in every run:
  * 16 against 24 for base21 from the original init, as the original report said;
  * 16 against 20 from the `same_FFXIII` `weights_avg`;
  * 19–20 against 21 from the committed init.

### Reveal modes

**What each mode actually shows** (`reveal_log`, cards arm, training decisions; eval
is the same within 0.3 points):

| Mode | Share of opponent-Hand cards known | Decisions with a known Summon | Decisions where `opp_hand_summons_x_attack` is live |
| --- | --- | --- | --- |
| all | 100% | 8.8% | 2.9% (10,815 / 374,866) |
| persist | 3.8% | 0.02% | 0.01% (32 / 373,671) |
| forget | 0% | 0% | 0% |

**Comparisons** (cards arm, same init and eval games; points, with seeds positive out
of 15):

| | Last | Select | EMA | Mean checkpoint after game 100 |
| --- | --- | --- | --- | --- |
| all − forget | −7.3 [−8.4, −6.1], 2 / 15 | +0.4 [−0.5, +1.4], 6 / 15 | −2.5, 9 / 15 | −2.1, 7 / 15 |
| persist − forget | −0.0, main path identical in 12 / 15 jobs | +1.0 [+0.1, +2.0], 1 / 15 | +0.2 | +0.3 |
| all − persist | −7.3 [−8.4, −6.1], 2 / 15 | −0.6 [−1.5, +0.3], 5 / 15 | −2.7 | −2.5, 6 / 15 |

**Does the trained policy use the reveal feature?** No. `tools/ablate_summons.py`
re-scored every `all500` cards policy on the held-out games, once as trained and once
with the `opp_hand_summons_x_attack` weight set to 0:

* final policies: 6,030 against 6,033 wins out of 7,500;
* selected policies: 6,819 against 6,816 wins;
* no job moves by more than 6 / 500.

The learned weight is small: −0.010 to +0.044, mean +0.014. It is mostly positive, so
a known Summon in the opponent's Hand slightly *favours* attacking, not holding back.

**Verdict: no reveal benefit is verified.**

* **reveal=all does not help.**
  * With checkpoint selection it is level with forget.
  * Its last policy is 7.3 points *worse*, but that gap is mostly two or three runs that
    ended inside a collapse (`same_FFVII` seed 1 at 0.382, `same_FFXIII` seed 1 at
    0.724). On the mean checkpoint it is −2.1 points, with 7 / 15 seeds positive.
  * Since the trained policy does not use the feature, the difference comes from the
    training trajectory: the extra non-zero feature changes every Monte Carlo update on
    attack decisions. It does not come from using the information.
  * The `same_FFVII` and `same_FFXIII` mirrors lose most (−7 and −9 points on the mean
    checkpoint).
* **persist is effectively forget for this feature.** It reveals 3.8% of the
  opponent's Hand (searched cards and look-at-hand effects). A Summon is almost never
  among them, so 12 / 15 jobs are bit-identical to forget. Only three `random_opus1`
  jobs differ, and the +1.0 under selection comes from one of them
  (`random_opus1` seed 1: 0.918 against 0.762).
* **The reveal weakness is the feature, not the mode.** Under all, the opponent's whole
  Hand is visible in every decision, but one Summon count gated on attack actions is
  live in only 2.9% of decisions, and the learner leaves it near 0.

### Checkpoint selection and checkpoint EMA

| Run / arm | Select − last | Select below last | Selection optimism (checkpoint − held-out) | EMA − last: mean (worst) | EMA below last |
| --- | --- | --- | --- | --- | --- |
| `all500` cards | +10.6 | 0 / 15 | +0.1 | +4.7 (−32.0) | 2 / 15 |
| `forget500` cards | +2.9 | 2 / 15 | +1.5 | −0.1 (−3.4) | 9 / 15 |
| `persist500` cards | +3.9 | 1 / 15 | +0.9 | +0.1 (−3.4) | 8 / 15 |
| base21 (any mode) | +3.4 | 3 / 15 | +0.3 | +0.5 (−8.2) | 9 / 15 |
| repro cards | +7.4 | 2 / 15 | +2.4 | +5.0 (−4.4) | 7 / 15 |
| repro base21 | +8.5 | 1 / 15 | +2.0 | +0.8 (−85.0) | 1 / 15 |
| `ffxiii_wavg_all500` cards | +4.0 | 2 / 15 | +2.7 | +2.7 (−3.8) | 3 / 15 |
| `ffxiii_wavg_all500` base21 | +11.2 | 3 / 15 | +2.0 | +8.8 (−2.6) | 5 / 15 |

* **Checkpoint selection is the remedy to use.**
  * It is the best or level-best delivered policy in every run: 0.904–0.927 pooled.
  * It meets the 76.8% bar in 15 / 15 jobs per arm in every run except `forget500`
    cards (14 / 15: `random_opus1` seed 1 picked a 0.762 checkpoint).
  * Its checkpoint score overstates the held-out score by only 0.1–2.7 points.
* **Checkpoint EMA (rate 0.25, not tuned) is not safe here.** It never dips on the
  checkpoint games, but its held-out score can collapse:
  * `all500` cards `same_FFXIII` seed 1: 0.404 against 0.724 for the last policy.
    Three late bad checkpoints (0.20, 0.35, 0.63) pull the EMA down.
  * repro base21 `same_FFXIII`: one job scores 85 points below its last policy.
  * Averaging the weights of a good and a collapsed linear policy does not give an
    average policy.
  * Phase 0 saw the EMA at most 3.2 points below the last policy; Phase 1 does not keep
    that bound.
* Neither remedy changes training: the dips are still there.

### Convergence

Still **PARTIAL**.

* Jobs with a checkpoint at or below 30% after game 100:
  * `all500`: cards 4 / 15, base21 3 / 15;
  * `forget500` and `persist500` cards: 1 / 15;
  * repro: cards 2 / 15, base21 5 / 15;
  * `ffxiii_wavg_all500`: cards 4 / 15, base21 8 / 15.
* Plateau (last 4 checkpoints within 0.15 and all above 0.5): 5–9 / 15 for the raw
  curve and 14–15 / 15 for the EMA curve.
* The original report's exit-condition picture holds:
  * the plateau above 76.8% is partly met;
  * "improving over the last 100 games" is mixed (3–11 / 15);
  * the fail flag (mean checkpoint after game 300 below 70%) trips in 1–2 jobs per arm.

### Starting from the 0.844 policy

`ffxiii_wavg_all500` starts from the `weights_avg` that belongs to the original Phase 1
init (`phase0-final500/same_FFXIII-seed1.json`).

* **The init is not quite 0.844.** Its `same_FFXIII` init eval is 411 / 416 / 413 of
  500 (tie-break seeds 1 / 2 / 3).
  * Replayed with Phase 0's own `extended.greedy_eval` and fresh tie-break seeds 1–4,
    the vector gives 411 / 416 / 413 / 413.
  * The saved 422 / 500 (0.844) also depended on the Phase 0 learner's tie-break RNG
    state at the end of training, which no file saves.
  * In the mirror decks, duplicate cards make equal Q values common, so the tie-break
    matters more there than for `starter_mix`, where the committed file replays within
    one game.
  * Across all conditions this init scores 0.807, against 0.642 for the raw `w`.
* **A better init does not give a better trained policy.** Selected policies:
  * cards 0.904 against 0.922 from the raw-`w` init;
  * base21 0.925 against 0.927.

  Across all runs the selected policies land at 0.904–0.927 from inits of 0.642, 0.760
  and 0.807.
* **The original `same_FFXIII` cards weakness was the last policy.** It is 0.904 here
  (0.733 in the original run). Under selection, cards is 0.903 against base21's 0.935
  on that deck.

## The original Phase 1 findings, re-checked

| Original finding (2026-12-09 report) | Status on latest `main` |
| --- | --- |
| 30 / 30 runs pass the gate | Reproduced for the original init (repro 30 / 30). From the committed `weights_avg`: 29 / 30 under all (one late collapse), 30 / 30 under forget and persist. From the `same_FFXIII` `weights_avg`: 29 / 30. Selected policies: 150 / 150 |
| Cards 0.837 vs base21 0.834 overall | The 24 starter-deck jobs reproduce bit-for-bit. With the 6 re-run `random_opus1` jobs the repro gives 0.848 vs 0.842. Not the case from the `weights_avg` init: 0.803 vs 0.883 under all, 0.876 vs 0.883 under forget / persist |
| Cards help where the deck varies (`starter_mix`, `random_opus1`, `same_FFVII`) and hurt on `same_FFXIII` | Only for the last policy from the raw-`w` init. Under checkpoint selection the cards arm is level with or below base21 overall in every run. Per condition it is −6.7 to +1.6 points from base21, and no gain excludes 0 |
| Cards collapse less (2 / 15 vs 6 / 15 runs below 30%) | Mixed: repro 2 vs 5, `all500` 4 vs 3, forget / persist 1 vs 3 |
| Reveal-specific signal weak; `opp_hand_summons_x_attack` small and mostly positive | **Confirmed and sharpened.** Weight −0.010 to +0.044. Zeroing it moves the held-out wins by 3 / 7,500, so the trained policy does not use it. reveal=all brings no benefit over forget, and its last policy is worse |
| The Phase 0 checkpoint is not the 0.844 policy; no Phase 0 file reproduces 0.844 | First half confirmed: the raw `w` init scores 0.641 on `same_FFXIII`. Second half no longer true: `phase0-final500/same_FFXIII-seed1.json` holds the matching `weights_avg` (same raw `w`, same final eval). Replayed with fresh tie-break seeds, that vector scores 411–416 / 500 (0.822–0.832), because the saved 0.844 also used the learner's unsaved tie-break RNG state. Starting from it: cards 0.864 / base21 0.813 (last), 0.904 / 0.925 (selected) |
| Stability is the main problem; checkpoints swing hard | Confirmed: dips in 1–8 / 15 jobs per arm and run |
| Recommendation: checkpoint selection or EMA | Selection verified as the robust remedy. EMA 0.25 is **not** safe in Phase 1 (held-out drops of 32 and 85 points) |
| Recommendation: run a `--reveal forget` control | Done, plus persist |
| Weights for Phase 2: cards `weights_avg` for the varied decks, base21 / cards seed 3 for `same_FFXIII` | Superseded below: the original files came from the raw-`w` init and the last policy |

## Recommendations for Phase 2

**Verified by these runs:**

1. **Deliver the checkpoint-selected policy, not the last one.** Use
   `--checkpoint_select` and load the `weights_avg` of `<job>.select.weights.json`. Pick
   the seed by its checkpoint score (`selection_win_rate`), never by the held-out score.
2. **Do not use checkpoint EMA 0.25 in Phase 1 / Phase 2 without a guard.** It can fall
   far below the last policy.
3. **Train with `reveal=forget`** (or `persist`, which is equivalent for these features).
   reveal=all brings no measured benefit, and its last policy is less stable.
4. **Use a `weights_avg` init, not a raw `w`.** It is the policy Phase 0 evaluated.
   The committed file replays its score within one game; the `same_FFXIII` one replays
   within 6–11 games because of tie-breaks. Do not expect a better init to give a
   better trained policy: selected policies reach 0.904–0.927 from inits of 0.64–0.81.
5. **The card features do not beat base21 against RandomPolicy.** Keep them only if
   Phase 2 needs card identity (a stronger opponent or self-play). Do not expect a gain
   against RandomPolicy.

**Weights to carry into Phase 2.** These are the `forget500` cards arm's selected
checkpoints, with the seed picked by checkpoint score:

| Condition | File (`phase0-runs/phase1-pretraining/forget500/`) | Checkpoint | Held-out (CI) |
| --- | --- | --- | --- |
| random_opus1 | `random_opus1-cards-seed3.select.weights.json` (**committed** as `weights/phase1_cards_random_opus1_select.json`) | game 100 | 0.928 [0.902, 0.948] |
| same_FFVII | `same_FFVII-cards-seed3.select.weights.json` | game 250 | 0.952 [0.930, 0.968] |
| same_FFXIII | `same_FFXIII-cards-seed1.select.weights.json` | game 250 | 0.972 [0.954, 0.983] |
| same_FFX | `same_FFX-cards-seed1.select.weights.json` | game 100 | 0.910 [0.882, 0.932] |
| starter_mix | `starter_mix-cards-seed2.select.weights.json` | game 500 | 0.920 [0.893, 0.941] |

For a 21-feature learner, the base21 equivalents (identical in every mode) score
0.892–0.964 held-out. The `random_opus1` file is committed because it is the most
general condition, trained on fresh random two-element Opus I decks.

**Inferred, not tested here:**

* A reveal benefit needs a richer reveal feature before it is worth claiming. Options:
  * known opponent Forwards' and Summons' effect on the attack or block outcome
    (e.g. the power swing a known Summon could cause);
  * known opponent Hand counts per card type or code, gated on attack and block
    decisions;
  * an ablation like `tools/ablate_summons.py` to show the policy actually uses the
    feature.
* `persist` is the right mode once such a feature exists. It is rules-accurate, but
  today it reveals only 3.8% of the opponent's Hand.
* The dips are a learner property (see Phase 0). A lower α, TD(λ) or a stronger opponent
  needs fresh full runs, and selection only hides the dips in the delivered weights.

## Saved checkpoint

`crystalvision/simulation/learning/weights/phase1_cards_random_opus1_select.json` holds
the `forget500` `random_opus1` cards seed 3 checkpoint, selected after 100 of 500
training games. It is the selection file exported unchanged, except that the init path
is made repository-relative and `source` is added.

* It carries the 240 feature names, `weights` (raw `w`), `weights_avg` (the scored
  policy), the hyperparameters and provenance: condition, arm, seed, reveal mode,
  `after_games`, `selection_win_rate`, the init, the commit and the held-out
  `final_eval`.
* Load it with `Phase1LinearQAgent.load(path, seed=...)`.
* **Replay.** On the held-out games (`random_opus1`, reveal forget, 5 opponent
  seeds × 2 seat orders × 50) it scores 464 / 500 with tie-break seed 3, which is the
  saved result. Seeds 1, 2 and 4 give 465, 463 and 463: the learner's random tie-break
  between equal Q values is not saved, so the replay is good to about one game.
* **Scored with its raw `w` it wins 8 / 500.** The raw and averaged vectors are not
  interchangeable: always load `weights_avg`.
* `tests/test_simulation_phase1.py` checks that the file loads both vectors and its
  provenance. The 500-game replay is not in the suite.

## Reproduce

Each run takes about 17–22 minutes at 12 workers:

```sh
export PYTHONPATH=. SDL_VIDEODRIVER=dummy PYTHONHASHSEED=0
COMMON="--games 500 --seeds 1 2 3 --initial-final-eval --checkpoint_select --checkpoint_ema 0.25 --workers 12"
OUT=../phase0-runs/phase1-pretraining
for mode in all forget persist; do
  python -m crystalvision.simulation.learning.phase1 --reveal $mode --out $OUT/${mode}500 $COMMON
done
# the original run's init (raw w of the stale Phase 0 file)
python -m crystalvision.simulation.learning.phase1 --reveal all --init ../phase0-runs/run3/stabilized500_wa/same_FFXIII-seed1.json \
  --init-vector weights --out $OUT/repro_original_all500 $COMMON
# the matching evaluated policy (0.844)
python -m crystalvision.simulation.learning.phase1 --reveal all --init ../phase0-runs/phase0-final500/same_FFXIII-seed1.json \
  --init-vector weights_avg --out $OUT/ffxiii_wavg_all500 $COMMON
```

The tables come from `tools/summarize.py <run root>` and the feature ablation from
`tools/ablate_summons.py <run dir>`; both scripts live in the run root.

## Run artifacts (not committed)

`../phase0-runs/phase1-pretraining/` (outside the repository) holds:

* `REPORT.md`, `summary.txt` and `summary.json`;
* one directory per run, each with the per-job JSON (with every checkpoint's `weights`
  and `eval_weights`, `reveal_log` and `card_log`), `raw.json`, `run_meta.json`, and
  `*.weights.json`, `*.select.weights.json` and `*.ema.weights.json` per job;
* the run logs, `ablate_summons_all500.json` and the `tools/` scripts.

The 2026-12-09 run stays in `../phase0-runs/phase1/`. It is superseded by these runs,
but its 24 starter-deck jobs are reproduced exactly by `repro_original_all500`.

Trajectories were not logged in these runs (no `--traj-dir`); the original run's
seed-1 trajectories are still in `../phase0-runs/phase1/trajectories/`.

## Limits

* RandomPolicy is the only opponent, so "card features add nothing" means against
  RandomPolicy only.
* Each condition × arm has 3 seeds. Per-condition differences under 3–4 points are
  within seed noise.
* The reveal conclusion covers this one reveal feature. A richer one is untested.
* A selected policy's checkpoint score overstates its held-out score by 0.1–2.7 points
  on average (it is the maximum of noisy scores). The held-out score itself shares no
  game seeds, opponent seeds or random decks with the selection games.
* Convergence of training itself is unchanged (PARTIAL), as in Phase 0.
