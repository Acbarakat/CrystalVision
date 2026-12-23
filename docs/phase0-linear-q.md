# Phase 0: engine harness and linear-Q baseline

> **Sub-decision mode.** Every result in this document was measured with
> `SeededSelectors(mode="deterministic")` (first legal target, which is the
> chooser's own permanent whenever both sides are legal; EX Burst and "you
> may" always yes; effect discards take Hand index 0) and the env's seeded
> random payment agent. Heuristic sub-decisions (#119) are opt-in and were not
> used; see
> [simulation.md](simulation.md#sub-decision-selectors-deterministic-random-heuristic-issue-119).

Phase 0 checks that a simple learner can beat `RandomAgent` on the engine
before any bigger learning layer is built.

**Status (2026-12-09, item 46).** The Phase 0 protocol is now the `extended`
runner's defaults: weight averaging with `avg_beta=0.0001`, `alpha=0.01`, and
checkpoint selection as the delivered policy. Details, the pre-registration and all
runs: [phase0-convergence.md](phase0-convergence.md).

* **Pass gate (CI low > 50%): met** in every job of every protocol run.
* **Original 76.8% bar: met** by the last policy and the selected policy in 54 / 54
  jobs (seeds 1–9, 6 conditions).
* **Training-curve convergence: STRICT targets met** on the screening seeds 1–3 and
  the fresh confirmation seeds 7–9 (and on seeds 4–6): 0 dips to 30% or below after
  game 100, plateau in every job. Two caveats: one plateau sits exactly on the 0.15
  limit, and the stage-2 trigger was decided after a first candidate missed its
  confirmation (see the verdict there).
* The item 42 learner (`alpha=0.05`, `avg_beta=0.001`, below) stays PARTIAL: 2 / 18
  dips and 10 / 18 plateaus on seeds 1–3; on seeds 4–6, 10 / 18 plateaus and 10 / 18
  last policies over the 76.8% bar.

Reproduce the original run (200 games, one core; the engine is now several times
faster than when the 9-minute figure was first measured, so it takes less):

```sh
PYTHONPATH=. SDL_VIDEODRIVER=dummy python -m crystalvision.simulation.learning.phase0 --out runs/phase0
```

Run the adopted protocol (18 jobs, about 10 minutes at 12 workers; the defaults are
the protocol, and each job's delivered policy is saved under `<out>/weights/`):

```sh
PYTHONHASHSEED=0 PYTHONPATH=. SDL_VIDEODRIVER=dummy python -m crystalvision.simulation.learning.extended \
  --out ../phase0-runs/protocol500 --games 500 --seeds 1 2 3 --workers 12
```

Reproduce the item 42 500-game verification, which used the old learner. Since item 46
the `alpha` default is 0.01, so pass `--alpha 0.05`. Add `--no-checkpoint_select` for
the old plain output; the main-path fields are identical either way.

```sh
PYTHONPATH=. SDL_VIDEODRIVER=dummy python -m crystalvision.simulation.learning.extended \
  --out ../phase0-runs/phase0-final500 --games 500 --seeds 1 2 3 \
  --weight_average --avg_beta 0.001 --alpha 0.05 \
  --conditions same_FFVII same_FFXIII same_FFX starter_mix random_opus1 random_mono --workers 12
```

## What changed

* **Break-watch fix (done first, as the owner chose).** `Game.register_break_watch`
  used to drop a second watch on the same target when it came from a different
  source. That broke 1-192S Cid Raines and 1-211S Rygdea when both hit one
  Forward. Watches are now kept per (target, source). New tests:
  `tests/test_simulation_break_watch.py`.
* **`envs/pettingzoo.py` harness options.** All are opt-in, and the defaults keep
  the old behaviour, so existing tests, CLI arguments and render flags are unchanged:
  * `observation="info_set"`: `info_set_observation(game, seat, reveal_mode)` is a
    pure function. It reads the seat's own hand, the public zones, and only the
    opponent-hand knowledge its reveal mode allows (`forget` = none, `persist` =
    engine `HiddenZone.known_to`, `all` = everything). It never reads the deck order.
  * `selectors=SeededSelectors(seed, mode)`: explicit selectors for target choice,
    EX Burst, optional effects and effect discards. `"deterministic"` (the
    default; every result here used it) returns exactly what the engine defaults
    would. `"random"` draws every choice from a seeded RNG. `"heuristic"` (#119,
    opt-in, per seat) aims harmful effects at the opponent; see
    [simulation.md](simulation.md#sub-decision-selectors-deterministic-random-heuristic-issue-119).
  * `action_mode="base"`: exposes `Game.legal_actions()` without payment variants.
    The env pays for a chosen PlayCard or ActivateAbility with a seeded
    `RandomAgent.choose_payment`.
  * `sequential_discards=True` (default): the End Phase hand-limit discard becomes
    one `DiscardOne` per excess card, so the action list never grows
    combinatorially. For example, C(18,13) = 8568 subsets become 18 single-card
    choices.
  * `first_player`: picks which seat takes turn 1.
  * Reveal mode stays `"forget"` by default.
* **`crystalvision/simulation/learning/`**: features, the linear-Q learner,
  RandomAgent-equivalent policy, train/eval/benchmark harness, trajectory logger,
  Opus I deck tools, the `phase0` runner (original 200-game protocol) and the
  `extended` runner (500-game runs over 6 deck conditions, see below).
* **Learner options (all opt-in in `LinearQAgent`, whose defaults are unchanged).**
  It takes `weight_average` and `avg_beta` (an EMA of the weights, `w_avg`, that
  greedy play scores with), `alpha_decay`, and (item 46) `epsilon_final` with
  `epsilon_decay_games`, a linear epsilon schedule. `alpha_decay` and the epsilon
  schedule were both measured harmful; leave them off. The `extended` command line
  turns on the item 46 protocol (`weight_average`, `avg_beta=0.0001`, `alpha=0.01`).
* **Engine fixes found along the way** (details in the item 38 and 39 notes, not
  repeated here):
  * `payment_options_for_spec` listed payments in set order, so seeded games
    differed between processes (`PYTHONHASHSEED`). It now lists them in first-seen
    order (`f963932`).
  * Two lupa wrapper-slot bugs (GH#293, GH#294) exist on Lua 5.4 as well as 5.5
    in lupa up to 2.8. The stopgap (remedy 1) stops the automatic Lua GC and
    collects once per game (`3891171`). Upgrading to lupa >= 2.9 (remedy 3) is
    prepared, not done; `tests/test_lua_wrapper_finalizing.py` is xfail until then.

## Original results (run of 2026-12-08, seed 1, 200 training games)

These are the first Phase 0 numbers: one seed, `starter_mix` decks, no weight
averaging. They ran before the speed-up and the payment-order fix, so exact
replay of this run on today's engine is not possible. The 500-game verification
below supersedes them for evidence of robustness.

| Metric | Value |
| --- | --- |
| Throughput, Random vs Random, headless (old engine) | **163 games/min** (200 games in 74 s, about 107 decisions/game) |
| Eval throughput, learner vs Random | 277 games/min (shorter games) |
| Training | 200 games, ε=0.1, α=0.05, γ=0.995, zero init; train win rate 80% in the first half, 85% in the second |
| **Eval, learner vs RandomAgent** | **768 / 1000 = 76.8%, 95% CI [74.1%, 79.3%]**, 0 draws |
| Going first | 385/500 = 77.0% [73.1, 80.5] |
| Going second | 383/500 = 76.6% [72.7, 80.1] |
| By RandomAgent seed (0-4, 200 games each) | 75.0, 77.5, 79.0, 74.5, 78.0%; every lower CI bound ≥ 68% |
| Average game length | 89.9 decisions, 21.7 turns |
| Untrained control (zero weights, so random tie-breaks) | 91/200 = 45.5% [38.7, 52.4]: no edge, so the gain comes from learning |
| Diversity audit | 20 random two-element Opus I decks, 40 games, 207 distinct codes: 0 crashes, 0 non-finite Q |

The eval used 5 RandomAgent seeds × 2 seat orders × 100 games, cycling every
ordered pair of the three Opus I starter decks (mirrors included).

### Learned weights (original run)

These are the raw weights of the original run, saved in
`crystalvision/simulation/learning/weights/phase0_linear_q.json`
(see [Saved checkpoints](#saved-checkpoints)).

The state weights estimate how good the position is. `my_damage` −0.52,
`opp_damage` +0.22, `forward_diff` +0.25 and `is_my_turn` +0.14 have the
expected signs. Within one decision, only the action terms change the choice:

* `block` +0.25 is the strongest action preference.
* Playing cards (`play_forward` +0.13, `play_summon` +0.11, `play_backup` +0.11)
  and `attack` +0.09 are all preferred over `pass` −0.03.
* `party_attack` −0.05 and `discard` −0.02 are slightly disfavoured.

`went_first` is −0.09, which says the first player is at a small disadvantage
(it draws one card on turn 1).

## Final verification (item 42, 2026-12-09)

Run on `5bca246`: 6 conditions × 3 learner seeds = 18 jobs, 500 training games each
(ε=0.1, α=0.05, γ=0.995, `weight_average` with `avg_beta=0.001`, `alpha_decay=None`).
Each job also ran 11 greedy checkpoint evals (100 games, opponent seed 0), a
500-game frozen zero-weight control, and a 500-game final greedy eval (5 opponent
seeds × 2 seat orders × 50) scored with `w_avg`. 46,800 games, 0 crashes, 0
action-space overflows, 0 draws.

| Check | Result |
| --- | --- |
| Pass gate (CI low > 50%) | **18 / 18** jobs, 6 / 6 conditions pooled |
| Original bar (CI low > 76.8%), last policy | **16 / 18** jobs; 6 / 6 pooled. Misses: `starter_mix` s1 (75.4% [71.4, 79.0]) and `random_opus1` s3 (79.2% [75.4, 82.5]) |
| Pooled final eval | 83.1% (`random_opus1`) to 90.5% (`same_FFVII`) |
| Zero-weight control | 43.8–51.8% per job, about 47% pooled |
| Dipped to ≤ 30% after game 100 | **2 / 18** (`same_FFVII` s2 0.28 at game 350, `starter_mix` s3 0.01 at game 450); both recovered |
| Plateau (last 4 checkpoints within 0.15, all > 0.5) | 10 / 18 |
| Verdict, training curve | **PARTIAL** |

### Convergence (final verification, item 42)

The target was 0 / 18 dips. The original `extended500` run had 14 / 18 dips; the
stabilized runs (`weight_average`, no `alpha_decay`) reduced that to **2 / 18**, and
the final verification reproduces exactly that 2 / 18. **Strict convergence is not
met**, and nothing in the learner has changed to fix it. At both collapses the
card-play preferences (`play_forward`, `play_backup`, `play_summon`) fall to or
below `pass`: Monte Carlo credit pushes frequent actions negative after a losing
streak. With `avg_beta=0.001` the EMA covers only about the last 10 games, too short
to absorb a 50-game excursion. A real fix is a learner change (lower base alpha,
TD(λ), smaller `avg_beta` or an epsilon schedule), each needing a fresh full run.
`alpha_decay` should not be retried.

### Opt-in remedies: checkpoint selection and checkpoint EMA (`dd35f54`)

Both are `extended` flags, run **after** training, and leave training, the
checkpoints, the control and `final_eval` unchanged (a unit test checks this; the
18-job rerun matched in every main-path field).

* `--checkpoint_select`: take the checkpoint with the best checkpoint eval (latest
  on ties) and re-score it on the held-out final-eval games. Selection sees only
  the checkpoint games; the held-out games share no game seeds, opponent seeds or
  random decks with them.
* `--checkpoint_ema RATE`: `ema = (1 − rate)·ema + rate·checkpoint` over the
  checkpoints' weights (not the within-run `w_avg`). Scored after each checkpoint
  and at the end on the held-out games. The rate 0.25 was fixed before the run and
  not tuned.

Results, 18 jobs, `PYTHONHASHSEED=0`:

| | Last policy | Checkpoint selection | Checkpoint EMA (0.25) |
| --- | --- | --- | --- |
| Held-out CI low > 76.8% | 16 / 18 | **18 / 18** | **18 / 18** |
| Mean change vs last policy | – | +6.5 points | +3.1 points |
| Pooled conditions | 83.1–90.5% | 89.3–95.4% | 87.2–94.8% |
| Dips ≤ 30% after game 100 | 2 / 18 | one chosen policy, so no curve | **0 / 18** |
| Plateau | 10 / 18 | – | 17 / 18 (`random_opus1` s3 misses) |

Selection's checkpoint score beats its held-out score by 1.1 points on average. The
EMA is below the last policy in 6 jobs, by at most 3.2 points. Cost: about 2,000
extra eval games per job (+50% job time).

**Item 46 update.** The owner chose to adopt checkpoint selection. It is now on by
default (`--no-checkpoint_select` turns it off), and the item 46 learner made training
itself converge (see [phase0-convergence.md](phase0-convergence.md)). The rest of
this section describes the item 42 state.

**Not adopted as the Phase 0 protocol (item 42).** At that point, which remedy, if
any, would become the protocol was the owner's call, and the defaults were unchanged. The checkpoint EMA meets
the dip target but one plateau miss keeps it short of STRICT on every criterion, and
the raw training curve stays PARTIAL by design. These remedies change which weights
are delivered, not how the learner trains, so they do **not** make training itself
converge.

### Weight averaging and the saved format

* Training with `weight_average=True` keeps `w_avg ← avg_beta·w + (1 − avg_beta)·w_avg`,
  updated at every decision and every Monte Carlo step. Greedy play scores with
  `w_avg` (the raw `w` still learns).
* `LinearQAgent.save` writes `features`, `weights` (raw `w`), `weights_avg` (`null`
  when averaging is off), `alpha`, `gamma`, `epsilon`, `alpha_decay`,
  `weight_average` and `avg_beta`. `load` restores both vectors. A file without
  `weights_avg` loads as before, with `w_avg` rebuilt from `w` if averaging is turned
  on. Extra JSON fields are ignored.
* `extended.job` returns `weights` and `weights_avg` next to `final_eval`, so the
  weights that produced the evaluated win rate are no longer lost. With the remedy
  flags it also stores each checkpoint's `eval_weights` and adds
  `checkpoint_select` and `checkpoint_ema`.

### Reproducibility and speed

* **Reproducible across processes.** After `f963932`, all 18 jobs run at
  `PYTHONHASHSEED=0` match the unset-hash run in every main-path field, weights
  included. Four jobs also match game by game at hash seeds 1, 2 and unset. The
  71-run golden trace (item 39) is identical at hash seeds 0, 1, 2 and unset.
* **Old outputs are stale.** The 12 starter-deck jobs of `stabilized500_wa` (run on
  `8a0bd0d`) still match; its 6 random-deck jobs do not, because the old payment
  order depended on an unrecorded hash seed. Old traces cannot be regenerated.
* **Speed**, single process, 40 games, median of 3, `PYTHONHASHSEED=0`, measured
  against the pre-speed-up commit `8a0bd0d`: `harness.benchmark` on starter decks
  **4.5x** faster (11.88 s → 2.62 s), random mono decks **3.6x**, linear-Q training
  with averaging **2.7x**. The earlier speed-up report gave 4.96x (best of 3) and
  4.57x (median) for starter decks, `8a0bd0d` → `2e7fadd`; the later commits
  (including `f963932`, the Lua GC change and the item 41 save/load change) add no
  measurable speed change. Parallel throughput plateaus at 7.3–7.6k games/min from
  10 to 14 processes. The whole 46,800-game run took 7 min 56 s.

## Saved checkpoints

Both live in `crystalvision/simulation/learning/weights/` and load with
`LinearQAgent.load`.

| File | What it is | Evaluated policy |
| --- | --- | --- |
| `phase0_linear_q.json` | The **original** run (200 games, 2026-12-08), raw weights only | Raw `w` (no averaging was used) |
| `phase0_linear_q_w_avg.json` | The `starter_mix` seed 1 job of the 500-game final verification, `5bca246` | `weights_avg` (the EMA), which is what its `final_eval` scored |
| `phase0_linear_q_select.json` | **Item 46 protocol** delivered policy: `starter_mix` seed 2 of the BD seeds 1–3 run (`314a39a`), the starter job with the best checkpoint score | `weights_avg` at the selected checkpoint (game 500); held-out 452 / 500 = 0.904; replays exactly |

`phase0_linear_q.json` is kept unchanged for back-compat. It was saved before
`weights_avg` existed, and it was a raw-weights run, so there is no averaged copy of
it to recover.

`phase0_linear_q_w_avg.json` carries `weights`, `weights_avg`, the hyperparameters
(`alpha=0.05`, `gamma=0.995`, `epsilon=0.1`, `weight_average=true`, `avg_beta=0.001`,
`alpha_decay=null`) and provenance (`source`, `condition`, `seed`, `commit`,
`final_eval`). It was exported from the job's end-of-training state, not hand-edited.
`starter_mix` seed 1 was chosen because it matches the original run's scope (the
starter decks, seed 1). It is **not** the best job: it is one of the two that miss
the 76.8% bar (377 / 500 = 75.4%, CI [71.4, 79.0]).

Verification of the file: loaded with `LinearQAgent.load(path, seed=...)` and re-run
through `extended.greedy_eval` with the same final-eval games (5 opponent seeds,
2 seat orders, 50 games each), it scores 377 / 500 with tie-break seeds 2, 3 and 4
(identical to the saved result) and 376 / 500 with seed 1. The one game of difference
comes from the learner's random tie-break between equal Q values, which the saved
file cannot carry. So the checkpoint reproduces the evaluated result to within one
game, not always bit-for-bit. With the raw `w` instead of `w_avg` the same games give
406 / 500 (81.2%), so the evaluated policy is the EMA and the raw weights are not
interchangeable with it. `tests/test_simulation_learning.py` checks that the file
loads with both vectors and differs between them; the 500-game replay is not in the
suite because it takes about a minute.

The EMAs the remedy runs produced (selected checkpoints and checkpoint EMA) are not
committed.

## Run artifacts (not committed)

The run directories sit **outside** this repository, in `../phase0-runs/`, and are
not tracked. Their reports are the source for the numbers above:

| Directory | Contents | Status |
| --- | --- | --- |
| `convergence/` | Item 46: every candidate run, confirmations, replays, hash-seed checks, `REPORT.md` | **Current** protocol evidence |
| `phase0-final500/` | 18 job JSONs, `raw.json`, `REPORT.md`, `run.log`, `weights/`, `checks/`, `tools/`; commit `5bca246` | Item 42 verification run (old learner) |
| `phase0-final500-remedy/` | Rerun of the same jobs with `--checkpoint_select --checkpoint_ema 0.25`, `PYTHONHASHSEED=0`, per-game records, `weights/<job>-select.json` and `-ema.json`; commit `dd35f54` | Item 42 remedy results (old learner) |
| `phase0-final500-repro/` | Hash-seed 1, 2 and unset spot checks | Item 42 reproducibility evidence |
| `run3/stabilized500_wa/`, `run3/REPORT.md` | Earlier stabilized run on `8a0bd0d`, hash seed unset | **Stale**: superseded by `phase0-final500`; its random-deck jobs cannot be regenerated |

## Trajectory log

The log is JSONL. A file rotates every 100 games or when the UTC date changes:
`trajectories-YYYYMMDD-NNNN.jsonl`. It has one `decision` record per decision
from either seat, plus one `game` record per game.

* Decision fields: `state` (8 compact features), `action`, `action_index`,
  `legal_actions`, `q`, `reveal_mode`, `went_first`, `seat`, `agent`, `game_id`,
  `step`.
* Game fields: `outcome`, `winner`, `game_length`, `turns`, `reveal_mode`,
  `went_first`, `seed`, `decks`.

The 200 training games came to 5.5 MB in two files. To read the first entries:
`learning.trajectory.read_entries(path, 10)`.

## Deck scope

* The card pool is all 216 Opus I codes. 200 of them have a `cards/1-*.lua`
  script; the item spec said 209.
* `learning/decks.py: TRAINING_EXCLUDED` holds codes kept out of active training
  decks. It is empty now that the break-watch bug is fixed. Add a code there, with
  its reason, if an audit flags it.
* Training and eval use the three 2016 Opus I starter decks. The audit deals
  random decks from the full pool.

## Limits and next steps

* Training-curve convergence meets the strict targets under the item 46 learner,
  with the caveats in [phase0-convergence.md](phase0-convergence.md). Phase 1 has
  not been re-run with that learner.
* RandomAgent is a weak baseline. The gate shows the pipeline learns, not that the
  policy is strong. Mirror self-play or a heuristic opponent is the natural next
  benchmark.
* Payment, targets, EX Burst, optional effects and effect discards are all
  delegated, either to the seeded RandomAgent payment choice or to deterministic
  selectors. The learner only picks base actions. The deterministic target
  default picks the chooser's own permanent whenever both sides are legal (#119);
  the opt-in `"heuristic"` mode fixes that without changing these results.
* The features are action-type heavy (21 dims), and the card identity is not
  encoded.
