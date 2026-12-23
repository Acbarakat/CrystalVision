# Phase 0 convergence: checkpoint selection protocol and learner remedies (item 46)

> **Sub-decision mode.** Every result in this document was measured with
> `SeededSelectors(mode="deterministic")` (first legal target, which is the
> chooser's own permanent whenever both sides are legal; EX Burst and "you
> may" always yes; effect discards take Hand index 0) and the env's seeded
> random payment agent. Heuristic sub-decisions (#119) are opt-in and were not
> used; see
> [simulation.md](simulation.md#sub-decision-selectors-deterministic-random-heuristic-issue-119).

## Pre-registration (written and committed before any candidate run)

This section was committed before the candidate runs started. It fixes the
candidates, their values, the targets and the decision rule in advance. Results
go in later sections; this section is not edited after the runs, except to fix
typos.

### Fixed run protocol (every candidate)

* `extended` runner, 6 conditions (`same_FFVII`, `same_FFXIII`, `same_FFX`,
  `starter_mix`, `random_opus1`, `random_mono`) × learner seeds 1, 2, 3 = 18 jobs.
* 500 training games, checkpoint every 50 games (100 checkpoint games, opponent
  seed 0), 500-game zero-weight control, 500-game final eval (5 opponent seeds × 2
  seat orders × 50).
* `weight_average` on, `gamma=0.995`, `alpha_decay=None`, `PYTHONHASHSEED=0`,
  12 workers, `--checkpoint_select` on (now the default).
* Baseline learner: `alpha=0.05`, `epsilon=0.1`, `avg_beta=0.001`.

### Candidates (stage 1, each one full 18-job run, one change from the baseline)

| Id | Change from baseline | Why this value |
| --- | --- | --- |
| A | none (baseline), plus `--checkpoint_ema 0.25` scored after training | Reference; also re-tests candidate F on Phase 0 |
| B1 | `avg_beta=0.0003` | EMA window ~30 games instead of ~10 |
| B2 | `avg_beta=0.0001` | EMA window ~100 games, longer than the ~50-game collapses seen in item 42 |
| C | `epsilon` 0.1 → 0.02 linearly over the first 400 training games, then 0.02 | Simple schedule; keeps exploration for most of the run |
| D1 | `alpha=0.025` | Half the base step |
| D2 | `alpha=0.01` | A fifth of the base step |
| F | `checkpoint_ema 0.25` | Post-training only; scored inside run A, not a learner change |

`alpha_decay` is not tested (measured harmful). E (TD(λ)) runs only under stage 2.

### Strict targets (per 18-job run)

Checkpoint curve = the 11 greedy checkpoint evals of the policy the learner plays
greedily with (`w_avg`).

* **T1** jobs with a checkpoint `win_rate <= 0.30` at `after_games > 100`: **0**
* **T2** jobs with a checkpoint `win_rate <= 0.20` at `after_games > 100`: **0**
* **T3** plateau (last 4 checkpoints within 0.15 and all > 0.5): **18 / 18**
* **T4** last policy (`final_eval`): CI low > 0.5 and CI low > 0.768 in **18 / 18**
  jobs, pooled per condition **6 / 6**; the delivered `checkpoint_select` policy
  (held-out): CI low > 0.768 in **18 / 18**, pooled **6 / 6**
* **T5** 0 crashes, 0 overflows, 0 non-finite values; seat split, draws and game
  length reported
* **T6** reproducible: a rerun of at least 4 jobs at another hash seed matches in
  every main-path field, and every saved selected checkpoint replays its selection
  and held-out scores exactly

A run **meets STRICT** when T1–T5 all hold.

### Decision rule

1. If one or more stage-1 candidates meet STRICT, take the first in this order of
   smallest change: **B1, B2, D1, D2, C**.
2. **Confirm** it on fresh learner seeds 4, 5, 6 (18 jobs), next to the baseline on
   the same seeds. The remedy is reported as verified only if the confirmation run
   also meets STRICT. Otherwise the verdict stays PARTIAL.
3. If no stage-1 candidate meets STRICT (stage 2):
   1. Score each candidate as failures = T1 jobs + T2 jobs + (18 − T3 jobs) +
      last-policy CI ≤ 0.768 jobs. Run the combination of the two lowest-scoring
      candidates (ties broken by the order in step 1), then apply steps 1–2 to it.
   2. If that also fails, implement E: TD(λ) with λ = 0.9 on the best combination,
      after unit tests (λ = 1 must equal the Monte Carlo update exactly).
   3. If E also fails, report PARTIAL with every check, what blocks it, and how far
      each candidate got.
4. No value is changed after seeing a result and then reported as a clean test.
   Anything run after the fact is labelled exploratory.

### Amendment 1 (committed after the B2 confirmation run, before any stage-2 run)

* Stage 1 picked **B2** (B1 failed; B2 met STRICT on seeds 1–3). Its confirmation on
  seeds 4–6 met every target except one plateau: `random_mono` seed 5, last four
  checkpoints 0.94 0.90 0.83 0.78 (range 0.16 > 0.15). As pre-registered, **B2 alone
  is PARTIAL**.
* The rule above did not say what to do when a stage-1 pick fails confirmation. The
  decision to continue is made here, after seeing that result, so the trigger is
  post hoc. The combination itself is the one step 3.1 names: the two lowest
  failure scores in stage 1, **B2 (0) and D2 (2)**, run together as **BD**
  (`avg_beta=0.0001`, `alpha=0.01`, everything else as the baseline).
* Runs, all with the fixed protocol: BD on seeds 1–3 (screening), BD and B2 on
  **fresh seeds 7–9** (confirmation; no run has used these seeds), and BD on seeds
  4–6 (reported, but not a clean test, because those seeds have been seen).
* BD is reported as verified only if it meets STRICT on seeds 1–3 **and** on seeds
  7–9. Otherwise the verdict stays PARTIAL, and step 3.2 (TD(λ), λ = 0.9) applies to BD.

## Results (runs of 2026-12-09)

All runs: fixed protocol above, `PYTHONHASHSEED=0`, 12 workers. Stage-1 runs and the
seeds 4–6 runs used commit `88679f5`; the BD runs and B2 on seeds 7–9 used
`314a39a`, which only adds Amendment 1 to this doc (same code). 12 runs × 18 jobs,
about 720,000 games: **0 crashes, 0 action-space overflows, 0 non-finite values,
0 draws** in training and in every final eval.

### Verdict

* **Strict convergence: met by BD** (`avg_beta=0.0001` + `alpha=0.01`) on the
  screening seeds 1–3 and on the fresh confirmation seeds 7–9. It also meets
  STRICT on seeds 4–6, though those seeds had been seen, so that run is not a clean
  test. Over the 54 jobs: 0 checkpoints at or below 30% after game 100, all 54
  plateau, and both the last policy and the selected policy have CI low > 76.8% in
  54 / 54 jobs and 6 / 6 pooled conditions per run.
* **Two caveats, stated plainly:**
  1. *Process.* BD came from Amendment 1. Its trigger was decided after B2 missed its
     confirmation, so the path to BD was not fully fixed in advance. The candidate
     itself was the one the pre-registered stage-2 rule names.
  2. *Boundary.* One BD plateau sits exactly on the limit: seeds 7–9 `random_mono`
     seed 9, last four checkpoints 66, 81, 79, 77 wins out of 100 (range 15 / 100 =
     0.15, which meets "within 0.15"). The first analysis counted it as a miss,
     because `0.81 - 0.66` evaluates to `0.15000000000000002` in floating point. The
     check now compares integer win counts. I found and fixed this after seeing that
     result, so it is disclosed here. Re-scoring every run exactly changes three
     plateau counts and one decision: B1 15 → 16, A seeds 4–6 8 → 10, BD seeds 7–9
     17 → 18 (the BD seeds 7–9 verdict). Item 42's 10 / 18 is unchanged.
* **B2 alone** (`avg_beta=0.0001`, one change) is almost as good. It meets STRICT on
  seeds 1–3 and 7–9, but it missed its pre-registered confirmation on seeds 4–6 by one
  plateau (`random_mono` seed 5, range 0.16). Over 54 jobs: 0 dips, 53 / 54 plateau,
  54 / 54 CI bars. On these targets, B2 and BD differ by one job at the plateau edge.
* **Adopted protocol** (`extended` command-line defaults, `PROTOCOL` in
  `extended.py`): weight averaging on, `avg_beta=0.0001`, `alpha=0.01`,
  `epsilon=0.1`, `gamma=0.995`, no `alpha_decay`, `--checkpoint_select` on.
  `LinearQAgent` and `job()` keep their library defaults (the original learner), so
  existing callers and saved files keep their meaning.

### All runs (exact plateau check)

| Run | Seeds | Change | T1 dips ≤ 0.30 | T2 dips ≤ 0.20 | T3 plateau | Last CI > 0.768 (pooled) | Select CI > 0.768 (pooled) | Last mean | Select mean | Played Δ | Failures | STRICT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 1–3 | baseline (`avg_beta` 0.001) | 2 | 1 | 10 / 18 | 16 / 18 (6 / 6) | 18 / 18 (6 / 6) | 0.868 | 0.933 | 0.155 | 13 | no |
| B1 | 1–3 | `avg_beta` 0.0003 | 0 | 0 | 16 / 18 | 16 / 18 (6 / 6) | 18 / 18 (6 / 6) | 0.882 | 0.938 | 0.078 | 4 | no |
| **B2** | 1–3 | `avg_beta` 0.0001 | 0 | 0 | 18 / 18 | 18 / 18 (6 / 6) | 18 / 18 (6 / 6) | 0.927 | 0.934 | 0.035 | 0 | **yes** |
| C | 1–3 | ε 0.1 → 0.02 over 400 games | 3 | 2 | 12 / 18 | 16 / 18 (5 / 6) | 18 / 18 (6 / 6) | 0.840 | 0.931 | 0.155 | 13 | no |
| D1 | 1–3 | `alpha` 0.025 | 1 | 1 | 12 / 18 | 18 / 18 (6 / 6) | 18 / 18 (6 / 6) | 0.914 | 0.928 | 0.118 | 8 | no |
| D2 | 1–3 | `alpha` 0.01 | 0 | 0 | 16 / 18 | 18 / 18 (6 / 6) | 18 / 18 (6 / 6) | 0.921 | 0.924 | 0.067 | 2 | no |
| A | 4–6 | baseline | 0 | 0 | 10 / 18 | 10 / 18 (4 / 6) | 18 / 18 (6 / 6) | 0.806 | 0.925 | 0.151 | 16 | no |
| B2 | 4–6 | confirmation | 0 | 0 | 17 / 18 | 18 / 18 (6 / 6) | 18 / 18 (6 / 6) | 0.913 | 0.918 | 0.036 | 1 | no |
| **BD** | 1–3 | `avg_beta` 0.0001 + `alpha` 0.01 | 0 | 0 | 18 / 18 | 18 / 18 (6 / 6) | 18 / 18 (6 / 6) | 0.914 | 0.912 | 0.026 | 0 | **yes** |
| **BD** | 7–9 | confirmation (fresh) | 0 | 0 | 18 / 18 | 18 / 18 (6 / 6) | 18 / 18 (6 / 6) | 0.902 | 0.904 | 0.024 | 0 | **yes** |
| B2 | 7–9 | comparison (fresh) | 0 | 0 | 18 / 18 | 18 / 18 (6 / 6) | 18 / 18 (6 / 6) | 0.906 | 0.928 | 0.038 | 0 | yes |
| BD | 4–6 | seen seeds | 0 | 0 | 18 / 18 | 18 / 18 (6 / 6) | 18 / 18 (6 / 6) | 0.903 | 0.901 | 0.023 | 0 | yes |

"Played Δ" is the mean L2 distance the action-feature block of the played weights
(`w_avg`) moves between consecutive checkpoints after game 100. "Failures" is the
stage-2 score (T1 + T2 + plateau misses + last-policy CI misses). Every run passes
the 50% gate in 18 / 18 jobs for the last policy, except C (17 / 18: `same_FFXIII`
seed 1 ends fully collapsed, 0 / 500).

Final-eval details for the adopted learner (BD, per run, mean over the 18 jobs):
going first / going second 0.920 / 0.908, 0.913 / 0.892 and 0.908 / 0.896; 80, 78
and 83 decisions (16.5–17.5 turns) per game; zero-weight control 0.47–0.48. Pooled
per condition, the last policy scores 0.859–0.945 and the selected policy
0.861–0.944. The baseline on seeds 1–3: 0.879 / 0.857, 81 decisions, pooled
0.831–0.905. Per-job tables are in the run report (see [Artifacts](#artifacts)).

### What the learner research shows

* **The collapses come from the played policy moving too fast, not from the raw
  learner alone.** The raw weights move about 0.20–0.25 per 50 games at `alpha=0.05`
  in every run (0.09 at `alpha=0.01`). What separates the runs is how far the
  *played* weights move: A and C 0.155 (13 failures), D1 0.118 (8), B1 0.078 (4),
  D2 0.067 (2), B2 0.035 (0), BD 0.023–0.026 (0). With `avg_beta=0.001` the EMA spans
  about 10 games, shorter than the ~50-game excursions. At 0.0001 it spans about 100,
  so a losing streak shifts the played policy only slightly. Because training plays
  greedily with `w_avg`, the behaviour data is smoothed too.
* **The epsilon schedule hurts** (C): less exploration late in training leaves less
  data to recover from a bad turn. `same_FFXIII` seed 1 ends at 0 / 500, and C has
  the most dips of any run.
* **A lower base step alone (D1, D2) fixes the final win rate but not the plateau.**
  D2 has 0 dips and 18 / 18 CI bars, but two plateau misses.
* **A slower learner costs some speed of learning on the hardest condition.** Under
  BD, `random_opus1` checkpoints stay around 0.71–0.78 for most of the run (B2:
  0.74–0.93). The held-out final eval of the same jobs is 0.84–0.95, so this is
  partly the checkpoint games being harder, but those jobs do learn more slowly.
* **The plateau check has a noise floor.** A checkpoint is 100 games, so even a
  perfectly stable policy fails "range ≤ 0.15" by chance: an estimated 3.1% per job at
  a 80% win rate and 1.1% at 85%. Over 18 jobs that is a 43% / 19% chance of at least
  one miss (binomial approximation; the shared checkpoint games make the real figure
  somewhat lower). So 18 / 18 needs policies that are both stable and strong. Single
  misses like B2's seeds 4–6 are within this noise.
* **TD(λ) (E) was not implemented.** The pre-registered rule stops at the first
  remedy that verifies, which was BD. `alpha_decay` was not retried.

### Checkpoint selection (adopted protocol)

* **Verified identical to item 42.** Run A reproduces `phase0-final500` in every
  main-path field (18 / 18 jobs), and its `checkpoint_select` and `checkpoint_ema`
  results match `phase0-final500-remedy` exactly (18 / 18 each).
* **Replayable.** Each job now saves `<out>/weights/<job>.select.json` (see
  [Delivered checkpoint format](#delivered-checkpoint-format)).
  `replay_checkpoint_select` reproduced both scores exactly for every saved file
  checked: **216 / 216** files across all 12 runs. The BD files from seeds 4–6 and 7–9 were replayed at
  `PYTHONHASHSEED=2`, not the run's 0.
* **Under the old learner it is a large gain**: +6.5 points (seeds 1–3) and +11.9
  points (seeds 4–6) over the last policy, and 18 / 18 CI bars where the last policy
  has 16 / 18 and 10 / 18.
* **Under BD it is insurance, not a gain**: −0.2 to +0.2 points on average. It is
  below the last policy in 8–11 of 18 jobs, by up to 6.4 points (BD seeds 7–9
  `same_FFX` seed 7: 0.858 against 0.922), because it picks by a 100-game score. It
  still meets the 76.8% bar in every job. It stays the protocol, as the owner chose.
  With BD, the last policy is an equally valid deliverable.
* Selection optimism (checkpoint score − held-out score): +0.0 to +1.8 points per run.

### Checkpoint EMA (candidate F)

* Phase 0, baseline learner: on seeds 1–3, 0 dips, 17 / 18 plateau and 18 / 18 CI
  bars; on seeds 4–6, 0 dips, 18 / 18 plateau and 18 / 18 bars. It is below the last
  policy in 6 and 3 jobs, by at most 3.2 points.
* **Not adopted.** Phase 1 (item 45, PR #86) measured held-out drops of 32 and 85
  points: averaging a good and a collapsed linear policy is not an average policy.
  This item did not re-test Phase 1, which is out of scope, so no safe schedule or
  condition set is claimed. BD does the smoothing inside training, where it also
  stabilizes the behaviour data, and it needs no extra eval games. The flag stays
  opt-in and its help text says it is not recommended.

### Reproducibility

* **Hash seeds:** four BD jobs (`same_FFVII` s1, `starter_mix` s2, `random_opus1` s3,
  `random_mono` s1) rerun at `PYTHONHASHSEED=1` and with it unset match the
  hash-seed-0 run in **every field** except timing and provenance, including RNG
  states, per-checkpoint raw and played weights and the selected checkpoint
  (8 / 8).
* **The committed defaults are the verified learner:** `extended` run with no
  learner flags at `c06808f` reproduces BD seeds 1–3 `same_FFX` s1 and
  `random_mono` s1 in every field (2 / 2).
* **Tie-break RNG gap closed:** the learner's RNG state before the selected
  checkpoint's eval and before `final_eval` is saved. Item 42 could replay its saved
  checkpoint only to within one game; both scores now replay exactly. A unit test
  checks this.

### Speed

Single process, `PYTHONHASHSEED=0`, nothing else running, 3 interleaved reps,
median. One `starter_mix` job: 100 training games, 3 checkpoints, 100-game control and
100-game final eval (`tools/bench.py`).

| Code / config | Median | Games |
| --- | --- | --- |
| `main` `505d8c4`, item 42 learner, no selection | 36.06 s | 600 |
| this branch, same | 36.79 s (+2.0%) | 600 |
| `main`, `--checkpoint_select` | 41.00 s | 700 |
| this branch, `--checkpoint_select` | 41.71 s (+1.7%) | 700 |
| this branch, BD learner + selection (the protocol) | 39.18 s | 700 |

* The branch overhead (+1.7–2.0%) is within `main`'s own rep-to-rep spread
  (34.9–37.5 s). Both produce identical results (same training wins, final wins and
  weights).
* Checkpoint selection adds 500 held-out games to a 3,100-game protocol job (+16%
  games).
* The BD learner costs nothing per decision. Its games are a little shorter here, so
  the job is faster.
* The 12-worker run wall times (8–11 min per 18-job run) are not compared: the
  machine has 7 cores / 14 threads, and replays ran alongside some runs.

### Delivered checkpoint format

`<out>/weights/<cond>-seed<n>.select.json` is a `LinearQAgent.save` file:

* `weights`: raw `w` at the selected checkpoint;
* `weights_avg`: the EMA both evals scored with;
* the hyperparameters, now including `epsilon_final` and `epsilon_decay_games`.

It also carries:

* `source: "checkpoint_select"`, `condition`, `seed`, `commit`, `commit_dirty` and
  `pythonhashseed`;
* `checkpoint`: `index`, `after_games`, `selection_win_rate`, `selection_ci95`,
  `selection_games`, `selection_rng_state` and the selection rule;
* `holdout_tiebreak_seed`, the held-out `final_eval`, `last_policy_final_eval` and the
  `eval_spec` of both evals.

`LinearQAgent.load` now also restores `alpha`, `gamma` and `epsilon` from the file
(older files hold the defaults, so they load as before).

The committed `weights/phase0_linear_q_select.json` is the BD seeds 1–3
`starter_mix` job with the best checkpoint score (seed 2, 0.97 at game 500). It is
byte-identical to the run's output, and its held-out score is 452 / 500 = 0.904
[0.875, 0.927]. The seed was picked by the checkpoint score, never by the held-out
score.

### Artifacts

`../phase0-runs/convergence/` (not committed): one directory per run
(`<id>-s<seeds>/`, with 18 job JSONs, `raw.json`, `run.log`, `run_meta.txt`,
`weights/*.select.json` and `checks/analysis.{txt,json}` plus `replay_select.json`),
`tables.md`, `weight_noise.txt`, `REPORT.md` and `tools/` (runner, analysis, replay,
repro, benchmark).
