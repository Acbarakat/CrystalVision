# Phase 0 convergence: checkpoint selection protocol and learner remedies (item 46)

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
