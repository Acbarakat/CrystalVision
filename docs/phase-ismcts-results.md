# Separate new learner SO-ISMCTS: verified results

> **Sub-decision mode.** Every result in this document was measured with
> `SeededSelectors(mode="deterministic")` (first legal target, which is the
> chooser's own permanent whenever both sides are legal; EX Burst and "you
> may" always yes; effect discards take Hand index 0) and the env's seeded
> random payment agent. Heuristic sub-decisions (#119) are opt-in and were not
> used; see
> [simulation.md](simulation.md#sub-decision-selectors-deterministic-random-heuristic-issue-119).

**Answer first: verified ISMCTS improvement on the pre-registered primary
comparison.** The protocol is `docs/phase-ismcts-protocol.md`. Its code,
tests and text were committed as `00936fe` before any protocol game.

The player under test is single-observer ISMCTS at fixed settings: 50
iterations per decision, c = 0.7, random rollouts, `reveal=forget` and the
open-decklist information model. On the same held-out games against the
committed snapshot, it beat the strongest verified linear-Q learner cell:

- ISMCTS won 4295/7500 = **0.5727**; `td_lambda_random_cards` won
  3356/7500 = **0.4475**.
- The pooled difference is **+12.52 points**. The paired 95% CI is
  **[+9.57, +15.47]** (15 pairs), and the unpaired Newcombe CI is
  [+10.93, +14.10].
- ISMCTS was ahead in **15/15** pairs, and in all three seeds of each of the
  **5/5** conditions.

All five gate items pass: CI, seed rule, safety, reproducibility, and tests
and lint. Every pre-registered secondary comparison passes too:

- **Absolute strength:** ISMCTS pools 0.5727 against the snapshot, Wilson
  CI95 [0.561, 0.584]. Every learner cell pools below 0.5 against the
  snapshot (0.397–0.448 here).
- **Mirror-only primary:** +9.84 points, CI [+6.69, +13.00].
- **The other 11 learner cells:** +12.52 to +17.60 points. **The BD init:**
  +16.31. **`RandomPolicy`:** +51.43.
- **The oracle-best learner:** +8.21 points, CI [+4.35, +12.08].

**Scope.** ISMCTS is a planner, not a learner. It trains no weights. The
result says that search over the rules engine, at this budget, plays better
than the verified trained linear policies. It does not say that a learner
improved. ISMCTS costs about 1,100× more per game than a linear-Q policy (83 s
vs 0.075 s). Every claim is limited to these settings, the five conditions
and the two opponents (§6). This track is separate from discontinued Phase 2
and from the closed current-learner experiments, and it reopens neither.

## 1. What was run

- **Runner and environment.**
  - Runner: `crystalvision.simulation.learning.phase_ismcts`, per
    `docs/phase-ismcts-protocol.md` §4.
  - Run commit: `00936fe6ebd6f6a2dec877557c0f0133205ad7fe` (the
    pre-registration commit). It ran from a clean detached checkout of that
    commit, so later edits in the working tree could not reach the run.
  - Environment: `PYTHONPATH=.`, `SDL_VIDEODRIVER=dummy`, 12 workers.
  - Output: scratch outside the repo (`/tmp/opencode/ismcts-runs/protocol500`,
    not committed).
  - Machine: i7-5960X under WSL2 (7 physical cores / 14 threads, 47 GB RAM).
    For several hours it was shared with another session's processes (§4).
- **Stages, in the registered order:**
  1. **Baselines:** `phase_td.main`, unchanged, ran 180 jobs (12 learner
     cells × 5 conditions × seeds 22–24) under `PYTHONHASHSEED=0`, from
     18:15 to about 19:30 PST on 2026-12-10.
  2. **Frozen controls:** 45 jobs (BD init `base21`, snapshot mirror,
     `RandomPolicy`), finished by 19:32.
  3. **ISMCTS:** 8,250 held-out games. Each of the 15 jobs played 500 games
     against the committed snapshot and 50 against `RandomPolicy`.
  4. **Replay:** under `PYTHONHASHSEED=0`, then again in a separate
     invocation under `PYTHONHASHSEED=2`.
  5. **Analyze:** finished 12:17 PST on 2026-12-11.
- **Interruption and resume.** This was a deviation in execution only; the
  specification did not change.
  - At 08:15:56 PST on 2026-12-11, an external restart of the agent host
    killed the run's process tree. By then 6,441 of the 8,250 ISMCTS games
    were recorded, and every recorded line parsed.
  - The run resumed at 08:20:25 with the same commit, specification and
    arguments, as the protocol's §4 restart rule allows:
    - recorded games were skipped and none was rewritten;
    - the up to 12 games that were in progress were played from scratch;
    - the completed baselines and frozen stages were not re-invoked, so
      neither their outputs nor `baselines/run_meta.json` were rewritten.
  - Every game is a pure function of its task (protocol §2, seeds), so the
    resumed games are the games an uninterrupted run would have played. Two
    further checks:
    - The worker process ids split the records at exactly the 6,441
      pre-interruption games, so no recorded game was replaced or
      duplicated.
    - An extra check, not pre-registered, replayed the first post-resume game
      of three jobs (`random_opus1` seed 23, `same_FFXIII` seed 22 and
      `starter_mix` seed 24) in fresh processes. Winner, steps, turns, search
      counts and card choices all matched their records.
  - `run_meta.json` records all four invocations. The interrupted one has no
    `finished` stamp.
  - To prevent a repeat, the resumed run executed as a user systemd service
    outside the agent's process tree.
- **Shared virtualenv upgrade.** This was also a deviation in execution only.
  At 23:02 PST on 2026-12-10, during the ISMCTS stage, another session
  upgraded packages in the shared Poetry virtualenv: notebook and dev
  tooling, `pytest`, `ruff`, `pillow`, `numba` and others.
  - None of the distributions the simulation loads changed. A process
    playing ISMCTS games loads 13 distributions, among them `lupa` 2.8,
    `numpy` 2.5.5, `pandas` 3.1.2, `gymnasium` 1.4.0 and `pettingzoo` 1.28.0.
    All 13 were installed by 2026-12-05.
  - The replays (§5) ran after the upgrade. The games and baseline
    selections they replay ran before it: the first task of every ISMCTS job
    started at about 19:32, and the baselines finished by 19:30. Every replay
    matched.
- **Baselines and the task's named baselines.** Every learner cell is
  retrained fresh and paired on seeds 22–24. Each starts from the committed BD
  init. The BD settings apply (`alpha` 0.01, `avg_beta` 0.0001, `gamma`
  0.995, `epsilon` 0.1, `weight_average`), `checkpoint_select` is on, and
  `checkpoint_ema` and `alpha_decay` are absent. Each cell delivers its
  checkpoint-selected `w_avg`. The task's named baselines map to these cells
  and controls:
  - `G_mc`, `G_frozen` and Option G: `mc_snapshot_*`.
  - `G_mixed` and Option G2: `mc_mixed_*`.
  - `G_td_lambda`: `td_lambda_*`.
  - The verified random-trained learner: `mc_random_*`.
  - `init`: the frozen BD init.
  - `RandomPolicy`: the frozen control of that name.

## 2. Primary result: ISMCTS − `td_lambda_random_cards`

Both sides play the same 500 held-out games per job against the committed
snapshot. The game seeds, decks, seats, first player and opponent seeding are
identical.

| Player | Pooled | Win rate | Wilson CI95 | CI low > 0.5 |
| --- | --- | --- | --- | --- |
| ISMCTS (50 it, c 0.7) | 4295/7500 | 0.5727 | [0.5614, 0.5838] | yes |
| `td_lambda_random_cards` | 3356/7500 | 0.4475 | [0.4362, 0.4587] | no |

**Gate (protocol §1):**

1. The paired CI95 is [+9.57, +15.47], above 0, and the pooled difference
   is +12.52, positive: **pass**.
2. Conditions with ISMCTS ahead in at least 2 of 3 seeds: 5/5 (3 required):
   **pass**.
3. Safety is clean (§5): **pass**.
4. The replays match under `PYTHONHASHSEED` 0 and 2 (§5): **pass**.
5. The full suite, `ruff check`, the format baseline and `git diff --check`
   are clean (§5): **pass**.

**Verdict: verified ISMCTS improvement.** The falsification rule (paired CI95
upper bound below 0) is far from triggered.

Per condition (pooled over seeds 22–24; the difference is ISMCTS minus the
primary baseline):

| Condition | ISMCTS | `td_lambda_random_cards` | Diff (pts) | Seed diffs (pts) | Seeds ahead |
| --- | --- | --- | --- | --- | --- |
| `random_opus1` | 929/1500 = 0.619 | 632/1500 = 0.421 | +19.80 | +20.6, +21.8, +17.0 | 3/3 |
| `same_FFVII` | 886/1500 = 0.591 | 742/1500 = 0.495 | +9.60 | +11.4, +8.8, +8.6 | 3/3 |
| `same_FFX` | 817/1500 = 0.545 | 613/1500 = 0.409 | +13.60 | +15.0, +14.8, +11.0 | 3/3 |
| `same_FFXIII` | 820/1500 = 0.547 | 725/1500 = 0.483 | +6.33 | +4.8, +2.8, +11.4 | 3/3 |
| `starter_mix` | 843/1500 = 0.562 | 644/1500 = 0.429 | +13.27 | +11.0, +11.4, +17.4 | 3/3 |

Per job, ISMCTS scored 0.522–0.628 against the snapshot. Its lowest job
(0.522) is above every primary-baseline job (highest 0.504):

| Condition | Seed | ISMCTS | `td_lambda_random_cards` | Diff (pts) |
| --- | --- | --- | --- | --- |
| `random_opus1` | 22 | 314/500 = 0.628 | 211/500 = 0.422 | +20.6 |
| `random_opus1` | 23 | 310/500 = 0.620 | 201/500 = 0.402 | +21.8 |
| `random_opus1` | 24 | 305/500 = 0.610 | 220/500 = 0.440 | +17.0 |
| `same_FFVII` | 22 | 300/500 = 0.600 | 243/500 = 0.486 | +11.4 |
| `same_FFVII` | 23 | 293/500 = 0.586 | 249/500 = 0.498 | +8.8 |
| `same_FFVII` | 24 | 293/500 = 0.586 | 250/500 = 0.500 | +8.6 |
| `same_FFX` | 22 | 280/500 = 0.560 | 205/500 = 0.410 | +15.0 |
| `same_FFX` | 23 | 265/500 = 0.530 | 191/500 = 0.382 | +14.8 |
| `same_FFX` | 24 | 272/500 = 0.544 | 217/500 = 0.434 | +11.0 |
| `same_FFXIII` | 22 | 261/500 = 0.522 | 237/500 = 0.474 | +4.8 |
| `same_FFXIII` | 23 | 266/500 = 0.532 | 252/500 = 0.504 | +2.8 |
| `same_FFXIII` | 24 | 293/500 = 0.586 | 236/500 = 0.472 | +11.4 |
| `starter_mix` | 22 | 272/500 = 0.544 | 217/500 = 0.434 | +11.0 |
| `starter_mix` | 23 | 270/500 = 0.540 | 213/500 = 0.426 | +11.4 |
| `starter_mix` | 24 | 301/500 = 0.602 | 214/500 = 0.428 | +17.4 |

The pilot's `same_FFXIII` concern (0/6, protocol §8) was not borne out.
ISMCTS is ahead in 3/3 `same_FFXIII` seeds, although this is its smallest
margin of the five conditions.

**Seat split** (pooled, against the snapshot):

| Player | First | Second |
| --- | --- | --- |
| ISMCTS | 2241/3750 = 0.598 | 2054/3750 = 0.548 |
| `td_lambda_random_cards` | 1809/3750 = 0.482 | 1547/3750 = 0.413 |

ISMCTS is above 0.5 from both seats.

**Game length** (against the snapshot):

| Player | Mean steps | Max steps | Mean turns | Max turns |
| --- | --- | --- | --- | --- |
| ISMCTS | 82.85 | 253 | 17.07 | 41 |
| `td_lambda_random_cards` (selected) | 75.06 | 228 | 16.09 | 40 |

## 3. Secondary comparisons (pre-registered; scoped)

Every row below uses the protocol's criteria: paired CI95 over 15 pairs, the
seed rule, safety and evidence. No row was needed to support the primary
result, and none would have rescued a failed one.

**Absolute strength against the committed snapshot:** 4295/7500 = 0.5727,
Wilson CI95 [0.561, 0.584], so `pass_gate` holds. By condition:

| Condition | Win rate | CI95 |
| --- | --- | --- |
| `random_opus1` | 0.619 | [0.594, 0.644] |
| `same_FFVII` | 0.591 | [0.566, 0.615] |
| `same_FFX` | 0.545 | [0.519, 0.570] |
| `same_FFXIII` | 0.547 | [0.521, 0.572] |
| `starter_mix` | 0.562 | [0.537, 0.587] |

**Paired ISMCTS minus each comparator,** against the committed snapshot.
ISMCTS is 4295/7500 = 0.5727 in every row except mirror-only, where it is
2523/4500 = 0.5607. Every row passes its criteria, with 5/5 conditions ahead
in at least 2 of 3 seeds (mirror-only: 3/3).

| Comparator (selected `w_avg` unless stated) | Comparator pooled | Diff (pts) | Paired CI95 (pts) | Pairs ahead |
| --- | --- | --- | --- | --- |
| Mirror-only primary (`same_*`, 9 pairs) | 2080/4500 = 0.4622 | +9.84 | [+6.69, +13.00] | 9/9 |
| `mc_random_cards` | 3333/7500 = 0.4444 | +12.83 | [+9.74, +15.91] | 15/15 |
| `mc_snapshot_cards` (`G_mc` / `G_frozen`) | 2975/7500 = 0.3967 | +17.60 | [+14.91, +20.29] | 15/15 |
| `mc_mixed_cards` (`G_mixed`) | 3018/7500 = 0.4024 | +17.03 | [+14.37, +19.69] | 15/15 |
| `td_lambda_snapshot_cards` (`G_td_lambda`) | 3021/7500 = 0.4028 | +16.99 | [+14.74, +19.23] | 15/15 |
| `td_lambda_mixed_cards` | 3104/7500 = 0.4139 | +15.88 | [+13.42, +18.34] | 15/15 |
| `mc_random_base21` | 3271/7500 = 0.4361 | +13.65 | [+10.64, +16.66] | 15/15 |
| `mc_snapshot_base21` | 3047/7500 = 0.4063 | +16.64 | [+12.24, +21.04] | 14/15 |
| `mc_mixed_base21` | 3104/7500 = 0.4139 | +15.88 | [+12.61, +19.15] | 15/15 |
| `td_lambda_random_base21` | 3356/7500 = 0.4475 | +12.52 | [+9.63, +15.41] | 15/15 |
| `td_lambda_snapshot_base21` | 3134/7500 = 0.4179 | +15.48 | [+12.82, +18.14] | 15/15 |
| `td_lambda_mixed_base21` | 3317/7500 = 0.4423 | +13.04 | [+9.58, +16.50] | 15/15 |
| Frozen BD init (`base21`) | 3072/7500 = 0.4096 | +16.31 | [+14.23, +18.38] | 15/15 |
| `RandomPolicy` | 438/7500 = 0.0584 | +51.43 | [+49.57, +53.28] | 15/15 |
| Oracle-best learner (per pair, best of 12) | 3679/7500 = 0.4905 | +8.21 | [+4.35, +12.08] | 14/15 |

- **Mirror-only.** In a mirror the opponent's decklist is the searcher's own,
  so the open-decklist assumption gives ISMCTS no information the learners
  lack. The mirror-only comparison passes on its own: +9.84 points, 9/9 pairs.
- **The only trailing pair.** One learner job beat ISMCTS on its pair:
  `random_opus1` seed 24, `mc_snapshot_base21`, 347/500 = 0.694 against
  ISMCTS's 305/500 = 0.610. It is 1 of 180 cell-pairs. The same job is the
  oracle-best learner's 1/15 trailing pair. It sits inside the registered
  analysis and is reported only for transparency.
- **Oracle-best learner.** This comparator is selected on the evaluation data
  itself, so it is biased toward the baselines (protocol §1). ISMCTS clears it
  anyway.
- `td_lambda_random_base21` happens to have the same pooled total as the
  primary cell (3356/7500). Its per-job values differ, as its paired CI
  shows.

**Against `RandomPolicy`** (50 games per job, a 750-game subset; reported,
not used to rescue anything):

- ISMCTS won 725/750 = 0.9667, CI95 [0.951, 0.977], so `pass_gate` holds.
- By condition it ranged 0.953–0.980.
- Paired against each of the 12 learner cells, re-scored on exactly these
  subset games, ISMCTS passes every comparison:
  - the difference ranges from +4.27 points (`td_lambda_random_cards`,
    693/750 = 0.924) to +8.67 points (`mc_snapshot_cards`, 660/750 = 0.880);
  - pairs ahead range from 11/15 to 15/15;
  - conditions ahead range from 4/5 to 5/5.

**Frozen controls and calibration** (the same games, no training):

| Control | Against the snapshot | CI95 | Against the random subset |
| --- | --- | --- | --- |
| BD init (`base21`) | 3072/7500 = 0.4096 | [0.399, 0.421] | 650/750 = 0.867 |
| `RandomPolicy` | 438/7500 = 0.0584 | [0.053, 0.064] | 372/750 = 0.496 |
| Snapshot mirror | 3760/7500 = 0.5013 | [0.490, 0.513] | 700/750 = 0.933 |

The snapshot mirror at 0.501 and `RandomPolicy` against the random subset at
0.496 are consistent with a seat-balanced paired schedule on both yardsticks.

**Per match.** This is evaluation only; nothing was tuned per match.
Rates are against the snapshot, pooled over seeds, and the primary baseline is
the comparator.

- The mirror conditions are single matches; see the per-condition table in §2.
- In `starter_mix`, ISMCTS is ahead in 8 of 9 ordered deck matches:

  | ISMCTS deck v opponent deck | ISMCTS | Baseline | Diff (pts) |
  | --- | --- | --- | --- |
  | FFVII v FFVII | 99/180 = 0.550 | 0.444 | +10.6 |
  | FFVII v FFX | 112/180 = 0.622 | 0.650 | −2.8 |
  | FFVII v FFXIII | 120/165 = 0.727 | 0.442 | +28.5 |
  | FFX v FFVII | 94/180 = 0.522 | 0.278 | +24.4 |
  | FFX v FFX | 103/180 = 0.572 | 0.417 | +15.6 |
  | FFX v FFXIII | 108/150 = 0.720 | 0.533 | +18.7 |
  | FFXIII v FFVII | 65/165 = 0.394 | 0.291 | +10.3 |
  | FFXIII v FFX | 61/150 = 0.407 | 0.313 | +9.3 |
  | FFXIII v FFXIII | 81/150 = 0.540 | 0.493 | +4.7 |

- `random_opus1` produced 381 distinct element-pair matches over 1,500 games,
  with 3–12 games each. ISMCTS is ahead in 196, behind in 79 and tied in 106.
  These matches are too sparse to interpret one by one, and no per-match claim
  is made.

**Per card.** These figures are descriptive frequencies, not causal per-card
attribution.

- **ISMCTS:** 63,821 `PlayCard` choices over 210 distinct codes, plus 528
  `DiscardOne` choices, in its 7,500 games against the snapshot.
- **The registered comparison source** is the primary baseline's
  `card_log_final`. It counts the *last* (unselected) policy's two final
  evals, against the snapshot and against random: 15,000 games, 113,829 plays
  and 209 codes. The two sources therefore differ in both policy and opponent
  mix.
- **Shares of plays:**
  - The most-played codes are similar: `1-198S` 2.74% vs 2.66%, `1-216S`
    2.65% vs 3.32%, `1-213S` 2.57% vs 3.13%.
  - ISMCTS plays relatively more `1-206S` (1.47% vs 0.63%), `1-159C` (1.25%
    vs 0.40%), `1-068C` (1.14% vs 0.30%) and `1-077C` (0.90% vs 0.20%).
  - It plays relatively fewer `1-201S` (2.13% vs 3.20%), `1-078C` (0.90% vs
    1.96%), `1-202S` (1.84% vs 2.61%) and `1-054C` (1.03% vs 1.71%).
- No per-card, matchup or knowledge claim is made.

## 4. Search statistics and throughput

Totals over all 8,250 ISMCTS games:

- **Decisions:** 321,355. Of these, 214,973 (66.9%) ran a search; the other
  106,382 had a single legal action and returned it without searching.
- **Iterations:** 10,748,650, which is exactly 50 per search.
- **Rollouts:** 65.5 simulated steps per iteration on average. No rollout hit
  the 5,000-step cap (0 rollout truncations).

Speed and memory (overall, then the range across the 15 jobs):

| Measure | Overall | Per-job range |
| --- | --- | --- |
| Seconds per search | 3.19 | 2.97–3.48 |
| Iterations per second, per process | 15.7 | 14.4–16.8 |
| Seconds per game | 83.3 | 73–99 |

The slowest condition was `same_FFX`, at 3.45–3.48 s per search. Max RSS was
218 MB per process.

- **Where the time goes:**
  - 190.96 process-hours of ISMCTS game time, 99.9% of it inside searches.
  - The ISMCTS stage took about 16.5 h of wall clock on 12 workers. It ran
    from 19:32 on 2026-12-10 to the interruption at 08:15:56, then from
    08:20:25 to 12:08:46.
  - That is about 500 games/h, against the protocol's estimate of about 575
    games/h. For several hours the machine was shared with another session's
    processes, which slowed searches.
  - The budget is a fixed iteration count, not a time limit. Contention
    therefore changed only speed, never a decision, and the replays (§5)
    support this.
- **Cost relative to linear-Q:**
  - ISMCTS takes 83.3 s per game. Frozen linear-Q policies took 0.075 s per
    game on the same games, in the `frozen` stage. ISMCTS is therefore about
    1,100× slower per game.
  - The learner baseline jobs averaged 281 s each, for about 3,600 games
    including training.
- **Headless:** `render_mode` is `None`. ISMCTS refuses to search if a render
  mode is set. A spot check found that `pygame` is never imported during
  searches.
- **Profile** (exploratory, measured during the run; not evidence):
  - About 91% of search time is engine `env.step` (`rules.apply`).
    Legal-action enumeration takes about 35% of step time, payment options
    about 21%, and rule processing about 21%.
  - Cloning plus determinization takes about 6%.

  The main speed-up lever is therefore the engine's hot paths. Such changes
  must be behavior-identical and regression-tested against recorded games
  (§6).

## 5. Safety, reproducibility, tests, artifacts

**Safety** was counted from every game record and job, and `safety_ok` is
true:

- **ISMCTS games:** 8,250 recorded, 8,250 unique and 8,250 expected.
  - Aborted 0, crashes 0, action-space overflows 0, draws 0, truncated 0.
  - Searches verified: 214,973/214,973, all fingerprints unchanged, with 0
    live-game contamination.
  - Known opponent Hand cards kept by determinization under `reveal=forget`:
    **0**.
- **Baselines:**
  - 180/180 jobs present.
  - Crashes 0, overflows 0, `remedy_aborted` 0, non-finite values 0.
  - Draws and truncated games in the selected held-out evals: 0.
    `train_draws`: 0.
- **Frozen controls:** 0 aborted.

**Reproducibility:**

- **Replay files.** One file per `PYTHONHASHSEED` (0 and 2), each from a
  separate invocation. Each replayed:
  - the first held-out game against the snapshot from each of the 15 ISMCTS
    jobs, in a fresh process;
  - every one of the 180 baseline checkpoint selections.

  All 30 game checks and all 360 selection checks match exactly. The game
  checks compare winner, steps, turns, decisions, searches, single-action
  decisions, iterations, simulated steps and card choices.
- **Extra check (not pre-registered):** three post-resume games replayed
  exactly (§1).
- **Independent recomputation.** The primary statistics were recomputed from
  the raw per-game JSONL and the baseline job JSONs, separately from
  `analyze`. The result matched `analysis.json` exactly. The recomputation
  also checked:
  - the count and uniqueness of games;
  - the held-out game-seed schedule and the seat mapping;
  - every record's safety and search fields (`decisions = searches +
    single_action`, 50 iterations per search);
  - the primary baseline jobs' `eval_spec`, commit and `PYTHONHASHSEED`;
  - the committed snapshot's SHA-256, which is still
    `055215857232dfa4eca03804d7c01251f47d00ab4a67c4a6f0dd3678841e3708`.

**Tests and lint on this tree:**

- **Full suite:** 1103 passed, 53 skipped, 2 xfailed. That is the 1080 /
  53 / 2 baseline on merged main `79ea1ce` plus the 23 new ISMCTS tests in
  `tests/test_simulation_ismcts.py` (listed in protocol §6).
- **On a local merge preview** with current `main` (`13aab6a`, four newer
  UI and lockfile commits that touch none of this branch's files), the full
  suite gives 1124 passed, 53 skipped and 2 xfailed.
- `ruff check .` is clean (ruff 0.17.7, the upgraded virtualenv's version).
- `ruff format --check .` is at the pre-existing baseline:
  - the same 14 pre-existing files, none touched by this branch, would be
    reformatted;
  - every new file, both docs included, is formatted;
  - there was no repo-wide reformat.

  It reports 152 files already formatted rather than the earlier 132,
  because ruff 0.17.7 also checks the repo's 20 Markdown files.
- `git diff --check` is clean.

**Artifacts** are kept in scratch outside the repo, about 111 MB, and are not
committed:

- 15 per-game JSONL files and 15 per-job summaries;
- 180 baseline job JSONs with their last and selected weights files, plus the
  baselines' `raw.json` and `run_meta.json`;
- 45 frozen-control JSONs and `baselines_random_subset.json`;
- both replay files, `run_meta.json` and `analysis.json`.

No checkpoint from this run is committed. No pre-existing repo output,
checkpoint, renderer, CLI, test-data or engine file was touched. The only
engine-package addition is the standalone `engine/clone.py`.

## 6. Scope, recommendation, and what remains unverified

**Verified here, and only here.**

- **The player:** SO-ISMCTS as implemented in `learning/ismcts.py`, with:
  - 50 iterations per decision and c = 0.7;
  - random rollouts capped at 5,000 steps;
  - `reveal=forget` with the open-decklist information model;
  - `verify` on.
- **The conditions and seeds:** the five conditions, on fresh seeds 22–24.
- **The opponents:** the committed snapshot (the primary yardstick) and
  `RandomPolicy` (the secondary yardstick, on a 50-game subset per job).
- **The comparators:** the 12 linear-Q cells, retrained fresh on the same
  seeds by the unchanged TD-track runner, plus the frozen controls.

**Verified results:**

- **The primary improvement** over `td_lambda_random_cards`: +12.52 points,
  CI [+9.57, +15.47].
- **Absolute strength** against the snapshot: CI low 0.561, above 0.5.
- **The mirror-only primary:** +9.84 points, CI [+6.69, +13.00].
- **Improvements over the other 11 learner cells,** the BD init,
  `RandomPolicy` and the oracle-best learner.
- **The vs-random `pass_gate`** and paired passes on the small random subset.

**Caveats that bound these claims:**

- **Planner, not learner.** ISMCTS trains no weights. Nothing here shows that
  any learner improved.
- **Open decklist.** Outside the mirrors, ISMCTS knows the multiset of the
  opponent's hidden cards (not where they are). The linear features carry no
  opponent-decklist information.
  - The mirror-only comparison passes on its own, so the improvement does
    not require that knowledge.
  - The larger non-mirror margins, however, may partly reflect it:
    `random_opus1` +19.80 and `starter_mix` +13.27 against +6.33 to +13.60
    in the mirrors. This protocol does not separate the two effects.
- **Cost.** ISMCTS takes about 3.2 s per decision and about 83 s per game on
  this machine, about 1,100× a linear-Q policy. Real-time play, and bulk data
  generation (for example as a teacher), are correspondingly expensive.
- **Opponents.** Only the committed snapshot and `RandomPolicy` were tested.
  Nothing is claimed against other policies, ISMCTS itself, humans, or other
  decks or formats.

**Not verified and not claimed:**

- other iteration budgets, exploration constants, time budgets, or heuristic
  or learned rollout and value functions;
- multiple-observer ISMCTS, PIMC or determinized UCT;
- search-as-teacher distillation, or AlphaZero/MuZero-style training;
- masked PPO, SARSA, Q, CFR, DQN, advantage baselines or λ variants;
- deck conditioning, blends, knowledge graphs, or reveal variants (`persist`
  exists for tests only);
- any engine speed-up;
- any per-card or per-match claim.

**Recommendation.** Keep SO-ISMCTS at these settings as the repo's strongest
verified player against the committed snapshot, and as a benchmark for future
learners. Any extension is a new owner choice that needs its own
pre-registration with fresh seeds (25 or later) and disclosure of this run
(protocol §7). Possible extensions include:

- a larger budget;
- heuristic or value-evaluated rollouts;
- behavior-identical engine fast paths, regression-tested by replaying
  recorded games, to cut the ~1,100× cost;
- ISMCTS as a teacher for a learner.

This PR (code, tests, protocol and this results doc) is **ready for the
owner's review and merge decision**. No merge is performed by this change.
