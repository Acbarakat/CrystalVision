# Search distillation (Expert Iteration): verified results (#122)

> **Sub-decision mode.** Every result in this document was measured with the
> heuristic sub-decisions of #119 Stage A for both seats
> (`SeededSelectors.from_spec(seed, "heuristic")`: heuristic targets, EX
> Burst, "you may" and effect discards, `HeuristicPaymentAgent` payments).
> The numbers are **not comparable** with results measured under the
> deterministic defaults (#80–#94, the ladder's `snapshot_det`); see
> [simulation.md](simulation.md#sub-decision-selectors-deterministic-random-heuristic-issue-119).

**Answer first: Stage 1 is verified, and Stage 2 is `PARTIAL`.** In Stage
1, the distilled network beats the strongest linear learner by about 31
points and also beats its own teacher. Stage 2's guided search beats
ISMCTS50 by 24–28 points, but its registered equal-time arm went over the
time tolerance. The protocol is
[phase-distill-protocol.md](phase-distill-protocol.md). Its code, tests and
text were committed as `954b371` before any block-1 data game, protocol
network, baseline, held-out evaluation or search game.

**Stage 1 (behaviour cloning, raw network, no search).** A 402,562-parameter
set transformer was trained on the GPU to clone SO-ISMCTS's moves (50
iterations, heuristic sub-decisions) from 960 teacher games (40,171
decisions), then played on the CPU as a plain argmax over legal actions.
On the same 7,500 held-out games against the committed snapshot it beat the
strongest verified linear learner, retrained fresh on the same seeds:

- The network won 5383/7500 = **0.7177**; `td_lambda_random_cards` won
  3092/7500 = **0.4123**.
- The pooled difference is **+30.55 points**. The paired 95% CI is
  **[+26.30, +34.79]** (15 pairs), and the unpaired Newcombe CI is
  [+29.03, +32.05].
- The network was ahead in **15/15** pairs, and in all three seeds of each of
  the **5/5** conditions.

All five Stage 1 gate items pass: CI, seed rule, safety, reproducibility,
and tests and lint. Both claimed secondaries pass too:

- **Absolute strength:** the network pools 0.7177 against the snapshot,
  Wilson CI95 [0.707, 0.728]. The CI low is above 0.5.
- **Mirror-only primary:** +29.93 points, paired CI [+22.60, +37.27], 9/9
  pairs.
- **Reported, not claimed:**
  - Against `RandomPolicy`, the network leads the baseline by +11.05
    points.
  - **The student beats its teacher (descriptive).** On the 500-game search
    subset, the seed-25 network won 372/500 = 0.744. The 50-iteration
    ISMCTS teacher won 324/500 = 0.648 on the same games. That is +9.6
    points, paired CI [+4.6, +14.6]. Seeds 26 and 27 are +6.6 and +7.2,
    both with CI low above 0.
  - **Cost:** about 0.29 s per network game, against 0.10 s for linear-Q
    and 127 s for ISMCTS (about 440× cheaper than ISMCTS).

**Stage 2 (network-guided search): `PARTIAL`.** The guided searcher uses
PUCT priors and the network value at leaves, with Gumbel sequential halving
at the root. It played the same 500 subset games as vanilla ISMCTS50
(324/500 = 0.648):

- **`guided_time` (the registered equal-time arm, 235 iterations):**
  - It won 464/500 = **0.928**, **+28.00 points**, paired CI95
    **[+23.69, +32.31]**, positive in 5/5 conditions.
  - It took **1.122×** ISMCTS's mean seconds per search (5.27 s against
    4.69 s). The registered tolerance is 1.10×, so the equal-time claim is
    `PARTIAL` (protocol §7).
  - The calibration's equal-time rule used the cost per iteration at 50
    iterations. Deeper trees at 235 iterations cost about 24% more per
    iteration (22.4 ms against 18.1 ms).
  - Measured per game rather than per search, the two arms spent the same
    total time: 126.9 s per game each, and 63,352 against 63,336 s of
    search over the 500 games. The guided games were shorter (13.8 against
    17.1 turns) and needed 11% fewer searches. That per-game equality is
    descriptive, not the registered criterion.
- **`guided_iter` (pre-registered secondary, equal iterations: 50):**
  - It won 443/500 = **0.886**, **+23.80 points**, paired CI95
    **[+19.38, +28.22]**, positive in 5/5 conditions.
  - It used **0.219×** ISMCTS's time per search (1.03 s against 4.69 s) and
    25.9 s per game against 126.9 s.
  - It meets every criterion registered for the Stage 2 claim. Guided
    search therefore beats ISMCTS50 while using about a fifth of its time.
    That is a stronger statement than "at equal wall-clock", but it comes
    from the registered secondary arm, not from the registered equal-time
    arm.

**Scope.** These are behaviour cloning results (Stage 1) and one round of
guided search (Stage 2), with heuristic sub-decisions, on the five
conditions, against the committed snapshot. The teacher is SO-ISMCTS at 50
iterations with random rollouts. The data is 960 teacher games, the
networks have 0.4M parameters, and evaluation is the raw argmax on the CPU.

Stage 3 (iterating with the guided searcher, DAgger relabelling) was **not
run** (§6). No ladder re-rating is claimed. The network is registered as
`network_heur` for that.

## 1. What was run

- **Runner and environment.**
  - Runner: `crystalvision.simulation.learning.phase_distill`, per protocol
    §5.
  - Run commit: `954b371915160e5542a3f24f48bf9017dff535e1` (the
    pre-registration commit, pushed before the run started). The run used a
    clean detached checkout of that commit, so later edits in the working
    tree could not reach it.
  - It ran as a user systemd service (`cv-distill-protocol`), with
    `PYTHONPATH=.`, `SDL_VIDEODRIVER=dummy` and 12 workers.
  - `PYTHONHASHSEED=0` for every stage, except the second replay
    invocation, which used `PYTHONHASHSEED=2`.
  - Output: scratch outside the repo (`/tmp/opencode/distill-runs/protocol`,
    not committed).
  - Machine: i7-5960X under WSL2 (7 physical cores / 14 threads, 47 GB RAM)
    and an RTX 4090 for training only.
  - Software: Python 3.12.3, torch 2.11.0+cu128, numpy 2.5.5. The
    virtualenv's `pip freeze` was saved at the start and at the end of the
    run. The two lists are identical: nothing in the shared virtualenv
    changed during the run.
- **Stages, in the registered order (PST, 2026-12-23):**
  1. **Data, block 1:** 640 teacher games (5 conditions × (64 self-play + 64
     against the snapshot)), 12:11–16:12. Block 0's 320 games were already on
     file from the pilot (09:52–11:55, commit `3f91e4d`; protocol §10).
  2. **Encode:** re-played all 960 games from their action logs, checked
     every recorded decision's legal keys, and replayed all 960
     `GameRecorder` files to their digests (0 failures). The result is
     40,171 decisions: 27,376 self-play and 12,795 against the snapshot.
     Dataset SHA-256 `69fdbe6c77cbedc94b78107d613d81d6916cc3c3942f0635d07c81b60e724486`.
  3. **Train:** seeds 25, 26 and 27 on the GPU, 16:12–16:25 (189–284 s
     each).
  4. **Baselines:** 15 `phase_td` jobs (`td_lambda`, random opponent,
     `cards` arm, `--sub-decisions heuristic`, seeds 25–27), 16:25–16:37.
  5. **Eval:** 15,000 network games plus 10,000 frozen-control games on the
     held-out schedule, 16:37–16:45.
  6. **Search:**
     - Calibration: 20 `ismcts` games and 20 guided games at 50
       iterations, in one pool, 16:45–16:49. That gave 4.265 s per vanilla
       search and 18.13 ms per guided iteration, so `guided_time` got **235
       iterations**.
     - The 500-game subset per arm: `ismcts` 16:49–18:20, `guided_time`
       18:20–19:52, `guided_iter` 19:52–20:08.
  7. **Replay:** under `PYTHONHASHSEED=0`, then in a separate invocation
     under `PYTHONHASHSEED=2`, 20:08–20:12 and 20:12–20:15.
  8. **Analyze:** 20:15.
- **No interruptions, restarts or deviations in execution.** The run went
  through every stage in one pass. Block 0 is part of the training data by
  design and is disclosed in protocol §10.
- **Baseline.** `td_lambda_random_cards`, retrained fresh on seeds 25–27 by
  `phase_td.main` with `--sub-decisions heuristic`:
  - starting from the committed BD init, with the BD settings (alpha 0.01,
    `avg_beta` 0.0001, gamma 0.995, epsilon 0.1, weight averaging), λ 0.8;
  - 500 training games, `checkpoint_select` on (50 check games per order);
  - it delivers its checkpoint-selected `w_avg`.

  Its held-out evaluations are the same 500 games per condition and
  opponent as the network's. The opt-in `--sub-decisions` argument (new in
  this branch) passes the mode to every training, checkpoint and held-out
  game of the job. Without it, `phase_td` output is unchanged.

## 2. Stage 1 primary result: network − `td_lambda_random_cards`

| Side | Wins/games vs snapshot | Rate | Wilson CI95 | CI low > 0.5 |
| --- | --- | --- | --- | --- |
| network (seeds 25–27) | 5383/7500 | **0.7177** | [0.707, 0.728] | yes |
| `td_lambda_random_cards` | 3092/7500 | 0.4123 | [0.401, 0.423] | no |

- Pooled difference **+30.55 points**; paired mean +30.55; paired CI95
  **[+26.30, +34.79]** over 15 (condition, seed) pairs; Newcombe
  [+29.03, +32.05].
- Pairs with the network ahead: **15/15**. Conditions with the network ahead
  in at least 2 of 3 seeds: **5/5**.

| Condition | Network | `td_lambda_random_cards` | Diff (pts) | Seed diffs 25 / 26 / 27 (pts) | Seeds ahead |
| --- | --- | --- | --- | --- | --- |
| `starter_mix` | 1094/1500 = 0.729 | 589/1500 = 0.393 | +33.67 | +36.0 / +31.0 / +34.0 | 3/3 |
| `random_opus1` | 1044/1500 = 0.696 | 605/1500 = 0.403 | +29.27 | +31.4 / +24.0 / +32.4 | 3/3 |
| `same_FFVII` | 1114/1500 = 0.743 | 617/1500 = 0.411 | +33.13 | +37.8 / +30.0 / +31.6 | 3/3 |
| `same_FFX` | 1168/1500 = 0.779 | 594/1500 = 0.396 | +38.27 | +43.0 / +32.8 / +39.0 | 3/3 |
| `same_FFXIII` | 963/1500 = 0.642 | 687/1500 = 0.458 | +18.40 | +16.8 / +18.8 / +19.6 | 3/3 |

## 3. Stage 1 secondary comparisons

Each is under the primary's criteria plus safety and evidence (protocol §1).
None upgrades or rescues anything.

- **Absolute strength against the snapshot (claimed).** The network pools
  5383/7500 = **0.7177**, Wilson CI95 **[0.707, 0.728]**, so the CI low is
  above 0.5 (`pass_gate`). By seed:

  | Seed | Wins/games | Rate | Wilson CI95 |
  | --- | --- | --- | --- |
  | 25 | 1868/2500 | 0.7472 | [0.730, 0.764] |
  | 26 | 1705/2500 | 0.6820 | [0.663, 0.700] |
  | 27 | 1810/2500 | 0.7240 | [0.706, 0.741] |

  - Seat split: first 2758/3750 = 0.736, second 2625/3750 = 0.700.
  - By opponent seed: 0.709–0.734 across the five.
- **Mirror-only primary (claimed).** On `same_FFVII`, `same_FFX` and
  `same_FFXIII`: network 3245/4500 = 0.7211 against 1898/4500 = 0.4218,
  **+29.93 points**, paired CI95 **[+22.60, +37.27]** (9 pairs), Newcombe
  [+27.97, +31.86]. The network was ahead in 9/9 pairs and in 3/3
  conditions. In a mirror the teacher's open-decklist assumption gives it
  nothing the student lacks.
- **Against `RandomPolicy` (reported).** Network 7302/7500 = 0.9736
  (Wilson [0.970, 0.977]); baseline 6473/7500 = 0.8631. That is **+11.05
  points**, paired CI95 [+9.83, +12.28], 15/15 pairs, 5/5 conditions.
- **Frozen controls (seed 25 only, the same held-out games):**

  | Control | vs snapshot | vs `RandomPolicy` |
  | --- | --- | --- |
  | snapshot mirror (linear-Q) | 1246/2500 = 0.498 [0.479, 0.518] | 2282/2500 = 0.913 |
  | `RandomPolicy` | 220/2500 = 0.088 [0.078, 0.100] | 1247/2500 = 0.499 |

  The mirror's 0.498 shows that the held-out yardstick is calibrated under
  heuristic sub-decisions.
- **Training (descriptive).** All three seeds used the same dataset; only
  the initialization and minibatch order differ.

  | Seed | Weights SHA-256 | Epochs (best) | Val. top-1 agreement | Val. policy CE | Value: val. BCE / accuracy vs outcome | GPU seconds |
  | --- | --- | --- | --- | --- | --- | --- |
  | 25 | `2c1ec5d241b7` | 24 (16) | 0.487 | 1.0480 | 0.454 / 0.760 | 284 |
  | 26 | `7f2b5312f63a` | 15 (7) | 0.485 | 1.0517 | 0.448 / 0.764 | 189 |
  | 27 | `d18c62433b82` | 22 (14) | 0.486 | 1.0489 | 0.457 / 0.761 | 253 |

  - Validation is 89 whole games (3,569 decisions); training is 871 games
    (36,602 decisions).
  - Top-1 agreement is with the teacher's move. A uniform guess over the
    action groups would score about 0.35.
  - The value columns are for the refit head, which kept 10, 13 and 3 refit
    epochs. A constant predictor scores BCE 0.693.
  - Seed variance here reflects training only, since the dataset is shared.

## 4. Stage 2: guided search

- **The searcher** (`learning/guided.py`, the seed-25 network):
  - It is SO-ISMCTS with a network prior per node and PUCT below the root
    (c_puct 1.25, first-play urgency from the node's value).
  - The network value is backed up at newly reached nodes instead of a
    rollout.
  - At the root it uses Gumbel sequential halving (m = 16, c_visit 50,
    c_scale 1.0).
  - `verify` was on.
- **Calibration** (protocol §7; 20 games per arm, one pool, block 8):
  4.265 s per vanilla search and 18.13 ms per guided iteration at 50
  iterations. That gives `guided_time` = floor(4.265 / 0.01813) = **235
  iterations**.
- **The subset:** the first 10 games of every (opponent seed, seat order)
  block of the held-out schedule against the snapshot, 100 per condition,
  500 per arm. All three arms played the same games with the same search
  seeds.

| Condition | `ismcts` (50 it.) | `guided_iter` (50 it.) | `guided_time` (235 it.) | network seed 25 (no search) |
| --- | --- | --- | --- | --- |
| `starter_mix` | 66/100 | 88/100 | 94/100 | 78/100 |
| `random_opus1` | 61/100 | 89/100 | 90/100 | 73/100 |
| `same_FFVII` | 61/100 | 84/100 | 92/100 | 70/100 |
| `same_FFX` | 70/100 | 93/100 | 98/100 | 83/100 |
| `same_FFXIII` | 66/100 | 89/100 | 90/100 | 68/100 |
| **All** | **324/500 = 0.648** [0.605, 0.689] | **443/500 = 0.886** [0.855, 0.911] | **464/500 = 0.928** [0.902, 0.948] | **372/500 = 0.744** |

**Game-level paired differences against `ismcts` on the 500 games:**

| Arm | Diff (pts) | Paired CI95 | Games won only by the arm / only by ISMCTS | Conditions positive | Seconds per search (ratio to `ismcts`) | Registered criteria |
| --- | --- | --- | --- | --- | --- | --- |
| `guided_time` | **+28.00** | [+23.69, +32.31] | 150 / 10 | 5/5 | 5.266 (**1.122**) | CI yes, conditions yes, **time no** → `PARTIAL` |
| `guided_iter` (secondary) | **+23.80** | [+19.38, +28.22] | 137 / 18 | 5/5 | 1.026 (0.219) | all met |

- **Why `guided_time` went over time.** The per-iteration cost grows with
  tree depth. At 50 iterations it was 18.1 ms per iteration in the
  calibration (20.5 ms on the subset); at 235 iterations it was 22.4 ms.
  The registered rule extrapolated linearly from 50 iterations. The
  vanilla search was also measured with its exact early stop (43.9 of 50
  iterations per search on average), which made the reference stricter, as
  registered.
- **Per game, the time was equal.** Each arm averaged 126.9 s per game.
  Guided games ended sooner (13.8 against 17.1 turns, 12,031 against 13,501
  searches). This is descriptive; the registered criterion is per search.
- **Search statistics:**
  - `ismcts`: 43.9 iterations per search and 65 simulated steps per
    iteration (random rollouts), 0 rollout truncations.
  - `guided_iter`: 3.9 simulated steps per iteration and 67.6 network calls
    per search.
  - `guided_time`: 5.4 simulated steps per iteration and 310 network calls
    per search.
  - Network calls exceed iterations, because a node is re-evaluated when a
    determinization shows legal keys without a prior.
- **Seat split** (first / second): `ismcts` 168/250 and 156/250;
  `guided_iter` 228/250 and 215/250; `guided_time` 234/250 and 230/250.
- **What this does and does not show.**
  - With 500 games the CI half-width is about 4–5 points. Both guided arms
    clear ISMCTS50 by more than 19 points at the CI low.
  - The registered equal-time claim is still `PARTIAL`, and no rule was
    changed to rescue it.
  - The `guided_iter` result is the registered secondary. It means "guided
    search at 50 iterations beats ISMCTS at 50 iterations, at about a fifth
    of the cost per search." Taken together with the per-game timing, that
    supports guided search at equal or lower wall-clock time. As a claim
    under the registered rule it remains `PARTIAL`.

**Cost per game** (wall time of the whole game, both seats, 12 workers on 14
threads):

| Player (vs the snapshot) | Seconds per game | Relative to the network |
| --- | --- | --- |
| linear-Q (snapshot mirror) | 0.103 | 0.35× |
| `RandomPolicy` | 0.099 | 0.34× |
| **network (raw argmax)** | **0.291** (23.2 network calls per game) | 1× |
| `guided_iter` (50 iterations) | 25.9 | 89× |
| `ismcts` (50 iterations, early stop) | 126.9 | 436× |
| `guided_time` (235 iterations) | 126.9 | 436× |

The network wins about 31 points more often than the strongest linear
learner, at about 3× a linear-Q game's cost. It also beats ISMCTS50 at about
1/440 of its cost per game.

## 5. Safety, reproducibility, tests, artifacts

**Safety** was counted from every game record and job, and `safety.pass` is
true:

- **Teacher data:** 960 games recorded, 960 expected.
  - Aborted 0, engine crashes 0.
  - Searches verified: 40,171/40,171, with 0 live-game contamination and 0
    known opponent Hand cards kept by determinization under
    `reveal=forget`.
  - All 960 `GameRecorder` files replayed to their recorded digests in the
    `encode` stage.
- **Network held-out games:** 15,000 recorded, 15,000 expected, all unique.
  - Aborted 0, draws 0, truncated 0.
  - Every game seed follows the held-out formula, and every seat mapping is
    right.
  - In every record, `decisions = network_calls + single_action`.
- **Frozen controls:** 10,000 games, with 0 aborted, drawn or truncated.
- **Search subset:** 1,500 games over three arms.
  - Aborted 0, draws 0, truncated 0.
  - Searches verified: 38,073/38,073, with 0 contamination and 0 known
    cards kept.
  - Every guided search used exactly its budget (50 or 235 iterations).
    Every `ismcts` search used at most 50.
- **Baselines:**
  - 15/15 jobs present.
  - Crashes 0, overflows 0, `remedy_aborted` 0, `train_draws` 0, non-finite
    weights 0.
  - Draws and truncated games in the selected held-out evals: 0.
  - Every job records commit `954b371`, `PYTHONHASHSEED=0`, heuristic
    sub-decisions and the 9,000,000 held-out space.

**Reproducibility:**

- **Replay files.** One file per `PYTHONHASHSEED` (0 and 2), each from a
  separate invocation in fresh processes. Each replayed:
  - the first held-out game against the snapshot of all 15 network jobs and
    of both frozen controls in each condition (25). These were checked
    field for field, including the network call count;
  - the first subset game of each search arm in each condition (15). These
    were checked on winner, steps, turns, searches, iterations, simulated
    steps and card choices;
  - all 15 baseline checkpoint selections;
  - the first vs-snapshot data game of blocks 0 and 1, checked on moves,
    decisions with their visit counts, winner and record digest;
  - the hash checks of all three checkpoints.

  Every check matches under both hash seeds (`replay.pass` is true).
- **Independent recomputation.** The primary statistic was recomputed from
  the raw per-game JSONL and the baseline job JSONs, separately from
  `analyze`. It matched `analysis.json` exactly (5383 against 3092, paired
  CI [+26.31, +34.79]). The committed snapshot's SHA-256 is still
  `055215857232dfa4eca03804d7c01251f47d00ab4a67c4a6f0dd3678841e3708`.
- **GPU training is not bitwise reproducible.** The checkpoints are the
  artifacts. Every evaluation replays exactly from them on the CPU (one
  thread, `torch.use_deterministic_algorithms(True)`).

**Tests and lint on this tree:**

- **Full suite:** 2571 passed, 53 skipped. The 7 warnings all come from the
  pre-existing `tests/test_models_*` files.
  - `tests/test_simulation_distill.py` has 35 tests: 34 at the
    pre-registration commit, plus the test for the committed `network_heur`
    checkpoint.
  - Without torch, the module imports and its torch tests skip. A
    subprocess test hides torch and checks this.
- `ruff check` is clean on every changed file, and every new file is
  formatted (ruff format and black). `ladder.py` already had one line that
  ruff format would change before this branch; that line is untouched.
- `git diff --check` is clean.

**Artifacts.**

- **Committed:**
  - the seed-25 checkpoint,
    `crystalvision/simulation/learning/weights/distill_net_seed25.pt` (1.6
    MB, SHA-256
    `2c1ec5d241b73aaed1fb4084d7b7c2d956381cd4cc759b39f65db07e954ad2d7`),
    with its `.json` sidecar;
  - the run's `analysis.json`, as `docs/phase-distill-results/analysis.json`.
- **Scratch outside the repo, about 51 MB, not committed:**
  - the data game files and 960 game records;
  - the dataset and its manifest;
  - the three checkpoints and 15 baseline jobs;
  - the evaluation, calibration and search records;
  - both replay files, `run_meta.json` and the virtualenv freezes.

No engine, rules, renderer or CLI file was changed. `phase_td` and
`phase2g` gained only the opt-in `sub_decisions` argument, and their default
output is unchanged.

## 6. Scope, what was not done, and what remains unverified

**Verified here, and only here.**

- **Stage 1 player:** the raw argmax of `DistillNet` (`NetConfig()`: d_model
  128, 2 attention blocks, 402,562 parameters) as trained by
  `phase_distill.TRAINING`. It was trained on 960 SO-ISMCTS games (50
  iterations, c 0.7, random rollouts, `reveal=forget`, open decklists) with
  heuristic sub-decisions for both seats.
- **Comparator:** `td_lambda_random_cards`, retrained fresh on seeds 25–27
  under the same sub-decisions.
- **Yardstick:** the committed snapshot with heuristic sub-decisions, on the
  held-out schedule of the five conditions. `RandomPolicy` is reported
  only.
- **Stage 2:** the guided searcher of `learning/guided.py` with the seed-25
  network, at 50 and 235 iterations, against ISMCTS at 50 iterations, on a
  500-game subset.

**Not shown here:**

- anything under the deterministic sub-decision defaults, or under other
  teachers, data sizes, architectures or seeds;
- strength against opponents other than the snapshot and `RandomPolicy`.
  The ladder (#120) can rate `network_heur` next to `snapshot_heur` and
  `ismcts50_heur`; that has not been run;
- **why** the student beats the teacher. The likely reason is that cloning
  averages out the run-to-run noise of 50-iteration searches with random
  rollouts. That is a hypothesis, not a measured result. The comparison
  also uses a single search seed per game for the teacher;
- guided search at equal per-search time. This is `PARTIAL`, as explained
  in §4.

**Not done (Stage 3 of #122):**

- regenerating data with the guided searcher (Expert Iteration proper) and
  retraining;
- DAgger relabelling of states the network reaches;
- a stronger teacher (more iterations, or the guided searcher itself);
- search-time improvements such as batched network calls, which would
  lower the cost per iteration.

Stage 2's result suggests that the guided searcher is a much stronger and
cheaper teacher than ISMCTS50. One Stage 3 round would therefore be the
natural next experiment, under a new pre-registration with fresh seeds (28
or later) that discloses this run.

> **Update: Stage 3 has since been run** under its own pre-registration
> ([phase-distill3-protocol.md](phase-distill3-protocol.md), fresh seeds
> 28–33, a fresh held-out block). Results:
> [phase-distill3-results.md](phase-distill3-results.md). There,
> `network_heur` got its first ladder rating, on the held-out block:
> +733 Elo [+705, +769], above `ismcts50_heur` (+664) and `snapshot_heur`
> (+535). The record above is unchanged.

**Recommendation.**

- Use `network_heur` (or the seed-25 checkpoint) as the fast strong baseline
  for heuristic-mode work. It beats the snapshot 0.72 of the time, at about
  0.3 s per game.
- Use the guided searcher (50 iterations, about 1 s per search) wherever
  ISMCTS50 is used today in heuristic mode.
- Re-rate both on the ladder's held-out block before they replace any
  ladder anchor.
