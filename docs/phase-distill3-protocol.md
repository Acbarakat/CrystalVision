# Search distillation Stage 3 (iteration / DAgger): pre-registered protocol (#122)

**Status: pre-registered before any Stage 3 protocol game.** No data game of
blocks 10–13, no Stage 3 network, no game of the fresh held-out block of §5
and no ladder game of the `heldout` block had been played when this document
was committed. It fixes the claims, gates, settings, seeds, sizes and analysis
below. The runner is `crystalvision.simulation.learning.phase_distill3`; its
constants are this document, and `tests/test_simulation_distill3.py` pins
them. No setting may be tuned after seeing protocol results. Any deviation
makes the affected claim `PARTIAL` (§9). The plan was posted on #122 first
(owner preference).

The only Stage 3 games played before this commit are the dev-block pilot of
§10 (blocks 20 and 21). It fixed the one setting left open in the plan, the
value target, and measured throughput. It never touched a held-out game.

Issue #122, Stage 3: "iterate. Regenerate data with the guided searcher and
retrain. Use DAgger-style relabelling (search labels on states the network
itself reaches). Stop when the ladder shows no gain." Stages 1 and 2
(`docs/phase-distill-protocol.md`, results in
`docs/phase-distill-results.md`) found:
- the seed-25 network (`net0`) wins 0.718 against the snapshot;
- the guided search with it at 50 iterations wins 0.886 at about 1 s per
  search.

Stage 3 asks whether a network distilled from that stronger, cheaper expert,
on its own states as well as the expert's, is a stronger network.

## 0. Starting point and feasibility

- **Code** (commit `4db1c82`, before this document):
  - `distill.play_task` takes two opt-in task fields: a guided teacher
    (`teacher["kind"] == "guided"`) and a DAgger roll-in (`task["rollin"]`).
  - Without them a task and its record are unchanged. The Stage 1/2 protocol
    output replays under this code: every eval, search, baseline, data-game
    and checkpoint check matches (§8.4).
  - The guided search checks the live game after every labelling search
    (`verify`), so the roll-in game is the one the network plays.
- **Engine merge.** The branch merges `main` (#126, reprint aliases). On the
  merged tree:
  - the Stage 1/2 replay evidence matches;
  - 275/275 games sampled from the #120 ladder dev cache (75 of them ISMCTS
    games) replay field for field with `ladder.play_one`.
- **Throughput** (pilot, §10, 12 workers on 14 threads): 0.99 s per expert
  search.

  | Game type | Labelled decisions per game | Seconds per game |
  | --- | --- | --- |
  | ExIt self-play | 50.3 | 51 |
  | ExIt vs snapshot | 25.6 | 25 |
  | DAgger self-play | 45.7 | 46 |
  | DAgger vs snapshot | 23.5 | 25 |

  - 320 pilot games took 16.5 minutes.
  - Iteration 1's 1,920 data games (about 70,000 labelled decisions) should
    take about 1.7 hours; the whole iteration about 3.

## 1. Iteration 1: primary claim and acceptance gate

- **Sub-decision mode (fixed).** Every game, for both seats, uses the
  heuristic sub-decisions of #119 Stage A, as in Stages 1 and 2.
- **Networks.**
  - `net0` = the three Stage 1 networks, seeds 25, 26, 27. Their weights
    SHA-256 values are registered in `phase_distill3.NET0` and checked when
    installed:
    - seed 25: `2c1ec5d2…` (the committed `weights/distill_net_seed25.pt`);
    - seed 26: `7f2b5312…`;
    - seed 27: `d18c6243…`.
  - `net1` = three networks trained on Stage 3 iteration 1 data with fresh
    seeds **28, 29, 30** (§2).
- **Primary comparison.**
  - **What:** the paired difference `net1_win_rate − net0_win_rate`, both
    against the committed snapshot, on the **same fresh held-out games**
    (§5).
  - **Pairs:** seed 28 with 25, 29 with 26, 30 with 27, in each of the five
    conditions: 15 pairs. Each side pools 7,500 games.
- **Primary statistic.** Over the 15 paired (condition, seed-pair) win-rate
  differences:
  - the pooled difference and a paired 95% t-interval (14 df);
  - the unpaired pooled Newcombe 95% CI, as a conservative check.
  - This is `phase2g.paired_analysis`, as in Stage 1.
- **Gate.** All of the following must hold to claim that iterating improved
  the network:
  1. Paired CI95 low > 0, and pooled difference > 0.
  2. In at least 3 of the 5 conditions, `net1` is ahead in at least 2 of the
     3 seed pairs.
  3. **Safety** (§8.5). Every item is counted and reported, even if nonzero:
     - **Data games:** all completed (0 aborted); every expert search
       verified (`verified_searches == searches`); 0 contamination; 0 known
       opponent Hand cards kept; every `GameRecorder` file replays to its
       digest.
     - **Network and mirror games:** all 17,500 held-out games played, with
       0 aborted, 0 draws and 0 truncated.
     - **Guided-subset games:** all 1,000 played, with every search verified,
       0 contamination and 0 aborted.
  4. **Reproducibility** (§8.4): the replay evidence matches under
     `PYTHONHASHSEED` 0 and 2.
  5. **Code checks:** the full test suite, `ruff check` and the formatting
     baseline are green.
- **Secondary claims (iteration 1).** Each needs the same safety and
  evidence. None of them upgrades a failed primary gate.
  - **Expert improvement.**
    - Comparison: `guided50(net1 seed 28) − guided50(net0 seed 25)`, on the
      500 guided-subset games (§5), game-level paired. Both arms use the same
      search seeds, so they differ only in the network.
    - Claimed if the CI95 low is above 0 and the mean difference is positive
      in at least 3 of the 5 conditions.
  - **Mirror-only primary:** the primary comparison on `same_FFVII`,
    `same_FFX` and `same_FFXIII` alone (9 pairs). Claimed if at least 2 of
    those 3 conditions have `net1` ahead in at least 2 of 3 seed pairs.
  - **Absolute strength:** `net1` against the snapshot, pooled over its
    7,500 games, with a Wilson CI. Reported only.
- **Descriptive (no claim):**
  - the student against its expert, `net1` seed s minus `guided50(net0)` on
    the subset;
  - game-level paired differences per seed pair;
  - per-condition, per-seat and per-match tables;
  - the snapshot-mirror control;
  - DAgger label agreement: how often `net0`'s own move is the expert's label;
  - data costs.
- **Scope.** A positive result covers networks trained from scratch, at the
  settings of §2, on this expert's labels for its own games and for `net0`'s
  games. It says they play better than the Stage 1 networks against the
  committed snapshot, under the heuristic sub-decisions, on the five
  conditions. It says nothing about other experts, budgets, data sizes,
  architectures or opponents.

## 2. Definitions and fixed settings

- **Expert** (`distill.GUIDED_TEACHER`): `guided.GuidedISMCTSPolicy` exactly
  as in Stage 2 (`docs/phase-distill-protocol.md` §7):
  - **network:** the previous iteration's first network (`net0` seed 25 for
    iteration 1), CPU, one thread, deterministic;
  - **search:** 50 iterations; PUCT below the root with c_puct 1.25; network
    leaf values; Gumbel sequential halving at the root (m 16, c_visit 50,
    c_scale 1.0); cap of 5,000 simulated steps;
  - **information and seeds:** `reveal=forget`, `verify` on; search seed
    `game_seed·31 + 10 + seat`.
  - Its move is the best surviving candidate by Gumbel noise + prior logit +
    σ(q), so it is a sample from the improved policy.
- **ExIt block.** The expert plays and labels its own moves, exactly like the
  Stage 1 teacher. There are 96 self-play games per condition (both seats
  expert, first player `k mod 2`) and 96 games against the snapshot per
  condition (expert in seat `k mod 2`, first player `(k // 2) mod 2`).
- **DAgger block.** The same schedule, with the previous iteration's first
  network playing in the expert's seats. It plays by raw argmax
  (`network.NetworkPolicy`; ties go to the lower index).
  - **Labels:** at each of its decisions with two or more legal actions, the
    expert first searches the same live state with that seat's search seed.
    The search is verified to leave the game unchanged. Its chosen index is
    recorded as the label (`chosen`), and the network's index is played and
    recorded (`played`).
  - **Information:** the expert sees only what that seat sees, as in every
    search.
- **Recorded per labelled decision:** the legal action keys, the root visit
  count and summed root reward per key, and `chosen`, plus `played` in
  DAgger games. Per game: the env action log, the outcome, the search and
  roll-in statistics, and a `GameRecorder` file.
- **Training** (`phase_distill.TRAINING` with one change):
  - **Policy target:** the expert's chosen move (one-hot, cross-entropy per
    action group).
  - **Value target:** **`chosen_q`** (`phase_distill3.VALUE_TARGET`,
    fixed by the pilot, §10). It was chosen from:
    - `root`: the mean root reward over the root's visits;
    - `chosen_q`: the mean reward of the chosen key's root child.
  - **Unchanged from Stage 1:** value weight 0.25, AdamW at lr 1e-3 with a
    one-cycle schedule, weight decay 1e-4, batch 128, gradient clip 1.0, up
    to 40 epochs, selection on the validation policy cross-entropy, patience
    8, the value-head refit (up to 60 epochs), and the 10% validation split by
    whole game (crc32 of the game id).
  - **From scratch:** `NetConfig()` (d_model 128, 2 layers, 4 heads, FF 256;
    402,562 parameters), initialised with `torch.manual_seed(seed)`.
  - **Hardware:** trained on the GPU (RTX 4090), which is not bitwise
    reproducible, so the checkpoints are the artifacts. Every evaluation is
    on the CPU (one thread, deterministic) and replays exactly from them.
- **Data per iteration.**
  - Iteration 1 trains on blocks 10 and 11 only: 1,920 games. Stage 1 data
    (ISMCTS labels) is not mixed in.
  - Iteration 2 trains on the aggregate of blocks 10–13 (DAgger dataset
    aggregation).

## 3. Seeds and blocks

- **Data seed space** (`distill.game_seed`): `300,000,000 + block·1,000,000 +
  condition·100,000 + kind·50,000 + k`, as in Stage 1.
  - Earlier blocks: 0 and 1 (Stage 1 data), 7 (Stage 1 pilot dev games),
    8 (Stage 2 calibration) and 9 (tests).
  - **Stage 3 uses fresh blocks:**

    | Block | Iteration | Type | Expert / roll-in |
    | --- | --- | --- | --- |
    | 10 | 1 | ExIt | `net0` seed 25 |
    | 11 | 1 | DAgger | `net0` seed 25 |
    | 12 | 2 | ExIt | `net1` seed 28 |
    | 13 | 2 | DAgger | `net1` seed 28 |
    | 20, 21 | — | pilot (dev, §10) | — |

- **Network seeds:**
  - Stage 3 seeds start at 28, as the Stage 1 protocol requires for any
    reopening (§9 there). 1–24 were used by earlier runs, 25–27 by Stage 1.
  - **Iteration 1:** 28, 29, 30. **Iteration 2:** 31, 32, 33. The pilot uses
    seed 0 (dev).
- **Held-out space** (`STAGE3_SPACE = 400,000,000`): `game_seed =
  400,000,000 + opp·1,000,003 + g`.
  - It lies above the distillation space and every other recorded space,
    and is disjoint from the Stage 1 held-out games (9,000,000+). A test
    asserts this.
- **Guided-subset search seed:** `28·1,000,000,007 + game_seed·31 + opp` for
  both arms (`SEARCH_SEED = 28`).

## 4. Opponent and control

- **Committed snapshot** (the yardstick): `phase2g.FrozenSnapshotPolicy`, the
  same as Stage 1, with SHA-256 `05521585…`. It is fresh per game, seeded
  `game_seed·31 + opp`, and uses heuristic sub-decisions.
- **Control:** the snapshot itself (`snapshot_mirror`, seed 28) on every
  held-out game.

## 5. Run specification

- **Runner and environment:**

  ```
  python -m crystalvision.simulation.learning.phase_distill3 \
    --out /tmp/opencode/distill-runs/stage3 --net0-dir <Stage 1 networks> \
    --workers 12 --iteration 1
  ```

  - Run from a clean detached checkout of this pre-registration commit.
  - Environment: `PYTHONPATH=.`, `SDL_VIDEODRIVER=dummy`,
    `PYTHONHASHSEED=0`.
  - Stages, in order: `data`, `encode`, `train`, `eval`, `search`, `replay`;
    then `replay` again in a separate invocation under `PYTHONHASHSEED=2`;
    then `analyze`.
  - A restart only continues the same specification. Recorded tasks are
    skipped, never rewritten.
- **Held-out games:** for each condition, opponent seeds 0–4 × seat orders
  {first, second} × 50 games.
  - Decks: `extended.game_decks(condition, game_seed, g)`.
  - The evaluated seat is 0 for `first` and 1 for `second`; seat 0 moves
    first.
  - Every network of this and the previous iteration plays all 500 per
    condition against the snapshot (iteration 1: six networks, 15,000
    games), plus the mirror control (2,500 games).
  - Each game is a pure function of its seed, the checkpoint and the
    snapshot, so a network's games are the same in every iteration that
    evaluates it.
- **Guided subset:** the first 10 games of each (opponent seed, seat order)
  block: 100 per condition, 500 in all.
  - Played by `guided50` with the iteration's expert network (`net0` seed
    25) and with its first new network (`net1` seed 28).

## 6. Iteration 2 and the stop rule

- **Runs only if iteration 1's primary gate passes.** The runner refuses
  `--iteration 2` otherwise (`iteration_allowed`).
- **Design:** the same as iteration 1, with these changes:
  - blocks 12 (ExIt) and 13 (DAgger);
  - expert and roll-in: `net1` seed 28;
  - training on blocks 10–13 with seeds 31, 32, 33 (`net2`).
- **Primary:** `net2 − net1` on the same fresh held-out games (pairs 31/28,
  32/29, 33/30), with the gate of §1.
- **Secondary:** `guided50(net2 seed 31) − guided50(net1 seed 28)` on the
  subset, using the §1 rule.
- **Stop rule:** stop at the first iteration whose primary gate fails ("no
  gain"). If iteration 2 still gains, further iterations are reported as
  open, not run.

## 7. Ladder re-rating (#120): the first use of its `heldout` block

- **When:** after the last Stage 3 network is frozen and committed. This is
  the first table of the ladder's claim block. The dev block has only been
  used for bring-up (`docs/benchmark-ladder-results.md`).
- **Players (registered ids):**
  - the default pool (`random`, `bd_init`, `snapshot_det`, `snapshot_heur`,
    `ismcts10`, `ismcts25`, `ismcts50`);
  - `ismcts50_heur`;
  - `network_heur` (`net0` seed 25);
  - `network3_heur` (`net1` seed 28, committed as
    `weights/distill_net_stage3_seed28.pt`);
  - `network3_it2_heur` (`net2` seed 31, only if iteration 2 ran);
  - `guided50_heur`, the guided search with `net0` seed 25 at 50
    iterations. This is a new `guided` player kind, with `verify` on and its
    constants in its version hash.
- **Command:**

  ```
  ladder --block heldout --players <the above> --workers 12
  ```

  - Ladder defaults: 100 games per condition for pairings without a costly
    player, 8 for pairings with one.
  - `PYTHONHASHSEED=0`, from the commit that registers the Stage 3
    players.
  - `--plan` is printed first.
- **Reported:** the ladder table (Bradley-Terry / Elo with bootstrap CIs, the
  full matrix with Wilson CIs, cycles, seat splits, safety) with its block
  and commit.
- **"Ladder gain"** (the issue's stop criterion, per iteration):
  - Iteration 1: `network3_heur` scores above 0.5 against `network_heur`,
    head to head on 500 held-out ladder games, with a Wilson CI95 low above
    0.5 (`phase_distill3.ladder_gain`).
  - Iteration 2, if run: the same test for `network3_it2_heur` against
    `network3_heur`.
- **`LADDER_SCHEMA` stays 1.** Neither change below makes cached games
  incomparable, so the "bump when cached games are no longer comparable"
  rule does not apply:
  - **The engine merge (#126):** the 275/275 sampled dev-cache replays of §0
    show it does not change play.
  - **The new player kind:** it changes no other player's version hash (a
    test recomputes every one with the old formula).
  - **The held-out block** has no cached games.

## 8. Required evidence

1. **Tests:** the full suite green, including
   `tests/test_simulation_distill3.py`. It covers:
   - **Stage 1 compatibility:** Stage 1 tasks are unchanged, and the roll-in
     is opt-in.
   - **Seeds and settings:** the fresh blocks, network seeds and held-out
     space; the CLI defaults; the iteration settings and the expert's
     network.
   - **Guided teacher and DAgger:** labels without touching the game,
     verified searches, `played` equal to the network's argmax, the exact
     budget, record replay, re-encoding and reproducibility; the
     `chosen_q` value target; refusal of a wrong network hash.
   - **Runner:** the gates, the stop rule and the ladder-gain rule; a tiny
     end-to-end run (pilot and iteration 1) whose replays match.
   - **Ladder:** the guided ladder kind (versions, verified reproducible
     play).
   - **No torch:** the modules import without torch.
2. **Lint:** `ruff check .` clean; new files formatted; `git diff --check`.
3. **Artifacts** (scratch, not committed): game files and records, datasets
   and manifests, checkpoints, evaluation and search records, replay files,
   `run_meta.json`, `analysis-iter<i>.json`, `pilot.json`. Committed with the
   results:
   - the analyses;
   - the `net1` seed-28 checkpoint, plus `net2` seed 31 if run (needed by
     the ladder and by iteration 2's expert);
   - the ladder table.
4. **Reproducibility:** under `PYTHONHASHSEED` 0 and 2, the replay stage
   re-plays the following in fresh processes:
   - the first game of every network job and of the mirror control per
     condition (field for field, including the network call count);
   - the first subset game of both guided arms per condition (including
     searches, iterations, simulated steps and card choices);
   - the first game of each (new data block, kind), checking moves,
     decisions with labels, `played`, visit counts, winner and record
     digest;
   - every checkpoint's hash checks.
5. **Safety scan:** §1 gate item 3, counted even if nonzero.

## 9. Failure handling

- **Partial:** if a gate item cannot be evidenced (an interrupted run that
  cannot finish, or missing replay evidence), the deliverable is
  `PARTIAL_<reason>`, with its claims stated honestly as unverified.
- **Negative:** a failed gate is a successful verification with a negative
  result. The code, protocol and results are kept, and by the stop rule the
  iteration stops there.
- **Falsified:** the iteration-1 claim is falsified if the paired CI95 upper
  bound is below 0.
- **No rescue:** after the run, nothing may change to rescue a claim: no
  seed, condition, size, block, expert, budget, training setting, value
  target, opponent, constant or analysis. A crash or contamination is
  recorded and fails safety; affected games are not re-run to clear it.
- **Reopen:** only a new pre-registration with fresh seeds (34 or later) and
  fresh blocks, disclosing this run.

## 10. Pilot disclosure (exploratory, not evidence)

Run before this document was committed:
- **Code and command:** commit `4db1c82`, a detached checkout,
  `phase_distill3 --pilot --workers 12`, `PYTHONHASHSEED=0` (replay also
  under 2).
- **Blocks:** dev blocks 20 (ExIt) and 21 (DAgger), 16 self-play plus 16
  vs-snapshot games per condition each: 320 games.
- **Expert and roll-in:** `net0` seed 25.
- **Training:** two dev networks with seed 0 on that data, one per candidate
  value target.
- **Not used:** no held-out game, Stage 3 protocol seed, ladder game or
  protocol block.

- **Data:**
  - 320 games, with 0 aborted, 0 engine crashes, 0 draws and 0 truncated.
  - 11,609 labelled decisions: 11,609/11,609 expert searches verified, 0
    contamination, 0 known opponent Hand cards kept.
  - Every `GameRecorder` file replays to its digest. The first game of each
    (block, kind) re-plays identically under `PYTHONHASHSEED` 0 and 2.
  - Dataset SHA-256 `d58518c6…`.
- **DAgger label agreement:** `net0`'s own move was the expert's label at
  3,473 of 5,539 roll-in decisions (0.627). So the DAgger block relabels about
  37% of the states the network reaches.
- **Value target.**
  - **Rule:** registered in the #122 plan comment before the pilot: lower
    validation outcome BCE of the refit value head wins; within 0.002 the
    Stage 1 `root` is kept.
  - **Setup:** two dev networks, seed 0, the registered training settings,
    on the GPU. 10,285 training and 1,324 validation decisions (35 validation
    games). The outcome mean is 0.639.

  | Value target | Val outcome BCE (refit head) | Val value accuracy | Label-vs-outcome BCE | Mean label | Val policy CE | Val top-1 |
  | --- | --- | --- | --- | --- | --- | --- |
  | `root` | 0.4537 | 0.763 | 0.4372 | 0.562 | 0.837 | 0.624 |
  | `chosen_q` | **0.4445** | 0.765 | 0.4224 | 0.595 | 0.848 | 0.623 |

  - **Result:** the rule picks **`chosen_q`** (0.009 lower). The mean root
    reward is pulled down by the candidates Gumbel halving forces visits to:
    0.562, against an outcome mean of 0.639.
- **A first attempt was stopped.**
  - **What happened:** the first pilot launch, same commit and command,
    reached about 6 s per search, six times the usual. It was stopped after
    30 games.
  - **Diagnosis** (on a quiet machine, run from my shell):
    - the code was as fast as the pre-merge commit `4b322e6` (0.91 against
      0.92 s per search);
    - one of those games took 29 s alone, 28 s through a one-worker pool and
      29 s in a systemd unit;
    - 12 of them through a 12-worker pool took 47 s per game, against 314 s
      in the slow attempt.
  - **Cause:** a transient slowdown of the host, invisible inside WSL.
  - **Restart:** the pilot was restarted from scratch. All 30 games of the
    stopped attempt are identical in the restart; only their timing differed.
    The numbers above are from the restart.

- **Choices informed by the pilot:**
  - the value target, `chosen_q`, by the rule above;
  - confirming that the planned 96 + 96 games per condition and block fit the
    time budget (about 1.7 hours of data per iteration).
- **Unchanged from the posted plan:** everything else.

## 11. Not done here

- **Other changes are not tried:** no other expert budget, no
  visit-distribution or completed-Q policy targets, no larger networks, and
  no mixing of Stage 1 ISMCTS-labelled data.
- **No third iteration,** even if iteration 2 gains (§6).
