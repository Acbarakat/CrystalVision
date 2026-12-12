# Separate new learner: SO-ISMCTS protocol

**Status: pre-registered before any ISMCTS protocol run.** This document
fixes the claim, gate, scope, settings, cells and analysis below. No game
under this protocol has been played at the time of writing. The only ISMCTS
games played so far are the exploratory pilots in §8 (a separate pilot seed
space, disjoint from every protocol space), a dress rehearsal of the runner
on a separate held-out space (41,000,000+) and the tiny test jobs. No
setting may be tuned after seeing protocol results. Any deviation makes the
affected claim `PARTIAL` (see §7).

This track is the owner-named, separately scoped ISMCTS new-learner track.
It does not reopen discontinued Phase 2, the verified-negative current-learner
experiments (A1, Option G, Option G2, TD(λ)) or any cancelled item. Issue
#78 listed ISMCTS as option 2 ("covers hidden information; no training
needed; works on any deck; strong baseline and teacher; needs cheap game
cloning"). This protocol tests that option.

The question under test is whether search over the rules engine itself
(SO-ISMCTS, which plans per decision and has no trained weights) plays FFTCG
better than the verified linear-Q learners. Measured against the fixed
committed snapshot, every verified learner cell has stayed below 0.5
(pooled 0.388–0.456 in PR #92).

Matchup label for this track's primary yardstick:
`fixed_committed_snapshot`.

## 0. Feasibility evidence (why the track is worthwhile)

All of the following was measured on this machine before pre-registration.
It is recorded here so the run can be checked against it.

- **Exact cloning.** `copy.deepcopy` of a live game is silently wrong.
  Stack objects and `AbilityResolver.defer` are Python closures over the
  game, and `deepcopy` shares function objects, so a copy resolves against
  the original. Lua closures cannot be deep-copied at all. In a
  clone-equivalence harness (60 games over the five conditions, clone points
  at decisions 5/17/33/61/97, the copy played to the end first) naive
  `deepcopy` gave **266 mismatches and 16 contaminations of the original in
  283 clones**.

  `engine/clone.py` adds closure-aware and Lua-aware copying: cards are
  shared, Python closures are rebuilt around copied cells, and Lua closures
  holding Python upvalues (1-104H Kefka's end-of-turn destroy) are rebuilt
  from bytecode with copied upvalues. With it the same harness gave **0
  mismatches and 0 contaminations in 284 clones** (17 with a non-empty stack,
  1 with a granted trigger). A further 110 clone points in `random_opus1`
  games containing 1-104H or 1-141L also gave 0 bad clones. The Kefka
  upvalue rebinding is checked directly: with rebinding disabled, the copy
  destroyed a Forward (1-082R) in the *original* game.

  Clone cost is 2.7 ms median and 5.5 ms p95. `fingerprint` (a SHA-256 over
  the full game state) checks that a search leaves the live game unchanged,
  for about 0.2% extra time per search.
- **No hidden-information leak.** The determinization depends on the hidden
  cards only through their multiset (§2). With the same search seed,
  permuting the true opponent Hand↔Deck assignment and the searcher's own
  Deck order left the chosen action, the root visit counts and the simulated
  step totals identical (pilot check, plus unit tests in
  `tests/test_simulation_ismcts.py`). No hidden card identity, renderer or
  reveal output, `reveal_log` or `card_log` is read by the search.
- **Throughput.** 50 iterations per decision take about 1.8 s per search
  with 5 concurrent processes and 3.1–3.6 s with 13–14. That is about
  60–70 simulated steps per iteration and about 25 searches per game, or
  55–90 s per game. Max RSS is 154 MB per process, with 0 crashes and 0
  overflows in 70 pilot games. The aggregate at 12 workers is about 575
  games/h. The linear-Q runs play about 9,400 games/min on the same machine
  (180 TD jobs, about 648,000 games in 69 min), so ISMCTS is about 1,000×
  slower per game. That is affordable for evaluation, which needs no
  training games, and this protocol is sized to it (about 15 h).
- **Engine correctness.** No engine, renderer, CLI, test-data, output or
  checkpoint file is changed. ISMCTS uses the engine unchanged. The only
  engine-package addition is the standalone `engine/clone.py`.

## 1. Primary claim and acceptance gate

- **Primary comparison.** The paired difference
  `ISMCTS_win_rate − td_lambda_random_cards_win_rate`. Both sides are
  evaluated on the **same held-out games against the same committed frozen
  snapshot opponent** (§3).
  - `ISMCTS` is the SO-ISMCTS player of §2.
  - `td_lambda_random_cards` is the checkpoint-selected `w_avg` policy of
    the `cards` arm, trained against `RandomPolicy` with offline TD(λ),
    λ = 0.8. It was the strongest learner cell of the most recent verified
    run (PR #92: pooled 0.4557 vs the committed snapshot) and is retrained
    fresh and paired on this protocol's seeds rather than reused.
- **Pool.** The five verified conditions × fresh seeds 22, 23, 24 give 15
  pairs. Each held-out eval is 500 games, so each side pools 7,500 games.
  Aborted games are reported and never silently dropped from the safety
  counts.
- **Primary statistic.** The 15 paired (condition, seed) win-rate
  differences. Report the pooled difference (total wins over total games on
  each side) and a paired 95% CI (paired t-interval on the 15 differences,
  14 df). Also report the unpaired pooled Newcombe 95% CI as a secondary,
  conservative check, as in A1/G/G2/TD.
- **Gate.** All of the following must hold to claim a verified ISMCTS
  improvement:
  1. The paired CI95 excludes 0 with a positive pooled difference
     (`CI low > 0` and a positive pooled `ISMCTS − td_lambda_random_cards`).
  2. At least 3 of the 5 conditions have ISMCTS ahead in at least 2 of 3
     seeds (`conditions_a_ahead_2_of_3 >= 3`).
  3. Safety:
     - All 8,250 ISMCTS games completed: 0 aborted, 0 crashes, 0
       action-space overflows.
     - 0 draws and 0 truncated games among the ISMCTS held-out games.
     - Every search verified (`verified_searches == searches`), with 0
       live-game contamination.
     - 0 known opponent Hand cards kept by any determinization under
       `reveal=forget`.
     - Every baseline job present (180), with 0 crashes, overflows,
       `remedy_aborted` games and non-finite values.
     - 0 draws/truncated in the baselines' selected held-out evals and 0
       `train_draws`.
     - 0 aborted games in the frozen controls.

     Any such game anywhere is counted and reported even if nonzero, and
     this gate item then fails.
  4. Reproducibility (§6): the replay evidence matches under
     `PYTHONHASHSEED` 0 and 2. That evidence is the first vs-snapshot
     held-out ISMCTS game of each of the 15 jobs, played again in a fresh
     process (same winner, steps, turns, searches, iterations, simulated
     steps and card choices), plus every baseline job's checkpoint selection
     replayed exactly.
  5. The full test suite, `ruff check` and the formatting baseline (§6) are
     green.
- **Secondary claims.** Each is claimed only under the same paired-CI and
  seed-rule criteria, plus safety and evidence. None upgrades a failed
  primary gate.
  - **Absolute strength:** ISMCTS vs the committed snapshot, pooled over
    7,500 held-out games, claimed if its Wilson CI95 low is above 0.5
    (`pass_gate`). Every verified learner cell so far has been below 0.5.
  - **Mirror-only primary:** the primary comparison restricted to
    `same_FFVII`, `same_FFXIII` and `same_FFX` (9 pairs; at least 2 of 3
    conditions ahead in at least 2 of 3 seeds). In a mirror the opponent's
    decklist is the searcher's own, so the open-decklist assumption (§2)
    gives ISMCTS no information beyond what the learners have.
  - ISMCTS minus each of the other 11 learner cells (§3), each on its own.
  - ISMCTS minus the frozen BD init (`base21`) and minus `RandomPolicy`, on
    the vs-snapshot yardstick.
  - **ISMCTS minus the oracle-best learner:** per (condition, seed), the
    best of the 12 learner cells on the held-out yardstick itself. This is
    selected on the evaluation data, so it is biased towards the baselines
    and is a deliberately conservative check.
  - **Vs `RandomPolicy`:** the ISMCTS pooled `pass_gate` on its 750-game
    vs-random subset, and paired ISMCTS minus each learner cell on the same
    subset games (§4). This is a small subset (50 games per job), so it is
    reported, not used to rescue anything.
  - **Calibration:** the committed snapshot vs itself on the same games
    (frozen mirror). Descriptive only.
- **Scope of any claim.** Any claim is about SO-ISMCTS at exactly the §2
  settings, under the open-decklist information model with
  `reveal=forget`, evaluated on the five conditions against the committed
  snapshot (primary) and `RandomPolicy` (secondary). ISMCTS plans per
  decision and learns no weights. A positive result says that search over
  the engine plays better than the verified trained policies, not that a
  learner improved. Nothing is claimed about:
  - other iteration budgets, exploration constants or rollout policies;
  - multiple-observer ISMCTS, PIMC or determinized UCT;
  - learned rollout or value functions, search-as-teacher distillation, or
    AlphaZero/MuZero-style training;
  - masked PPO, SARSA, Q, CFR, DQN, advantage baselines or λ variants;
  - deck conditioning, blends, knowledge graphs, reveal variants, or any
    other learner.

  Those remain separate owner choices, and this protocol authorises no
  post-hoc pivot.

## 2. ISMCTS definition and fixed settings

- **Algorithm:** single-observer ISMCTS (Cowling, Powley and Whitehouse
  2012, Algorithm 3), `learning/ismcts.py:ISMCTSPolicy`. Before each
  decision with two or more legal actions it runs **50 iterations**. Each
  iteration does the following:
  1. **Clone** the live env with `engine.clone.clone`, starting the copy
     with an empty log (the search never reads the log).
  2. **Determinize** the copy for the deciding seat (§2, information model)
     and reseed the copy's engine RNG and payment agent from the search
     RNG.
  3. **Select** down the tree with UCB1 using availability counts:
     `mean + c·sqrt(ln(available)/visits)` with **c = 0.7**, over the
     actions legal in this determinization. Opponent decisions are tree
     nodes chosen for the opponent's own reward.
  4. **Expand** one untried legal action, chosen uniformly.
  5. **Roll out** to the end of the game with `RandomPolicy` for both seats,
     capped at **5,000 simulated steps**. A capped rollout scores as a draw.
  6. **Back-propagate** 1 for a win, 0.5 for a draw and 0 for a loss of the
     seat that chose each node's action.

  The move played is the most-visited root action, ties broken by higher
  mean reward and then lower legal-action index. A decision with one legal
  action returns it without a search.
- **Node keys:** `PlayCard` and `DiscardOne` are keyed by the chosen card's
  code, because Hand indices differ between determinizations, so copies of
  one card share a node. Every other env action is keyed by the action
  itself, whose indices refer to public zones. Payments, targets, EX
  Bursts, optional effects and effect discards are delegated exactly as for
  the linear-Q learners: the env's seeded payment agent and the game's
  `SeededSelectors`.
- **Information model: `reveal=forget`, open decklist.** In every game,
  both seats use `reveal=forget`.

  The searcher sees its own Hand and every public zone: Field, Break Zone,
  Damage Zone, Removed From Game and the stack.

  The determinization does three things:
  - It reshuffles the searcher's own Main Deck.
  - It pools the opponent's Hand and Main Deck and redeals them, keeping
    the Hand size.
  - It sorts each pool by card code before shuffling, so the result depends
    on the hidden cards only through their multiset (the opponent's decklist
    minus its public cards), never on which hidden card is where.

  This means the searcher is assumed to know *which* cards the opponent's
  deck contains, not where they are. The linear-Q features carry no
  opponent-decklist information. In the three mirror conditions the
  opponent's decklist is the searcher's own, which is why the mirror-only
  secondary exists. Under `forget`, knowledge recorded in `HiddenZone` is
  ignored, and the determinization reports how many known opponent Hand
  cards it kept (gate item 3 requires 0). `persist` exists in the code for
  tests only and is not part of this protocol.
- **Live-game safety:** `verify` is on. The full-state `fingerprint` of the
  live game is taken before and after every search, and a difference raises
  an error. The error aborts that game, which is recorded as a crash and
  fails gate item 3. One full Lua garbage collection runs after each search
  (the lupa ≤ 2.8 stopgap in `engine/scripting.py`).
- **Seeds:** the search RNG of each held-out game is
  `random.Random(seed·1,000,000,007 + game_seed·31 + opp)`, fresh per game.
  Each iteration draws its own RNG from it. A game is therefore a pure
  function of (condition, seed, game, opponent seed, seat order), and the
  workers' scheduling cannot change it.
- **No training, weights or checkpoints.** ISMCTS has no `training` mode
  (setting it raises an error). `checkpoint_ema` and `alpha_decay` are not
  part of this track, and the runner rejects them, `reveal` other than
  `forget`, and rollout policies other than random.
- **Fixed before any protocol run:** iterations 50 (chosen from throughput,
  so that the protocol fits about 15 h on 12 workers), c = 0.7 (a common
  default, not tuned), random rollouts, cap 5,000, verify on.

## 3. Opponents, matchup and baselines

- **Committed snapshot** (the held-out yardstick for every cell, and a
  training opponent for some baselines): committed
  `weights/phase1_cards_random_opus1_select.json`, vector `weights_avg`,
  240 features. It is a `checkpoint_select` policy (`random_opus1`, seed 3,
  after 100 training games, commit `40633e6f…`) with recorded held-out
  `final_eval` 0.928 vs `RandomPolicy` and file SHA-256
  `055215857232dfa4eca03804d7c01251f47d00ab4a67c4a6f0dd3678841e3708`. The
  opponent object is `phase2g.FrozenSnapshotPolicy`, built fresh per game,
  never trained, and seeded `game_seed·31 + opp`. The file is only read.
- **`RandomPolicy`**, seeded `game_seed·31 + opp` per game.
- **Learner baselines.** Twelve cells, retrained fresh and paired on seeds
  22–24 by the verified TD-track runner `phase_td.main`, unchanged (PR #92):
  algorithm {`mc`, `td_lambda` (λ = 0.8)} × training opponent {`random`,
  `snapshot`, `mixed`} × arm {`cards`, `base21`}.
  - The BD learner settings apply (`alpha` 0.01, `avg_beta` 0.0001, `gamma`
    0.995, `epsilon` 0.1, `alpha_decay` None, `weight_average`), with
    `checkpoint_select` on and no `checkpoint_ema`, under `reveal=forget`.
  - Every cell starts from the committed BD init
    `weights/phase0_linear_q_select.json` `weights_avg`.
  - Each delivers its checkpoint-selected `w_avg`.

  These cells are the verified learner family. `mc_snapshot_*` is Option G
  (`G_frozen`) and the TD track's `G_mc`, `mc_mixed_*` is Option G2
  (`G_mixed`), `mc_random_*` is the verified random-trained baseline, and
  `td_lambda_*` is `G_td_lambda`.
- **Frozen controls** on the same games, with no training:
  - `init`, the committed BD init (`base21`, `weights_avg`);
  - `snapshot_mirror`, the committed snapshot playing itself;
  - `random_policy`, `RandomPolicy` (seeded with the job seed).

## 4. Run specification (paired; no post-hoc changes)

- **Runner:** `crystalvision.simulation.learning.phase_ismcts`. Output goes
  to scratch outside the repository and is never committed (suggested
  `/tmp/opencode/ismcts-runs/protocol500`). The environment is
  `PYTHONPATH=.`, `SDL_VIDEODRIVER=dummy`, `PYTHONHASHSEED=0` and 12
  workers. The stages run in order:
  1. `baselines`: 180 `phase_td` jobs.
  2. `frozen`: 45 jobs.
  3. `ismcts`: 8,250 games.
  4. `replay`: under `PYTHONHASHSEED=0`, then again in a separate
     invocation under `PYTHONHASHSEED=2`.
  5. `analyze`.

  A restart only continues the same specification. Recorded games and
  finished jobs are skipped and never rewritten, and every game is identical
  on resume by construction (§2 seeds).
- **ISMCTS held-out games.** There are 15 jobs: 5 conditions × seeds 22, 23
  and 24.
  - **Vs the committed snapshot:** 500 games per job, on the verified
    held-out schedule of `phase2g.greedy_eval_g`. That schedule is 5
    opponent seeds × 2 seat orders × 50 games, with
    `game_seed = 9,000,000 + opp·1,000,003 + g`, the opponent seeded
    `game_seed·31 + opp`, and decks from `extended.game_decks`. The searcher
    sits in seat 0 (moving first) for order `first` and in seat 1 for
    `second`, exactly as the learners' held-out evals do.
  - **Vs `RandomPolicy`:** 50 games per job, the first 5 games of each
    (opponent seed, seat order) block of the same schedule.

  That is 8,250 ISMCTS games in all, an estimated 14–15 h at about 575
  games/h.
- **Baselines (pairing).** The baselines' own held-out evals play these
  same 500 vs-snapshot games and the full 500-game vs-random schedule. For
  pairing on the vs-random subset, `analyze` re-scores each selected
  baseline policy on exactly the subset ISMCTS played (a frozen greedy eval
  of the selected weights). Baseline sizes are the verified repo sizes:
  - 500 training games, block 50;
  - a checkpoint eval every block of 100 games (50 per seat order, opponent
    seed 0);
  - held-out evals of 500 games vs the snapshot and 500 vs random;
  - about 3,600 games per job, 180 jobs, about 70 min.
- **Seeds 22–24 are fresh.** Seeds 1–9 were used by earlier runs, 10–12 by
  A1, 13–15 by Option G, 16–18 by Option G2 and 19–21 by TD(λ). The
  held-out game schedule is the verified one shared by every track, which
  is what makes the comparisons paired.
- **Recorded outputs.** Every ISMCTS game record carries its task (seed,
  game seed, seat order, opponent), result (won, draw, truncated, steps,
  turns), the search statistics (decisions, searches, single-action
  decisions, iterations, simulated steps, rollout truncations, search
  seconds, verified searches, contamination, known opponent cards kept),
  card choices, time, max RSS and process id. Every per-job summary and
  `analysis.json` record the `eval_spec` (spaces, sizes, seed derivations,
  settings, information model, snapshot and init provenance including
  SHA-256), the commit and `PYTHONHASHSEED`. `run_meta.json` records every
  invocation's arguments, commit, `PYTHONHASHSEED`, CPU count and platform.
  Baseline jobs record everything `phase_td` records.

## 5. Secondary analyses and per-match / per-card evaluation

These are reported with the same paired-CI method (pooled difference, paired
CI95, Newcombe CI95, pairs ahead, conditions ahead in ≥2/3 seeds), per
condition, seed, opponent and matchup where supported.

- **Per match:** every summary records `by_match`, the searcher-centric
  matchup label (the mirror name for `same_*`, `own_deck v opp_deck` for
  `starter_mix`, own elements `v` opponent elements for `random_opus1`),
  with games, wins, win rate and CI95. Match tables pool the three seeds for
  ISMCTS and for the primary baseline. This is per-matchup *evaluation*,
  not per-match tuning.
- **Per card:** the codes of the cards ISMCTS chose to play or discard in
  its vs-snapshot held-out games (from its own Hand, which it sees),
  compared descriptively with the baselines' `card_log_final`. These are
  descriptive frequencies, not causal per-card attribution. No per-card,
  matchup or knowledge claim is made unless separately pre-registered and
  verified on fresh data.
- **Per seat order and opponent seed:** `seat_split` and
  `by_opponent_seed` for every summary.
- **Length and safety:** draws, truncated, `draw_rate`,
  `mean_steps`/`max_steps` and `mean_turns`/`max_turns`, plus search
  statistics (seconds per search, iterations per second, simulated steps
  per iteration, rollout truncations).
- **Throughput:** seconds per search and per ISMCTS game, iterations per
  second per process, max RSS, workers and CPU count. These are compared
  with frozen linear-Q seconds per game (measured in the `frozen` stage on
  the same games) and with the baseline jobs' mean seconds.

## 6. Required evidence (all before any claim)

1. **Tests.** The full test suite is green. The baseline on merged main
   `79ea1ce` is 1080 passed, 53 skipped and 2 xfailed, plus the new ISMCTS
   tests:
   - clone equivalence and no contamination, including a pending stack
     object;
   - the documented naive-`deepcopy` hazard;
   - Lua closure upvalue rebinding and fingerprint sensitivity;
   - determinization invariants (public zones, own Hand, multisets, sizes,
     persist-known slots) and dependence on the multiset only;
   - search decisions that do not change when the true hidden arrangement is
     permuted (no leak);
   - reproducibility, legality, verification, node keys, the single-action
     shortcut, no training and headless-only operation;
   - a full game vs the committed snapshot;
   - CLI defaults that equal this protocol, baseline arguments that equal
     the TD-track registered cells, and guards against unregistered
     settings;
   - the held-out schedule, resume after a cut write, and the gate and
     replay rules;
   - a tiny end-to-end run of every stage.
2. **Lint.** `ruff check .` is clean. `ruff format --check .` stays at the
   pre-existing baseline (14 files to reformat), with every new file
   formatted and no repo-wide reformat. `git diff --check` is clean.
3. **Artifacts.** The scratch run artifacts are preserved outside the repo:
   - per-game JSONL and per-job summaries;
   - 180 baseline job JSONs with their last and selected weights files;
   - 45 frozen-control JSONs and `baselines_random_subset.json`;
   - both replay files, `run_meta.json` and `analysis.json`.
4. **Reproducibility.** The replay files under `PYTHONHASHSEED` 0 and 2 all
   match (gate item 4). The tests reproduce the same decision from the same
   seed, and a game played twice gives the same result.
5. **Safety scan** of every game and job, counted and reported even if
   nonzero (gate item 3).

## 7. Failure handling, stop and reopen rules

- **Partial result.** If any gate item cannot be evidenced, for example an
  interrupted run that cannot finish or missing replay evidence, the
  deliverable is `PARTIAL_<reason>` with honest unverified claims, never a
  widened claim.
- **Negative result.** A failed primary gate (CI includes 0, seed rule
  fails, or safety or evidence nonzero) is a *successful verification with a
  negative result*. It is reported as no verified ISMCTS improvement; the
  code, protocol and results are kept, and the track stops at these
  settings.
- **Falsification.** The claim that ISMCTS at these settings plays better
  than the strongest verified learner is falsified if the paired CI95 upper
  bound is below 0. If the CI includes 0, it is not supported.
- **No rescue.** After the run, no seed, condition, size, opponent,
  iteration budget, exploration constant, rollout policy, information model
  or analysis may change to rescue a claim. In particular there is no
  iteration sweep, no c tuning, no heuristic rollouts and no pivot to
  another learner. A crash or contamination during the run is recorded and
  fails safety; the affected games are not re-run to clear it.
- **Reopen.** Only a new owner-approved pre-registration may reopen the
  track (for example a larger budget, heuristic rollouts, or ISMCTS as a
  teacher for a learner). It must use fresh seeds (25 or later) and
  disclose this run.

## 8. Pilot disclosure (exploratory, not evidence)

Before this protocol, the ISMCTS prototype played exploratory pilot games.
Each pilot game used `game_seed = 31,000,000 + k`, the opponent seeded
`game_seed·31 + 7`, first player `(k // 2) % 2` and searcher seat `k % 2`.
That space is disjoint from the training, checkpoint and held-out spaces
(0 / 7,000,000 / 9,000,000).

- **Vs the committed snapshot, 50 iterations:** 21/37 (0.57). By condition:
  `random_opus1` 6/10, `same_FFVII` 5/6, `same_FFX` 2/3, `same_FFXIII`
  **0/6**, `starter_mix` 8/12.
- **Vs the committed snapshot at other budgets:** 100 iterations 4/4
  (`same_FFX`), 200 iterations 1/2 (`same_FFVII`).
- **Vs `RandomPolicy`, 50 iterations:** 27/27.
- **Safety and cost:** 0 crashes, 0 overflows, 70 games; mean 87–89 s per
  game at full load; max RSS 154 MB.

The pilots fixed nothing except the observation that 50 iterations fit the
time budget. They are small, unpaired and not part of any claim. The
`same_FFXIII` pilot result is disclosed because it bears on gate item 2.
