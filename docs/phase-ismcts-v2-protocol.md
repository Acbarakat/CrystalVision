# ISMCTS v2: heuristic sub-decisions, informed or truncated rollouts and a budget curve: pre-registered protocol (#121)

**Status: pre-registered before any protocol game; amended once during the run (§12: the analysis uses the complete n=300 subset, so every claim is at most `PARTIAL`).** When this document was
committed, no game had been played on the held-out space of §4, and no ladder
game with an ISMCTS v2 player. The document fixes the claims, gates, arms,
budgets, T, ε, the leaf evaluator, seeds, sizes and analysis below.

- **Runner:** `crystalvision.simulation.learning.phase_ismcts_v2`. Its
  constants are this document, and `tests/test_simulation_ismcts_v2.py` pins
  them.
- **No tuning after results.** No setting may change after any protocol
  result has been seen. Any deviation makes the affected claim `PARTIAL`
  (§7).
- **Plan first.** The plan was posted on #121 before this document (owner
  preference).

Before this commit, only three kinds of game were played (§11):
- the timing pilot;
- the leaf-evaluator data games;
- the equal-time calibration.

All three used their own seed spaces. None touched a held-out game, a #120
ladder block or a #122 game.

Issue #121 reopens the #94 track under a new owner-approved pre-registration,
as `docs/phase-ismcts-protocol.md` §7 requires. #94 found that SO-ISMCTS at 50
iterations, c = 0.7, uniform-random rollouts and `reveal=forget` scored 0.5727
against the committed snapshot. It also beat the best linear learner by
+12.52 points (paired CI [+9.57, +15.47]).

#121 asks whether the same player gets stronger at equal or lower cost,
without a network, from three changes:
- better sub-decisions inside the search (A1);
- an informed rollout policy (A2);
- truncated rollouts scored by a calibrated leaf evaluator (A3).

It also measures a budget curve (A4).

## 0. Starting point

- **Code base.** `main` at `4216322` (#128, "faster, smaller games with
  identical results") and the #121 commits on top.
  - The rollout of `ismcts.ISMCTSPolicy._iterate` is now the overridable hook
    `_rollout(sim, rng, steps) -> (steps, reward of seat 0)`.
  - The default path is **byte-identical** to the pre-#121 searcher. A golden
    record pins this: 6 searches, with and without heuristic simulations,
    recorded on the old code, give the same chosen index, iterations,
    simulated steps and root visit/reward statistics. The check is
    `test_default_search_is_byte_identical_to_the_pre_121_code`.
  - The golden record still matches after the rebase onto #128.
  - #128's `discard(game)` stays the last line of `_iterate`.
- **New modules:**
  - `ismcts_v2.py`: the rollout policies, the leaf features, the evaluator
    and `ISMCTSv2Policy`;
  - `leaf_value.py`: the evaluator's data and fit;
  - `phase_ismcts_v2.py`: the runner;
  - three ladder players (§10).
- **Snapshot.** The committed snapshot is
  `learning/weights/phase1_cards_random_opus1_select.json`, scored with
  `weights_avg`, SHA-256 `05521585…41e3708`. The runner checks the hash
  before playing.
- **Machine.** 14 CPU threads, 47 GB, WSL2 (`Linux-6.18.58.1-microsoft-standard-WSL2`),
  Python 3.12.3. The runs use the shared poetry venv; §9 lists the provenance
  checks for it.

## 1. Arms and fixed settings

Every arm is SO-ISMCTS (`ismcts.py`, #93/#94). The settings common to all
arms:
- **Search:** exploration c = 0.7 with UCB1 on availability counts; the move
  is the most-visited root action.
- **Information model:** `reveal=forget` with open-decklist determinization.
  The searcher sees its own Hand and every public zone; the opponent's Hand
  and Main Deck are redealt from their combined multiset, and its own Main
  Deck is reshuffled.
- **Checks:** `verify` is on (the live game's fingerprint must be unchanged
  after every search). The safety cap is 5,000 simulated steps per iteration
  (`MAX_SIM_STEPS`); it is never the cut.
- **Early stop:** the exact early stop of the #94 speed follow-up, which plays
  the same moves and skips only iterations that cannot change them.
- **Search seed:** `seed·1,000,000,007 + game_seed·31 + opp`. It is the same
  for every arm, so all arms play with common random numbers.

| Arm | Searcher's real sub-decisions | Simulation sub-decisions (both seats) | Rollout | Iterations |
| --- | --- | --- | --- | --- |
| `A0` | the live env's (deterministic targets, random payments), as #94 | the live env's, as #94 | uniform random (`RandomPolicy`) to the end | 50 |
| `A1` | heuristic (#119 Stage A) | heuristic | uniform random to the end | 50 |
| `A2` | heuristic | heuristic | committed snapshot, greedy linear, **ε = 0.1**, both seats | 50 |
| `A3` | heuristic | heuristic | uniform random, cut after **T = 20** rollout steps; the leaf evaluator scores the cut | 50 |
| `A2_time` | as A2 | as A2 | as A2 | **73** |
| `A3_time` | as A3 | as A3 | as A3 | **159** |
| `A4_10`, `A4_25`, `A4_100` | as A0 | as A0 | as A0 | 10 / 25 / 100 (subset schedule, §4) |

The definitions behind the table:
- **Heuristic sub-decisions** are #119 Stage A
  (`SeededSelectors.from_spec(seed, "heuristic")`): heuristic targets and the
  heuristic payment agent.
  - In A1–A3 the searcher's real moves use them (`sub_decisions={seat:
    "heuristic"}` in the live game). Inside every simulation they are
    installed for **both** seats (`sim_sub_decisions="heuristic"`).
  - The simulations do not assume the opponent's real sub-decision policy:
    the opponent keeps its #94 deterministic targets and random payments.
- **A2 rollout policy** (`EpsilonGreedyLinearPolicy`), used by both seats in
  every rollout.
  - **Exploration:** with probability ε = 0.1 it plays a uniformly random
    legal action.
  - **Greedy move:** otherwise it plays the argmax of `phi(s, a) · w`. Here
    `phi` is the Phase 1 feature vector (`cards` arm, 240 features, the moving
    seat's view) and `w` is the snapshot's `weights_avg`. Ties go to the RNG.
  - **Single legal action:** returned without drawing from the RNG.
  - **Seeds:** the two rollout policies take seeds from the iteration RNG,
    exactly as the two `RandomPolicy` objects of the default rollout do.
- **A3 truncation.** The rollout stops once it has played T = 20 steps.
  - Tree descent and expansion steps do not count towards T; only steps after
    the tree are counted.
  - A game that ends within T steps is scored by its result (1, 0, or 0.5 for
    a draw).
  - Otherwise the evaluator scores the state: `value(game)` = P(seat 0 wins)
    (§2). It is backed up exactly like a rollout result: seat 0's nodes add
    `value`, seat 1's nodes add `1 − value`.
- **Equal-time arms.** The `A2_time` and `A3_time` iteration counts were set
  before this commit by the calibration of §11.3, on this code. With them,
  each arm's seconds per search match A1's.
- **Budget curve.** A4 is calibration for #120, not a claim. Its points are
  10, 25, 50 (A0's own subset games) and 100 iterations.
- **Control.** `snapshot_mirror`: the snapshot playing the searcher's seat on
  every held-out game. It is a descriptive check of seat and deck balance.

## 2. The A3 leaf evaluator (fitted and committed before this document)

- **Model.** A logistic P(win) over a seat-safe public state block, computed
  from one seat's view by `ismcts_v2.leaf_features(game, seat)`.
  - **Damage:** the seat's and the opponent's damage, each divided by the
    damage that loses.
  - **Board and hand:** the Forward, Backup and Hand count differences
    (Forwards and Backups /5, Hand /10).
  - **Turn state:** whether the seat went first, whether it is the seat's
    turn, and the turn number (min(turn, 40) / 20).
  - **The `extended` set** adds the squared damages, the Forward power
    difference (/20,000) and both Main Deck sizes (/50).
  - **No hidden information:** no feature reads hidden information. The
    opponent's Hand enters only as a count.
- **Symmetrised value.** `value(game) = ½·(σ(z₀) + 1 − σ(z₁))`. Here z₀ and
  z₁ are the logits from seat 0's and seat 1's view, so the two seats' values
  sum to 1.
- **Data.** 10,000 games on the seed space `520,000,000 + condition·100,000 +
  k` (2,000 per condition).
  - **Policy:** self-play of the A2 rollout policy itself (snapshot, ε = 0.1,
    heuristic sub-decisions for both seats, first player `k mod 2`).
  - **Rows:** every env step from both seats' views. The label is whether
    that seat won.
  - **Split by game:** `k mod 5` gives 0–2 train, 3 validation, 4 test.
  - **Outcome:** 0 aborted and 0 games without a winner, at 78.2 steps per
    game on average.
  - **Rows per split:** 469,519 train, 156,177 validation and 156,117 test.
- **Fit.** Newton-IRLS logistic regression with L2 1e-4 on the weights (not
  the bias).
  - **Rule fixed in the plan:** the `extended` set replaces `base` only if it
    lowers the *validation* log-loss by at least 0.005.
  - **Result:** validation log-loss was 0.4012 for `base` and 0.3565 for
    `extended`, a gain of 0.0447, so `extended` is used.
- **Held-out test report** (156,117 rows, never used for fitting or
  selection):

  | Model | Log-loss | Brier | Accuracy | ECE (10 bins) |
  | --- | --- | --- | --- | --- |
  | evaluator (`extended`) | **0.3658** | 0.1183 | 0.826 | **0.0033** |
  | constant 0.5 | 0.6931 | 0.2500 | 0.496 | – |

  Train log-loss is 0.3560 and validation 0.3565, so there is no sign of
  overfitting. Reliability on test:

  | Predicted bin | Rows | Mean predicted | Observed |
  | --- | --- | --- | --- |
  | 0.0–0.1 | 35,276 | 0.030 | 0.031 |
  | 0.1–0.2 | 12,591 | 0.147 | 0.140 |
  | 0.2–0.3 | 10,246 | 0.248 | 0.250 |
  | 0.3–0.4 | 9,553 | 0.352 | 0.343 |
  | 0.4–0.5 | 10,933 | 0.453 | 0.440 |
  | 0.5–0.6 | 10,710 | 0.547 | 0.544 |
  | 0.6–0.7 | 9,405 | 0.649 | 0.649 |
  | 0.7–0.8 | 9,886 | 0.752 | 0.749 |
  | 0.8–0.9 | 12,401 | 0.853 | 0.847 |
  | 0.9–1.0 | 35,116 | 0.969 | 0.971 |

- **Committed file.** `learning/weights/ismcts_v2_leaf_value.json`, SHA-256
  `43ba2e73…7b432f93667e450d430b797` (`phase_ismcts_v2.LEAF_SHA256`). The
  runner and the ladder refuse any other file. The full fit report, the
  candidate weights and the reliability tables of every split are in its
  `fit` field.
- **Provenance.** The fit ran at `f987977` with the #121 code uncommitted
  (`dirty: true`), before the rebase onto #128.
  - **Refit check:** after the rebase, the same command on this code
    reproduced the identical file contents apart from the commit field
    (the refit at `6c74f28` gave the same features, weights, bias and every fit metric bit for bit; only the commit and the generation time differ (81 s against 188 s before #128)).
- **Known limit.** A3 scores states reached after uniform-random rollout
  steps, while the evaluator was fitted on states of ε-greedy snapshot play.
  That is the issue's default design, and the transfer is not tuned. The
  protocol games do not log leaf states. A descriptive check of the
  evaluator on A3-style leaves may be run afterwards on pilot-space games;
  it cannot change anything here.

## 3. Primary claims and acceptance gate

There are three primary claims, each a paired difference in win rate against
the committed snapshot, on the **same held-out games** (§4):

| Claim | Question |
| --- | --- |
| **A1 − A0** | Do heuristic sub-decisions (real moves and simulations) make the searcher stronger? |
| **A2 − A1** | Does the ε-greedy snapshot rollout beat the uniform-random rollout, at equal iterations? |
| **A3 − A1** | Do T = 20 truncated rollouts with the leaf evaluator beat full random rollouts, at equal iterations? |

- **Pairs.** Pairing is by (condition, seed): 5 conditions × 3 seeds = 15
  pairs, each the difference of two 500-game win rates on identical games.
- **Statistic.** `phase2g.paired_analysis`, as #94:
  - the pooled difference and a paired 95% t-interval over the 15 pairs
    (14 df);
  - the unpaired pooled Newcombe CI as a conservative check;
  - per-condition seed counts.
- **Gate.** Each claim needs all of the following (#94's gate):
  1. Paired CI95 low > 0, and pooled difference > 0.
  2. In at least 3 of the 5 conditions, the first arm is ahead in at least 2
     of the 3 seeds.
  3. **Safety at 0 over both arms' games:**
     - 0 aborted games, 0 engine crashes and 0 overflows;
     - 0 draws and 0 truncated games;
     - 0 contamination, with every search verified
       (`verified_searches == searches`);
     - 0 known opponent cards kept by determinization.
     - Every expected game played exactly once.
  4. **Replay:** the first game of every (arm, job) of both arms replays field
     for field in fresh processes under `PYTHONHASHSEED` 0 **and** 2 (§9).
  5. **Code checks:** the full test suite and `ruff check` are green, and the
     formatting baseline is unchanged.
- **Scope.** A positive claim covers these settings only: these arms, 50
  iterations, the snapshot opponent with its #94 sub-decisions, the five
  conditions, Opus I decks and `reveal=forget` open-decklist information. It
  says nothing about other budgets, opponents, information models or
  evaluators.

## 4. Opponent, schedule and seeds

- **Opponent.** The committed snapshot (`phase2g.make_opponent("snapshot",
  game_seed·31 + opp)`) with the live env's sub-decisions (deterministic
  targets, random payments), as in #94. So A0 is a straight rerun of #94 on
  new games, and only the searcher changes between arms.
- **Jobs.** Each (condition, seed) is a job, with conditions `starter_mix`,
  `random_opus1`, `same_FFVII`, `same_FFX` and `same_FFXIII`, and job seeds
  **34, 35, 36**.
  - Seeds 1–24 were used up to #94, and 25–33 by #122.
  - #122's held-out ladder block is spent; nothing here is tuned against it.
- **Games per job: n = 500 for every full arm.** That is 5 opponent seeds × 2
  seat orders × 50 games (`GAMES_PER_ORDER = 50`).
  - **Seed:** game `g` of opponent seed `opp` in job seed `s` has
    `game_seed = 600,000,000 + s·1,000,000 + opp·10,000 + g`.
  - **Both seats:** each game seed is played once with the searcher first and
    once second, with the same decks (`ext.game_decks(condition, game_seed,
    g)`).
  - **Independent pairs:** each job seed has its own games, so the 15 pairs
    are independent.
  - **Totals:** 7,500 games per full arm (A0, A1, A2, A3, A2_time, A3_time,
    control).
- **Subset schedule (A4).** The first 10 games of each (opponent seed, seat
  order) block, which is 100 games per job and 1,500 per A4 arm. The A0 point
  of the curve is A0's games on the same subset.
- **Seed spaces.** Every space is fresh, and the spaces are disjoint:

  | Space | Range | Use |
  | --- | --- | --- |
  | held-out (this protocol) | 634,000,000 – 636,040,049 | protocol games |
  | pilot | 530,000,000 – 530,100,039 | timing pilot, equal-time calibration |
  | leaf evaluator | 520,000,000 – 520,401,999 | evaluator data |
  | #122 Stage 3 | 400,000,000+ | not touched |
  | #122 distillation | 300,000,000+ | not touched |
  | #120 ladder blocks | 200,000,000+ | not touched (the ladder rows of §10 use the existing `heldout` block, descriptively) |
  | #94 | 9,000,000+ | not touched |

- **Order of play.** All arms and the control are interleaved in one pool:
  game by game, then job by job, then arm by arm. A host slowdown therefore
  hits all arms alike, which matters for the cost comparison.

## 5. Secondary and descriptive analyses

None of these can upgrade a failed primary gate.

- **Mirror-only primaries.** Each primary is repeated on `same_FFVII`,
  `same_FFX` and `same_FFXIII` alone (9 pairs), because the information
  model is still open-decklist.
  - **Claimed if:** paired CI95 low > 0, at least 2 of the 3 conditions are
    ahead in at least 2 of 3 seeds, and the same safety and evidence hold.
- **Strength per second.** For every arm the results report:
  - seconds per search and per game;
  - searches per game;
  - iterations (and skipped iterations) per search;
  - simulated steps per search and per iteration;
  - rollout steps and leaf evaluations per iteration;
  - peak RSS.

  All of these are measured on the protocol games, under the same
  interleaved load.
- **Equal wall-clock (the issue's strength-per-second claim).**
  `A2_time − A1` and `A3_time − A1` use the gate of §3 (items 1–5).
  - **Extra rule:** the realised seconds-per-search ratio (arm / A1, over all
    7,500 games) must be at most **1.10** (`TIME_TOLERANCE`).
  - **If the ratio is above 1.10:** a comparison that passes items 1–5 is
    reported `PARTIAL (not at equal time)`, never `PASS`.
  - **If the arm is faster:** a ratio below 1 is conservative against the arm
    and needs no correction.
  - **Mirror-only:** these comparisons also get the mirror-only repeat.
- **Absolute strength.** Each arm against the snapshot, pooled over its
  games, with a Wilson CI, plus per-condition, per-seat and per-match tables.
- **Budget curve (A4).** For each point, the win rate against the snapshot on
  the subset (with its CI and cost). Steps between consecutive budgets are
  paired over the 15 subset jobs. This is calibration only, with no gate.
- **Descriptive pairs.** Every other pair of full arms (A2 − A3, A2 − A0,
  A3 − A0, A2_time − A2, …), with no gate.
- **Control.** The snapshot mirror's pooled rate and per-match table.

## 6. Power and run size

- **Paired SD per job:** SD ≈ √(2·p(1−p)·(1−ρ)/n + τ²).
  - **Inputs:** p ≈ 0.6; ρ ≈ 0.3 is the within-game correlation between two
    arms on the same game; τ is the spread of the true effect across
    conditions, which was 2–5 points in #94.
  - **MDE:** the minimum detectable effect at 80% power with a two-sided 5%
    paired t over 15 pairs is (t₀.₉₇₅,₁₄ + t₀.₈,₁₄)/√15 · SD ≈ 0.78·SD.

  | Games per job n | MDE at τ = 2 pts | MDE at τ = 4 pts |
  | --- | --- | --- |
  | 100 | 4.7 | 5.4 |
  | 200 | 3.6 | 4.4 |
  | **500 (registered)** | **2.6** | **3.7** |

- **Expected effects.**
  - **A1 − A0:** expected to be large. On the #120 held-out ladder,
    `ismcts50_heur` is rated +179 Elo over `ismcts50`.
  - **A2 − A1 and A3 − A1:** unknown, and they could be small or negative.
    So n = 500, the #94 size, is used for every arm.
- **Run length.** From the §11.3 round-1 speed on this code (12 workers),
  per game: A0 and A1 about 46 s, A2 34 s, A3 16 s, A2_time about 54 s (it
  makes more searches per game), A3_time about 42 s, the control under 1 s;
  A4 about 10 / 23 / 90 s on 1,500 games each.
  - That is about 2.0 million game-seconds, or **about 46 h** on 12 workers.
  - It is longer if the host starves the VM as in calibration round 2. The
    arms are interleaved, so a slowdown does not bias the comparisons.
  - The ladder rows of §10 come after that.

## 7. Verdicts, failure handling and no rescue

Each claim gets one verdict, from `phase_ismcts_v2.verdict`:

| Verdict | When |
| --- | --- |
| `FAIL` (a verified negative result) | item 1 or item 2 fails, or any safety count is nonzero, or a replayed game differs |
| `PARTIAL_<reason>` | items 1 and 2 hold and nothing failed, but some games or some replay evidence are missing (for example an interrupted run that cannot finish) |
| `PASS` | every gate item holds |

- **Equal-time comparisons** follow the same rules, plus the 1.10 ratio rule
  of §5.
- **Tests and lint** (item 5) are checked outside the analysis. If they are
  red, every verdict becomes at most `PARTIAL`.
- **Falsification.** A claim is falsified if its paired CI95 upper bound is
  below 0. If the CI includes 0, it is not supported.
- **No rescue.** After the run, nothing may change to rescue a claim:
  - no seed, condition, size, opponent or schedule;
  - no arm, budget, T, ε, exploration constant, rollout policy, evaluator,
    feature set, information model or analysis.
  - There is no refit of the evaluator and no re-run of a failed arm.
- **Crashes and contamination.** A crash, overflow or contamination during
  the run is recorded and fails safety. The affected games are not re-run to
  clear it.
- **Resuming.** A run interrupted by the host may resume from the per-game
  JSONL files. Every game is a pure function of its task, so a resumed run
  plays the same games. This is disclosed in the results.
- **Reopen.** Only a new owner-approved pre-registration may reopen the track.
  It must use fresh seeds and disclose this run.

## 8. What is recorded

- **Per game:** `<out>/games/<arm>/<condition>-seed<seed>.games.jsonl`, one
  JSON line per finished game. Each line holds:
  - the task (arm, condition, seed, opponent seed, seat order, g, game seed);
  - seat, decks label and match label;
  - won / draw / truncated / aborted, crash and overflow;
  - steps, turns and seconds;
  - the full search statistics;
  - the card log and the sub-decision record;
  - peak RSS and pid.
- **Per job:** a `<condition>-seed<seed>.json` summary.
- **Run level:**
  - `run_meta.json`: commit, argv, platform, Python, `PYTHONHASHSEED`, the
    arms' settings, the snapshot and evaluator hashes, the time-iteration
    counts and the eval spec. The run log adds `git status` and the start
    and end times;
  - `replay-pythonhashseed0.json` and `replay-pythonhashseed2.json`;
  - `analysis.json`.

## 9. Run procedure and required evidence

1. **Checkout.** Run from a clean detached checkout of the commit that adds
   this document (or a later commit that changes only documentation), with
   `PYTHONHASHSEED=0`, `PYTHONPATH=.`, `SDL_VIDEODRIVER=dummy` and 12 workers:

   ```bash
   PYTHONHASHSEED=0 python -m crystalvision.simulation.learning.phase_ismcts_v2 \
     --out <runs>/protocol --stages games --workers 12
   ```

2. **Replay** under hash seed 0, then 2. Each command re-plays the first game
   of every (arm, job) in fresh processes:

   ```bash
   PYTHONHASHSEED=0 python -m ...phase_ismcts_v2 --out <runs>/protocol --stages replay
   PYTHONHASHSEED=2 python -m ...phase_ismcts_v2 --out <runs>/protocol --stages replay
   ```

3. **Analyze:**

   ```bash
   PYTHONHASHSEED=0 python -m ...phase_ismcts_v2 --out <runs>/protocol --stages analyze
   ```

4. **Venv provenance.** The shared poetry venv can be upgraded by other
   sessions (it happened during the #94 run). `pip freeze` is recorded before
   and after the run. If the venv changed, that is disclosed, and the replay
   evidence (played after the games) must still match.

5. **Code checks.** The full test suite, `ruff check .` and the formatting
   baseline are run on the run commit.

## 10. Ladder rows (#120), after the run

- **Players.** Frozen players `ismcts50_v2_a1`, `ismcts50_v2_a2` and
  `ismcts50_v2_a3` (kind `ismcts_v2`, the A1/A2/A3 settings) are registered
  in `ladder.PLAYERS`.
  - Their version hashes cover the search settings, the leaf evaluator's
    SHA-256 and the rollout weights' SHA-256.
  - Every previously recorded player version is unchanged, as a test checks.
- **When.** They join the existing `heldout` block only after the protocol
  run, with the 12 players of the #122 held-out table. The ladder cache plays
  only their new pairings, at the ladder's default budget for costly players.
- **Use.** The ratings are descriptive. They are not one of this protocol's
  claims, and nothing is selected or tuned on them.
- **A4.** The budget points map to the existing `ismcts10`, `ismcts25`,
  `ismcts50` rows; there is no `ismcts100` row in the held-out table, so A4's
  100-iteration point is reported only from this protocol.

## 11. Pilot disclosure (exploratory, not evidence)

### 11.1 Timing pilot (before the rebase onto #128)

- **Games:** 3 games per arm on the pilot space with 12 concurrent processes,
  on the pre-#128 code.
- **Seconds per search:**

  | Arm | Seconds per search | Simulated steps per iteration |
  | --- | --- | --- |
  | A0 | 2.9–4.8 | 60–81 |
  | A1 | 3.7–4.5 | – |
  | A2 | 2.1–2.9 | about 41 (snapshot rollouts are shorter) |
  | A3 | 1.2–1.8 | about 21 |

- **What it was used for:** only to plan the run and to see that the
  equal-time arms would get more than 50 iterations. No outcome was looked
  at to choose a setting.

### 11.2 Leaf-evaluator smoke fit and fit

- **Smoke fit:** a 500-game smoke fit checked the pipeline. Its numbers were
  not used.
- **Registered fit:** the registered 10,000-game fit of §2 followed. Its
  feature-set choice followed the rule fixed in the plan.

### 11.3 Equal-time calibration (on this code, after the rebase onto #128)

`--stages calibrate`, 12 workers, `PYTHONHASHSEED=0`, on the pilot space.

- **Round 1:** 40 games per arm (game `k`: condition `k mod 5`, seat order
  `(k // 5) mod 2`, seed `530,000,000 + k`), with A1, A2 and A3 at 50
  iterations interleaved in one pool:

  | Arm | Iterations | Seconds per search | Seconds per game | Searches per game | Iterations run per search | Simulated steps per iteration | ms per iteration |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | A1 | 50 | 1.631 | 46.4 | 28.4 | 44.7 | 64.5 | 36.5 |
  | A2 | 50 | 1.183 | 34.1 | 28.8 | 45.7 | 44.3 | 25.9 |
  | A3 | 50 | 0.549 | 15.6 | 28.2 | 46.9 | 20.7 | 11.7 |

  "Iterations run" is below the budget because the exact early stop skips
  iterations that cannot change the move. A3 makes 0.77 leaf evaluations per
  iteration (the other iterations end the game within 20 rollout steps or in
  the tree).

  The proposed counts were `round(50 · s(A1) / s(arm))`.

- **Round 2:** 40 new games (seed `530,100,000 + k`), with A1, A2_time and
  A3_time at the proposed counts. Per-iteration cost grows with tree depth
  (the #122 lesson), so the counts were re-measured:

  | Arm | Iterations | Seconds per search | Seconds per game | Searches per game | Iterations run per search | Simulated steps per iteration | ms per iteration |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | A1 | 50 | 5.001 | 140.9 | 28.1 | 44.0 | 66.7 | 113.6 |
  | A2_time | 69 | 4.734 | 163.6 | 34.5 | 62.5 | 44.8 | 75.7 |
  | A3_time | 148 | 4.643 | 126.3 | 27.1 | 134.2 | 21.6 | 34.6 |

  Seconds-per-search ratios to A1 were 0.947 (A2_time) and 0.929 (A3_time).
  Round 2 ran about 3 times slower per iteration than round 1 for every arm,
  A1 included (113.6 against 36.5 ms per iteration). No other process was
  running inside WSL, and the evaluator refit right afterwards ran at normal
  speed, so this was host-side CPU starvation, as seen in #122. The arms are
  interleaved in one pool, so they share it; the ratios are what the
  calibration uses.

- **Registered counts.** The round-2 adjusted counts are
  `round(proposed · s(A1) / s(arm))`. They are registered as
  `TIME_ITERATIONS`: **A2_time = 73, A3_time = 159**.
  These are the rule's output with no judgement applied. The rule was written in this document before the calibration finished.
- **Not looked at.** Win rates in these pilot games are against the snapshot
  on non-protocol seeds. They were not looked at to choose any setting; the
  only output used was seconds per search.
- **Throughput:** round 1 is the normal speed of this code. ISMCTS games take about 0.4 times as long as before #128 (A1 3.7–4.5 s per search in the pre-#128 timing pilot, 1.63 s now), as [speed.md](speed.md) reports.

## 12. Amendment 1: analyze the complete n=300 subset (2026-12-25, during the run)

**Decided by the owner at about 23:20 PST on 25 December, during the run,
after the two disclosed interim looks. Committed before any subset analysis,
replay or results document.**

- **Why.** Other work is waiting for a formal #121 result and a merge. Finishing
  n=500 needed about 17 more hours.
- **The interim looks.** Both were made in my working session at the owner's
  request:
  - about 06:40 PST on 25 December, at 18,534 recorded games;
  - about 21:57 PST on 25 December, at 34,729 recorded games.

  Each computed per-arm win rates and game-level paired differences, and both
  were reported in that session. This amendment was decided after them.

### 12.1 What changes

- **Games per job: 500 → 300.** The analysis uses exactly the games with
  `g < 30` (`--games-per-order 30`): 5 opponent seeds × 2 seat orders × 30
  games, the first 30 game indices of every block.
  - **Full arms:** 4,500 games per full arm and for the control.
  - **A4:** unchanged, 1,500 games per arm (`g < 10`).
- **Completeness.** The run plays game index by game index, so this subset was
  complete for every arm and job when the run was stopped (23:23 PST, 25
  December).
- **Excluded games.** Games recorded with `g ≥ 30` are excluded from every
  analysis. Only their count and safety counters are reported.
- **Mechanics.** The subset's game lines are copied unchanged into a new
  output directory, and the raw run directory is kept intact. The registered
  stages then run there with `--games-per-order 30`:
  - `replay` under `PYTHONHASHSEED=0` and under `PYTHONHASHSEED=2`, on the
    first recorded game of every (arm, job), as registered (`g = 0`);
  - `analyze`.
- **Power.** At n=300 the minimum detectable effect at 80% power is about 3.0
  points (τ = 2) or 4.1 (τ = 4), against 2.6 and 3.7 at n=500.

### 12.2 What does not change

- Arms, settings, seeds, schedule and the opponent.
- The analysis code (`355012f`).
- The gate (§3), the mirror-only and equal-time rules (§5), and the 1.10 ratio
  rule, which is now measured over the subset's games.

### 12.3 Verdicts under the amendment

Per §7, a deviation makes the affected claims `PARTIAL`. This amendment
affects every claim.

| Gate outcome on the subset | Reported verdict |
| --- | --- |
| Items 1–5 all hold | `PARTIAL (amended: n=300 after interim looks)` |
| Item 1 or 2 fails, or a safety count is nonzero, or a replayed game differs | `FAIL`, as §7 |

The runner's own gate output (its `PASS` / `PARTIAL` / `FAIL`) is reported
next to the reported verdict.

