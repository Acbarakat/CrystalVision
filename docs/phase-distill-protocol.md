# Search distillation (Expert Iteration): pre-registered protocol (#122)

**Status: pre-registered before any protocol network was trained, before any
data game of block 1, and before any baseline, held-out evaluation, search
or Stage 2 game of this protocol.** This document fixes the claims, gates,
settings, seeds, sizes and analysis below. The runner is
`crystalvision.simulation.learning.phase_distill`; its constants are this
document and `tests/test_simulation_distill.py` pins them. No setting may be
tuned after seeing protocol results. Any deviation makes the affected claim
`PARTIAL` (§9).

The only games played before this document was committed are disclosed in
§10: the block-0 teacher games (generated at commit `3f91e4d` by the same
code path, and **used as training data by this protocol**), the pilot
networks trained on block 0 alone, and their exploratory evaluation on
development games in a separate seed block. None of them touched the
held-out games of §5.

Issue #122 asks whether the strongest verified player, SO-ISMCTS (#94), can be
turned into a fast learned policy/value network (Stage 1), and whether that
network can make search stronger and cheaper (Stage 2). This protocol tests
Stage 1 and Stage 2. Stage 3 (iterating with the guided searcher and DAgger
relabelling) is not part of it (§11).

## 0. Feasibility evidence

Measured on this machine before pre-registration:

- **Seat-safe encoder.** `learning/encoder.py` encodes one decision from the
  deciding seat's view only. Over 2,665 decisions of 20 random games (all
  five conditions, heuristic sub-decisions), the encoding was byte-identical
  across three `ismcts.determinize` redeals each (830 checks). An early draft
  failed this check: the mean of the own-deck pool was computed in deck order,
  so float rounding depended on the hidden order. Pooled zones are now sorted
  by card code first; the unit tests check the invariance on 45 states.
  Encoding costs about 0.9 ms per decision.
- **Recorder.** Attaching `GameRecorder` (#118) to a live ISMCTS game does not
  change it (the same 65 moves with and without the recorder), and the saved
  record replays to the recorded final state digest. Records are about 18 KB.
- **Teacher throughput (heuristic sub-decisions).** Block 0 (§10): 320 games
  in 2.0 h of wall time with 12 workers on 14 threads, about 5 s per search.
  A self-play game took 299–462 s per condition (about 57 labelled
  decisions), a game against the snapshot 125–196 s (about 27). That is
  13,427 labelled decisions, about 6,700 per hour, and 0 aborted, drawn or
  truncated games. The teacher won 109/160 = 0.68 of its block-0 games
  against the snapshot.
- **Network cost.** A network decision (encode, collate and forward on one CPU
  thread) takes about 4 ms. A raw-network game against the snapshot took about
  0.3 s in the pilot, against about 0.1 s for linear-Q against linear-Q.
- **Guided search cost.** A guided iteration (clone, determinize, a few
  steps, one network call) takes about 15–20 ms, against about 100 ms for a
  vanilla ISMCTS iteration with a random rollout. A pilot guided game at 50
  iterations against the snapshot took about 21 s.

## 1. Stage 1: primary claim and acceptance gate

- **Sub-decision mode (fixed).** Every game of this protocol, for both seats
  (teacher, student, baseline, snapshot, `RandomPolicy`, searches), uses the
  heuristic sub-decisions of #119 Stage A: `SeededSelectors.from_spec(seed,
  "heuristic")`, i.e. heuristic targets, EX Burst, "you may" and effect
  discards, and `HeuristicPaymentAgent` payments. ISMCTS simulations use the
  live game's selectors (cloned), so the teacher models both seats as
  heuristic. Numbers here are **not comparable** with any result measured
  under the deterministic defaults (#80–#94, #120's `snapshot_det`).
- **Primary comparison.** The paired difference
  `network_win_rate − td_lambda_random_cards_win_rate` on the **same held-out
  games against the same committed frozen snapshot opponent** (§4).
  - `network` is the raw network policy of §2 (argmax over legal actions, no
    search), trained with seed `s`.
  - `td_lambda_random_cards` is the strongest verified linear learner cell
    (#92, #94), retrained fresh on seed `s` by `phase_td.main` under the
    heuristic sub-decisions (§4).
- **Pool.** Five conditions × seeds 25, 26, 27 give 15 pairs. Each held-out
  evaluation is 500 games against the snapshot, so each side pools 7,500
  games.
- **Primary statistic.** The 15 paired (condition, seed) win-rate differences:
  the pooled difference and a paired 95% t-interval (14 df), plus the
  unpaired pooled Newcombe 95% CI as a conservative check (as in #94).
- **Gate.** All of the following must hold to claim that the distilled network
  beats the strongest linear learner:
  1. Paired CI95 low > 0 and pooled difference > 0.
  2. At least 3 of the 5 conditions have the network ahead in at least 2 of 3
     seeds.
  3. Safety (§8.5), all counted and reported even if nonzero:
     - every teacher data game completed (0 aborted), every teacher search
       verified (`verified_searches == searches`), 0 contamination, 0 known
       opponent Hand cards kept, and every game record replays to its digest;
     - all 15,000 network held-out games played, 0 aborted, 0 draws, 0
       truncated;
     - all 15 baseline jobs present with 0 crashes, overflows,
       `remedy_aborted` games, non-finite weights, `train_draws`, and 0
       draws/truncated in their selected held-out evaluations;
     - every search game of §7 with all searches verified and 0
       contamination, 0 aborted.
  4. Reproducibility (§8.4): the replay evidence matches under
     `PYTHONHASHSEED` 0 and 2.
  5. The full test suite, `ruff check` and the formatting baseline are green.
- **Secondary claims (Stage 1).** Each only under the same criteria plus
  safety and evidence; none upgrades a failed primary gate.
  - **Absolute strength:** the network against the snapshot, pooled over all
    7,500 held-out games of the three seeds, claimed if the Wilson CI95 low is
    above 0.5 (`pass_gate`).
  - **Mirror-only primary:** the primary comparison on `same_FFVII`,
    `same_FFX` and `same_FFXIII` (9 pairs; at least 2 of 3 conditions ahead in
    at least 2 of 3 seeds). In a mirror the teacher's open-decklist assumption
    gives it no information the student lacks.
  - **Against `RandomPolicy`:** the paired network minus baseline difference
    on the 500-game held-out schedule against `RandomPolicy`. Reported only.
- **Descriptive (no claim):** the gap to the teacher (§6), cost per game
  against linear-Q and ISMCTS (§6), per condition, seat and match tables, and
  the frozen controls (snapshot mirror, `RandomPolicy`).
- **Scope of any claim.** A positive result says that a network trained by
  behaviour cloning on SO-ISMCTS games (the settings of §2–§3) plays better
  than the strongest verified linear learner, at the same heuristic
  sub-decisions, on the five conditions against the committed snapshot. It
  says nothing about other teachers, data sizes, architectures, sub-decision
  modes, decks outside the five conditions, or Stage 3.

## 2. Definitions and fixed settings

- **Teacher.** `ismcts.ISMCTSPolicy` at the #94 settings: 50 iterations,
  c = 0.7, random rollouts, cap 5,000 simulated steps, `reveal=forget`,
  open-decklist determinization, `verify` on. **Early stop is off** (it
  truncates the visit counts used as labels). Search seed of a data game:
  `game_seed·31 + 10 + seat`.
- **Encoder** (`learning/encoder.py`, version 1; its spec hash is stored in
  every dataset and checkpoint, and a mismatch refuses to load):
  - *Entities* (one row each, with a zone and 21 dynamic features): own Hand
    cards; both seats' Forwards, Backups and Monsters (dull, frozen, damage,
    current power, power change, entered or attacked this turn, current
    Haste/Brave/First Strike, attacking, blocking, temporary Forward,
    skip-next-activation); stack objects (summon/ability/trigger, Special,
    depth). Every entity row also flags whether a legal action uses it.
  - *Pooled zones* (mean card features and size): own remaining Main Deck (a
    multiset: the seat's own decklist minus what it can see; sorted before
    pooling), both Break Zones, both Damage Zones, both Removed From Game.
  - *Scalars* (37): Hand, Deck, damage and Break Zone counts, turn, whose
    turn, first player, phase, step, stack size, the hand-limit discard and
    party-building sub-steps, Forward and Backup counts, response window.
  - *Card features* (100 per card) come from the card database, not a card
    ID: type, cost (scalar and bins), power, Elements, multi-element and
    Light/Dark, EX Burst, generic, Limit Break, Special ability, Crystal,
    printed keywords, 16 hashed Job and 16 hashed Category buckets (crc32),
    28 text tags and 2 raw-text tags (regular expressions over the printed
    text), and the reviewed target polarity (`engine/target_polarity.json`).
  - *Actions*: type (11), the entity played / attacked with / blocked with /
    activated (`src`), its target (`tgt`), and 9 scalars (cost, power margin,
    attack × opponent damage, party size, end turn with attacks open, 4 hashed
    ability buckets).
  - Never read: the opponent's Hand or Deck contents, any deck order, the log.
    Only `reveal=forget` is supported.
- **Network** (`learning/network.py`, `NetConfig()` defaults): d_model 128,
  2 pre-norm self-attention blocks (4 heads, FF 256, no dropout) over one
  global token (scalars), 7 pool tokens and the entity tokens, with no
  positional encoding. The action head scores each legal action from
  [state, action embedding, src entity, tgt entity] with a 3-layer MLP; the
  value head predicts P(win) from the global token.
- **Training** (`distill.train_network`, `phase_distill.TRAINING`; fixed
  after the pilot, §10):
  - *Policy:* behaviour cloning of the teacher's move (`target="chosen"`):
    cross-entropy between a one-hot on the teacher's chosen action group and
    the network's probability per group (copies of one card share an ISMCTS
    node, so their probabilities are summed). The root visit counts are
    stored and reported, but at 50 iterations they are nearly flat (the top
    share averages 0.50 over 3.6 groups), and cloning them played worse in
    the pilot.
  - *Value:* binary cross-entropy against the teacher's **root value** (mean
    rollout reward over the root's visits, for the deciding seat;
    `value_target="root"`), weight 0.25. Game outcomes are shared by every
    decision of a game and overfit at once; the root value varies per
    decision and predicts the outcome (pilot BCE 0.44 against 0.69 for a
    constant).
  - AdamW, lr 1e-3 with a one-cycle schedule, weight decay 1e-4, batch 128,
    gradient clip 1.0, up to 40 epochs. The kept weights are those of the
    epoch with the lowest **validation policy cross-entropy**; training stops
    after 8 epochs without a lower one.
  - *Value refit* (`value_refit=True`): then everything but the value head is
    frozen, the head is re-initialised and trained alone on the frozen state
    features (up to 60 epochs, same early stopping on the validation value
    BCE), and the head with the lowest validation BCE is kept (the jointly
    trained one included). The policy is unchanged by it.
  - Validation = the whole games with `crc32(game id) mod 1000 < 100` (10%). One network per
  seed 25, 26, 27 (`torch.manual_seed(seed)`, minibatch order from the same
  seed) on the same dataset, on the GPU (RTX 4090). GPU training is not
  bitwise reproducible; the checkpoints are the artifacts, and every
  evaluation replays exactly from them.
- **Network policy** (`network.NetworkPolicy`): encode, score, play the
  highest-scoring legal action (ties to the lower index); a decision with one
  legal action is returned without a network call. CPU only, one thread,
  `torch.use_deterministic_algorithms(True)`. It never trains.
- **Checkpoints:** `net-seed<s>.pt` (state_dict) + `net-seed<s>.json` (config,
  parameters, encoder spec hash, card vocabulary and card-feature table hash,
  dataset SHA-256, training settings and history, commit, `PYTHONHASHSEED`,
  device, SHA-256 of the `.pt`). Loading refuses a mismatched weights hash,
  encoder spec or card-feature table.

## 3. Data

- **Seed space.** `DISTILL_SPACE + block·1,000,000 + condition·100,000 +
  kind·50,000 + k` with `DISTILL_SPACE = 300,000,000`, condition order
  `starter_mix, random_opus1, same_FFVII, same_FFX, same_FFXIII` and kinds
  `selfplay, vs_snapshot`. This lies above every recorded seed space (the
  ladder's is 200,000,000+; a test asserts it). Block 0 is the pilot block
  (§10), block 1 the protocol block, block 7 the pilot's development games
  and block 8 the Stage 2 calibration games.
- **Games per condition and block:** block 0: 32 self-play + 32 against the
  snapshot; block 1: **64 self-play + 64 against the snapshot**. Training uses
  blocks 0 and 1 together: **960 games** (about 40,000 labelled decisions).
  - Self-play: both seats are the teacher, first player `k mod 2`.
  - Against the snapshot: the teacher sits in seat `k mod 2`, the first
    player is `(k // 2) mod 2`; the snapshot (seeded `game_seed·31 + 1`)
    plays its greedy linear policy.
  - Decks from `extended.game_decks(condition, game_seed, k)`.
- **Recorded per teacher decision with ≥ 2 legal actions:** the legal action
  keys (as ISMCTS keys them), the root visit count and summed root reward per
  key, and the chosen index. Per game: the env action log, the outcome, the
  search statistics, and a `GameRecorder` file. The encode stage re-plays
  every game from its action log, checks every recorded decision's keys, and
  replays every `GameRecorder` file to its recorded digest.
- **Versioning.** The dataset (`dataset/distill.npz`) and its manifest record
  the SHA-256 of the file and of each block's game file, the encoder spec
  hash, the teacher settings and counts. Checkpoints record the dataset
  SHA-256.

## 4. Opponents, baseline and controls

- **Committed snapshot** (the held-out yardstick): committed
  `weights/phase1_cards_random_opus1_select.json`, `weights_avg`, 240
  features, SHA-256 `055215857232dfa4eca03804d7c01251f47d00ab4a67c4a6f0dd3678841e3708`,
  as `phase2g.FrozenSnapshotPolicy`, fresh per game and seeded
  `game_seed·31 + opp`, here with heuristic sub-decisions.
- **`RandomPolicy`**, seeded `game_seed·31 + opp`, heuristic sub-decisions.
- **Baseline.** `td_lambda_random_cards`: `phase_td.main` with
  `--algorithms td_lambda --train-opponents random --arms cards
  --sub-decisions heuristic --seeds 25 26 27`, every other argument at the
  verified BD defaults (alpha 0.01, avg_beta 0.0001, gamma 0.995, epsilon 0.1,
  weight averaging, `checkpoint_select` on, λ 0.8, 500 training games, block
  50, 50 check games per order, 500 held-out games against each opponent),
  starting from the committed BD init. `--sub-decisions` is a new opt-in
  argument of `phase_td` (default: unchanged behaviour and output) that passes
  the mode to every training, checkpoint and held-out game of the job,
  through new opt-in arguments of `phase2g.greedy_eval_g` and `run_schedule_g`.
- **Frozen controls** on the same held-out games (seed 25 only): the
  committed snapshot itself (`snapshot_mirror`) and `RandomPolicy`.

## 5. Run specification

- **Runner and environment:** `python -m
  crystalvision.simulation.learning.phase_distill --out
  /tmp/opencode/distill-runs/protocol --workers 12` from a clean detached
  checkout of the pre-registration commit, `PYTHONPATH=.`,
  `SDL_VIDEODRIVER=dummy`, `PYTHONHASHSEED=0`. Stages in order: `data`
  (block 1; block 0 is on file), `encode`, `train`, `baselines`, `eval`,
  `search`, `replay` (then again in a separate invocation under
  `PYTHONHASHSEED=2`), `analyze`. A restart only continues the same
  specification; recorded tasks are skipped, never rewritten, and every task
  is a pure function of its inputs.
- **Held-out games** (`FINAL_SPACE` = 9,000,000; identical to
  `phase2g.greedy_eval_g`, so they pair with the baseline's own held-out
  evaluation): for each condition, opponent seeds 0–4 × seat orders
  {first, second} × 50 games, `game_seed = 9,000,000 + opp·1,000,003 + g`,
  decks `extended.game_decks(condition, game_seed, g)`, the evaluated seat 0
  for `first` and 1 for `second`, seat 0 moving first. Each network plays all
  500 against the snapshot and all 500 against `RandomPolicy` per condition:
  15,000 network games.
- **Search subset:** the first 10 games of each (opponent seed, seat order)
  block of the vs-snapshot schedule: 100 per condition, 500 in all. Search
  seed `25·1,000,000,007 + game_seed·31 + opp`.
- Seeds 25–27 are fresh: 1–24 were used by earlier runs (#94 used 22–24).

## 6. Descriptive analyses

- **Gap to the teacher:** on the 500 search-subset games, each network minus
  `ismcts` (the teacher's settings and moves, heuristic sub-decisions, §7), game-level paired
  difference with a normal 95% CI over the 500 per-game differences, and per
  condition.
- **Cost per game:** mean wall time per held-out game of the network, the
  snapshot mirror (linear-Q against linear-Q) and `RandomPolicy`, and of
  ISMCTS and the guided searches on the subset (12 workers on 14 threads).
- Per condition, per seat order, per opponent seed and per match tables; the
  training history and validation metrics (policy KL to the visit
  distribution, agreement with the teacher's move, value accuracy).

## 7. Stage 2: guided search at equal wall-clock time

- **Guided search** (`learning/guided.py`, `GuidedISMCTSPolicy`): the same
  SO-ISMCTS (clone, determinize, shared action-key tree, availability counts)
  with the seed-25 network: a node's prior is the network's softmax over its
  legal actions (summed per key; re-evaluated when a determinization shows
  keys without a prior), PUCT below the root with c_puct 1.25 and the node's
  network value as first-play urgency, the network value (P(win) of the seat
  deciding at the leaf, flipped for the other seat) backed up instead of a
  rollout, and **Gumbel sequential halving at the root** (m = 16 candidates,
  c_visit 50, c_scale 1.0; exactly the budget's iterations). `verify` on.
- **Arms on the search subset (vs the snapshot):** `ismcts` (the teacher's
  settings, 50 iterations, with the exact early stop of #94: it plays the same
  moves as the full search and skips only iterations that cannot change the
  most-visited action, about 12% of the cost), `guided_iter` (50 iterations:
  equal iterations) and `guided_time` (equal wall-clock time). Using the
  cheaper exact `ismcts` as the time reference makes the equal-time
  comparison stricter; the guided search has no early stop.
- **Equal-time rule (registered procedure, not a number):** before the
  subset games, the `search` stage plays calibration games (block 8, 4 per
  condition against the snapshot) with `ismcts` and with the guided search at
  50 iterations in one pool, and sets `guided_time` iterations to
  `floor(vanilla seconds per search / guided seconds per iteration)`, capped
  at 2,000 (`search/calibration.json`). The subset games of all three arms
  then share one pool.
- **Stage 2 claim:** `guided_time` beats `ismcts` if the game-level paired
  difference over the 500 subset games has CI95 low > 0, it is positive in at
  least 3 of the 5 conditions, its measured mean seconds per search on the
  subset is at most 1.10× that of `ismcts` (else the comparison is not at
  equal time and the claim is `PARTIAL`), and the search safety items hold.
  `guided_iter − ismcts` is reported the same way as a secondary. With 500
  games the CI half-width is about 6 points, so only a large effect can
  pass; a null here does not show that guidance is useless.

## 8. Required evidence

1. **Tests.** The full suite green, including `tests/test_simulation_distill.py`:
   hidden-card permutation invariance of the encoder (45 states), visible
   changes do change it, action pointers, copies of one card encode and
   score identically, legal actions only, CPU determinism, hand-permutation
   equivariance, group log-probabilities, checkpoint round trip and tamper
   checks, the module importing and its torch tests skipping cleanly without
   torch, the data seed space, schedule balance, teacher visit counts,
   record replay and reproducible generation, replay-encode key checks,
   dataset hashing, guided search legality/verification/reproducibility/leak
   freedom and its exact budget, the CLI defaults, the baseline arguments,
   the held-out schedule, the per-game evaluator matching
   `greedy_eval_g`, the gate and replay rules, and a tiny end-to-end run.
2. **Lint.** `ruff check .` clean; new files formatted; `git diff --check`.
3. **Artifacts** (scratch, not committed): game files and records, dataset and
   manifest, checkpoints, baseline jobs, evaluation and search records,
   calibration, replay files, `run_meta.json`, `analysis.json`. The analysis
   and the seed-25 checkpoint are committed with the results.
4. **Reproducibility.** Under `PYTHONHASHSEED` 0 and 2 the replay stage
   re-plays, in fresh processes: the first vs-snapshot game of every network
   job and of both frozen controls per condition (field for field, including
   the network call count); the first subset game of every search arm per
   condition (including searches, iterations, simulated steps and card
   choices); every baseline job's checkpoint selection; the first vs-snapshot
   data game of each block (moves, decisions with their visit counts, winner,
   record digest); and every checkpoint's hash checks.
5. **Safety scan** (§1 gate item 3), counted even if nonzero.

## 9. Failure handling

- **Partial:** if a gate item cannot be evidenced (an interrupted run that
  cannot finish, missing replay evidence), the deliverable is
  `PARTIAL_<reason>` with honest unverified claims.
- **Negative:** a failed gate is a successful verification with a negative
  result; the code, protocol and results are kept.
- **Falsified:** the Stage 1 claim is falsified if the paired CI95 upper bound
  is below 0.
- **No rescue:** after the run, no seed, condition, size, data block,
  architecture, training setting, opponent, iteration budget, constant or
  analysis may change to rescue a claim. A crash or contamination is
  recorded and fails safety; affected games are not re-run to clear it.
- **Reopen:** only a new pre-registration with fresh seeds (28 or later),
  disclosing this run.

## 10. Pilot disclosure (exploratory, not evidence)

Everything below was run before this document was committed. It is
disclosed so that the choices it informed can be judged; none of it is
evidence for a claim, and none of it touched the held-out games of §5.

- **Block 0 (protocol training data).**
  - Generated 2026-12-23, 09:52–11:55 PST, at commit `3f91e4d` ("WIP:
    distillation encoder, network, data generation"), from a detached
    checkout, with `phase_distill --stages data --data-blocks 0
    --selfplay-games 32 --snapshot-games 32 --workers 12` and
    `PYTHONHASHSEED=0`.
  - Since that commit, `distill.py`'s data path and `encoder.py` changed only
    in formatting. The `encode` stage re-plays and re-checks every block-0
    game under the registered commit like any other.
  - Seen before registration: throughput (§0), 0 aborted games, and the
    teacher's 109/160 wins against the snapshot.
  - Block 0 is in the training set by design. It was generated before the
    training settings were fixed, and those settings were tuned on it (next
    item), so they fit it at least as well as they would fit fresh data.
- **Pilot networks.** Exploratory, seed 1, trained on the GPU on block 0
  (or on its first 142 self-play games while it was running). Each was
  played against the snapshot on development games in **block 7**
  (`DISTILL_SPACE + 7,000,000`; seat alternating, opponent seed 0,
  heuristic sub-decisions), and the same games were used for every variant.
  - Preliminary file (142 self-play games, 8,071 decisions), 200 dev games:
    - The first draft's settings won 46/200 = 0.23. Those were visit-share
      targets, outcome values at weight 1.0, and selection on the summed
      validation loss, which kept the epoch-1 weights because the value
      head overfit at once.
    - With selection on the validation policy cross-entropy: visit targets
      0.380, chosen-move targets 0.460, visits sharpened with τ = 0.25:
      0.400.
  - Same file, chosen targets, 400 dev games: value weight 0.25: 0.468;
    1.0: 0.480; d_model 256 with 3 layers: 0.520; dropout 0.1: 0.465.
  - Value targets, preliminary file. Validation BCE against the outcome
    after the refit (a constant scores 0.693):
    - outcome: 0.89 or worse;
    - root value: 0.625–0.64;
    - their mix: 0.67–0.82.
  - Full block 0 (13,427 decisions), the registered training settings, 400
    dev games:
    - d_model 128 with 2 layers (the registered `NetConfig()`): 245/400 =
      0.613, Wilson CI [0.564, 0.659], 0.29 s per game;
    - d_model 256 with 3 layers: 244/400 = 0.610, 0.44 s per game;
    - with half of the training games: 0.512 and 0.530.
    - The refit value head scored a validation BCE of 0.558 against the
      outcome.
  - Guided search with the d_model 128 network at 50 iterations (Gumbel
    root): 84/100 = 0.84 against the snapshot on the first 20 of those dev
    games per condition, at 21 s per game. No vanilla ISMCTS reference was
    played on the dev games.
- **Choices informed by the pilot:**
  - the training settings of §2 (chosen-move policy target, root-value value
    target at weight 0.25, selection on validation policy cross-entropy,
    value refit, batch 128, patience 8);
  - the default `NetConfig()` (the larger network was no better and slower);
  - block 1's size: halving the data cost about 10 points, so block 1 is
    twice block 0;
  - the exact early stop of the `ismcts` arm (§7).
- **Caveat.** About ten variants were compared on the same development
  games, so the best pilot numbers are optimistic (winner's curse). They
  are not estimates of the protocol result.

## 11. Not done here

- **Stage 3** (regenerate data with the guided searcher, retrain, DAgger
  relabelling of states the network reaches) is not run. It needs Stage 2's
  guided searcher to be worth its cost first.
- No ladder (#120) re-rating is claimed here. The network is registered as a
  ladder player kind (`network`) so it can be rated later on the held-out
  block next to `snapshot_heur` and `ismcts50_heur`.
