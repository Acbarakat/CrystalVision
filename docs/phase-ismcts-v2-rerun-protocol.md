# ISMCTS v2 rerun on the faster engine: pre-registered protocol (#121)

**Status: pre-registered before any game of this rerun.** When this document was
committed, no calibration game, protocol game, replay or ladder game of the
rerun had been played. The equal-time iteration counts are the only values
still open; §5 fixes the rule that sets them, and they are committed before any
held-out game.

**Run and reported** in
[phase-ismcts-v2-rerun-results.md](phase-ismcts-v2-rerun-results.md).

**Amended before any rerun game (§10):** a defect on `main` was found by the
check of §6 item 1. The run is pinned to the fixed code.

The owner asked for the deferred ladder rows of #121 and chose, on 2027-01-01,
to also repeat the #121 comparisons under a new pre-registration: fresh seeds,
the originally registered n=500 and recalibrated equal-time counts, so that each
claim can end as a clean `PASS` or `FAIL`.

## 1. What is already known (disclosure)

[phase-ismcts-v2-protocol.md](phase-ismcts-v2-protocol.md) §7 allows a reopen
only under a new owner-approved pre-registration with fresh seeds that
discloses the first run. This is that disclosure.

- [The #121 run](phase-ismcts-v2-results.md) was registered at n=500 and cut to
  n=300 during the run, after two interim looks. Every claim is therefore
  `PARTIAL`, although every gate item held.
- Its results were known when this document was written: A1 − A0 +18.2 points,
  A2 − A1 +12.2, A3 − A1 +15.2, A2_time − A1 +14.6, A3_time − A1 +20.8, each
  ahead in 15/15 pairs.
- This rerun is a confirmatory replication of those five comparisons. The
  hypotheses, arms, settings and gate are the ones registered for #121. No
  setting was chosen or changed in the light of the results.
- Its results document (§10) suggested other designs (smaller n, A3 as the
  baseline, new arms, a refit of the leaf evaluator). None is adopted here.
- The ladder rows were started once and stopped at 163 of 1,560 games. The
  cache copy was deleted and no rating was computed.

## 2. What is the same

Everything in [phase-ismcts-v2-protocol.md](phase-ismcts-v2-protocol.md) applies
unless this document says otherwise:

- the arms A0–A3, A2_time, A3_time, A4 and the snapshot-mirror control (§1);
- SO-ISMCTS at c = 0.7, `reveal=forget`, open decklist, `verify` on and the
  exact early stop; 50 iterations (10 / 25 / 100 for A4); ε = 0.1; T = 20;
- the committed snapshot as the opponent, with deterministic targets and random
  payments (§4), SHA-256 `05521585…41e3708`;
- the committed leaf evaluator, SHA-256 `43ba2e73…`, **not refitted** (§2). It
  was fitted on games of the engine before #128 moved play to the block, which
  is meant to change no outcome (§6, item 1);
- the three primary claims A1 − A0, A2 − A1 and A3 − A1, the equal-time
  comparisons A2_time − A1 and A3_time − A1 with the 1.10 ratio rule, the
  mirror-only repeats, and the A4 curve as calibration only (§3, §5);
- the gate: paired CI95 above 0, at least 3/5 conditions ahead in at least 2/3
  seeds, safety at 0, replay under `PYTHONHASHSEED` 0 and 2, green tests and
  lint;
- n = 500 games per job (50 per opponent seed and seat order), 15 jobs, 7,500
  games per full arm and for the control, 1,500 per A4 arm; 57,000 games;
- the verdicts and the no-rescue rule (§7), and what is recorded (§8). Each
  game record now also has a `finished_at` timestamp.

**Power** is that of #121: a minimum detectable effect of about 2.6 points
(τ = 2) or 3.7 (τ = 4) at 80% power.

## 3. What differs

| Item | #121 | This rerun |
| --- | --- | --- |
| Job seeds | 34, 35, 36 | **37, 38, 39** |
| Held-out game seeds | 634,000,000–636,040,049 | **637,000,000–639,040,049** |
| Search seed | `seed·1,000,000,007 + game_seed·31 + opp` | the same formula on the new seeds |
| Pilot (calibration) seeds | 530,000,000+ and 530,100,000+ | **530,200,000+ and 530,300,000+** |
| Calibration games per round | 40 | **200** |
| Equal-time counts | 73 / 159 | recalibrated (§5) |
| Code | `355012f`, Python engine | `main` with the fix of §10 plus this rerun's commits, **compiled engine** |

- **Registration.** `learning/phase_ismcts_v2_rerun.py` holds the new seeds,
  pilot offset and equal-time counts, and runs the runner of #121
  (`phase_ismcts_v2.py`) with them. The runner refuses to play games while a
  count is unset. The #121 registration is unchanged.
- **Engine.** The tuned compiled build
  (`python -m crystalvision.simulation.engine.build --tune`) of the run commit,
  with `CRYSTALVISION_ENGINE=compiled`, so that a missing or stale build stops
  the run instead of falling back to Python. Exact play; batching is not used.
  No engine code is changed by this rerun.
- **Pinned code.** Every game is played from a clean detached checkout of one
  commit. Later changes on `main` do not enter the run. They are listed in the
  results, with whether they would matter.

## 4. Order of work

1. This document and the code are committed and pushed.
2. The engine is built in the run checkout.
3. The checks of §6 that concern old records (items 1 and 2).
4. Calibration (§5). The counts are committed and pushed.
5. The time estimate goes to the coordinator.
6. Protocol games, then the replays, then the analysis.
7. The ladder rows (§7) and their replays (§6, item 4).

## 5. Equal-time calibration

The rule of #121, on the code that plays the protocol:

- **Round 1:** 200 pilot games per arm from seed `530,200,000 + k`, with A1, A2
  and A3 at 50 iterations interleaved in one pool of 12 workers under
  `PYTHONHASHSEED=0`. Proposed counts: `round(50 · s(A1) / s(arm))`, where `s`
  is seconds per search.
- **Round 2:** 200 new games from `530,300,000 + k`, with A1, A2_time and
  A3_time at the proposed counts.
- **Registered counts:** `round(proposed · s(A1) / s(arm))` of round 2, with no
  judgement applied.
- Only costs are read from the pilot games. Their win rates choose nothing.
- The counts are written to `TIME_ITERATIONS` and to §9, and committed before
  any held-out game.

The realised ratio is measured on the protocol games; above 1.10 an equal-time
comparison can be at most `PARTIAL`.

## 6. Replays and checks

1. **Old records (descriptive).** The registered replay picks of the #121 run,
   the first game of every (arm, job), are replayed on the new engine, from a
   copy of its output directory, with the #121 registration. It checks that the
   engine still plays the same games, which the evaluator of §2 assumes. A
   difference is reported; it changes no claim of this rerun, whose games are
   all new.
2. **Cached ladder games (a condition of §7).** The first cached game of every
   cell of the #122 held-out table is replayed with `ladder-check`.
3. **Protocol replays (gate item 4).** The first game of every (arm, job), 150
   games, replayed field for field under `PYTHONHASHSEED=0` and again under
   `PYTHONHASHSEED=2`. The same picks are also replayed once on the Python
   engine, in a copy of the output directory (descriptive: compiled against
   Python; a difference is reported as a deviation and the claims become
   `PARTIAL`).
4. **Ladder replays.** The first game of every cell with an ISMCTS v2 player,
   under `PYTHONHASHSEED` 0 and 2.

## 7. Ladder rows (#120 held-out block)

These are the rows deferred by #121. They are **descriptive**: Elo ratings and
the pairwise matrix, with no claim, gate or verdict. Nothing is selected or
tuned on them.

- **Players:** the 12 of the #122 held-out table and `ismcts50_v2_a1`, `_a2`
  and `_a3`; block `heldout`; the ladder's default budgets (40 games per new
  pairing). That is 39 new pairings, 1,560 games.
- **Cache:** a copy of the #122 held-out cache (14,300 games, commit
  `4ffe43e`). The original is not modified.
- **Mixing rule:** if every game of §6 item 2 matches, only the new pairings
  are played. If any differs, old and new games are not mixed: the whole table,
  15,860 games, is played afresh on the run commit, and the difference is
  reported.
- The table is stored with this rerun's results. The recorded #122 table
  (`benchmark-ladder-results/heldout-table.json`) is not overwritten.

## 8. Run procedure

- **No interim looks.** The run prints only the number of games played. No
  per-arm result is computed before every game is recorded. A look the owner
  asks for is disclosed; any change after it makes the affected claims
  `PARTIAL`.
- **Pauses.** The machine is the owner's. A run is paused by stopping it and
  resumed with the same command (finished games are kept, every game is a pure
  function of its task). It is never suspended, which would count the pause as
  search time. A run limited to fewer workers or lower priority is allowed;
  the arms are interleaved, so it hits them alike. Both are disclosed.
- **Hygiene.** Outputs, logs and scripts stay out of `/tmp`. The run checkout
  is made read-only while games are played. `pip freeze` is recorded before and
  after.

```bash
export PYTHONHASHSEED=0 PYTHONPATH=. SDL_VIDEODRIVER=dummy CRYSTALVISION_ENGINE=compiled
M=crystalvision.simulation.learning.phase_ismcts_v2_rerun

python -m $M --out <runs>/calibration --stages calibrate --calibration-games 200
python -m $M --out <runs>/protocol --stages games
python -m $M --out <runs>/protocol --stages replay            # hash seed 0
PYTHONHASHSEED=2 python -m $M --out <runs>/protocol --stages replay
python -m $M --out <runs>/protocol --stages analyze

python -m $M ladder-check --cache <runs>/ladder/cache --out <runs>/ladder-old.json
python -m crystalvision.simulation.learning.ladder --out <runs>/ladder \
  --block heldout --workers 12 --players random bd_init snapshot_det \
  snapshot_heur ismcts10 ismcts25 ismcts50 ismcts50_heur network_heur \
  network3_heur network3_it2_heur guided50_heur \
  ismcts50_v2_a1 ismcts50_v2_a2 ismcts50_v2_a3
python -m $M ladder-check --cache <runs>/ladder/cache --new-only \
  --out <runs>/ladder-new-0.json                              # then hash seed 2
```

## 9. Calibration outcome

Filled in after §5 and before any held-out game.

| Seconds per search | Round 1 | Round 2 |
| --- | --- | --- |
| A1, 50 iterations | 0.07392 | 0.06896 |
| A2 | 0.10981 (50 it) | 0.07443 (34 it) |
| A3 | 0.05839 (50 it) | 0.07203 (63 it) |

Round 1 proposed 34 and 63. Round 2 cost 1.079 and 1.044 times A1, so the
**registered counts are 32 iterations for A2_time and 60 for A3_time**
(#121: 73 and 159, on the Python engine).

- **Commits.** `main` at `ac76fb9` (which contains #157, `e8bffab`). The checks
  of §6 and the calibration ran at `c313614`; the protocol games run at the
  commit that adds this section, which differs from `c313614` in these two
  counts, their test and this document. Tuned compiled build
  `969ff4839d0e9d65aaa4`.
- **§6 item 1:** 150/150 recorded picks of the #121 run match. **Item 2:**
  350/350 cached ladder games match, so §7 adds the new pairings only.
- Tests at `c313614`: 3874 passed, 76 skipped; `ruff check` clean.
- **Change of order.** The ladder rows (§7) and their replays (§6, item 4) were
  played after the checks and **before** calibration, not after the protocol
  games, as the coordinator allowed. Nothing in this rerun is chosen from them.

## 10. Amendment 1: pin the code that keeps the search's choosers (2027-01-01)

Made **before any calibration, protocol or ladder-row game** of this rerun. The
only games played before it were replays of old records (§6, items 1 and 2).
This document was first committed as `15ffad1`, which is `a0efab8` after the
branch was rebased onto `main` at `15deea6` (#155).

### 10.1 What was found

§6 item 1, run on `main` at `91a30e4`, matched only **78 of 150** recorded
picks of the #121 run: 75/75 of the arms and control without simulation
sub-decisions, and **3/75** of the heuristic arms. The 350 cached ladder games
all matched (item 2).

Since #153 a search reuses its simulation copies, and a reused copy took the
**live** game's target and discard choosers instead of the search's
`sim_sub_decisions`. The arms A1–A3 as registered could not have been played on
that code: their simulated opponent took deterministic targets after the first
simulation of a search.

### 10.2 What changes

- **Code.** The run commit is `main` with the fix of
  [PR #157](https://github.com/Acbarakat/CrystalVision/pull/157) (commit
  `d34951b`, on `15deea6`) merged, plus this rerun's commits. The merge commit
  is recorded in §9 with the calibration outcome. No rerun game is played
  before the fix is merged.
- **§6 item 1 becomes a condition.** On the run commit, all 150 picks must
  match before calibration. Item 2, all cached ladder games, is repeated there.
- On `d34951b` both already hold: 150/150 under `PYTHONHASHSEED` 0 and 2, and
  350/350.

### 10.3 What does not change

Arms, settings, seeds, sizes, claims, gate, analysis, the calibration rule and
the ladder rows.

### 10.4 A known difference that stays

Of 1,500 further replayed games (10 per arm and job) on `d34951b`, one differs
from its record (A1, `same_FFXIII`, seed 36, opponent seed 0, first, game 2).
It bisects to #131: a tie between two equal targets is broken by a different
random draw. Both choices are legal, and this rerun's games are all new, so no
claim depends on it.

## 11. Amendment 2: re-pin after the merge (2027-01-01)

Made **before any calibration, protocol or ladder-row game**.

PR #157 merged as `e8bffab`, and #156 (less memory for experiment processes,
#128) merged after it. The run commit is **`main` at `ac76fb9` plus this rerun's
commits**. The rebase renamed the two earlier commits of this document,
`a0efab8` and `a375496`, to `5b336d4` and `fe6e299`.

#156 moves numpy products to the compiled engine, changes what pools share and
touches the runner of #121, and states that every game, search and record stays
the same. That is not assumed here: §6 items 1 and 2 must match completely on
the run commit before calibration. Nothing else changes.
