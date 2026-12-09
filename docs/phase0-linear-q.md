# Phase 0: engine harness and linear-Q baseline

Phase 0 checks that a simple learner can beat `RandomAgent` on the engine
before any bigger learning layer is built. **Pass gate: met.**

Reproduce (about 9 minutes on one core):

```sh
PYTHONPATH=. SDL_VIDEODRIVER=dummy python -m crystalvision.simulation.learning.phase0 --out runs/phase0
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
    recommended default) returns exactly what the engine defaults would.
    `"random"` draws every choice from a seeded RNG.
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
  Opus I deck tools, and the `phase0` runner.

## Results (run of 2026-12-08, seed 1)

| Metric | Value |
| --- | --- |
| Throughput, Random vs Random, headless | **163 games/min** (200 games in 74 s, about 107 decisions/game) |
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

### Learned weights

The weights are in `crystalvision/simulation/learning/weights/phase0_linear_q.json`.

The state weights estimate how good the position is. `my_damage` −0.52,
`opp_damage` +0.22, `forward_diff` +0.25 and `is_my_turn` +0.14 have the
expected signs. Within one decision, only the action terms change the choice:

* `block` +0.25 is the strongest action preference.
* Playing cards (`play_forward` +0.13, `play_summon` +0.11, `play_backup` +0.11)
  and `attack` +0.09 are all preferred over `pass` −0.03.
* `party_attack` −0.05 and `discard` −0.02 are slightly disfavoured.

`went_first` is −0.09, which says the first player is at a small disadvantage
(it draws one card on turn 1).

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

* RandomAgent is a weak baseline. The gate shows the pipeline learns, not that the
  policy is strong. Mirror self-play or a heuristic opponent is the natural next
  benchmark.
* Payment, targets, EX Burst, optional effects and effect discards are all
  delegated, either to the seeded RandomAgent payment choice or to deterministic
  selectors. The learner only picks base actions.
* The features are action-type heavy (21 dims), and the card identity is not
  encoded.
