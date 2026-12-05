# FFTCG Simulation: Assessment and Design Proposal

## Short version

There is **no playable FFTCG simulation** in the repository yet. What exists is
a renamed and mostly commented-out copy of rlcard's UNO example, plus two
example deck lists. The rules engine is a stub: a round ends after a single
action, there are no legal actions, no phases, no card effects and no winner.
This document maps the scaffolding and proposes a design instead of silently
inventing rules.

## What exists

| Path | What it is | State |
| --- | --- | --- |
| `crystalvision/simulate.py` | CLI that loads deck CSVs and is meant to run a PettingZoo-style match | Broken: imports `crystalvision.simulation.env.fftcg_1v1`, which does not exist |
| `crystalvision/simulation/decks.py` | Deck CSV loader (extracted from `simulate.py` in this pass) | Working and tested |
| `crystalvision/simulation/decks/*.csv` | Two 50-card example decks (`2016_FFVII`, `2016_FFX`) | Data only |
| `crystalvision/simulation/envs/fftcg.py` | `FFTCGRLCardEnv`, an rlcard `Env` wrapper with a zero observation tensor | Skeleton: observation encoding is commented out |
| `crystalvision/simulation/game/game.py` | `FFTCGGame`: players, decks, payoffs, step/step_back | Partial: step-back references `self.dealer`, which is never set |
| `crystalvision/simulation/game/round.py` | Turn/round state | Stub: `proceed_round` immediately ends the round; `get_legal_actions` returns `[]` |
| `crystalvision/simulation/game/player.py` | Hand, break zone, damage zone, removed-from-game zone, stack | Data containers only |
| `crystalvision/simulation/game/dealer.py` | Shuffle, draw, take damage | Working for a DataFrame deck |
| `crystalvision/simulation/game/phase.py` | Empty classes for the official phases/steps | Names only, no behavior |
| `crystalvision/simulation/game/card.py` | `UnoCard` | Dead UNO leftover |
| `crystalvision/simulation/game/judger.py` | `UnoJudger` (winner = fewest cards in hand) | Unused and not an FFTCG rule |
| `crystalvision/simulation/game/utils.py` | UNO action space/colour/trait encoding, loaded from the installed `rlcard` UNO package | Wrong game; couples the simulation to rlcard internals |
| `crystalvision/simulation/game/jsondata/action_space.json` | Local copy of the UNO action space | Unused by the code |

### What it models today

- Two players, each with a DataFrame deck and zones (hand, break, damage,
  removed-from-game, stack).
- Opening hand of five cards; optional "showdown" mode that deals six damage
  to each player.
- A round that ends after one action, with no legal actions and no winner.

It does **not** model summoning, casting, CP, dulling/activating, attacking,
blocking, damage resolution, the stack, priority, card abilities, or any
FFTCG-specific win condition.

### Test coverage

Before this pass: none. This pass adds `tests/test_simulation_decks.py`, which
checks that every deck CSV expands to 50 cards, rejects malformed decks, and
smoke-tests the opening deal. There are no rules tests because there are no
rules to test.

### Coupling

- `rlcard` is imported by `envs/fftcg.py` and `game/utils.py`; the local action
  space is rlcard's UNO space.
- `gymnasium` and `pettingzoo` are declared in the simulation dependency group
  but are not used by any current code.
- `pandas` is used as the card/zone store throughout the game classes.
- `termcolor` is only needed by the dead `UnoCard`.
- `simulate.py` assumes a PettingZoo AEC environment (`fftcg_1v1.env`,
  `agent_iter`, `last`), while `envs/fftcg.py` implements an rlcard `Env`.
  These are two different APIs; neither is complete.

## Proposed design

### Recommendation

Build a small, framework-agnostic rules engine first, then wrap it:

```
crystalvision/simulation/
  engine/        # pure Python rules: no RL/UI dependencies
    state.py     # GameState: players, zones, turn, phase, priority, stack
    cards.py     # Card definitions loaded from data/cards.json
    effects.py   # Effect objects and a stack resolver
    actions.py   # Action types + legal-action generation
    rules.py     # Turn structure, combat, damage, win condition
  envs/
    pettingzoo.py  # thin AEC wrapper (if we want multi-agent RL)
    rlcard.py      # optional rlcard-compatible wrapper
  agents/
    random.py, human.py
```

Keeping the engine free of RL/UI dependencies makes it testable with plain
pytest and reusable by a future Discord bot or web UI.

### Core model

1. **State**: immutable-ish `GameState` with per-player zones (deck, hand,
   break, damage, removed), CP pool, turn/phase/step, active player, priority
   player, and a stack of effects.
2. **Cards**: load from the existing card database (`data/cards.json` via
   `crystalvision.data.card_database.make_database`) rather than duplicating
   card data. Card text parsing can reuse `crystalvision.finetune.fftcg_markdown`.
3. **Actions**: explicit action objects (`PlayCard`, `Activate`, `Attack`,
   `Block`, `Pass`, `Discard`, ...) with a `legal_actions(state)` generator.
   This replaces the UNO action-space JSON.
4. **Effects**: a small interpreter for the subset of card abilities we
   support, resolved through a stack with priority. Start with keywords
   (Brave, Haste, First Strike, Freeze) before full text parsing.
5. **Rules**: implement the official turn structure already named in
   `phase.py` (Active, Draw, 1st Main, Attack, End), combat steps, damage
   resolution and the win condition.

### Win condition

The current stub's showdown mode deals six damage, which suggests seven is
the intended threshold, but this should be confirmed against the official
rules before implementation.

### Test plan

- Unit tests per rule: CP generation, summoning sickness, dull/activate,
  attack/block, damage, first strike, win condition.
- Property tests: random games terminate, actions always produce a legal
  state, no negative CP/damage.
- Golden games: replay fixed deck/seed sequences and assert final state.
- Env tests: observation shapes, legal action masks, reward/payoff on
  terminal states.

### Milestones

1. Engine core + win condition + random-agent self-play (no card abilities).
2. Keyword abilities and a stack.
3. Card text/effect subset driven by the card database.
4. PettingZoo/rlcard adapter and a baseline agent.
5. Discord/UI integration (out of scope for the first pass).

## Decisions needed from the owner

- Which API matters: PettingZoo, rlcard, or a plain engine with adapters?
- How faithful should card effects be (keywords only vs. full card text)?
- Is the target 1v1 constructed play, draft, or both?
- Should the engine reuse `data/cards.json` as the card source?
- Confirm the win condition and any house rules.
