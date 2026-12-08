# FFTCG Simulation: Assessment and Design Proposal

## Short version

A **basic playable 1v1 engine** now lives in `crystalvision/simulation/engine/`.
It implements the core loop from Comprehensive Rules v3.3: setup and mulligan,
turn phases, CP payment, playing characters, combat with blockers, damage,
field limits and the loss conditions. A starter slice of Lua card abilities
and damage-revealed EX Bursts is implemented; Limit Break and the
priority/stack loop remain out of scope.

The older `simulation/game/` and `simulation/env/` code is the mostly
commented-out rlcard UNO example. Treat it as legacy scaffolding; the new
engine and the engine-based AEC wrapper in `simulation/envs/pettingzoo.py` are
independent of it.

## What exists

| Path | What it is | State |
| --- | --- | --- |
| `crystalvision/simulation/engine/cards.py` | Card definitions loaded from `data/cards.json` or the committed `fftcg_data.csv` | Working and tested |
| `crystalvision/simulation/engine/state.py` | Game state: players, zones, permanents, phases/steps | Working |
| `crystalvision/simulation/engine/actions.py` | Action and payment dataclasses | Working |
| `crystalvision/simulation/engine/rules.py` | Core 1v1 rules engine | Basic game playable; abilities/stack pending |
| `crystalvision/simulation/engine/abilities.py` | Ability events, definitions, resolver and card registry | First slice working |
| `crystalvision/simulation/engine/scripting.py` | Lua card-script registry (hot reload, keyword queries) | Working |
| `crystalvision/simulation/cards/*.lua` | Card definitions as Lua scripts (keywords first) | Brave/Haste/First Strike examples |
| `crystalvision/simulation/engine/agents.py` | Random and human agents | Working |
| `crystalvision/simulation/engine/ui.py` | Interactive pygame play loop (keyboard/mouse action panel) | Working |
| `crystalvision/simulation/engine/render.py` | Optional pygame board renderer (`human` and `rgb_array` modes) | Working (text tiles, no card images yet) |
| `crystalvision/simulation/envs/pettingzoo.py` | PettingZoo AEC wrapper around the engine | Working: reset/step/observe/render/close |
| `crystalvision/simulation/engine/__init__.py` | Public exports | Working |
| `crystalvision/simulate.py` | CLI for a basic 1v1 game using the new engine | Working: `python -m crystalvision.simulate 2016_FFVII 2016_FFX` (add `--human` to play or `--pygame` for the board view) |
| `crystalvision/simulation/decks.py` | Deck CSV loader | Working and tested |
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

### What the engine models today

- Two players, 50-card decks, opening hand of five, optional full-hand
  mulligan before the first turn. The first-turn player decides first; each
  player can replace the full hand once. Since the UI has no ordering control,
  mulliganed cards go to the deck bottom in their opening-hand order.
- Turn phases: Active, Draw (2 cards; 1 on the first turn), Main 1, Attack,
  Main 2, End phase (discard to five, clear field damage).
- CP payment is declared by the player: choose/dull Backup sources (1 CP each)
  and/or discard hand cards (2 CP of one declared element each), then choose
  exactly `max(cost, element count)` CP to spend for positive-cost cards;
  zero-cost cards need no CP. Generated but unspent CP expires; a multi-element
  source produces CP of only one declared element;
  Light/Dark cards cannot be discarded for CP (CR 11.2). The pygame UI has a
  two-stage source and CP picker; headless agents return an explicit `Payment`.
- Playing Forward/Backup/Monster/Summon cards, Backups entering dull,
  field limits (five Backups, one per name, one Light/Dark). Normal printed
  Backup play when five are already controlled isn't legal until space is
  made; it can't itself break a controlled Backup. At actual Backup overflow
  (effects, simultaneous placement, or control changes that place six or
  more), the controller chooses which extras enter Break Zone (CR
  7.7.4/12.4.8 + official FAQ); `Game.backup_overflow_selector` supplies that
  choice, with a deterministic first-legal fallback. With four Backups,
  placing two can trigger reduction of extras to five. In Pygame human play
  (`choice_agent=None`), a choice panel lets the controller pick which
  breakable Backup is extra; reduction repeats for multiple extras. Automated
  or caller-provided controllers keep their existing selection hook.
  Reduction stops safely if no Backup can currently break, but does not
  silently claim invalid overflow is resolved.
- Combat: attack declaration, blockers, simultaneous damage, First Strike,
  Brave, Haste, break at damage >= power.
- Party Attack requires two or more Forwards sharing at least one Element;
  printed any-Element exceptions may apply. Printed matching-Job /
  matching-Category exceptions require every member to match. Conditional +
  temporary wording isn't inferred as unconditional; `party_any_element=true`
  is supported for explicitly scripted any-Element permission. Party First
  Strike applies only when every attacking member has First Strike.
- Loss conditions: 7 damage, drawing from an empty deck, taking damage with
  an empty deck; simultaneous defeat is a draw.
- First ability slice: enter-the-field and attack triggers collected
  turn-player-first (APNAP) and resolved LIFO, activated abilities with CP +
  dull costs, temporary keywords until end of turn, and a code-indexed
  ability registry (`engine/abilities.py`). A true priority/pass window and
  the declarative effect AST are still pending.
- Activated + Special abilities pay costs for `action.source.player`; Special
  requires discarding a same-name card in addition to other costs (CR 11.7).
  Dull-icon conditions follow CR 11.6.2.2 / 11.7.2.2; `1-120C`, for example,
  requires Earth + dull + putting Monk in Break Zone + choosing a Forward.
- Legal target choices exclude source (CR 11.6.5 / 11.7.5 / 11.8.9 / 11.9 and
  printed restrictions are still filtered by card scripts). In human Pygame
  play (`choice_agent=None`), target + Backup-overflow + payment + EX Burst
  pickers let the controller choose; automated/caller controllers keep
  existing hooks.
  Special `special_discard_name` / `special_discard_code`, dull, discard,
  sacrifice, CP payment, and controller routing are preserved.
- Turn logs attribute effects with source card + printed ability, action +
  target, chosen targets, paid costs, power changes, damage, keywords,
  dull/activate/freeze, and break events where implemented.
- Blocked attacks log `BLOCKER blocks ATTACKER`; party attacks list all
  attacking + contributing Forwards. Every Forward-damage event names target
  + source + `N applied` + `M requested`. Combat form is `TARGET takes N
  damage from SOURCE [M requested; N applied]`; combat sources are
  attacking/blocking Forwards. Printed-effect form is `SOURCE - PRINTED
  ABILITY: deals damage to TARGET [M requested; N applied]`. Prevented
  damage has `0 applied` + original `M requested`; breaks are logged
  separately.
- Rule processes after every action: break permanents at damage >= power or
  power <= 0, then check loss conditions.
- Interactive pygame play (`--pygame --human`): the board plus an action panel
  driven by arrow keys/Enter or mouse clicks, with a random opponent.
  `render_fftcg_markup` renders printed FFTCG `《...》`, `[[i]]`, `[[s]]`,
  `[[ex]]`, `[[b]]`, `[[br]]`, `[[/]]` markup with inline icons + wrapping;
  interactive action descriptions use it rather than raw markup +
  110-character truncation. Inline printed
  `《火》`, `《氷》`, `《風》`, `《土》`, `《雷》`, `《水》`, `《光》`, `《闇》`
  + `《ダル》` + `《S》` + `《C》`, numbered/X CP markers, generic-card,
  and Limit Break markers render icons when available + safe generated/text
  fallbacks. Full printed card text is preserved for rendering; unknown
  printed tokens render safe text.
- Optional pygame board view (`--pygame`) showing both players' zones,
  permanents, power/damage and dull state. Revealed hand + field cards render
  actual artwork when local images are available, placeholder artwork
  otherwise. `render_card_cost_icons` overlays printed numeric cost + printed
  element icons. Source FFTCG markup PNGs live in
  `crystalvision/simulation/assets/markup/` (`Fire`, `Ice`, `Wind`, `Earth`,
  `Lightning`, `Water`, `Light`, `Dark`; also `Dull`, `Special`, `Crystal`);
  source + reuse notice:
  `crystalvision/simulation/assets/markup/SOURCE.md`. Missing icons fall back
  to element letters.
  The renderer supports PettingZoo's `render_mode` convention (`human` or
  `rgb_array`), and `simulation/envs/pettingzoo.py` exposes the engine as an
  AEC environment with an observation summary and action mask.

Not yet modelled: the priority/stack loop for played Summons and abilities,
Limit Break, Warp/Priming, and many card-specific effects.
Several starter-deck effects and damage-revealed EX Bursts are implemented as
Lua scripts. EX Bursts resolve after the complete damage batch, in reveal order,
without a response window. **Using EX Burst is optional** (CR ver.3.3 §§6.5.2.1,
11.10.1–.3): each revealed EX Burst can be triggered or declined. The controller
can choose **Trigger EX Burst** / **Choose not to trigger** in human Pygame
(`choice_agent=None`), keyboard or mouse; printed card + EX Burst markup is
shown. `Game.ex_burst_selector(game, player, card) -> bool` preserves custom
choice; automated `choice_agent` + non-human seats retain it; default `True`
triggers. `GameRules.ex_burst_on_lethal_damage` defaults to the official
behavior; the custom `--showdown` mode disables the EX Burst on its final,
lethal damage point.

The Opus I card slice adds filtered targeting, additional activated abilities,
block and opponent-damage trigger events, common damage-prevention hooks, party
attacks, continuous power/static grants, and the Cosmos/Chaos, Ultimecia and
card-cost-reduction rules. General replacement effects beyond the party-damage
and optional removal hooks, and a complete player-choice interface remain
outside the engine's current scope; scripts with clauses requiring those systems
are explicitly incomplete.

### Test coverage

`tests/test_simulation_decks.py` checks deck CSV loading. `tests/test_simulation_engine.py`
covers card database loading, setup/mulligan, the draw rule, CP payment and
element requirements, discard-for-CP, Backups entering dull, unblocked damage,
blocker break, First Strike, Brave, the seven-damage win, end-phase cleanup,
field limits, deck-out and a seeded random self-play game.

### Card model

`crystalvision/simulation/engine/cards.py` defines an immutable `Card`:

- Core: `code`, `name`, `elements`, `cost`, `power`, `card_type`, `text`.
- Anatomy (optional): `job`, `categories`, `rarity`, `set_name`, `ex_burst`,
  `multicard`, `limit_break`.
- Helpers: `element`, `is_multielement`, `has_keyword(...)`, and
  `is_forward`/`is_backup`/`is_summon`.

Cards load from `data/cards.json` when present, otherwise the committed
`fftcg_data.csv`; `CardDatabase` resolves them by code.

### Coupling

- **Card definitions live in Lua** (`simulation/cards/*.lua`) and
  **card-independent effect primitives in the engine**; no card code is
  hardcoded in `engine/`. Lua receives a read-only `ctx` (source, event,
  controller, targets) and calls engine ops.
- `rlcard` is imported by `envs/fftcg.py` and `game/utils.py`; the local action
  space is rlcard's UNO space.
- `gymnasium` and `pettingzoo` are used by the two PettingZoo wrappers
  (`simulation/env/` and `simulation/envs/pettingzoo.py`).
- `pandas` is used as the card/zone store throughout the legacy game classes.
- `termcolor` is only needed by the dead `UnoCard`.
- The engine stays independent of the legacy env: `simulation/engine/` does
  not import `simulation/env/` or `simulation/game/`.

## Which wrapper to use

New consumers should use the engine-based PettingZoo AEC wrapper:

```python
from crystalvision.simulation.envs.pettingzoo import env
```

It wraps the rules engine in `simulation/engine/`, exposes a numeric
observation summary with an action mask, and supports `human` and
`rgb_array` rendering.

The wrapper in `simulation/env/` (`fftcg_1v1.py`) is **legacy compatibility**
code around the rlcard UNO-derived stub game. It is kept only for existing
callers and offers no legal actions, so it cannot progress a game. Migration:
switch callers to `simulation/envs/pettingzoo.py`; once nothing imports the
legacy wrapper, it can be deprecated and removed along with the UNO leftovers
in `simulation/game/`. `tests/test_simulation_parity.py` documents the current
behavioural difference between the two.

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

1. Engine core + win condition + random-agent self-play. Done.
2. First ability slice + Lua card layer. Done.
3. True priority/pass window, target-choice prompts, and a declarative effect
   layer shared with the Lua scripts.
4. More keyword cards (blocked triggers, static grants, activated Lua
   abilities) driven by the card database.
5. A baseline agent for the PettingZoo wrapper; add another framework adapter
   only when a concrete consumer needs it.
6. Discord/UI integration (out of scope for the first pass).

## Decisions needed from the owner

- Which API matters: PettingZoo, rlcard, or a plain engine with adapters?
- How faithful should card effects be (keywords only vs. full card text)?
- Is the target 1v1 constructed play, draft, or both?
- Should the engine reuse `data/cards.json` as the card source?
- Confirm the win condition and any house rules.
