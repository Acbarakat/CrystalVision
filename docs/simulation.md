# FFTCG Simulation: Assessment and Design Proposal

## Short version

A **basic playable 1v1 engine** now lives in `crystalvision/simulation/engine/`.
It implements the core loop from Comprehensive Rules v3.3: setup and mulligan,
turn phases, CP payment, playing characters, combat with blockers, damage,
field limits and the loss conditions. A starter slice of Lua card abilities
and damage-revealed EX Bursts is implemented, with a CR 11.1 priority/stack
loop; Limit Break remains out of scope.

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
| `crystalvision/simulation/engine/rules.py` | Core 1v1 rules engine | Basic game playable; priority + stack loop |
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
  ability registry (`engine/abilities.py`). The priority/pass loop is
  described below; the declarative effect AST is still pending.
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
  permanents, power/damage and dull state (no-reveal by default; see
  "Visibility" below for `--reveal-all`). Revealed hand + field cards render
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

Priority and the stack (CR v3.3 9.3, 10.1, 11.1; verified against the
official v3.0 PDF, with Game Research confirming the v3.3 wording is
unchanged for these rules): `GameState.stack` holds Summons, action/Special
abilities and triggered auto-abilities, bottom first. `Game.decision_player`
names the seat holding priority (`GameState.response_player`).

- Casting a Summon or activating an ability pays and locks its cost, puts it on
  the stack and gives its controller priority again (11.3.8, 11.6.11,
  11.7.11). Triggers are placed turn player first, so the stack resolves the
  non-turn player's first (11.8.7). Two consecutive passes resolve the top
  object, then the turn player gains priority (11.1.5, 11.1.7). With an empty
  stack they end the phase/step (9.3.1.2, 11.1.7).
- Main Phases: either player may cast Summons or use abilities while holding
  priority. Only the turn player, with an empty stack, casts Characters, which
  cannot be responded to (9.3.1.5, 11.4.1); their entry triggers can be.
  `Attack` / `PartyAttack` / `EndTurn` are shortcuts for the turn player passing
  until the Attack Declaration Step or the end of the turn. The opponent is
  still offered every window it can use, and a shortcut is cancelled whenever
  any Summon or ability is used. A shortcut attack is declared only if it is
  still legal.
- Attack Phase: preparation step (`step is None`, 10.1.1.2), attack response
  (`ATTACK_RESPONSE`, 10.1.2.6), block declaration (`BLOCKER_DECLARATION`, a
  decision without priority), block response (`BLOCK_RESPONSE`, 10.1.3.6, also
  when no blocker is declared), damage step (`DAMAGE_RESOLUTION`, 10.1.4.4).
  Then `ATTACK_DECLARATION` declares another attack or ends the phase
  (10.1.4.6, 10.1.2.7). If the attacker leaves the field, the attack ends. A
  blocked attack stays blocked if its blocker leaves the field, with no battle
  or player damage (10.1.3.2, 10.1.4.1-.2, FAQ [6-088L]).
- The damage step offers ordinary, "while attacking" and "while blocking"
  abilities (owner decision). A blocker that survived battle damage is still
  blocking, so its controller may use 1-194S Snow's Vendetta, and a surviving
  attacker (alone or in a party) may use 1-112R Delita's Northswain's Strike
  on the surviving blocker. Abilities whose attacker or blocker has left the
  field are not offered.
- First Strike damage has no window before normal damage (15.2.3.3). The End
  Phase allows no Summons or abilities (9.5.1.1), and Active/Draw have no
  priority (9.1.1.2, 9.2.1.2), so these are not modelled as windows.
- A holder whose only legal action is Pass passes automatically. Abilities
  marked `turn_only` are never offered to the non-turn player.

The pygame action panel groups legal actions by type, in this order: **Play
from hand**, **Activate ability**, **Use special**, **Attack** (including party
attacks), **Block**, **EX Burst**, **Pass** (Pass/End turn) and **Other**.
Empty groups are hidden. The title names the step and the deciding player's
role (attacker/defender) and who holds priority, and a stack line lists the
pending objects top first; the board header shows the priority holder and the
stack size. Ability rows show the printed Special name or cost,
plus the effect and any fixed target. EX Bursts are revealed mid-damage, not
as priority actions, so they use their own dialog with the same **EX Burst**
and **Pass** sections. Headless agents still receive `legal_actions()` in
engine order.

Not yet modelled: targets for Lua-scripted Summons/abilities are chosen on
resolution rather than locked when played (CR 11.3.3, 11.6.5); a player orders
their own simultaneous triggers only through `order_own_triggers`, not
interactively; Limit Break, Warp/Priming, and many card-specific effects.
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

### Visibility: reveal-all vs no-reveal (issue #19)

**No-reveal is the default on every surface**; reveal-all is an explicit
opt-in (`reveal_all=True`, CLI `--reveal-all`) for debugging, hotseat or a
trusted spectator. This deliberately departs from issue #19 acceptance
items 1-2, which kept reveal-all as the compatible default: the owner
overrode that on PR #73. The two modes and the CR v3.3 matrix below are
unchanged. Every board surface takes the same two settings: `reveal_all`
(default `False`) and `viewer` (a seat index; an invalid seat raises
`ValueError` under no-reveal). The policy lives in one place,
`crystalvision/simulation/render.py` (`card_visible`, `PUBLIC_ZONES`,
`HIDDEN_ZONES`, `visible_log_entries`); `FFTCGRender.card_identity_visible`
and `hover_identity_visible` apply it for drawing, hover and applied-effect
source names, so later zone displays (issue #29) can reuse it.

- **Reveal-all** (`reveal_all=True`, opt-in): the historical board. Both
  hands and the Main Deck top are drawn face up, the full game log and
  action details are shown. Use it only for debugging, hotseat or a trusted
  spectator: it leaks private information.
- **No-reveal** (default, `viewer=i`): only what seat `i` may see under
  FFTCG Comprehensive Rules ver.3.3:

  | Zone | CR v3.3 | No-reveal drawing |
  | --- | --- | --- |
  | Own Hand | 7.11.2 (owner sees own) | Face up, hoverable |
  | Opponent Hand | 7.11.2, 7.6.1 | Card backs only (the count stays visible) |
  | Main Deck (both) | 7.9.2, 7.6.1 | Card back + `Deck (N)` count |
  | Field | 7.7.2 | Face up for both players, with power/damage/dull |
  | Damage Zone | 7.8.3 | Face up, order kept |
  | Break Zone | 7.10.2 | Face up (top card drawn, count shown) |
  | Stack | 7.12.2 | Public (the board shows its size only) |
  | Removed from Play | 7.13.2 | Public, except face-down cards (7.13.3) |

  Public zones show everything except face-down cards (CR 7.6.2); a card
  object with `face_down=True` in any public zone is drawn as a card back.
  Hand and Deck stay hidden Zones even when their cards are revealed
  (CR 7.6.1). LB Decks (7.14) are not modelled and fail closed.
- **Card backs**: hidden cards use `FFTCGRender.get_card_back(height)`, a
  surface cached by height only, drawn with no text, code, name, type,
  cost, power, element or artwork. Hidden card codes never reach
  `get_card_image`, `get_scaled_card_image`, `get_card_source`,
  `get_placeholder_image` (which prints the code), cost icons or text
  rendering, so they cannot appear in image-cache keys or pixels, and they
  never get hover hit rects.
- **Game log**: `visible_log_entries` rewrites the entries whose wording
  depends on hidden cards ("chooses not to find" vs "finds no matching
  card", CR 15.1.1.8.2; "chooses not to play" vs "no legal card to play from
  hand") to one neutral phrase. Every other engine log entry names only cards
  that are searched and so revealed (CR 15.1.1.8.1), played, or moved to or
  from a public zone. Draws are logged as counts.
- **PygameUI** (no-reveal by default): the viewer is always `human_player`. The
  action panel and selected-card detail are drawn only while the human seat
  decides, so an opponent's legal actions and hand cards are never shown.
- Defaults per surface: `FFTCGRender(..., reveal_all=False, viewer=0)` and
  `PygameRenderer(..., reveal_all=False, viewer=0)` (seat 0 is "Player 1",
  drawn at the bottom); `render_game(..., reveal_all=None, viewer=None)`
  keeps the renderer's current setting for an omitted argument;
  `PygameUI(..., reveal_all=False)` views as `human_player`; the PettingZoo
  env (`env(..., reveal_all=False, viewer=None)`) renders each frame for the
  seat of the agent currently selected to act, or a fixed `viewer` (seat
  index or agent name). AEC observations and action masks are unchanged.
- Per-seat AI toggle (PettingZoo): `reveal_all` also accepts the seats whose
  views see everything, as a set/tuple of seats or agent names
  (`reveal_all={"player_0"}`) or a seat/name -> bool mapping
  (`{"player_0": True, "player_1": False}`). A frame drawn for a toggled seat
  is reveal-all; any other seat gets the CR v3.3 no-reveal view from the
  same shared policy. Plain `True`/`False` still mean every seat / no seat,
  and the default is no seat. Use it to compare a full-information
  (training/debug) view against the rules information-set view for an AI
  seat. The human viewer in `PygameUI` and the CLI is unaffected (no-reveal
  for the human seat unless `--reveal-all`). The CLI's global `--reveal-all`
  is unchanged: its pygame board is a single view, so a per-seat toggle
  belongs to the env.
- **Boundary:** the toggle changes rendered frames only. Agent decision
  inputs are not filtered yet: AEC observations, action masks, legal actions
  and the `(game, actions)` that `Agent.choose` receives are the same in
  every mode, and agents can still read the full `Game`. A real
  information-set observation for learning agents is future work, including
  known-vs-unknown tracking. One example: a Hand stays a hidden Zone when a
  card in it is revealed (CR 7.6.1), but a player who saw that card knows it
  while it stays there. The policy is built to take that later as a
  per-viewer known-card set consulted by `card_visible`, alongside the
  per-seat toggle.
- CLI: `python -m crystalvision.simulate DECK DECK --pygame [--viewer 1|2]`
  draws player 1's view by default (`--human` plays and always views as
  player 1, so `--human --viewer 2` is an error). `--reveal-all` opts into
  the debug board; `--viewer` is ignored with it. The old `--no-reveal` flag
  is gone (no-reveal is the default).

Safe to show seat `i` (and anyone allowed to see seat `i`'s hand):
no-reveal frames for `viewer=i` (`human` window or `rgb_array`) and the
filtered log. There is no spectator mode that hides both hands: no-reveal
always shows the viewer's own hand. The CLI text output (`Game.render()`)
prints counts only. Not safe: anything under reveal-all and `GameState.log`
read raw. AEC observations and action masks are agent policy and out of
scope here. The engine keeps no per-viewer reveal state
for card-specific reveal effects, so no-reveal never shows a hidden-zone
card because of such an effect.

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
