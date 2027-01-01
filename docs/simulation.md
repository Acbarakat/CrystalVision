# FFTCG Simulation: Assessment and Design Proposal

## Short version

A **basic playable 1v1 engine** now lives in `crystalvision/simulation/engine/`.
It implements the core loop from Comprehensive Rules v3.3: setup and mulligan,
turn phases, CP payment, playing characters, combat with blockers, damage,
field limits and the loss conditions. A starter slice of Lua card abilities
and damage-revealed EX Bursts is implemented, with a CR 11.1 priority/stack
loop; Limit Break remains out of scope.

Two environments wrap that engine: a PettingZoo one
(`simulation/envs/pettingzoo.py`) and an RLCard one
(`simulation/envs/rlcard.py`). See "Which wrapper to use". Neither has rules of
its own.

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
| `crystalvision/simulation/llm/` | LLM player (issue #17): state/action serializers, LangChain Ollama/Claude chat models, `LLMAgent`, `FallbackAgent`, optional Langfuse tracing/prompts | Working; offline-tested with a fake model |
| `crystalvision/simulation/engine/ui.py` | Interactive pygame play loop (keyboard/mouse action panel) | Working |
| `crystalvision/simulation/engine/logview.py` | Docked, scrollable action-log panel for the pygame window (icons, thumbnails, latest-event highlight, stack recap) | Working |
| `crystalvision/simulation/engine/render.py` | Optional pygame board renderer (`human` and `rgb_array` modes) | Working (text tiles, no card images yet) |
| `crystalvision/simulation/envs/pettingzoo.py` | PettingZoo AEC wrapper around the engine | Working: reset/step/observe/render/close |
| `crystalvision/simulation/server/` | Many games in one process (`GameRegistry`) or several (`GameServer`), for players outside and policies; see [speed.md](speed.md#a-server-for-many-games) | Working; no network protocol yet (#23) |
| `crystalvision/simulation/engine/__init__.py` | Public exports | Working |
| `crystalvision/simulate.py` | CLI for a basic 1v1 game using the new engine | Working: `python -m crystalvision.simulate 2016_FFVII 2016_FFX` (add `--human` to play or `--pygame` for the board view; `--seed N` replays a game exactly, while an omitted seed is a fresh random seed each run, printed as `Seed: N`; `--save FILE` / `--resume FILE` record and continue a game, see "Save, load and replay") |
| `crystalvision/replay.py` | Headless replay/export CLI for saved games | Working: `python -m crystalvision.replay FILE [--to N | --step | --log [OUT]]` |
| `crystalvision/simulation/engine/replay.py` | `GameRecorder`, `GameRecord` (versioned JSON file), `Replay`, state digest, log export | Working and tested (issue #30) |
| `crystalvision/simulation/decks.py` | Deck CSV loader | Working and tested |
| `crystalvision/simulation/decks/*.csv` | Two 50-card example decks (`2016_FFVII`, `2016_FFX`) | Data only |
| `crystalvision/simulation/envs/rlcard.py` | RLCard environment `fftcg` on top of the PettingZoo wrapper | Working: fixed action ids, seat-safe observations, payoffs, step_back, render |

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
- Legal target choices do not exclude the source (CR 11.6.5 / 11.7.5 / 11.8.9 /
  11.9 and printed restrictions such as "other than X" are filtered by card
  scripts via `exclude_self`). In human Pygame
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
  permanents, power/damage and dull state (`--reveal=forget` by default;
  see "Visibility" below for `persist` and `all`). Revealed hand + field cards render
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
names the seat making the current decision and `Game.priority_player` the
seat holding priority (`None` outside a priority window); both read
`GameState.response_player`.

- Casting a Summon or activating an ability pays and locks its cost, puts it on
  the stack and gives its controller priority again (11.3.8, 11.6.11,
  11.7.11). Two consecutive passes resolve the top object, then the turn
  player gains priority (11.1.5, 11.1.7). With an empty stack they end the
  phase/step (9.3.1.2, 11.1.7).
- Before anyone gains priority, `Game._settle_triggers` resolves all rule
  processes, then places the pending auto-abilities, and repeats until neither
  has anything left (11.1.3-11.1.4, 11.8.7, 12.3). The turn player places all
  of their pending auto-abilities in the order they choose, then the
  non-turn player all of theirs, whatever event each came from. The stack is
  LIFO, so the non-turn player's resolve first and each player's own order is
  reversed (CR example: T orders A then B, N places C; they resolve C, B, A,
  and N's response S, cast on top, resolves before C).
  `Game.trigger_order_selector(game, controller, triggers)` returns the
  placement order (positions into `triggers`, first placed resolves last) and
  is applied with `AbilityResolver.order_own_triggers`. It is asked only for
  two or more; `None` keeps the order they triggered in. The pygame UI asks the
  human, and `llm.attach_choices` asks the model.
- Each auto-ability declares its targets as it is placed (11.8.9). One whose
  required "choose" has no legal target is removed at once, with all of its
  effects, and nobody can respond to it (11.8.4); the log says
  `... auto-ability has no legal target and is removed`. "Choose up to N" is a
  legal choice of zero and is still placed (Game Research reading of v3.3).
  At resolution, conditions and targets are checked again: a declared target
  that is no longer valid is dropped, and if every one is gone the ability is
  cancelled (11.8.19, 11.11.2). A "you may" choice is made on resolution
  (11.8.14).
- Outside `Game.apply` (direct engine calls, as in many tests) there is no
  priority: the compatible fallback resolves pending auto-abilities at once,
  turn player's stacked first, without declaring targets.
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
- First Strike (15.2.3.2-15.2.3.3): Forwards with First Strike deal their
  damage first. Rule processes then run, so a Forward broken by it goes to the
  Break Zone and deals no damage (its continuous effects end too), then the
  remaining Forwards on the field deal theirs. The turn player's priority in
  between allows no Summon or ability, so it is not offered as a window.
  Auto-abilities triggered by any battle damage, breaks included, are placed
  only after all of it (10.1.4.3).
- Damage to a player (6.5.2.1, 6.5.3, 11.10.2): every point goes to the Damage
  Zone first, then each revealed EX Burst resolves in the order dealt. EX
  Bursts never use the stack and nobody can respond to them; auto-abilities
  triggered by the damage or by an EX Burst are placed after the last one.
- The End Phase allows no Summons or abilities (9.5.1.1), and Active/Draw have
  no priority (9.1.1.2, 9.2.1.2), so these are not modelled as windows.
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

Not yet modelled: the trigger-time check of a conditional auto-ability
("When X, if Y", 11.8.13; scripts check the condition when it resolves);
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

### Save, load and replay (issue #30)

A game is deterministic given its seed, both decks, its rules and what was
*decided* in it, so that is all a save file holds
(`crystalvision/simulation/engine/replay.py`):

```bash
python -m crystalvision.simulate 2016_FFVII 2016_FFX --seed 7 --save game.json
python -m crystalvision.simulate --resume game.json        # continue where it stopped
python -m crystalvision.replay game.json                   # headless re-simulation, verified
python -m crystalvision.replay game.json --to 12           # stop at revision 12
python -m crystalvision.replay game.json --step            # n / p / g N / q, forward and back
python -m crystalvision.replay game.json --log log.txt     # shareable text log
```

- **Recording.** `GameRecorder.attach(game)` hooks the engine itself
  (`Game.apply`, `mulligan`, `start`, `deal_showdown_damage`), so the terminal
  loop, the pygame UI, the LLM harness and any future server feed the same
  record. A *step* holds the accepted action object (type, fields, payment,
  player; never a UI click index), every in-resolution choice made while it
  resolved (EX Burst, targets, searches, discards, "you may", modes, trigger
  order, ... as an index into the options offered, or the plain value), and a
  digest of the full state afterwards. Rejected actions are not recorded.
  A *revision* is the number of steps applied: 0 is the dealt opening hand;
  each mulligan, the start of the game and every action is one step. Keeping
  a hand is not a step.
- **Attach last.** The recorder wraps the selectors present when it attaches,
  so attach it after the UI and agents have installed theirs
  (`simulate.py` does). A selector replaced afterwards raises
  `RecordError` on the next step rather than silently escaping the record.
- **File format.** JSON, `format: "crystalvision.game-record"`, `version: 1`,
  one step per line, with a SHA-256 checksum over the game header and steps.
  `GameRecord.load` rejects truncated, corrupt, edited, mismatched or newer
  files with a `RecordError` that says why; it never returns a partial
  record. Saving is atomic (temp file + rename), so an interrupted save keeps
  the previous file. `meta` (deck names, creation time) is free-form and not
  checksummed.
- **Replay.** `Replay(record)` rebuilds the game from the seed and decks and
  feeds the recorded actions and choices back in; no UI, agent or model runs.
  It verifies the state digest (zones, permanents, stack, RNG state, log) at
  every revision and raises `ReplayError` naming the first revision that
  differs (other card data or engine version, or a tampered file). `back()`
  and `goto(n)` re-simulate from the seed; there are no snapshots.
- **Resume.** `Replay.resume()` hands over the game at the head with the
  replay's selectors removed; install the live UI/agents, then
  `GameRecorder.attach(game, record=...)` continues the same record. The
  continuation is recorded back into the file. Agents restart with fresh RNGs,
  so a resumed random game is *a* continuation, not the one the original
  agents would have played; replaying the saved file is always exact.
- **Export.** `export_log` / `--log` re-simulates and prints the game log by
  revision. Its default `forget` mode uses the board's redaction (issue #19)
  and prints only the action *type*, so it is safe to share; `--reveal all`
  adds every recorded action and is a debug view.
- **Limits.** The card database and card scripts must match the ones the
  record was made with. State edited by hand outside a step (tests that build
  boards directly) is not recorded and fails the digest check. A game created
  with `auto_start=True` records its construction-time start in the initial
  digest only; attach before the first action.

### Sub-decision selectors: deterministic, random, heuristic (issue #119)

Choices made *while an effect resolves* (targets, "up to N" multi-targets,
EX Burst, "you may", effect discards) and costs paid in the base-action env
are not top-level actions. `SeededSelectors`
(`envs/pettingzoo.py`) supplies them, and a player owns that policy **per
seat** rather than the env owning it for both.

| Mode | Targets | EX Burst / "you may" | Effect discard |
| --- | --- | --- | --- |
| `"deterministic"` (default) | `targets[0]`; the controller's own field is listed first, so a contested choice is the chooser's own permanent | always yes | Hand index 0 |
| `"random"` | seeded uniform | seeded coin flip | seeded uniform |
| `"heuristic"` (opt-in) | harmful effect: strongest opposing legal target (power, then cost), the weakest own one only if no opposing target is legal; beneficial effect: strongest own; unknown or mixed: `targets[0]` | yes, unless a harmful effect's legal targets can only be the chooser's own permanents | lowest-cost Hand card |

Ties in the heuristic mode use the selector's seeded RNG (reseeded from the
game seed on every `reset`, like `"random"`), so a game is still a pure
function of its seed. Multi-target choices ("up to N", via
`multi_target_selector`, installed only when a seat is heuristic) follow the
same ranking and never add a target on the wrong side once the right side runs
out. `"deterministic"`, `"random"` and the default payment agent are
byte-identical to before: recorded protocols and `GameRecord`s replay
unchanged, and the engine paths for those modes are not touched.

**Polarity table.** Whether an effect hurts or helps its chosen target is
data, not a runtime parse: `engine/target_polarity.json` has an entry
(`harmful`, `beneficial`, `mixed` or `none`, plus the permanent `kinds` the
choice ranges over) for every Opus I-III card whose script chooses targets
(231 cards). `engine/polarity.py` drafts it from the Lua scripts (the effect
methods called on what a `ctx:choose_*` helper returned) and lists every
hand-corrected entry with its reason in `REVIEWED_OVERRIDES`. Regenerate with
`python -m crystalvision.simulation.engine.polarity --write`;
`tests/test_simulation_heuristic_selectors.py` fails if the file is stale, a
targeting card is missing, or a polarity does not drive the selection. A card
that is not in the table (every card outside Opus I-III, `mixed` and `none`)
keeps the default. The selector sees the card, not the effect, so a card with
a harmful and a beneficial choice is `mixed` and keeps the default.

**Payments.** `HeuristicPaymentAgent` (a `RandomAgent`, so it can sit in a CLI
seat) takes the legal payment with the fewest cards discarded, then the lowest
discarded cost, then the fewest Backups dulled, and breaks ties with its own
seeded RNG. A Backup-only payment always beats one that discards for CP.
`SeededSelectors(payment_modes=...)` picks it per seat; the env's own agent
(`payment_agent`) is still a seeded `RandomAgent` unless a seat asks for the
heuristic one.

**Opting in.**

```python
from crystalvision.simulation.envs.pettingzoo import SeededSelectors
from crystalvision.simulation.learning import harness

# Seat 1 aims removal at the opponent and pays cheaply; seat 0 keeps the defaults.
harness.play_game(decks, pair, policies, seed=7, sub_decisions={1: "heuristic"})
# Or explicitly:
SeededSelectors(7, seat_modes={1: "heuristic"}, payment_modes={1: "heuristic"})
```

`sub_decisions` takes a key of `SUB_DECISION_SPECS` (`"deterministic"`,
`"random"`, `"heuristic"`, `"heuristic-targets"`, `"heuristic-payments"`) for
both seats, or a `{seat: key}` mapping (unlisted seats stay `"deterministic"`).
It is also on `harness.evaluate`, `extended.run_schedule` and
`extended.greedy_eval`. `ISMCTSPolicy(sim_sub_decisions="heuristic")` gives the
simulations (rollouts and tree) heuristic selectors and payments for both
seats; the default keeps the live env's selectors and a seeded random payment
agent. The CLI takes `--computer-choices heuristic`, which affects computer
seats only (not the `--human` seat or the `--llm` seat) and is stored in the
save file's `meta`. No default changed.

**Recorded mode.** Every `eval_spec` / run metadata of the learning drivers
carries `"sub_decisions": {"targets": [...], "payments": [...]}` (one entry
per seat) and `GameResult.sub_decisions` records it per game. Results written
before #119 have no such key and used `"deterministic"` targets with random
payments. Numbers measured under `"heuristic"` are not comparable with them.

The pre-registered A/B of the heuristics on fresh seeds is
[phase-subdecisions-protocol.md](phase-subdecisions-protocol.md) with its results in
[phase-subdecisions-results.md](phase-subdecisions-results.md).

### Benchmark ladder (issue #120)

`crystalvision/simulation/learning/ladder.py` is a rated, paired evaluation pool
of frozen players (`RandomPolicy`, the BD init, the committed snapshot under
deterministic and heuristic sub-decisions, ISMCTS at 10 / 25 / 50 iterations).
One command plays only the pairings not cached yet and rebuilds a table with
Bradley-Terry / Elo ratings and bootstrap CIs, the full win-rate matrix, seat
and per-condition splits, mirror calibration and the verified-order check. How
to run it, add a player, its cost, and the rule that claims come from the
held-out seed block: [benchmark-ladder.md](benchmark-ladder.md).

### Speed and memory (issue #128)

[speed.md](speed.md) has the measurements against `main` before #128, how to
repeat them, and how to write a runner, a server or a search that stays fast. In
short:

- start workers with `learning/pool.py` (`game_pool`), which loads the cards,
  scripts and networks once and forks;
- read deck files with `simulation.decks.load_deck_codes`, not pandas;
- call `engine.clone.discard(copy)` on a cloned game when you are done with it;
- run `python -m crystalvision.simulation.engine.build` once per checkout to play
  on the compiled engine: the same games, faster. `CRYSTALVISION_ENGINE=python`
  switches back;
- let network players play exactly, one process per core. Ladders, training and
  registered experiments all do. `learning/batching.py` can play many of their
  games side by side with shared GPU passes, but only if you call it yourself: a
  few moves can differ, and it saves
  [about a tenth of the time at best](speed.md#batched-network-players-opt-in);
- `python -m crystalvision.simulation.learning.bench` measures time and memory,
  and its `trace` and `compare` commands prove that two checkouts play every
  game identically. Run them for any change meant to be only faster.

### Search distillation: policy/value network (issue #122)

Expert Iteration, Stages 1–3. The modules live in
`crystalvision/simulation/learning/`:

- `encoder.py` (numpy only): a seat-safe encoding of one decision. It has
  entities (own Hand, both fields, the stack), pooled zones (own remaining
  deck as a multiset, Break, Damage and Removed zones), scalars, and the legal
  actions as pointers into the entities. Card features come from the card
  database (type, cost, power, Elements, keywords, hashed Job and Category,
  text tags, target polarity), never a card ID. The encoding is invariant to
  every card the seat cannot see; a test redeals hidden cards to check it.
- `network.py` (needs `torch`): a small set transformer with an action-scoring
  head and a P(win) value head, checkpoints (`.pt` state_dict + `.json`
  sidecar with hashes) and `NetworkPolicy`, the raw argmax policy (CPU, one
  thread, deterministic).
- `distill.py`: teacher games (SO-ISMCTS self-play and against the snapshot,
  heuristic sub-decisions, `GameRecorder` attached), dataset building with
  replay checks and hashes, and GPU training. Stage 3 adds two opt-in task
  fields: a guided teacher (the Stage 2 search, its network's hash checked)
  and a DAgger roll-in (the network plays, the teacher labels the states it
  reaches; its search is verified to leave the game unchanged), plus a
  chosen-move Q value target (`chosen_q`).
- `guided.py`: `GuidedISMCTSPolicy`, SO-ISMCTS with network priors (PUCT), the
  network value at leaves instead of a rollout, and Gumbel sequential halving
  at the root.
- `phase_distill.py`: the pre-registered Stage 1/2 runner (data, encode,
  train, baselines, eval, search, replay, analyze).
- `phase_distill3.py`: the pre-registered Stage 3 runner (iteration / DAgger):
  the dev-block pilot, ExIt and DAgger data blocks with the guided expert,
  training on fresh seeds, a fresh held-out block, the guided arms, replays,
  the analysis and the stop rule (iteration 2 only if iteration 1 passed).

`torch` is optional (Poetry group `torch`). Without it everything imports, the
encoder works, and the network tests skip. With the
[compiled engine](speed.md#the-compiled-network), network players play without it too, much
faster and with the same moves. The ladder has a `network` player
kind for checkpoints in `learning/weights/`, and a `guided` kind for the
guided search with such a checkpoint (`guided50_heur`).

```bash
# Raw network against the committed snapshot, heuristic sub-decisions:
poetry run python -m crystalvision.simulation.learning.ladder --out runs/ladder \
    --players network_heur snapshot_heur
```

Protocols: [phase-distill-protocol.md](phase-distill-protocol.md) (Stages 1
and 2) and [phase-distill3-protocol.md](phase-distill3-protocol.md) (Stage 3).
Results: [phase-distill-results.md](phase-distill-results.md) (Stages 1 and 2)
and [phase-distill3-results.md](phase-distill3-results.md) (Stage 3).

### ISMCTS v2: informed and truncated rollouts (issue #121)

SO-ISMCTS without a network, with better simulations. The modules live in
`crystalvision/simulation/learning/`:

- `ismcts.py`: the rollout is the hook `ISMCTSPolicy._rollout(sim, rng, steps)`,
  which returns `(steps, reward of seat 0)`. The default (uniform random to the
  end) plays byte-identically to the searcher before #121.
- `ismcts_v2.py`:
  - `ISMCTSv2Policy(rollout="snapshot", rollout_weights=w, rollout_epsilon=0.1)`:
    both seats roll out with `EpsilonGreedyLinearPolicy`, the snapshot's greedy
    linear policy with ε exploration.
  - `ISMCTSv2Policy(horizon=20, leaf_evaluator=load_leaf_evaluator())`: cuts
    each rollout after 20 steps and scores the cut with the leaf evaluator.
  - `LeafEvaluator`: a symmetrised logistic P(win) over public state features
    (`leaf_features`).
- `leaf_value.py`: logs ε-greedy snapshot self-play on its own seed space and
  fits, calibrates and writes the evaluator (Newton-IRLS logistic regression,
  test log-loss, Brier, reliability, ECE). The committed fit is
  `learning/weights/ismcts_v2_leaf_value.json`.
- `phase_ismcts_v2.py`: the pre-registered runner, with arms A0–A4, the
  equal-time arms, replays and the analysis.

The ladder has an `ismcts_v2` player kind (`ismcts50_v2_a1`, `_a2`, `_a3`).
Protocol: [phase-ismcts-v2-protocol.md](phase-ismcts-v2-protocol.md).
Results: [phase-ismcts-v2-results.md](phase-ismcts-v2-results.md). Against the
snapshot, at n=300 per job (amended, so every claim is `PARTIAL`):
- heuristic sub-decisions gave +18 points;
- snapshot rollouts gave +12 points over A1;
- truncated rollouts with the evaluator gave +15 points over A1, at a third of
  A1's time per search.

### Visibility: reveal modes forget / persist / all (issue #19)

Every board surface draws for one `viewer` (a seat index) in one reveal
mode. The mode is per viewer:

1. **forget** (default everywhere): only what the viewer may see right now
   under FFTCG CR v3.3. A hidden card shown during an effect is masked again
   afterwards, even to the player who legally saw it; the rules do not
   require anyone to remember it.
2. **persist**: forget, plus the Hand cards this viewer legally saw, shown
   to this viewer only while each card stays in that Hand (see "Known
   cards" below).
3. **all**: everything, including both hands and the Main Deck top. Only
   for debugging, hotseat or a trusted spectator: it leaks private
   information.

Making no-reveal (forget) the default deliberately departs from issue #19
acceptance items 1-2, which kept reveal-all as the compatible default. The
owner overrode that on PR #73 and asked for all three modes. The CR v3.3
matrix below is unchanged.

The policy lives in one place, `crystalvision/simulation/render.py`
(`card_visible`, `REVEAL_MODES`, `resolve_reveal_mode`, `known_card_ids`,
`PUBLIC_ZONES`, `HIDDEN_ZONES`, `visible_log_entries`).
`FFTCGRender.card_identity_visible` and `hover_identity_visible` apply it to
drawing, hover and applied-effect source names, so later zone displays
(issue #29) can reuse it. Every surface takes `reveal_mode=` plus the older
boolean `reveal_all=`, which maps `True` to "all" and `False` to "forget";
conflicting values raise `ValueError`. Under forget or persist an invalid
viewer seat raises `ValueError`.

| Zone | CR v3.3 | forget | persist |
| --- | --- | --- | --- |
| Own Hand | 7.11.2 (owner sees own) | Face up, hoverable | Same |
| Opponent Hand | 7.11.2, 7.6.1 | Card backs (count visible) | Backs, except cards this viewer knows |
| Main Deck (both) | 7.9.2, 7.6.1 | Card back + `Deck (N)` | Same, even for known cards |
| Field | 7.7.2 | Face up for both players, with power/damage/dull | Same |
| Damage Zone | 7.8.3 | Face up, order kept | Same |
| Break Zone | 7.10.2 | Face up (top card drawn, count shown) | Same |
| Stack | 7.12.2 | Public (the board shows its size only) | Same |
| Removed from Play | 7.13.2 | Public, except face-down cards (7.13.3) | Same |

Public zones show everything except face-down cards (CR 7.6.2). A card
object with `face_down=True` is drawn as a card back in forget and persist,
even if the viewer saw it before. Hand and Deck stay hidden Zones even when
their cards are revealed (CR 7.6.1). LB Decks (7.14) are not modelled and
fail closed.

**Known cards (persist).** The engine records knowledge per viewer and per
card instance:

- **Store:** `PlayerState.hand` and `.deck` are `HiddenZone` lists.
- **Recording:** `Game.reveal_cards(owner, zone, viewers, cards)` is the
  single entry point. Two paths use it today:
  - `Game.look_at_hand(viewer, owner)` (Lua `ctx:look_at_hand(scope)`): the
    looker learns that whole hand; the log records the look, not the cards.
  - Searches that put the found card into a hand
    (`search_card_type/name/names/job`): CR 15.1.1.8.1 reveals a searched
    card, so every seat learns it.
- **Isolation:** one seat's reveal never adds to another seat's knowledge.
- **Lapse (CR 7.4):** knowledge for a card lapses as soon as it leaves the
  zone by any list operation (pop, remove, del, slice or item assignment,
  clear), so a card that comes back later is unknown:
  - played to the field, then returned to hand
  - discarded to the Break Zone, then returned
  - put into the deck, then drawn
  - mulligan
- **Not lapsing:** newly drawn or added cards start unknown and do not
  erase what is known about survivors, and reordering keeps knowledge.
  Replacing the list (`player.hand = [...]`) starts with no knowledge.
- **Copies:** `Game` gives every physical copy its own `Card` object
  (`deck_cards` repeats the database object), so a newly drawn copy of a
  known card is still unknown.
- **Position:** membership is per instance, not per slot. Persist draws a
  known card in its current slot even after the owner reorders the hand
  (CR 7.11.2) or draws cards, so the exact position it shows can overstate
  what a real player would remember. Only the identities are faithful.
- **Not tracked:** public-to-hidden moves (a Forward returned to hand, a
  card returned from the Break Zone to hand) add no knowledge even though
  both players saw the card move. Only explicit reveals record knowledge.
  Searched cards that go to the field or Removed from Play are public
  anyway. No Opus I script looks at a hand yet; `ctx:look_at_hand` is the
  primitive future scripts should use.

**Card backs.** Hidden cards use `FFTCGRender.get_card_back(height)`, a
surface cached by height only, drawn with no text, code, name, type, cost,
power, element or artwork. It uses the bundled artwork
`crystalvision/simulation/assets/card_back/card-back.jpg` (center-cropped to
the board card aspect, never distorted; see `SOURCE.md` there), falling back
to a generated text-free back if the file is missing or unreadable. Hidden card codes never reach `get_card_image`,
`get_scaled_card_image`, `get_inspection_card_image`, `get_card_source`,
`get_placeholder_image` (which
prints the code), cost icons or text rendering, so they cannot appear in
image-cache keys or pixels, and they never get hover hit rects. Under
persist only the viewer's known cards get images, text and hover.

**Game log.** In forget and persist, `visible_log_entries` rewrites the
entries whose wording depends on hidden cards to one neutral phrase each:
"chooses not to find" vs "finds no matching card" (CR 15.1.1.8.2), and
"chooses not to play" vs "no legal card to play from hand". Every other
engine log entry names only cards that are searched and so revealed
(CR 15.1.1.8.1), played, or moved to or from a public zone; draws and looks
at a hand are logged without card names. The filtered log is the same for
every viewer.

**Surfaces and defaults:**
- `FFTCGRender(..., reveal_all=None, viewer=0, *, reveal_mode=None)` and
  `PygameRenderer(..., reveal_all=None, viewer=0, reveal_mode=None)`:
  forget for seat 0 ("Player 1", drawn at the bottom).
  `FFTCGRender.reveal_all` is a compatibility property over `reveal_mode`.
- `render_game(..., reveal_all=None, viewer=None, reveal_mode=None)`: an
  omitted argument keeps the renderer's current value.
- `PygameUI(..., reveal_all=None, reveal_mode=None)`: forget, with the
  viewer always `human_player`. The action panel and selected-card detail
  are drawn only while the human seat decides. That detail shows the
  selected card's image beside its printed text and any effects currently
  applied to it; the image is scaled from the full-resolution artwork
  (`FFTCGRender.get_inspection_card_image`, thumbnail/placeholder fallback)
  and is gated exactly like the detail text.
  The payment picker (Backup / Hand sources, then the CP to spend) shows
  the highlighted source card the same way: its image, printed text and any
  effects currently applied to it (Backups only) in a column beside the rows.
  The card must pass the shared visibility policy for the viewer
  (`human_player`) in the UI's reveal mode: the viewer's own Hand, a face-up
  Backup, a Hand card seen under persist, or anything under reveal-all;
  face-down cards and other seats' unseen Hand cards get no image, text or
  image lookup. The column is dropped on panels too small to hold it.
- PettingZoo `env(..., reveal_all=False, viewer=None)`: each frame is drawn
  for the seat of the agent selected to act, or a fixed `viewer` (seat
  index or agent name), in that seat's mode. Every seat defaults to forget.
  `reveal_all` accepts:
  - a bool: `True` puts every seat in "all", `False` every seat in forget
  - a set or tuple of seats or agent names: those seats in "all"
  - a mapping of seat or agent name to a mode or bool, e.g.
    `{"player_0": "persist", "player_1": "all"}`; unlisted seats use forget

  `reveal_modes()` is the single validation path. It rejects unknown seats
  or names, values that are not a mode or bool, conflicting entries for one
  seat, a bare string and `None`. Use per-seat modes to compare
  full-information (all), remembered-reveals (persist) and rules (forget)
  views for AI seats in training or testing.
- CLI: `python -m crystalvision.simulate DECK DECK --pygame
  [--reveal={forget,persist,all}] [--viewer 1|2]`. The default is
  `--reveal=forget`; argparse rejects any other value. `--viewer` picks
  whose forget/persist view is drawn (default player 1) and is ignored with
  `--reveal=all`. `--human` plays and always views as player 1, so
  `--human --viewer 2` is an error unless `--reveal=all`. The VS Code tasks
  include `Play: 2016_FF7 vs 2016_FF10` (`--reveal=all`) and
  `... (Persist)` (`--reveal=persist`), both pinned to `--seed 42` for a
  reproducible reference game; the `(Showdown)` task leaves the seed unset
  so every run differs.

**Boundary.** Reveal modes change rendered frames only, using the knowledge
the engine now tracks. Agent decision inputs are not filtered: AEC
observations, action masks, legal actions and the `(game, actions)` that
`Agent.choose` receives are the same in every mode, and agents can still
read the full `Game`. An information-set observation for learning agents
that consumes `HiddenZone.known_to` is future work.

**Safe outputs.** Forget and persist frames for `viewer=i` (`human` window
or `rgb_array`) and the filtered log are safe to show seat `i`, and anyone
allowed to see seat `i`'s hand. There is no spectator mode that hides both
hands: the viewer's own hand is always shown. The CLI text output
(`Game.render()`) prints counts only. Not safe: anything in "all", and
`GameState.log` read raw.

### Table layout and player metrics (pygame board)

The board is purely presentational: none of this changes the game, the log
or any observation. Seat 0 is drawn at the bottom, seat 1 at the top; each
seat's half, from the outer edge in, is the **nameplate row**, **Hand**,
**Backups / Forwards / Monsters** rows, then the **Damage Zone** (left) and the
**Deck** and **Break Zone** piles (right) beside the centre bar.

- **Nameplates.** An avatar badge (seat number; gold for the viewer's seat,
  red for the other), `Player N - name`, and, for the seat whose turn it is,
  a `TURN` badge, a brighter plate and a brighter half of the mat (the fx
  director's glow is layered on top in the window).
- **Metric chips** to the right of each nameplate (as many as fit):
  `Hand n`, `DMG taken/limit (k left)`, `EX burst/deck pct` (own seat only),
  `CP active/total Backups`, `Deck n`, `Break n`. The Damage row also draws
  one pip per damage point (filled = taken, red for the lethal one) and
  `k to lose`; the limit and the Backup slot count come from the game's
  `GameRules` (`damage_to_lose`, `max_backups`).
- **Zone labels and counters.** `Hand (n)` beside the hand, a count under each
  field row label (`Backups 2/5`), `Damage (n)`, `Deck (n)` (amber at 10 or
  fewer cards, red at 5 or fewer) and `Break (n)`. Piles show a stack depth
  hint (up to three offset edges, one per ~10 cards) and an outline when
  empty.
- **Hand overflow.** Hand cards overlap by a fixed sliver when roomy and
  squeeze (down to 8 px of each card) so a large hand always stays on screen
  and every card stays hoverable; the later (topmost) card wins where cards
  overlap, and the hovered card lifts clear.
- **Header.** One status line on the centre bar built by
  `engine.metrics.turn_header`: `Turn N - <owner>'s turn - <phase>[ / <attack
  step>] [- priority: X] [- stack N] [- result]`, using the same labels as the
  phase tracker chips (`engine.metrics.PHASE_ORDER` / `STEP_LABELS`). In the
  interactive UI it shrinks to stay clear of the tracker.

**What the metrics may show.** `crystalvision/simulation/engine/metrics.py`
derives every number from what the viewer is allowed to know:

- Zone sizes, damage taken / left and Backup CP (an un-dulled Backup makes 1
  CP; CP from discarding is not counted, and the engine keeps no per-turn
  "CP generated" total, so none is shown) are public.
- **EX Burst odds** are `EX Bursts left in your Main Deck / cards left in your
  Main Deck`, shown only to the deck's owner (and for both seats in the
  explicit `--reveal=all` debug mode). A player knows their own deck list and
  every card that has left it, so the count is theirs to know; it is also the
  chance the next Damage card is an EX Burst. Only a count is derived: no
  card identity or order is read into the frame (a test reorders both decks
  and swaps the opponent's EX Bursts and checks the frame is pixel-identical),
  and the opponent's deck composition is never drawn.

Optional playmat skins are not implemented (the mat is a plain colour; no new
assets).

### Visual effects in the pygame window

`crystalvision.simulation.engine.fx.FxDirector` adds motion and status cues
to the board. It is visual only: it reads the `Game` (state, `power_of`,
`applied_effects`, keyword checks) and never changes it, so decisions, the
log, RL observations and rules are identical with or without it.

Each frame `observe` snapshots the read-only state and diffs it against the
previous frame; every difference becomes a short timed effect:

| Cue | Trigger |
|---|---|
| Attack lunge, held while the attack is live; blocker steps in; clash flash + shake | `state.attacker` / `party` / `blocker`, or `attacks_this_turn` rising (a quick strike when an attack ran between two frames) |
| Damage / power number pop, hit flash + shake, damage bar that ticks up | `Permanent.damage` / `power_of` change |
| Buff / debuff glow, Freeze tint, floating Haste / Brave / First Strike badges | `applied_effects`, `frozen`, `has_keyword` |
| Enter slide + sparkle | a permanent appears on the field |
| Shatter + slide to the Break Zone (or fade when it left otherwise) | a permanent leaves the field; matched against new Break Zone cards |
| Summon / discard glides into the Break Zone | new Break Zone cards that were not on the field |
| Cast trail to the stack, target highlight + animated arrows, resolve burst, stack chips | `state.stack` objects and their declared targets |
| `BURST` stamp (and an animated stamp in the EX Burst dialogue) | an EX Burst that was triggered |
| Phase / turn banner, active-player side glow | `state.phase`, `state.turn` |
| CP crystals (fly to the cast card or stack when one appears in the same frame) | a Backup becoming dull |
| Hover lift + shadow, selected-action ring, usable-card glow | pointer position and the legal actions shown in the panel |

Defaults and switches:

- `PygameRenderer(..., animations=None)` / `PygameUI(..., animations=None)`:
  on for the `human` window, off for `rgb_array`, so frames returned to
  agents stay deterministic and unchanged. `animations=True` opts an
  `rgb_array` renderer in (the tests do); `animations=False` or
  `CRYSTALVISION_ANIMATIONS=0` turns the window effects off.
- The window normally blocks on `pygame.event.wait()`. While effects run,
  a pygame timer posts a tick event (about 30 fps, or 10 fps for steady
  pulses such as auras and the selected-card ring) so the loop redraws; it is
  switched off when the board is still.
- Cards that lunge or are lifted are drawn last, but hit rects stay at the
  resting position, so hover never shifts under the pointer. Glow, icon and
  text surfaces are cached; nothing is added to the card-image cache.
- Effects use only what the viewer may see: Break Zone and field cards are
  public, other seats' hands only produce position cues (no identity), and
  the selected / usable highlights appear only while the human seat decides.
- A failure inside the director disables the effects instead of raising.

Tests: `tests/test_simulation_fx.py` (injected clock, no display needed for
the diff logic; off-screen renders and the dummy video driver for drawing).

### Action log panel (pygame window)

`crystalvision.simulation.engine.logview` replaces the old six-line text log
with a docked panel in the bottom-right corner of the window, to the right of
the bottom player's nameplate and below the centre bar and the Deck / Break
piles, so board cards stay uncovered. It is visual only: it reads the same
filtered entries as before (`PygameUI.visible_log` -> `visible_log_entries`),
so nothing hidden can reach the panel or its thumbnails, and it never writes
to the log or the game. The panel narrows to stay clear of the centred action
panel.

- **Readable rows.** Each line is classified (turn, attack, block, damage,
  break, stack, resolve, draw, play, discard, ability, move, EX Burst, win)
  and drawn with a shape-coded icon (never colour alone), a seat bar
  (gold = viewer, red = other) when the line starts with a player name, and
  word wrapping. `Turn for X` lines become turn dividers. Up to two card
  thumbnails per row are shown, only for codes whose board thumbnail exists in
  `crystalvision/data/thumb`; otherwise the code stays in the text.
- **Current event.** The newest entry has a gold outline; the other entries
  of the latest batch (what changed since the previous frame, i.e. what the
  board is animating) carry a soft tint that holds while effects run and then
  fades.
- **What just happened.** When the stack empties after at least two items
  resolved (or one item with three or more consequences), a recap box is
  pinned at the top of the panel for about 12 seconds: each resolved item,
  its effects, and a totals line (breaks, damage to players, cards drawn). It
  is rebuilt from the log text, so it works however many frames passed. Click
  it to dismiss it, press `R` to bring the last one back.
- **Scrolling and size.** The mouse wheel scrolls the log while the pointer is
  over it (it still scrolls the action list elsewhere); new entries do not
  move a log you scrolled back, and the header shows `v N new`. `L` or a click
  on the header collapses it to a header plus the newest line. Windows
  shorter than 800 px start collapsed.

Tests: `tests/test_simulation_logview.py` (parsing, recap and tracker logic
need no display; drawing and input use the dummy video driver).

### LLM player (issue #17)

`crystalvision.simulation.llm.LLMAgent` is a player behind the same
`choose(game, actions) -> Action` interface as `RandomAgent`/`HumanAgent`. The
engine keeps every rule and card effect (Lua); the model only picks the index
of one of the legal actions.

* **Observation** (`describe_state`): a readable view for the deciding seat
  (`game.decision_player`): own hand, both fields (per permanent: code, name,
  Element, power, damage, active/dull, keywords), Damage/Break zones, deck and
  hand counts, damage vs. the limit, CP sources, phase/step and priority
  (`window_title`), attackers/blocker, the stack, printed text of every card in
  play or in hand, and the last log lines. Hidden information follows the
  reveal modes above: the opponent's hand and both Main Decks are never
  listed in `forget` (default); `persist` adds opponent hand cards the engine
  recorded as legally seen; `all` is debug only. The log goes through the same
  redaction as the board.
* **Actions** (`describe_actions`): the engine's `action_label` text with the
  action's position in the legal list as its index (`Pass` says what it does).
  Lists longer than 40 are cut with a note; every shown action is legal.
* **Reply**: `{"action": N}` (structured-output schema bounded by the list
  length). Bare integers, fenced/embedded JSON and `<think>` blocks are
  tolerated. An unusable reply is retried once with a corrective message;
  if the model still gives no usable choice, a backend call fails, or a
  `max_calls` / `max_seconds` budget is spent, the agent **raises
  `LLMChoiceError`** (and logs a warning) instead of substituting a move, so
  failures are visible. Substituting random play is opt-in:
  `LLMAgent(model, fallback=True)` (or `fallback=<any agent>`),
  `--llm-fallback` on the CLI, or the generic `FallbackAgent` wrapper.
  The same holds while targets are declared as a Summon or ability goes on the
  stack: a failed model choice, or a failed target or card panel of the
  pygame human (`HumanChoiceError`, shown in the window, exit code 2), stops
  the game. Other players' selector errors still leave the choice to
  resolution.
  Only one legal action? The model is not asked. `max_tokens`/`timeout` bound
  each call; `agent.stats` counts `llm`/`forced`/`payment_llm`/`payment_forced`/`invalid`/`errors`/`failed`
  (and `fallback` when opted in); `agent.last_error` has the last reason.
* **Payments are a model decision.** `PlayCard` / `ActivateAbility` are listed
  without a payment; once chosen, the engine enumerates the legal payments
  (`payment_options_for_action`) and, when there is more than one, the model
  is asked a second question: the numbered options (cheapest first: fewest
  cards lost, then least wasted CP; each spelled out as "dull Backup X for 1
  Fire; discard 1-025C Squire [Fire Forward, cost 2] for 2 Fire; spend Fire,
  Fire; 1 CP expires"), answered with `{"payment": N}`. A single legal payment
  is applied with no call; an unusable reply is retried and raises like any
  other decision. The engine stays authoritative: only its legal payments are
  offered. `LLMAgent(payment_agent=RandomAgent(...))` or `llm_payments=False`
  opts out of payments.
* **Mulligan (turn 0).** Before the first turn every seat may replace its
  opening hand once (CR 8.2.1.4: the first-turn player decides first; the whole
  hand goes to the bottom of the deck in order and a new hand is drawn).
  `Game(auto_start=False)` deals the hands without starting;
  `Game.offer_mulligans(agent)` asks `agent.choose_mulligan(game, seat)` for
  each seat in that order (an agent without the hook keeps its hand) and
  `game.start()` begins turn 1. `simulate.py` does this for every seat (an LLM
  seat asks its model; a `RandomAgent` seat keeps its existing rule: mulligan a
  hand with no zero-cost card; `HumanAgent` asks on the terminal), before
  showdown damage. The AEC env does it on `reset()` when built with
  `FFTCGAECEnv(..., mulligan_agent=SeatedAgents([...]))` (default: none, the
  game starts with the dealt hands). `LLMAgent.choose_mulligan` shows the model
  its own opening hand (the only information it has), its card text, whether it
  goes first or second, and the options `[0] Keep this hand` / `[1] Mulligan`;
  the reply is `{"mulligan": N}`. It uses the same retry, budget, tracing
  (`fftcg-mulligan`, turn 0) and strict failure rules as every other decision:
  an unusable reply or backend error raises `LLMChoiceError` (`simulate.py`
  stops with exit code 2 and "turn 0"), never a random keep/mulligan, unless
  you opt in with `fallback=` (then the fallback's `choose_mulligan`, else the
  seeded random rule). `LLMAgent(llm_mulligan=False)` opts out to that random
  rule. In chat mode the mulligan is the first (turn 0) message of the
  conversation. Not wired: `learning.harness.play_game`.
  In the PettingZoo env use `action_mode="base"` with `play_aec` (it routes the
  env's payment to the paying seat's agent); `"payment"` mode lists every
  payment as its own action and the shown list is cut at `max_actions`.
  (`learning.harness.play_game` pays with the env's own random payment agent.)
* **Engine choices are model decisions too.** While an effect resolves the
  engine asks its controller through selector hooks on `Game` (default: first
  legal option). `LLMAgent.attach(game, seat)` / `SeatedAgents.attach(game)` /
  `attach_choices(game, agents)` (also called by `simulate.py --llm`,
  `PygameUI` for its `choice_agent` / `ai_agent`, and `play_aec`) route them
  for the LLM's seats: each question becomes a numbered list of the engine's
  legal options plus the asking card's text, answered with `{"choice": N}`,
  and the chosen legal option goes back to the engine. LLM-controlled:
  **targets** (single, and multi/"up to N" with a "done choosing" option),
  **searched / played / returned cards** (deck search, play from hand, play
  from Break Zone, cancel a Summon, with a "choose none" option when the card
  may be declined), **discards** from hand, **"you may" optional effects**,
  **EX Burst** triggering, **named Elements**, **which Backup to break on
  overflow**, **how to divide damage** and **the order to put its own
  auto-abilities on the stack** (CR 11.8.7, one pick at a time). A single
  legal option is applied with no call (`stats["choices_forced"]`); the same
  retry / strict failure / budget rules apply (`choices`, `choices_llm`).
  Seats without an LLM keep their previous hooks. Not wired:
  `learning.harness.play_game` (does not attach).
* **Seating.** `Game.play_out(agent)` drives both seats with one agent, so
  seat an LLM against another agent with
  `SeatedAgents([LLMAgent(model), RandomAgent(1)])`. The pygame UI takes
  `PygameUI(game, choice_agent=llm)` (the human seat) and
  `PygameUI(game, ai_agent=llm)` (the other seat); the window blocks while the
  model thinks. For the PettingZoo env `LLMAgent.choose_index(env, seat)` has
  the same protocol as `learning/policies.py` (so it works in
  `learning.harness.play_game`) and `play_aec(env, [llm, policy])` runs one
  episode; prefer `action_mode="base"` (one action per play, payment by the
  env) so the list stays short.
* **LangChain.** The agent is plumbed through LangChain (as is `crystalvision/lang`):
  each decision is an LCEL chain `ChatPromptTemplate | chat_model.bind(format=<JSON schema>)
  | StrOutputParser`, run once per attempt (the corrective retry adds the bad reply and
  the retry prompt as `history`). The model is any
  `langchain_core.language_models.BaseChatModel`; the project provides
  `make_ollama(...)` (a `langchain_ollama.ChatOllama`: temperature 0, fixed seed,
  `think=false`, `num_predict` 64, 8192 ctx, per-request `num_gpu` / `num_ctx` options,
  server and model from `OLLAMA_HOST` / `OLLAMA_MODEL`), `ChatClaudeCLI` (below) and
  `ScriptedChatModel`, the offline fake used by `tests/test_simulation_llm_agent.py`,
  so the core suite never needs Ollama, Claude or the network. For API access to Claude
  pass `langchain_anthropic.ChatAnthropic(...)` yourself (not a project dependency); the
  JSON-schema `format` binding is applied to `ChatOllama` and the two classes above,
  other models are only prompt-constrained and parsed strictly.

Claude backend: `ChatClaudeCLI`, a small `BaseChatModel` around the logged-in `claude`
CLI (`claude -p`, default model `claude-haiku-5-5`, `CLAUDE_MODEL` / `CLAUDE_BIN`) with
no tools, no saved session and no project settings, so it needs no API key or SDK.
Ollama can crash on large local models, and this is the lighter option:

```bash
python -m crystalvision.simulate 2016_FFVII 2016_FFX --seed 3 --llm 1 \
    --llm-backend claude --max-turns 40      # --llm-model to pick another model
```

Chat mode (message history) is **on by default**, with no cap by turns: the
seat's conversation of every game turn so far is sent with each call, so the
model sees (and Langfuse shows) the whole game it has played. `--llm-history N`
/ `LLMAgent(history_turns=N)` keeps only the last N **game turns** (a game turn
is the engine's turn counter; the current turn counts as one, so `N=1` keeps
only what already happened in the current turn and forgets everything before it
as soon as a new turn starts, `N=3` keeps this turn and the two before it; the
opponent's turns count too, since the seat decides blocks and payments there),
and `--llm-history 0` / `history_turns=0` turns chat mode off (every decision is
a fresh single turn: system prompt + one user prompt; it uses the `single`
prompts, chat mode uses the `history` prompts, see *Prompt management*). The
history sits between
the system prompt and the current prompt (so the prefix stays stable between
calls): for each kept decision a user message, the action / payment /
choice / mulligan prompt the model saw (legal actions, payment options or choice
options, with the numbering) and an assistant message, its accepted reply as
canonical JSON (`{"action": 3}`). The history prompts are written for *new*
information, because the old information is already in the conversation: the
newest message carries the snapshot of the game now (`state`: turn, hand, CP,
boards) and then the **news** (`news`): the events since this seat's previous
decision (`New events:`; the first decision shows `Recent events:`) and the
printed text of cards that no kept message has explained yet. A kept message is
the same prompt rendered with `past=True`: a one-line header (`[Earlier
decision, turn 3: Main Phase 1. These numbers have expired.]`), its news and its
options, with no snapshot (it is outdated) and no reply-format footer. So an
event or a card text appears once in the conversation; if the message that held
it falls out of the history window or bounds, it is shown again. A payment that
immediately follows its action (same game state) reuses the action's message
(which keeps its snapshot while it is the newest) and only adds the payment
options. Single-turn mode has none of this: every request is self-contained. Actions, payments and engine choices all count, per
seat; rejected replies, corrective retries and failed decisions are not kept,
and the history is dropped when a different game starts (or
`agent.reset_history()`). Past user messages omit the game state, since the
current prompt has the up-to-date one; `--llm-history-state` / `history_state=True` keeps the full state in them too
(roughly a state's worth of tokens per kept decision).

Because the turns are uncapped by default, context growth is bounded by two
safety limits that are independent of the turn window, oldest decisions dropped
first: `--llm-history-max-decisions` / `history_max_decisions` (default 200 per
seat) and `--llm-history-max-chars` / `history_max_chars` (default 100000
characters, about 25k tokens; on Ollama `simulate.py` sizes it to twice
`--ollama-num-ctx` so the system prompt is not pushed out of a small context).
`0` / `None` removes a limit. Langfuse sees the history in each generation's
input and `history_messages` in the trace metadata; `llm.stats["history_decisions"]`
counts the kept decisions. Only the model side changes: the engine still
validates every choice and failures still raise `LLMChoiceError`.

Run it against a local Ollama (model name from `ollama list`; the "XS" Qwen
here is the IQ4_XS quant of Qwen4-35B-A3B):

```bash
ollama pull smtek/Qwen4-35B-A3B:IQ4_XS   # already present locally
python -m crystalvision.simulate 2016_FFVII 2016_FFX --seed 3 --llm 1 \
    --llm-model smtek/Qwen4-35B-A3B:IQ4_XS --max-turns 30
# --ollama-host http://host:11434, --ollama-num-gpu N, --ollama-num-ctx N, --llm-max-calls N
```

On a 24 GB GPU this 32 GB model fails to load with `cudaMalloc failed: out of
memory` at the default offload; `--ollama-num-gpu 16` (or `OLLAMA_NUM_GPU=16`)
loads it (sent per request as `options.num_gpu`; the context window is
`options.num_ctx`, `--ollama-num-ctx`, default 8192), at roughly 10 s per decision. Such errors are reported through
`agent.last_error`; by default that stops the game with `LLMChoiceError`
(CLI exit code 2), and with `--llm-fallback` it plays random moves instead.

Not done: retrieval of rules text (Qdrant) is not used: the prompt carries a
short rules summary pinned to Comprehensive Rules v3.3 plus card text. There is
no async variant, few-shot examples or chain-of-thought mode, and no strength
evaluation beyond smoke runs. Pass/priority and trigger ordering reach the
model as ordinary actions whenever the engine lists them (issue #16).

#### Langfuse tracing and prompt management

The LLM player can record every decision in a self-hosted
[Langfuse](https://langfuse.com) (default `http://localhost:3000`) and read its
system prompt from Langfuse Prompts. The `langfuse` SDK (>= 5.0, pinned in
`poetry.lock`) is a normal dependency of the `simulation` Poetry group
(`poetry install --with simulation`) and is imported directly by
`llm/tracing.py`, like gymnasium or pettingzoo. What is optional is the
*configuration*: **tracing is on by default** (`simulate.py --llm` and
`LLMAgent(...)` both use `default_tracer()` unless told otherwise) and needs
keys. Opt out with `--no-langfuse` or `LLMAgent(model, tracer=False)`
(`LANGFUSE_TRACING_ENABLED=false` also turns it off). Tracing is never
invented: without the keys, when the server is unreachable or rejects them, the
player runs untraced with the local prompt (`simulate.py` prints one line
saying so and how to configure or opt out; the library logs a warning for an
unreachable server or bad keys). A Langfuse error mid-game logs one warning and
switches tracing off; telemetry never ends a game.

Enable it:

1. Install the dependencies: `poetry install --with simulation`.
2. In the Langfuse UI create an organization/project (for example
   `CrystalVision`) and copy its API keys (Project settings, API keys).
3. Provide the standard SDK variables, either exported in the shell or in a
   `.env` file (nothing is hard-coded). `simulate.py` and
   `python -m crystalvision.simulation.llm` load the nearest `.env` found
   walking up from the working directory with python-dotenv (a normal
   `simulation`-group dependency; `.env` is gitignored). Variables already
   exported win over the file, values are never printed, and
   `CRYSTALVISION_LOAD_DOTENV=0` skips the loading. `.worktreeinclude` lists `.env` so new git
   worktrees get a copy of it. The library classes
   (`LLMAgent`, `default_tracer`) do not read files, only the process
   environment, so a script must call `crystalvision.simulation.llm.env.load_env()`
   itself if it wants the same behavior:

| Variable | Meaning |
| --- | --- |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | Project API keys; without both the player runs untraced |
| `LANGFUSE_HOST` (or `LANGFUSE_BASE_URL`) | Server URL, default `http://localhost:3000` |
| `LANGFUSE_TRACING_ENVIRONMENT` | Optional environment label (`dev`, `eval`, ...), read by the SDK |
| `LANGFUSE_TRACING_ENABLED=false` | Force tracing off even with keys set |

```bash
# .env (or export the same names in the shell)
#   LANGFUSE_PUBLIC_KEY=pk-lf-...
#   LANGFUSE_SECRET_KEY=sk-lf-...
python -m crystalvision.simulation.llm --seed-prompts   # check keys, create prompts
python -m crystalvision.simulate 2016_FFVII 2016_FFX --seed 3 --llm 1 \
    --llm-backend claude            # traced; add --no-langfuse to opt out
```

From code: `LLMAgent(model)` is traced when configured (it calls
`default_tracer()`; `tracer=False` opts out and any `Tracer` can be passed). The
repo's tests clear the `LANGFUSE_*` keys (`tests/conftest.py`) and use fakes, so
they never reach the network even if your shell has the variables set;
`tracer.start_session(seed=..., decks=...)` starts a game's Langfuse session and
trace and `tracer.flush()` ends the trace and sends it before the process exits
(`simulate.py` does both).

What is recorded: one trace per game (name `fftcg-game`, one Langfuse session).
Its root observation is opened by the turn-0 mulligan and stays open for the
game; every model decision (`fftcg-mulligan` first, then `fftcg-action`,
`fftcg-payment`, `fftcg-choice`) is an `agent` observation nested under that root,
never a root of its own (input: the
prompt variables; output: the chosen index and its label; metadata: kind, seat, turn,
phase, player names, option count, model, prompt name and source, plus the
chosen action for payments and the header/source for engine choices) with one
LangChain run per attempt, reported by Langfuse's LangChain callback handler
(the handler is passed in the run config): a `ChatPromptTemplate` / chat model /
`StrOutputParser` chain with a `generation` inside (model, invocation parameters
such as `num_gpu`/`num_ctx`, exact messages sent, raw reply, `ERROR` level on
backend errors, the linked prompt version). A corrective retry is a second run in
the same decision and a failed decision marks it, and the game root, `ERROR` before
`LLMChoiceError` is raised. Tags:
`crystalvision`, `fftcg`, `seed:<n>`, `kind:<action|payment|choice|mulligan>`. The
traces contain what the model saw, so the hidden-information policy (reveal
modes) applies to them too: the opponent's hand never appears in the default
`forget` mode. Forced single-option decisions are not asked and so not traced.

Tokens and cost: each `generation` carries `usage_details` as Langfuse wants them
([token & cost tracking](https://langfuse.com/docs/observability/features/token-and-cost-tracking)):
mutually exclusive buckets, so no token is counted twice and `total` is their sum.
LangChain reports the whole prompt in `input_tokens` with the cached part in
`input_token_details`; `llm/usage.py` converts that to the keys below and a
`UsageReporting` mixin on Langfuse's LangChain handler (`LangfuseUsageHandler`) hands them
to the SDK (the SDK's own default names, such as `input_cache_read`, would not match
Langfuse's price definitions).

| `usage_details` key | Tokens |
| --- | --- |
| `input` | prompt tokens that were neither cache reads nor cache writes |
| `output` | completion tokens (minus `output_reasoning_tokens` when reported) |
| `cache_read_input_tokens`, `cache_creation_input_tokens` | Claude models (name contains `claude`/`anthropic`): cache hits / cache writes |
| `input_cached_tokens` | other providers (OpenAI-style): cache hits (e.g. 17,903 prompt tokens with 17,817 cached are stored as `input` 86 + `input_cached_tokens` 17,817) |
| `output_reasoning_tokens` | reasoning/thinking tokens, when the provider breaks them out |
| `total` | sum of the buckets |

Sources: `make_ollama` models report `prompt_eval_count` / `eval_count` (`input` / `output`,
no cache); `ChatClaudeCLI` reports the `claude` CLI's `usage` (fresh input, cache reads and
writes, output) and its `total_cost_usd`. Langfuse infers cost from the generation's `model`
(and the model parameters the handler records) when a matching model definition has prices; it
does not guess token counts. `cost_details` (`{"total": USD}`) is ingested only when the model
reports a real cost, which today is the `claude` CLI; local Ollama models report none. A model
name Langfuse has no definition for (the Qwen build, and recent Claude models on older Langfuse
releases) shows tokens but no inferred cost until you add a model definition in Project
Settings > Models. Independently of Langfuse, `agent.usage.summary()` adds up the same buckets
and cost over all calls, including retries, and `simulate.py` prints it as `LLM usage:`.

Prompt management: every prompt the model sees is a Jinja template file in
`crystalvision/simulation/llm/templates/<mode>/<kind>.j2`; nothing is spelled
out in Python. There are two **modes**, each its own folder of the same seven
prompts, because the two ways of calling the model need different wording:

* `history` (the default chat mode): written for new information, since the old
  is in the conversation. The system prompt explains that earlier decisions'
  numbers have expired and that each message only adds news; only the newest
  user message carries the game-state snapshot and the reply format, with the
  `news` prompt (new events, unseen card text) after it; earlier ones are
  rendered with `past=True` (a header with the turn and decision window, their
  news, the options; no snapshot, no footer); the retry points at "the latest
  options". `state` here is the snapshot only; `events` and `card_text` moved to
  the `news` prompt.
* `single` (`--llm-history 0` / `history_turns=0`): one self-contained request
  per decision; the state, options and reply format are always in the message.

Each can be replaced from Langfuse Prompts by the `production`-labelled
version with the name `crystalvision/<mode>/<kind>` (the `/` makes Langfuse
show the folders `crystalvision/history/` and `crystalvision/single/`); the
file is the fallback when Langfuse is off, has no such prompt, or the fetch
fails or times out (3 s). An agent only fetches its own mode's folder (it never
borrows a prompt from the other one). A Langfuse version that does not parse or
uses a variable the decision does not provide is skipped with a warning (the
local template is used), so a bad edit cannot break a game. The earlier flat
`crystalvision-<kind>` prompts are no longer read; delete them in the UI once
`--seed-prompts` has created the folders.

| Prompt (`<mode>/` folder = file) | Role | Variables |
| --- | --- | --- |
| `system` | system message of every request: rules, reply format | none |
| `state` | the acting seat's view of the game, rendered once per decision and passed to the prompts below as `state` | `turn`, `turn_owner`, `decision`, `combat`, `stack`, `you_summary`, `you_cp`, `you_hand`, `you_board`, `opponent_summary`, `opponent_seen_hand`, `opponent_board` (and, in `single` only, `card_text`, `events`) |
| `news` | `history` only: events since the seat's last decision and card text not yet in the conversation, passed to the prompts below as `news` | `events`, `card_text` |
| `action` | user message: choose a legal action, reply `{"action": N}` | `state`, `actions`, `last_index` (`history` also: `news`, `past`, `turn`, `decision`) |
| `payment` | user message: choose how to pay, reply `{"payment": N}` | `state`, `action`, `options`, `last_index` (`history` also: `news`, `past`, `turn`, `decision`) |
| `choice` | user message: mid-effect choice (target, search, discard, ...), reply `{"choice": N}` | `state`, `header`, `source`, `options`, `last_index` (`history` also: `news`, `past`, `turn`, `decision`) |
| `mulligan` | user message at turn 0: keep or mulligan the opening hand, reply `{"mulligan": N}` (no `state`: the game has not started) | `going`, `hand`, `card_text`, `options`, `last_index` (`history` also: `past`) |
| `retry` | corrective user message after an unusable reply | `key`, `last_index`, `state` (unused by the local files) |

The state is its own prompt so it can be tuned separately (for example ordered
for prompt caching): `state_variables(game, seat)` formats plain facts from the
engine (each a text block; optional ones such as `combat`, `stack`,
`opponent_seen_hand`, `card_text`, `events` are empty strings), the `state`
template arranges them, and the rendered text is passed as the `state` variable
of `action`, `payment`, `choice` and `retry` (empty in a remembered `past`
message; rendered once per decision; it
shows up as its own `fftcg-state` run in the trace and the trace metadata names
`state_prompt_version`). The local `retry` template does not repeat it (the
history already holds it) but a Langfuse version may. It is subject to the
reveal mode (`describe_state` renders the local `history/state` file, for tests and debugging).
`actions` / `options` the numbered `[N] ...` list, `action` the
label of the action being paid for, `header` / `source` the engine's question
and the asking card (`source` may be empty), `last_index` the highest valid
number and `key` the reply key (`action`, `payment`, `choice` or `mulligan`). Local files
and Langfuse versions are LangChain `jinja2` prompt templates (rendered in
LangChain's sandbox; a missing variable is an error), so a decision reads the same
wherever its template came from. Use plain `{{variable}}` placeholders in the Langfuse
editor; `{% if source %}...{% endif %}` also works (see `choice.j2`).

`--seed-prompts` creates the missing prompts (all 15: 8 in `history`, 7 in `single`) from the
local files as text prompts labelled `production`, tagged `crystalvision`,
`fftcg`, `llm-player`, `mode:<history|single>` and `kind:<kind>`, with the
mode, kind and variable list in the prompt `config`. It never
overwrites ones that exist (edits made in the UI survive); to iterate, create a
new version in the UI and move the `production` label to it, or run
`--update-prompts`, which publishes a new `production` version of every prompt
whose text differs from the local file (so it overwrites UI edits).
`LLMAgent(system_prompt=...)` overrides the system prompt outright. Each
generation links to the Langfuse version of its user template (through the chat
prompt's `metadata["langfuse_prompt"]`, which the callback handler understands; the trace
metadata also names `prompt`, `prompt_mode`, `prompt_version`,
`prompt_source` and `system_prompt_version`), so Langfuse can compare versions.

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
- `rlcard` is imported only by `envs/rlcard.py`. `termcolor` is installed
  because `rlcard` requires it; nothing here uses it.
- `gymnasium` and `pettingzoo` are used by `envs/pettingzoo.py`, and the board
  renderer takes its font from `pettingzoo.classic.rlcard_envs`.
- The engine does not import `simulation/envs/`.

## Which wrapper to use

| | PettingZoo (`envs/pettingzoo.py`) | RLCard (`envs/rlcard.py`) |
| --- | --- | --- |
| Use it for | search, the learning harness, anything new | RLCard's agents and tools (DQN, NFSP, DMC, `env.run`, `tournament`) |
| Action number | position in the current legal list | fixed meaning, the same in every state |
| Paying costs | a policy, or the agent with `action_mode="payment"` | a policy |

For code that needs neither API, use `simulation.engine.Game` directly.

### RLCard environment (issue #88)

```python
import rlcard
import crystalvision.simulation.envs.rlcard  # registers "fftcg"

env = rlcard.make("fftcg", {"seed": 1, "game_decks": ["2016_FFVII", "2016_FFX"]})
state, player = env.reset()
while not env.is_over():
    state, player = env.step(next(iter(state["legal_actions"])))
print(env.get_payoffs())
```

**Config**, besides RLCard's `seed` and `allow_step_back`:

| Key | Default | Meaning |
| --- | --- | --- |
| `game_decks` | required | One deck per seat: a deck name, a list of card codes or a list of `Card`. 50 cards, no Limit Break cards. The three-copy limit is not checked, because official starter decks break it (`engine.decklist.validate_deck` checks it) |
| `game_first_player` | `"random"` | `0`, `1` or `"random"` (drawn on every reset) |
| `game_sub_decisions` | `"heuristic"` | Who pays costs and picks targets, EX Bursts and "you may" (see "Sub-decision selectors"); a key or a `{seat: key}` mapping |
| `game_mulligan_agent` | `None` | Object with `choose_mulligan(game, seat)`; `None` keeps every opening hand |
| `game_rules` | `None` | `GameRules`; `None` is CR v3.3 with a 100-turn limit |
| `game_max_steps` | `5000` | Decisions after which an unfinished game is stopped |
| `game_observation` | `"encoder"` | `"encoder"` (the #122 encoder) or `"info_set"` (the small `info_set_observation` vector) |
| `game_reveal` | `"forget"` | `"persist"` also shows opponent Hand cards the seat legally saw; needs `"info_set"` |
| `game_render_mode`, `game_viewer` | `"rgb_array"`, `None` | As for the PettingZoo wrapper |

**Actions.** An id names a slot: `PlayCard` or `DiscardOne` with Hand slot *h*;
`Attack`, `Block` or `PartyAdd` with Forward *f*; ability *k* of the permanent in
slot *s* of a field zone; and `Pass`, `EndTurn`, `PartyStart`, `PartyDeclare`.
`describe_action_id(id)` says what an id means. An id that is not legal now
raises `ValueError` and leaves the game as it was. A legal action outside the
slots (more than 32 Hand cards or Forwards) raises `RuntimeError`.

**State.** `obs` is a `float32` vector. With `"encoder"` it holds the scalars,
the pooled zones, then a fixed number of rows per zone in slot order
(`OBS_ROWS`); cards beyond those rows are only in `raw_obs`. `raw_obs` is a
readable dict that also has the encoder's own output (`raw_obs["encoding"]`,
which `learning.network.collate` takes). `raw_legal_actions` are the action
objects, and `env.step(action, raw_action=True)` accepts them.

**What a seat sees.** Its own Hand, the cards left in its own deck (sorted, not
in order), public zones and counts. The seat that is not deciding gets no legal
actions. In `action_record` the opponent's plays and discards do not say which
Hand slot they came from, and a party shows once it is declared.
`get_perfect_information()` and `env.action_recorder` hide nothing, so do not
give them to an agent.

**End of the game.** `get_payoffs()` is +1 / -1. A draw, the turn limit and the
step limit give 0 to both; `env.game.truncated` is true only for the step limit.

**Other methods.** Each `reset()` starts a new game seeded from the env's seed,
so the same seed gives the same series of games. `step_back()` (with
`allow_step_back=True`) restores everything, including the RNGs and card-script
effects; it keeps a copy of the game per step, so leave it off when training.
`render()` and `close()` work as in the PettingZoo wrapper. RLCard has no
save/load; use `engine/replay.py`. PettingZoo's `RLCardBase` cannot build this
env, because it passes no decks; use the PettingZoo wrapper instead.

**Not covered.** Payments, targets and mulligans are not agent decisions yet
(#119, Stage B). 2-077L Vincent's special ability can raise an error under
heuristic targeting (#134). Rule and card gaps are the engine's: Limit Break is not
implemented, most cards after Opus IV have no script and play as their printed
cost, power and keywords only, and the audit against the Comprehensive Rules is
#28.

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
    pettingzoo.py  # thin AEC wrapper
    rlcard.py      # RLCard adapter on top of it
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
4. **Effects**: a small interpreter for the subset of card abilities we
   support, resolved through a stack with priority. Start with keywords
   (Brave, Haste, First Strike, Freeze) before full text parsing.
5. **Rules**: implement the official turn structure (Active, Draw, 1st Main, Attack, End), combat steps, damage
   resolution and the win condition.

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
5. A baseline agent for the PettingZoo wrapper. Done.
6. Discord/UI integration (out of scope for the first pass).

## Decisions needed from the owner

- How faithful should card effects be (keywords only vs. full card text)?
- Is the target 1v1 constructed play, draft, or both?
- Should the engine reuse `data/cards.json` as the card source?
- Are there any house rules?
