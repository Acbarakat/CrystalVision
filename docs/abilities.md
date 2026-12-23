# FFTCG Ability Layer: Rules Reference

Implementation spec for card abilities, from the Game Research bot based on
Comprehensive Rules v3.3 (effective 2026-08-07). Rule numbers refer to that
document. Card text comes from `fftcg_data.csv` English rows.

Notation in card text: `《火》` = 1 Fire CP, `《1》` = 1 generic CP,
`《ダル》` = dull icon.

## Ability classes

| Class | Behaviour |
| --- | --- |
| Field (static) | Ongoing, never on the stack, applies while the card is in the stated zone (11.9.1). Recompute, never "resolve" (11.9.2). |
| Auto | Trigger + effect (11.8.2). Triggers when the event happens but does nothing yet (11.8.7); placed on the stack at the next priority, turn player's first, resolved LIFO. **Trigger ordering (CR 11.8.7, verified):** after rule processes are clean, the turn player places all their triggered auto-abilities in any order, then the non-turn player places all theirs in any order; only then is priority assigned. The controller orders only their own triggers; nothing can interrupt placement; because the stack resolves LIFO, opponent-controlled triggers resolve first, and a player's ordering reverses within their block. After placement the turn player may add more (11.1.5, respond 11.1.6); no-legal-target triggers are removed immediately (11.8.4); conditions/targets re-checked at resolution (11.8.13, 11.11.2). Ongoing-effect ordering is separate (11.12.4.8-.13). Rule processes run first; triggers aren't re-checked until placed; conditions + targets re-checked at resolution (cancelled if all illegal); no-target triggers removed immediately (11.8.4); `you may` chosen at resolution (11.8.14); Characters can't be interrupted (11.4.1); no Summons in End Phase (9.5.1.1); Active/Draw have no priority (9.1.1.2/9.2.1.2); First Strike splits damage and defers triggers, with no responses between first-strike and normal damage (15.2.3); First Strike triggers placed after all damage (15.2.3.3); one occurrence = one trigger, N simultaneous = N triggers (11.8.6); **EX Burst is NOT a stack trigger** — all damage first, then EX Bursts in placement order, can't respond, separate ordering (11.10, 6.5.2.1); zone-move reads source info just before leaving; source leaving doesn't cancel a placed trigger (11.8.16, 11.5.4); replacement effects first (11.12.5). |
| Action | `cost: effect` (11.6.2). Costs are paid simultaneously and locked, then it goes on the stack. |
| Special | Action ability that also discards a same-name card (11.7.1). A first scripted Special ability is modeled by Jihl Nabaat (1-193S). |

Damage-revealed EX Bursts are resolved immediately outside the stack: finish
the damage batch, then resolve optional EX Bursts in reveal order. Summons use
their complete `on_play` effect; Characters use only their `on_ex_burst`
script. The `Game.ex_burst_selector` hook lets a caller decline an optional
Burst. The custom `--showdown` mode disables the Burst revealed on the lethal
damage point; normal games keep the official default.

Two managers are enough: a static recompute pass and a trigger queue feeding
one stack.

## Timing windows

Per-turn event order:

```
ACTIVE_PHASE_START -> DRAW -> MAIN_PHASE_START (1) -> ATTACK_PHASE_START
-> ATTACK_DECLARED -> BLOCK_DECLARED -> DAMAGE_DEALT
-> MAIN_PHASE_START (2) -> END_PHASE_START -> END_OF_TURN
```

- Active/Draw: no priority (9.1.1.2, 9.2.1.2); triggers wait for Main 1.
- Main phase start: triggers placed before the turn player gets priority.
- `ATTACK_DECLARED`: after the attacker is chosen and dulled (unless Brave);
  "when X attacks" sees it dull.
- `BLOCK_DECLARED`: once the blocker is blocking (10.1.3.2).
- `DAMAGE_DEALT`: after all battle damage; First Strike damage triggers wait
  until normal damage is done too.
- `ENTER_FIELD`: a Character is already on the field when cast finishes; its
  ETB goes on the stack and can be responded to (11.4.7). Also fires on
  deployment by an effect (6.2.4), not on control change (6.2.6.1).
- `LEAVE_FIELD`/`BREAK`: zone-move triggers; "when broken" resolves after the
  source is in the Break Zone (11.5.4).
- End phase: triggers, priority, no Summons/action abilities (9.5.1.1), then
  discard to five, then simultaneously remove field damage and expire
  "until end of turn" effects.

Before handing out priority: run rule processes, place pending triggers,
repeat until stable (12.3, 11.1.3-.4). Both pass with a non-empty stack:
resolve top. Both pass with an empty stack: end the step/phase.

Engine (`Game._settle_triggers`, `Game._place_triggers`): the turn player's
pending auto-abilities are placed first, then the non-turn player's, grouped
by controller whatever event each came from (Game Research, CR 11.8.7). Each
player's own order comes from `Game.trigger_order_selector(game, controller,
triggers)` (positions into `triggers`, first placed resolves last; asked only
for two or more, `None` keeps trigger order), applied with
`AbilityResolver.order_own_triggers`. The pygame UI asks the human and
`llm.attach_choices` asks the model. Auto-abilities triggered while placing
(for example by a target choice) are placed in the next pass, still before
priority. Combat damage and a player's damage with its EX Bursts hold every
trigger until they finish (`Game._holding_triggers`, 15.2.3.3, 6.5.2.1).

## Targeting

- Targets are chosen at declaration and locked (11.3.3, 11.6.5, 11.8.9).
  See "Target declaration and responses" below for how the engine does it.
- "Choose" needs at least one legal target to play/activate. An auto-ability
  with no legal target still triggers but is removed immediately (11.8.4),
  with all of its effects (a "draw 1, then choose 1 Forward" ability draws
  nothing), and nobody can respond. The engine finds this while declaring:
  a required choice (not "up to") with no legal target and no target chosen
  at all (`TargetDeclaration.no_legal_target`). "Choose up to N" is a legal
  choice of zero, so it is still placed. "Select" never removes anything.
- At resolution: all targets illegal -> whole effect cancelled (11.11.2);
  some legal -> applies only to the legal ones (11.11.2.1).
- "All"/"each": no choice; evaluate the set at resolution.
- Unqualified "Forward" means any Forward on either field.
- Nothing can choose itself.

## Target declaration and responses

A "choose" is declared when a Summon is cast or an ability is used or placed,
not when it resolves, so the opponent sees the target and gets priority to
respond (11.1.6) before it resolves; the response resolves first (LIFO,
11.11.1). Example: a Summon that deals 5000 damage to a 1000-power Forward
can be answered with a +6000 power effect on that Forward, which resolves
first, so the Forward survives.

- `Game.declare_targets` runs the Lua handler once on a copy of the game
  (`engine/clone.py`) in recording mode as the object is put on the stack.
  Every `ctx:choose_*` / `choose_target(s)` goes through the usual target
  selectors (human UI, agents, LLM), which are shown the real game, and the
  chosen permanents are recorded in call order as a `TargetDeclaration`.
  The copy is then thrown away, so nothing else happens. The declaration is
  stored on the `StackObject` (`StackObject.targets`; the UI stack line and
  the LLM observation show it), "when chosen" triggers fire at this point,
  and the log says `... chooses <target>`.
- Resolution replays the declaration and never asks again (11.11.2). A
  declared target is valid only while it is still on the field, still matches
  the printed filter and can still be chosen: a target that left the field
  (a card that returns is a new card, 7.4), changed controller, or gained
  "cannot be chosen" in response is invalid. If the declared target of a
  single-target effect is invalid the whole effect is cancelled and a Summon
  still goes to the Break Zone (11.3.9, 11.11.10); with several targets the
  effect applies to those still valid (11.11.2.1). It never picks another.
- Only scripts that call a `choose_*` target helper are declared (checked
  once per script, `CardScript.chooses_targets`). Outside `Game.apply`
  (direct engine calls in tests) nothing goes on a stack, so the effect
  chooses as it resolves, as before.
- "Select" effects (`keep_one_forward_each_player`, searches, discards,
  "you may") are decided on resolution (11.11.5.1) and are not declared.
  The declaration run uses plain defaults for them, so the player is not
  asked twice.
- Auto-abilities declare their targets when placed on the stack (11.8.9).
  EX Bursts do not use the stack (11.10) and choose as they resolve.
- Known limits: a trigger or effect that picks a second target after the
  first target's effect changed the board is declared against the copy's
  board, and a target created by the effect itself while declaring cannot be
  declared (it is chosen on resolution). A handler that errors while
  declaring falls back to choosing on resolution. If every target of a
  multi-choice effect is invalid, the clauses that need no target still run.

## Activated abilities

- Only the player with priority, only in Main or Attack phases (9.3.1.7),
  never in the End phase, never while a Character is being cast.
- Cost is everything before the colon; paid simultaneously, then locked.
  If it cannot be completed, rewind everything (11.6.3, 14.1).
- Dull icon on a Forward/Backup requires control since turn start or Haste
  (11.6.2.2). Monsters are exempt. A Backup enters dull, so it cannot pay a
  dull cost until the next Active Phase.
- An ability with no dull icon can be used the turn the card is played.

## Continuous effects

- Field abilities apply immediately, including to the card that entered.
- Ongoing effects from resolved abilities only affect cards present at
  resolution; field abilities affect cards that arrive later (11.12.4).
- Apply order: control -> text -> type/job -> other -> power; dependencies
  before dependents, otherwise timestamps (11.12.4.6-.13).
- Engine shape: continuous power bonuses are derived by `Game.power_of` over
  field sources and queried before block legality, combat damage, damage
  prevention and break checks. Never store continuous power as mutable state.
- Restrictions are queries, not flags ("cannot attack/block/be chosen").
- Loop-changing keywords: Brave, Haste, First Strike, Freeze.

## First card subset (15 cards)

| Code | Card | Mechanism |
| --- | --- | --- |
| 1-167C | Viking | ETB, no target: draw 1 |
| 1-031C | Chemist | ETB with target: dull a Forward |
| 1-021H | Firion | ETB + 4000 damage + break check |
| 2-032C | Bard | ETB set effect: dull all opponent Backups |
| 2-003C | Ward | Attack trigger: +3000 power EOT |
| 1-113C | Delita | Block trigger: +2000 power EOT |
| 1-179H | Leila | Damage-dealt trigger: draw 1 |
| 1-019C | Chocobo Chick | Action ability: `《火》《ダル》` activate a Fire Backup |
| 5-021R | Mutsuki | Action ability: `《1》《ダル》` deal 1000 damage |
| 2-010C | Warrior | Action ability without dull icon: usable on entry |
| 1-049C | Time Mage | Action ability: restriction "cannot attack this turn" |
| 1-014C | Samurai | Keyword static: Brave |
| 3-139C | Knight | Calculated power from Backup count |
| 2-022H | Luneth | Field ability granting Haste to Jobs |
| 3-053C | Ranger | Targeting restriction (cannot be chosen) |

## Explicit engine assumptions

1. "Choose up to N": 0..N at declaration, invalid ones dropped at
   resolution, no effect if none remain.
2. Targets are locked when the ability is placed on the stack.
3. Auto-ability whose required "choose" has no legal target is removed as
   it would be placed (logged), never a stack object; "up to N" is placed.
4. One `DAMAGE_DEALT` event per (source, target) pair, queued after the whole
   damage step.
5. "Broken" means only damage >= power or power <= 0; a card put in the Break
   Zone by an effect is not "broken".
6. A Character's ETB can be responded to.
7. Casting a Character cannot be interrupted; the response window opens after
   it enters.
8. Field abilities apply before any ETB resolves.
9. Granted keywords are re-derived, not copied; they vanish with the source.
10. "Cannot be chosen" filters "choose" targets only, not "all"/"each".
11. Set effects ("all Backups") are computed at resolution.
12. A Backup that entered this turn is dull and cannot pay a dull cost.
13. Static Haste also waives the dull-icon control-since-turn-start rule.
14. Failed costs rewind the whole activation; nothing triggers.
15. Priority windows should be modelled as pass/pass even when nobody can
    act, so Summons slot in later without rewriting the phase machine.

## Opus I engine additions

Lua effects can filter Forward choices by controller, cost, damage, dullness
or activity, and Backup choices by controller and cost. The context can
recover a Character from the Break Zone, search by name/type/category, remove
the deck's top card, play an eligible Summon for no cost, and freeze other
Forwards. Up to three activations per card are supported, including a minimum
controller damage condition, Backup sacrifice costs and same-name Special
discards across printings. New block and opponent-damage events cover the
corresponding trigger windows. Combat and effect damage pass through common
prevention hooks for Gordon's next damage shield and Minwu's below-power
prevention. Card-specific rule hooks implement Cosmos/Chaos' Light/Dark and
CP exceptions, Ultimecia's entry dulling, and the cost reductions on Alma,
Cloud, Lightning and Tidus.

Targeting and effect protection is one shared query,
`Game.is_protected_from`, covering "cannot be chosen", "cannot be broken" and
"cannot become dull" with Summon/ability/either sources, opponent-only rows,
grants to another Card Name or card type you control, and a temporary
"cannot be chosen this turn" grant (Auron, Dajh, Serah, Terra, Aerith,
Zidane, Guy). An opponent Summon cost increase (Terra) applies before the
caster's own Summon cost reductions. See `docs/card-scripting.md`.

The engine now supports party attacks, a simplified replacement hook for
Knight's party damage prevention, and activation windows for abilities used
while attacking or blocking. Damage records its dealer, so printed and granted
"double the damage" replacements (Warrior of Light, Terra), "the Forward that
took damage from X" triggers (Cid Highwind), a per-card "remove from the game
instead of the Break Zone this turn" replacement (Bahamut) and "at the end of
the turn" delayed abilities (Kefka) are shared primitives; see
`docs/card-scripting.md`. It still lacks general replacement effects beyond
these hooks, a full player-choice UI for
searches and multi-target effects.
Scripts depending on those mechanics must be treated as incomplete until those
shared rules are implemented.

### Cast history and non-CP costs (1-013H, 1-043H, 1-082R, 1-020R, 1-022R, 1-078C, 1-111C)

- "If you have cast [Card Name (X)] this turn": `Game.cast_this_turn(player, name)`,
  exposed to Lua as `ctx:cast_this_turn(name)`. Only Summons are cast; the
  record is per controller and pruned at the end phase.
- "The cost required to cast [Card Name (X)] is reduced by N (it cannot become 0)":
  `summon_cost_reduction = { card_name = "X", amount = N, floor = 1 }`.
- "Discard 1 card from your hand" as an activation cost: `discard_cost = true`
  (`Payment.cost_discard`, any card, distinct from CP/Special discards).
- 《X》 cost: `x_cost = true`; `ctx:x_value()` is the extra CP paid.
- Up to four activated abilities per Character (`activated`..`activated4`).
- Printed keywords are read from keyword paragraphs only, not from sentences
  such as "gains First Strike until the end of the turn" (the one rule for
  every card; see `docs/card-scripting.md` "Printed keywords").

## Opus I triggers/misc additions (issue #34)

- **Blocked trigger.** `CardBlocked` carries every attacking Forward
  (`attackers`); `on_block` fires for the blocker and `on_blocked` for each
  blocked attacker, including every member of a blocked party (1-041L Squall).
- **Summon cancel.** `ctx:cancel_summon()` removes one chosen Summon from the
  stack without resolving it and puts it into its caster's Break Zone;
  `ctx:summons_on_stack()` gates "Choose 1 Summon" abilities so they are only
  offered while a Summon is on the stack (1-053C Summoner).
- **Opponent plays from hand.** `ctx:play_from_hand(..., scope = "opponent")`
  lets the opponent choose (and decline, when optional) a card from their own
  hand; it enters under their control (1-060H Leon).
- **Divided damage.** `ctx:divide_damage(targets, total, unit)` asks
  `Game.damage_division_selector` for one amount per chosen target; each must
  be a positive multiple of `unit` and the amounts must sum to `total`. Damage
  is dealt simultaneously; the headless default spreads units round-robin
  (1-085R Yuffie).
- **Search -> remove, return self.** `ctx:search_remove_card_name(name)` and
  `ctx:return_source_to_field(dull)` (only while the source card is still in
  its Break Zone; it enters as a new object) (1-093H Vanille).
- **Threshold keyword.** `conditional_keywords` rows accept `min_damage`
  (1-098R Gabranth). Keywords its text only *grants* (Special, threshold,
  "gains") are never read as printed: see "Printed keywords" in
  `docs/card-scripting.md` (Squall, Lightning, Gabranth).
- **Job and Element queries.** `Game.has_job` honours `all_jobs = true`
  while the card is on the field with its abilities (1-081R Bartz).
  `opponent_elements = { exclude = {...} }` adds the current Elements of the
  opponent's Characters in `Game.elements_of`; Backups produce CP of their
  current Elements (1-103C Kimahri).
- **Granted abilities.** `LuaTarget:grant_trigger(event, fn)` grants an
  auto-ability until end of turn (1-141L Lightning).
  `LuaTarget:gain_special_abilities_of(target, free_once)` copies the target
  card's Special Abilities until end of turn as `granted:<ability id>`
  actions; with `free_once` every cost is waived and the group can be used
  once (1-102H Kimahri). Both show as applied effects and are removed by the
  end-of-turn cleanup or when abilities are lost.

## Opus III rules additions (issue #36)

- **Modes and locked sets are declared.** "Select 1 of the following" on an
  auto-ability or Summon is chosen when it goes on the stack (11.8.10) and
  shown with the targets; "all the Forwards you control gain ..." from an
  auto-ability affects only the cards there when it triggered (11.12.4.2).
  The engine locks that set when the trigger is placed on the stack, which
  is the same moment unless another trigger is placed first.
- **Party blocks** (union per member, 15.1.1.9.6): "if <this> forms a
  party, that party cannot be blocked" (3-054C), "cannot be blocked by a
  Forward of cost N or more" granted by a field card (3-057R Seven), and
  printed restrictions only while the card has its abilities (3-111H) are
  all checked per member.
- **Must attack** (3-091C, same `must_attack` flag as 2-072C): passing the
  Attack Declaration is illegal too while such a Forward can still attack;
  other attacks may come first.
- **State-triggered abilities** (11.8.18, 3-142H) are checked with the rule
  processes before trigger placement, go on the stack once until they
  resolve and recheck their condition on resolution.
- **Light/Dark Summons.** The one-Light/Dark limit is about Characters on
  the field; a Light or Dark Summon can be cast while you control a
  Light/Dark Character (3-145L, 3-147L reduce their cost for that case).
- **Field costs** (paid with the rest of the cost, 11.6.3): put 1 Forward
  into the Break Zone (the damage uses its last-known power, 3-013R), dull
  1 active named Character (3-023C), remove this card from the game
  (3-063H), discard a named card (3-118H). A Backup dulled for CP cannot
  also pay these costs.

