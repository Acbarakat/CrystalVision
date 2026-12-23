# Card Scripting: Lua vs Python DSL

Decision notes for implementing individual card abilities. This is a first
recommendation, not final; the owner should confirm it.

## Options

| Option | What it looks like | Pros | Cons |
| --- | --- | --- | --- |
| Per-card Python handlers | `@register("1-021H")` functions calling engine effects | Full power, pytest-native, type-checked, no new runtime | Card scripts can do anything; no data separation |
| Declarative effect DSL | `Ability(trigger=ENTER_FIELD, effect=[DealDamage(target, 4000)])` | Data-shaped, easy to test/serialize, safe | Complex cards need an escape hatch |
| Lua via `lupa` | Per-card `.lua` scripts executed by a host API | Proven in other TCGs, hot reload, non-Python contributors | Second language + C extension, weak typing, needs sandboxing |
| Hybrid | DSL for common effects, Python handler fallback | Covers most cards declaratively, keeps an escape hatch | Two paths to document |

## Library maintenance (checked 2026-12-05)

| Library | Latest | Last release | Repo activity | Stars | Open issues | License |
| --- | --- | --- | --- | --- | --- | --- |
| lupa | 2.8 | 2026-04-15 | pushed 2026-11-12 | 1.2k | 65 | MIT |
| simpleeval | 1.0.8 | 2026-09-12 | pushed 2026-10-25 | 619 | 27 | MIT |
| asteval | 1.0.10 | 2026-08-21 | pushed 2026-11-25 | 226 | 0 | MIT |
| RestrictedPython | 9.0 | recent | pushed 2026-11-04 | 750 | 15 | ZPL |
| lark | 1.3.1 | 2025-10-27 | pushed 2026-12-04 | 6k | 209 | MIT |
| pydantic | 2.14.4 | 2026-11-19 | pushed 2026-12-05 | 30k | 665 | MIT |

All are actively maintained. `lupa` is the only serious Lua embedding for
Python; `pydantic`/`lark` are the mainstream Python DSL building blocks.
`simpleeval`/`asteval`/`RestrictedPython` only matter if card scripts become
untrusted input (for example LLM-generated or user-authored cards).

## Corpus evidence (fftcg_data.csv, 2026-12-05)

Analysis of the 4340 unique English cards:

- 4318 cards have effect text, but there are **4240 unique text strings**:
  almost every card is unique even after replacing its own name and digits
  (4194 normalized unique texts).
- At clause level: 9924 clauses, **6179 unique**; only 627 clauses appear
  twice or more and only 64 appear ten or more times.
- Effect verbs are broad and combinatorial: `choose` 2635 cards, `break`
  1875, `damage` 1450, `put` 1107, `deal` 887, `dull` 648, `play` 591,
  `search` 511, `draw` 432, `gain` 395, `remove` 365, `return` 332,
  `activate` 288, `discard` 237, `reveal` 219.
- Cards use a median of about three distinct verbs (range 0-9), so most
  effects are compounds, not single actions.

Implication: no scripting language removes the main cost, which is the
breadth of the engine's effect primitives and target/condition machinery.
A pure text-to-DSL parser would cover a small share and still need a handler
for the long tail. The DSL is most valuable as a typed intermediate
representation for the common clause shapes (and for LLM-assisted card-script
generation followed by human review), with Python handlers doing the rest.

## Recommendation

Start with the **hybrid Python DSL**:

1. Typed effect objects (dataclasses or pydantic models) for the common
   patterns: draw, damage, power change, dull/activate, restrictions,
   search, break.
2. A trigger/resolver layer keyed by event windows (see `docs/abilities.md`).
3. Per-card Python handlers registered by card code for the long tail.

Reasons: card scripts stay first-party code, so sandboxing is not the primary
problem; pytest and type checking cover the whole card library; there is no
second language or C extension to build on Windows/Linux; and most of the
first 15 cards are expressible as data.

**P0 fix:** trigger source scoping. Self `on_enter` fires only for the
entering permanent and self `on_attack` only for the attacking permanent;
`on_leave_field`/`on_broken`/`on_backup_broken` are zone-move triggers
(CR 11.8.16), with a source that has already left its zone still able to
trigger its own ability (CR 11.5.4); "when broken" (damage/power break,
CR 15.1.1.3.1-.2) is distinct from "put into the Break Zone"; a global
`global_leave = true` hook covers any own Backup leaving (e.g. Biggs).

**Owner decision (2026-12-05): go with Lua** to keep the engine and card
definitions separate. Implemented so far: `lupa` is in the simulation group,
and card scripts live in `crystalvision/simulation/cards/*.lua`, loaded by
`engine/scripting.py` with hot reload. Scripts declare keywords and simple
event handlers:

```lua
-- 1-142R Lightning
return {
    keywords = { "Haste" },
    on_enter = function(ctx)
        local target = ctx:choose_opponent_forward()
        if target then target:dull() end
    end,
}
```

Activated abilities and Summons are scripted too:

```lua
-- 1-121C Red Mage
return {
    activated = {
        cp_cost = { "Lightning" },
        dull_source = true,
        on_resolve = function(ctx) ... end,
    },
}
```

The Lua context exposes `choose_forward`, `choose_opponent_forward`,
`choose_backup`, `draw`, and `source`; targets expose `dull`, `activate`,
`deal_damage`, `gain_power`, `grant_keyword` and `destroy`. Scripted cards
include Brave/Haste/First Strike examples plus Lightning (ETB dull), Sephiroth
(ETB break), Garland (attack power), Vincent (attack First Strike), Geomancer
(ETB Brave), Red Mage (activated Haste), Odin (Summon: break a Forward) and
Apkallu (Monster ETB draw). Scripts are first-party code and are not
sandboxed yet.

The Dependency updates bot had reviewed the alternatives and ranked the
Python DSL first; its risk notes still apply to the Lua path:
pydantic v2 (or stdlib dataclasses) for effect data, interpreted by the engine,
with trusted per-card Python handlers as escape hatches; Lark only if a custom
text syntax is wanted. It warned that `lupa` is a C extension bundling
Lua/LuaJIT (source builds need a compiler and the right Lua library, and Lua
versions differ), and that Lua sandboxing is not automatic: strip
`os`/`io`/`package`/`debug`, disable bytecode, restrict metatables, cap
memory/CPU/instructions, and never expose raw mutable engine objects.
`RestrictedPython`, `asteval` and `simpleeval` are not security boundaries;
for untrusted card scripts prefer data-only effects, trusted handlers, or
isolated processes/containers.

## Current Lua API additions

The context now also supports filtered Forward and Backup choices, card name,
named-alternative, type/category, and Job deck searches, Break Zone recovery,
opponent discard, mandatory and optional discard, deck-top removal, free
Summon play, and freezing other Forwards. `play_card_from_deck` searches +
plays matching cards; `search_play_forwards_distinct_elements` offers up to N
matching cost-N Forwards with distinct printed Elements. `play_from_break_zone(kind,
max_cost, dull)` chooses 1 Forward (or any Character) of cost `max_cost` or
less from the controller's own Break Zone and plays it via `deploy_card`
(entry triggers run; it entered this turn). Duplicate-name and second
Light/Dark cards are not offered; the choice is required when a legal card
exists and does nothing otherwise. `is_my_turn()` backs "only during your
turn" activation conditions. Targets expose
`prevent_break`, `prevent_next_damage`, `set_power` and `has_element`. Forward
filters accept `damaged`, `dull` or `active`; Backup filters accept minimum
and maximum cost. Unless a caller supplies choice callbacks, selectors use the
first legal choice. That deterministic default is for headless simulation and
does not model player choice strategy.

**Printed target filters.** `ctx:choose_target(spec)` returns one target or
`nil`; `ctx:choose_targets(spec)` returns a Lua array (`ctx:all_matching(spec)` takes the same spec for printed
"all the ..." effects: no choice, so no cannot-be-chosen filtering, 1-080H
Bartz). `spec` keys are all
optional: `kind` (`Forward`/`Backup`/`Monster`/`Character`, default
Character), `scope` (`mine`/`opponent`/`all`), `element` (string or list,
any-of, derived through `Game.elements_of`), `min_cost`/`max_cost`
(inclusive), `dull` (`true` dull, `false` active), `attacking`/`blocking`,
`name`/`exclude_name` (Card Name), `job`, `category`, `exclude_self`
("other than X"), `count` (default 1) and `up_to`. Unlike the older
`choose_*` helpers, the source card is choosable unless `exclude_self` is set,
matching printed text (1-019C Chocobo Chick may choose itself). The legacy
`choose_forward*`/`choose_backup*`/`choose_character` helpers behave the same
way: they never exclude the source ("choose 1 Forward" may pick the Forward
whose ability this is, e.g. 1-191S Red XIII). A script whose printed text says
"other than X"/"another" must use `choose_target`/`choose_targets` with
`exclude_self = true` (see 1-064R Aerith). Without
`up_to` the controller must choose `min(count, legal)` targets; with `up_to`
zero is legal. No legal target means no chooser call and an empty result.
`ctx:has_target(spec)` is true when `spec` has a legal (not "cannot be chosen") target; scripts use it in an activated ability's `condition` so a printed "Choose ..." cost is not offered with nothing to choose (PR-001 Sephiroth).
Single required picks use `target_selector`; multi or optional picks use
`AbilityResolver.multi_target_selector(game, controller, source, refs,
min_count, max_count)`, defaulting to `sequential_target_selection` (repeated
`target_selector` picks; `None` stops once the minimum is met, so headless
play takes the first legal targets). Every pick is validated: a ref outside
the legal set, a repeat, a wrong count or declining a required pick raises
`ValueError`. The human Pygame seat gets a toggle list with a **Done** row.

**Deck search is not always automatic or always allowed to fail.** Single-card
searches first filter to cards matching printed name/names, type, category,
job, cost, Element, zone, and subsequent-action restrictions where the card
specifies them. `Game.search_choice_selector(game, controller, source,
matching_cards, requirement, required) -> Card | None` receives only proper
matching cards + printed requirement + source + controller; it returns which
card to find or `None` for **choose not to find**. Printed **“you may
search”** also requires separate `ctx:may()`; **“you may search up to N”**
can choose fewer or none; **“search for 1 X”** can still choose not to find
when matching X is in the main deck **unless** printed text requires finding
it. CR ver.3.3 §15.1.1.8.2 permits failure to find matching cards;
§15.1.1.8.3 requires finding specified number for effects such as **“search
for 1 card”** when possible; §15.1.1.8.1 forbids searching when subsequent
actions can't be performed. `required` preserves that distinction. The
controller can choose which matching printing/card to take; no automatic
“first proper card” grab. Matches are revealed/set aside, the main deck is
shuffled on find **or** no find, then printed instructions resolve. Built-in
human Pygame `choice_agent=None` uses a matching-card picker with **Choose not
to find** when permitted; automated/caller controllers retain hooks +
deterministic first-legal fallback. Printed per-card restrictions not listed
above remain card-script checks; verify printed `you may` separately from
`you may search up to`.

Scripts may declare `activated`, `activated2`, `activated3` and `activated4`
to expose multiple abilities on one Character (1-022R Firion has four); the original `activated` identifier
remains stable. `min_controller_damage` declares a minimum damage-zone count.
`sacrifice_backup` adds a Backup sacrificed as an activation cost; Special
discard costs match a same-name card across printings.
`discard_cost = true` adds a generic "discard 1 card from your hand" cost: the
payer picks any hand card (`Payment.cost_discard`), which cannot also be a CP
discard or Special discard (1-078C Ninja). `x_cost = true` is a 《X》 cost: the
payment spends any number of CP beyond the fixed `cp_cost` and the handler
reads it with `ctx:x_value()` (1-111C Tama plays a Character of cost X or less);
headless payment enumeration offers X from 0 to the highest hand cost, while
explicit payments may declare any X.

**Cast history.** The engine records every Summon cast (from hand or by an
effect) per controller for the current turn (`Game.cast_history`, pruned in the
end phase). `ctx:cast_this_turn("Brynhildr")` is true when the ability's
controller cast a Summon with that Card Name this turn (all printings, case
insensitive); `ctx:cast_this_turn()` matches any Summon (1-013H Sazh, 1-043H
Snow, 1-082R Hope). `summon_cost_reduction` also accepts `card_name` (alongside
`element`); its `floor = 1` encodes "it cannot become 0" (1-020R Fang reduces
[Card Name (Bahamut)] by 2). Printed keywords follow the one rule in
"Printed keywords" below.

An activated ability may set `window` to restrict when it can be used.
Omitting `window` makes an ordinary action/Special ability: the turn player
can use it in Main Phases and the Attack Phase, and **either** player can use
it in the attack and block response steps. `window = "attack_declaration"`
restricts it to while an attack is in progress: attack response, block
response and the damage step (1-209S Maqui). `window = "block_response"` restricts it to after
a blocker is declared (block response and the damage step), for abilities
usable while blocking or while blocked (1-194S Snow "while Snow is blocking",
1-112R Delita "Forward blocking Delita"). Each script's `condition` narrows
its source further. The combat helpers only see Forwards still on the field:
`source_is_attacker`, `has_attacking_element` and `attacking_forward` count
on-field attacking members (party members included), while `source_is_blocker`,
`has_blocker`, `is_blocking` and `blocking_forward` are false or nil once the
blocker has left the field, even though the engine still records that the
attack was blocked. `turn_only = true` encodes "You can only use this ability during
your turn" (1-128R Gilgamesh, 1-181H Onion Knight); such abilities are never
offered to the non-turn player. Printed `《S》` abilities must set
`special_discard = true`, and a printed `《ダル》` icon must set `dull_source`.
Window abilities can still declare `dull_source`, `special_discard`,
`sacrifice_backup` and `condition`. The Lua context also exposes
`is_party_attack`, `source_is_attacker`, `source_is_blocker`, `has_blocker`,
`attacking_forward`, `party_members` (every on-field member of the
attacking party, 1-075C/1-076C Chocobo), `blocking_forward`,
`has_attacking_element`, `choose_element` and targets expose `set_named_element`. The
`on_attack_phase_start` handler fires once for the turn player when the Attack
Phase begins (1-173C Mime). A script can set `party_damage_zero = true` to
prevent damage to the *other* Forwards in a party with it (1-165C/1-166C
Knight). A script can set `party_any_element = true` to explicitly permit
mixed-Element parties. Printed any-Element, matching-Job, or matching-Category
exceptions are also recognized. Party attacks require shared Element unless
such an exception applies. They themselves are declared with the engine
`PartyAttack` action and can be detected in `on_attack` through `is_party_attack`.

`power_grants` declares continuous power bonuses filtered by element or job.
Its `scale` field supports `backups`, `other_forwards` and `self` for
source-dependent bonuses, and `control_name` can gate a grant on another card. The engine derives these values through `Game.power_of`, which is used
for combat, damage prevention and break checks. `gained_elements` adds static
elements to the scripted permanent while it is on the field. The context also
supports `remove_all_forwards_from_game`, `put_top_card_on_bottom`, and targets
support `remove_from_game`. Cards with `replace_break_zone_with_removal = true`
can replace Character moves to the Break Zone through the optional-effect
selector.

**Damage replacement, damage tracking and delayed effects (issue #34).**
Damage now carries its dealer: `Game.deal_damage(permanent, amount,
source=None)` takes the dealing Character, a party (sequence of Characters)
or a Summon/`None`. Target `deal_damage` passes the ability's source (damage
from a Character's ability is dealt by that Character); battle damage passes
the attacker, the party members or the blocker.

- `damage_replacements = { { multiplier = 2, min_cost = 4 } }` is a printed
  "If X deals damage to a Forward [of cost N or more], double the damage
  instead" (1-005R Warrior of Light). `target:grant_damage_multiplier(mult,
  min_cost, duration)` grants the same replacement until end of turn (1-047R
  Terra's Magic Charge) and is listed in applied effects. Both apply only to
  Forward targets while the dealer is on the field with its abilities, once
  per replacement (CR 11.12.5.5); a party's damage is doubled as one attack
  (CR 15.1.1.9.1). Receiving-side "becomes 0" replacements (Gordon, Minwu,
  Knight) are applied first (CR 11.12.5.7: the damaged card's controller
  orders replacements; prevention first never deals more damage).
- `target:remove_instead_of_break_zone()` marks a permanent: if it is put
  from the field into the Break Zone this turn (broken or otherwise), it is
  removed from the game instead (1-018L Bahamut). It is mandatory, applies
  before the optional `replace_break_zone_with_removal` hook, and does not
  follow the card to a new object.
- `on_damaged_forward_break_zone(ctx)` is the trigger "When the Forward that
  took damage from X is put from the field into the Break Zone on the same
  turn" (1-072R/1-073C Cid Highwind). The engine records every damage event a
  Forward actually took (`Permanent.damaged_by`, cleared at end of turn); the
  trigger goes on the stack for X's controller when such a Forward reaches
  the Break Zone. X must be on the field then, except that a source broken
  in the same rule-process pass still sees the move (rule processes break
  simultaneously, CR 11.1.3). Removal or return to hand does not trigger it.
- `ctx:at_end_of_turn(function(ctx) ... end)` generates an "At the end of the
  turn, ..." delayed auto-ability (CR 11.8.17) resolved at the start of the
  End Phase, before the hand-size discard and before damage and
  until-end-of-turn effects are removed (CR 9.5.1.1-.3), even if its source
  left the field. Triggers it causes resolve in that End Phase. Targets
  captured in the closure stop being affected once they leave the field
  (`target:destroy()` and `target:is_on_field()` check this, CR 11.8.17.3;
  1-104H Kefka).

The Lua layer remains trusted first-party code, and these additions do not
change the sandboxing limitations above.

## Targeting and effect protection (issue #34)

`Game.is_protected_from(permanent, effect, source, controller)` is the one
query behind "cannot be chosen" (`effect="choose"`, applied by
`filter_target_refs` to every Lua choice), "cannot be broken" (`"break"`,
checked by `LuaTarget.destroy`) and "cannot become dull" (`"dull"`, checked
by `LuaTarget.dull`). `source` is the Summon card or ability source and
`controller` the player whose Summon/ability it is. Rows come from two script
tables, read on unsuppressed permanents controlled by the protected
permanent's controller:

```lua
unselectable_by = {        -- "cannot be chosen"
    { kind = "summon", opponent = true },                   -- 1-046H Terra
    { kind = "any", opponent = true, target_name = "Sazh" }, -- 1-017R Dajh
},
effect_protection = {      -- "cannot be broken" / "cannot become dull"
    { effect = "break", target_type = "Backup", kind = "any", opponent = true },
    { effect = "dull", kind = "any", opponent = true },     -- 1-097H Guy
},
```

`kind` is `summon`, `ability` or `any` (default); `opponent = true` limits
the row to the opponent's Summons/abilities (an unknown controller never
matches); `control_name` is an "if you control [Card Name]" gate; and
`target_name` (Card Name) / `target_type` (`Forward`/`Backup`/`Monster`)
protect other Characters you control instead of the source. Without either
target field the row protects only its source. A temporary
`grant_keyword("Cannot Be Chosen")` (`abilities.CANNOT_BE_CHOSEN`) blocks
every Summon and ability, including its controller's, until it expires
(1-064R Aerith). Protection from breaking does not stop the card from being
chosen; rule breaks (damage, field limits) are not Summons or abilities.

`summon_cost_increase = { amount = 1, scope = "opponent" }` (scope
`opponent`, `mine` or `all`) raises the total cost of Summons cast by that
scope while its source is on the field with abilities (1-046H Terra). It is
applied before the caster's `summon_cost_reduction` and its floor.

Terra's temporary First Strike is a grant (`grant_keyword`), not a printed
keyword; see "Printed keywords" below.

## Printed keywords (issue #34)

`abilities.has_keyword(permanent, keyword, turn, game)` is the only keyword
query the rules use. A keyword applies when any of these holds, in order:

1. a temporary grant is active (`LuaTarget:grant_keyword`, until its expiry);
2. the card's script lists it in `keywords = { ... }`;
3. a `conditional_keywords` row of the card's own script is met
   (`control_name`, `min_damage`, ...);
4. a `static_keyword_grants` row of another unsuppressed permanent grants it;
5. it is a **printed** keyword: `Card.has_keyword` finds it in a keyword
   paragraph of the card text.

A keyword paragraph is a paragraph (split on `[[br]]`, newlines or `<br />`,
with inline HTML such as `<p>` stripped) that consists only of keyword names
(Haste, Brave, First Strike, Back Attack), optionally followed by reminder
text in parentheses. A keyword named inside an ability sentence ("Squall gains
First Strike until the end of the turn", "if you have received 6 points of
damage or more, Gabranth gains Brave") is never printed; the script grants it
through steps 1-4 only while its condition holds. Abilities being lost
(`abilities_suppressed_turn`) removes every keyword.

This applies to scripted and unscripted cards alike, so no per-card opt-in is
needed. A script's `keywords` list must only name printed keywords; it is a
declaration, not an override. Audit (integration of issue #34, whole
`fftcg_data.csv`, 4340 codes): every keyword a script declares is also a
printed keyword paragraph, no printed keyword is lost relative to a plain
text search (the only paragraphs that search found and the parser initially
missed were `<p>`-wrapped rows such as 3-114C and 20-038H, now handled), and
no matched keyword paragraph carries trailing sentence text, so no granted or
conditional keyword is read as printed.

## Opus I triggers/misc API (issue #34)

- `on_blocked = function(ctx)`: "When X is blocked" (each blocked attacking
  Forward, party members included). `on_block` remains "when X blocks".
- `ctx:summons_on_stack()` / `ctx:cancel_summon()`: "Choose 1 Summon. Cancel
  its effect." The controller picks via `search_choice_selector` when more
  than one Summon is on the stack (default: the topmost).
- `ctx:play_from_hand(kind, element, max_cost, dull, name, optional, scope)`:
  `scope = "opponent"` makes the opponent the chooser and player.
- `ctx:divide_damage(targets, total, unit)` with
  `Game.damage_division_selector(game, controller, source, permanents, total,
  unit) -> amounts`.
- `ctx:search_remove_card_name(name)`, `ctx:return_source_to_field(dull)`.
- Script data: `conditional_keywords = { { keyword = "Brave", min_damage = 6 } }`,
  `all_jobs = true`,
  `opponent_elements = { exclude = { "Light", "Dark" } }`.
- `target:grant_trigger("attack", fn)` grants "gains 'When X attacks, ...'"
  until end of turn; `fn` runs as that printed handler with the holder as
  source.
- `target:gain_special_abilities_of(other, free_once)`: copied Specials are
  offered as `granted:<original ability id>` actions; conditions, windows,
  `turn_only` and `min_controller_damage` still apply, and `free_once`
  waives all costs (CP, Special discard, dull, sacrifice, put-into-Break-Zone)
  for a single use.

## Opus III API (issue #36)

**Declarative specs.** One spec language is shared by `choose_target(s)`,
`all_matching`, `count`, `condition`, `select_target(s)`, `search`,
`select_cards`, `cards`, `has_card` and the script data below
(`abilities.permanent_matches` / `card_matches` / `count_matching` /
`condition_met`). Beyond the keys listed above it takes `any_of` (list of
alternative specs), `exclude_element`, `cost` (list of exact costs, 3-037H),
`name` as a list or `"A|B"`, `zone` (`hand`/`break_zone`/`removed_from_game`
for card specs), `min`/`max` (condition bounds), `distinct = "element"`
(count distinct Elements, 3-079H), `turn = "mine"/"opponent"`,
`control_name` and `min_source_jobs` (3-065L Bartz). `choose_target` keeps
every key of its spec (`damaged`, `any_of`, ...); only `count` is forced to 1.
Script data tables are converted once at load (`CardScript.spec`,
`scripting.lua_to_python`).

**Context helpers.**

- Choices declared on the stack: `ctx:choose_mode(options)` ("select 1 of
  the following" on an auto-ability or Summon, 11.8.10; returns 1-based),
  `ctx:all_matching{..., snapshot = true}` (the set is locked when the
  object goes on the stack, 11.12.4.2; resolution returns those still on
  the field and matching) and `choose_targets{..., slots = true}` (a gone
  target keeps its position as `false`, so "1 of them 6000, 1 of them 4000"
  amounts follow choice order, 3-016H).
- Resolution-time selects (never declared, no "when chosen"):
  `ctx:select_option(options)`, `ctx:select_number(scope)` (0 up to the
  highest Forward cost + 1, 3-112H), `ctx:select_target(s){..., chooser =
  "opponent"}` (3-087H, 3-123R), `ctx:select_cards(spec)`,
  `ctx:cards(spec)` (every match, no choice), `ctx:reveal_hand_select_discard(scope)`
  (3-056H). All use `Game.option_selector(game, player, source, options) ->
  index` or the target/search selectors.
- `ctx:may_pay(cost, scope)`: "you may pay <cost>"; the scoped player picks
  a payment or declines through `Game.cp_payment_selector(game, player,
  source, cost, payments) -> Payment | None` (3-030L, 3-045R).
- Chosen-by triggers: `on_chosen_by_opponent` / `on_forwards_chosen_by_opponent`
  with `ctx:chooser()`, `ctx:chooser_is_summon()` and
  `ctx:cancel_chooser_effect()` (3-045R, 3-088L).
- Stack: `ctx:has_stack_ability{special = true, auto = true}` /
  `ctx:cancel_stack_ability(spec)` (3-057R Snakebite; chosen on resolution).
- Zones: `ctx:reveal_top(n)` + `ctx:count_cards(cards, spec)` +
  `ctx:put_cards_on_bottom(cards)`, `ctx:hand_to_bottom()`,
  `ctx:play_card(card, dull)`, `ctx:cast_free(card)`,
  `ctx:cast_summon_from_hand{max_cost}`, `ctx:play_from_hand_spec(spec)`
  (skips `no_effect_play_from_hand` cards), `ctx:put_card_in_break_zone`,
  `ctx:remove_card_from_game`, `ctx:remove_top_card_from_game`,
  `ctx:controller_damage()`, `ctx:entered_from()`, `ctx:sacrificed_power()`.
- Targets: `damage()`, `cost()`, `card()`, `same_as(other)`,
  `in_break_zone()`, `put_in_break_zone()`, `put_on_top_of_deck()`,
  `has_action_ability()`, `lose_keyword(k)`, `skip_next_activation()`
  (3-111H; not Freeze), `destroy()` (returns whether it broke).

**Script data.**

- Handlers: `on_attack2` (a second, separate attack trigger, 3-030L),
  `on_opponent_receive_damage`, `on_main_phase_1_start`,
  `on_character_enter` with `character_enter_filter` (spec + `scope` +
  `exclude_self`, checked when it would trigger, 3-138H) and
  `summon_cast_scope = "mine"` (only your own Summons, 3-129L).
- `state_trigger = { condition = spec, on_resolve = fn }`: a state-triggered
  auto-ability (11.8.18), checked before priority, placed once until it
  resolves, condition rechecked on resolution (3-142H).
- Activated-ability costs: `sacrifice_forward` ("put 1 Forward into the
  Break Zone", the source included), `remove_source`, `discard_cost =
  "<Card Name>"`, `dull_character = "<Card Name>"` ("dull 1 active ...";
  a Character that entered this turn may be dulled), with matching
  `Payment.sacrifice_forward` / `Payment.dull_character` fields that the
  payment picker, LLM observation and enumerator understand.
- Casting: `cast_cp_from = { element = "Ice" }` (all CP from Backups of that
  Element, no discards, 3-046H), `no_effect_play_from_hand`,
  `cost_reduction = { amount | set_to, condition | control_name }`,
  `play_cost_reduction = { { name, amount, floor } }`.
- Combat: `cannot_be_blocked_by = { { <attacker spec>, blocker_min_cost } }`,
  `party_unblockable`, `cannot_party`, `must_attack`, `attack_limit =
  { amount, condition }`.
- Static: `damage_modifiers = { { amount, turn, from, scope } }` (signed,
  folded with other modifiers), `also_named`, `jobs_of_my_forwards`,
  `unselectable_by` rows (`kind = "backup"`, `target_type`, `if_active`,
  `if_dull`), `power_grants` rows with `job`/`element`/`card_name`/
  `exclude_self`/`condition`/`scale = "count"` + `count`,
  `no_active_phase_activate`.

No card code is hard-coded in `engine/`; every Opus III behaviour is one of
these generic keys or helpers.

## Applied-effect provenance (issue #69)

Hovering a permanent lists every effect currently applied to it, with the
source card (name and code) and its duration. `Game.applied_effects(permanent)`
is the single enumeration behind that list **and** behind `Game.power_of`,
granted keywords (`static_keyword_grants`, `temporary_keyword_active`) and the
named Element, so the UI can never disagree with the rules. Each row is an
`AppliedEffect` (`engine/state.py`): `kind` (`power`, `override`, `keyword`,
`element`, `other`), signed `amount` or `value`, `source_name`/`source_code`/
`source_controller`, `duration` (`continuous`, `end_of_turn`, `until_turn`,
`permanent`), `expires_turn`, `applied_turn`, `ability` and an optional
`basis` for scaled grants (`"1000 x 3 Backups"`).

Rules for script and engine authors:

- **Continuous grants** (`power_grants`, `static_grants`) are derived on every
  read from the sources currently in play, one row per source instance (two
  Lebreaus give two rows). Nothing is stored, so they vanish when the source
  leaves, breaks or loses its abilities.
- **Temporary effects must record their source and expiry.** Mutate
  temporary fields only through the `LuaTarget` helpers (`gain_power`,
  `set_power`, `grant_keyword`, `set_named_element`, `prevent_break`,
  `prevent_next_damage`, `set_attack_limit`/`allow_attack_twice`,
  `force_block`, `suppress_abilities`, `becomes_forward`): each appends a
  provenance record via `LuaTarget._provenance`. A new temporary field or
  helper must do the same, add a row in `Game.applied_effects` derived from
  the field, and be pruned by `Game._prune_effect_records` in the same
  end-of-turn cleanup that clears the field. Get targets from
  `ctx:source()`/`ctx:_wrap_target()` (not a bare `LuaTarget(...)`) so the
  source is known.
- The engine fields stay authoritative: rows are produced from the fields and
  only *attributed* by records, so an effect applied without provenance shows
  as an unattributed row (amounts still sum to `power_of`) rather than being
  hidden, and a stale record can never produce a row.
- **Not applied effects:** printed keywords/Elements, a card's own
  `gained_elements`/`conditional_keywords`, and status (damage, dull,
  frozen, entered/attacked turn, once-per-turn use). `freeze` is status.
- Privacy: the hover names a source only while its card sits in a zone the
  viewer may inspect (`FFTCGRender.hover_identity_visible`); otherwise the
  row reads `Hidden source`.
