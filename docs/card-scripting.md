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
`engine/scripting.py` with hot reload. With the compiled engine, most of them also run
as numbers instead of Lua, which is made from the same file
([Speed](speed.md#games-on-the-block)). Scripts declare keywords and simple event
handlers:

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

## Reprints: one script per card (issue #68)

**Rule: a new printing of a scripted card is an alias entry, not a new
`.lua` file.** Never copy a script to a reprint's code.

The card data writes a reprint as a slash code field,
`<printing>/<original>`. Examples: `8-017C/1-023R` (an Opus VIII reprint),
`Re-008C/1-007R` (Legacy Collection) and `11-062R/PR-055` (a promo pair).
Each code is either a printing (left of a pair) or an original (right of a
pair), never both. So every family is one original plus its reprints.

- **Canonical card = the original printing** (the right-hand code). Its script
  is `<original>.lua`: every family that was scripted before this change was
  already filed this way, so nothing was renamed. `engine/reprints.py`
  (`ReprintIndex`) maps every printing to its canonical code.
- **Where aliases come from:** the slash pairs in the card data, read at load
  time. Add a pair the data does not encode to
  `engine/reprint_aliases.json` (`{"aliases": {"<printing>": "<canonical>"}}`).
  Identity never comes from name matching.
- **Scripts:** every `LuaCardRegistry` query (`get`, `keywords`, `handler`,
  `activated`, `activations`, and the code-keyed `state_trigger_codes`,
  `forward_keyword_losses` and `party_keyword_grants`) resolves a reprint
  code to the canonical script. Activated ability ids keep the canonical
  prefix (`2-099L:lua-activated` on a `Re-122L`). `reload()` rebuilds the
  alias index as well as the scripts (cached by file mtime), so hot reload
  picks up edits to either. A second script under a reprint code raises
  `ScriptError`.
- **Printing override (rare):** if a printing's text really differs in
  effect, not just in templating, its own script may set
  `printing_override = true`. Say why in the script header, and add a test.
  Setting the flag on a canonical code is an error.
- **Card database:** `CardDatabase` has one `Card` per printing code. The raw
  slash field still resolves, to the left-hand printing. `Card.code` is the
  printed code: deck lists, logs, replays and art (`data/thumb/<code>_eg.jpg`,
  full-res `data/img/<code>_eg.jpg`) follow it. Set and rarity also follow
  the printing; rarity is taken from the number, per CR 5.2.5.1. Name, text,
  cost, power and the other gameplay fields come from the canonical row, so
  either code plays identically. `Card.rules_code` is the canonical code;
  use it, not `code`, when engine code must recognise a specific card (the
  polarity table and the Mime 1-173C check do). `Card.numbers` lists every
  number the physical card bears: both, for a dual-number reprint.
- **Deck copy limit** (`engine/decklist.py`: `deck_problems`,
  `validate_deck`): "the same card" means the same card *number* (CR 5.2.5.1).
  A constructed deck holds at most three cards bearing any one number
  (CR 8.1.1.2), counted per number across printings. So 2x `1-023R` +
  2x `8-017C` is illegal, while two different Brynhildr numbers count
  separately. Limited decks have no cap. The generic icon (`multicard`,
  `Card.generic`) only lifts the one-per-name **field** limit (5.2.2.1,
  7.7.3), not the deck limit, and is unrelated to reprint identity.
- **Full-art variants** share their code (extra rows differing only in
  `is_fullart`/`image_type`), so they are the same `Card`. No alias is
  needed.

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

- Choices declared on the stack: `ctx:select_mode(labels)` ("select 1 of
  the following" on an auto-ability or Summon, 11.8.10; see Opus II API),
  `ctx:all_matching{..., snapshot = true}` (the set is locked when the
  object goes on the stack, 11.12.4.2; resolution returns those still on
  the field and matching) and `choose_targets{..., slots = true}` (a gone
  target keeps its position as `false`, so "1 of them 6000, 1 of them 4000"
  amounts follow choice order, 3-016H).
- Resolution-time selects (never declared, no "when chosen"):
  `ctx:choose_option(labels)` (3-012L, 3-126H), `ctx:select_number(scope)`
  (0 up to the highest Forward cost + 1, 3-112H; `Game.mode_selector`),
  `ctx:select_target(s){..., chooser = "opponent"}` (3-087H, 3-123R),
  `ctx:select_cards(spec)`, `ctx:cards(spec)` (every match, no choice),
  `ctx:reveal_hand_select_discard(scope)` (3-056H). They use
  `Game.mode_selector` or the target/search selectors, and are never asked
  while the effect only declares its targets.
- `ctx:may_pay(cost, scope)`: "you may pay <cost>" (see Opus II API); with
  `scope = "opponent"` the opponent decides and pays through
  `optional_selector` and `effect_payment_selector` (3-030L, 3-045R).
- Chosen-by triggers: `on_chosen_by_opponent` / `on_forwards_chosen_by_opponent`
  with `ctx:chooser()`, `ctx:chosen_by_summon()` and
  `ctx:cancel_chooser_effect()` (3-045R, 3-088L).
- Stack: `ctx:has_stack_ability{special = true, auto = true}` /
  `ctx:cancel_stack_ability(spec)` (3-057R Snakebite; chosen on resolution).
- Zones: `ctx:reveal_top(n)` + `ctx:count_cards(cards, spec)` +
  `ctx:put_cards_on_bottom(cards)`, `ctx:hand_to_bottom_any()` (any number,
  in the order picked; `ctx:hand_to_bottom(n)` is the fixed-count form),
  `ctx:play_card(card, dull)`, `ctx:cast_free(card)`,
  `ctx:cast_summon_from_hand{max_cost}`, `ctx:play_from_hand_spec(spec)`
  (skips `no_effect_play_from_hand` cards), `ctx:put_card_in_break_zone`,
  `ctx:remove_card_from_game`, `ctx:remove_top_card_from_game`,
  `ctx:controller_damage()`, `ctx:entered_from()`, `ctx:sacrificed_power()`.
- Targets: `damage()`, `cost()`, `card()`, `same_as(other)`,
  `in_break_zone()`, `put_in_break_zone()`, `put_on_top_of_deck()`,
  `has_action_ability()`, `remove_keyword(k)`, `skip_next_activation()`
  (3-111H; not Freeze), `destroy()` (returns whether it broke).

**Script data.**

- Handlers: `on_attack_2` (a second, separate attack trigger, 3-030L; see
  Opus II API), `on_opponent_receive_damage`, `on_main_phase_1_start`,
  `on_character_enter` with `character_enter_filter` (spec + `scope` +
  `exclude_self`, checked when it would trigger, 3-138H) and
  `summon_cast_scope = "mine"` (only your own Summons, 3-129L).
- `state_trigger = { condition = spec, on_resolve = fn }`: a state-triggered
  auto-ability (11.8.18), checked with the rule processes before trigger
  placement (`Game._settle_triggers`), placed once until it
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
- Static: `damage_modifiers = { { amount, turn, from, scope } }` (signed
  amounts, each one a damage replacement step applied in the least-damage
  order; `from = "effect"` covers Summon, ability and Special damage,
  `"battle"` battle damage), `also_named`, `jobs_of_my_forwards`,
  `unselectable_by` rows (`kind = "backup"`, `target_type`, `if_active`,
  `if_dull`), `power_grants` rows with `condition` (alongside the Opus II
  keys; `scale = "count"` takes a `CountSpec`, `scale = "hand_cards"` is
  "for each card in your hand", 3-133C), `static_grants` rows with
  `condition` and `card_name = "A|B"`, `no_active_phase_activate`.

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

## Opus II API (issue #35)

Shared primitives added while scripting every `2-*` code. Each is tested on
its own in `tests/test_simulation_opus2_primitives.py`; the card tests live
in `tests/test_simulation_opus2_{fire_ice,wind_earth,lightning_water}.py`.
No card code appears in `engine/`.

**Damage layer.** Every damage event is collected as replacement steps and
the damaged card's controller orders them for the least damage (CR
11.12.5.7; a "becomes 0" step is absorbing). Script data:

- `damage_received = { { effect = "zero"|"halve"|"reduce", ... } }` on the
  receiving side. `target`: `"self"` (default), `"forwards"`,
  `"other_forwards"` or `"characters"` you control; optional filters `job`,
  `name`, `dealer_type` (the dealing Character's type), `kind` (list of
  `"battle"`, `"summon"`, `"ability"`, `"special"`), `while_dull`, and
  `amount` for `reduce`. `halve` rounds up to units of 1000 (2-024R,
  2-037R, 2-126R).
- `damage_dealt = { { effect = "zero", to = "forward"|"player"|"any",
  while_dull } }` on the dealer (2-088C, 2-124H).
- `ctx:add_turn_effect(kind, data)` starts a game-level "this turn"
  effect: `"damage_increase"` (`amount`, every Forward, 2-018C) or
  `"prevent_damage_below_power"` (the controller's Forwards, 2-143R).
  Effects that change a group's information ("cannot attack this turn")
  lock the group at resolution (CR 11.12.4.2) and are per-Forward grants.
- `target:reduce_next_damage(n)` (2-144C), `target:deals_damage_to(other,
  amount)` (the first Character is the dealer, 2-093H),
  `ctx:damage_opponent(n)` (2-015H). `run_lua_effect` takes an
  `effect_kind` (`"special"` for Special abilities) so `kind` filters can
  tell Specials from other abilities.
- `break_zone_at_damage = N` puts the card into the Break Zone (not broken)
  as a rule check once its controller has N damage (2-074C).
  `suppress_ex_burst_damage = { max_cost = N }` limits the existing flag to
  cards of cost N or less (2-118C).

**Attack and block obligations.** `must_block = true` makes the Forward the
required blocker when it can legally block (CR 10.1.3.1.3, 2-129L);
`must_be_blocked = true` removes Pass from the opponent's blocker
declaration while any legal block exists (2-088C); `must_attack = true`
keeps the Attack Phase open until the Forward has attacked, if it can
(10.1.2.1.3, 2-072C). `block_restriction = { min_cost = N }` stops every
Forward of cost N or more from blocking (2-100H); `cannot_block_party =
true` stops the Forward blocking a party (2-124H). The temporary keyword
`"Blocked Only By Cost Or Less"` (`BLOCKED_ONLY_BY_COST_OR_LESS`) limits
blockers to the attacker's cost (2-070R), checked per party member.

**Keywords.** `target:remove_keyword(k)` removes a keyword until end of
turn; a later `grant_keyword` of the same keyword wins (2-040C).
`forwards_lose_keywords = { "Haste" }` removes printed and granted copies
from every Forward while its source is on the field (2-031C).
`party_grants = { "First Strike" }` gives the keyword to the other members
of a party the source attacks in (2-060C). `grant_keyword(k,
"end_of_opponent_turn")` and the grant `"Cannot Be Chosen By Opponent"`
(`CANNOT_BE_CHOSEN_BY_OPPONENT`) back 2-103H; `"Cannot Attack"` as a
grant backs 2-033C. `target:unselectable_by_element(e)` is "cannot be
chosen by Summons or abilities of the named Element this turn" (2-023H).

**Costs.** `pay_only_element = "Fire"` requires every CP of the card's cost
to be that Element (2-007L). `cost_reduction_per_damage = N` (2-081L),
`cost_reduction_per_break_zone = { job, amount }` (per differently named
card of that Job in your Break Zone, 2-109H) and
`character_cost_reduction = { kind, job, amount, floor }` (your matching
Characters, 2-141H) reduce play costs. Activated abilities accept
`dull_named = "Porom"` (dull 1 active Character with that Card Name you
control, chosen with `target_selector` before paying; it may have entered
this turn, 2-015H/2-135H), `sacrifice_named = { "Ormi", "Logos" }` (put one
of each into the Break Zone, 2-096H) and `special_discard_alt = { type =
"Summon", element = "Earth" }` (the Special discard may instead be a card
matching the filter, 2-094H).

**Field locks.** `opponent_no_activate = { kind, min_cost }` keeps the
opponent's matching Characters dull in their Active Phase (2-026L).
`opponent_cannot_use_abilities = true` stops the opponent's Characters
using action and Special abilities while the source is on the field
(2-147L).

**Triggers.**

- `global_enter = { kind = "Backup" }` turns `on_enter` into "when a
  [kind] enters your field" (the source itself included; 2-065L).
  `ctx:entered()` is the entering card and `ctx:entered_from()` its zone
  (`"hand"`, `"deck"`, `"break_zone"`; 2-015H only triggers when not cast
  from hand).
- `on_chosen` fires when the card is chosen by either player's Summon or
  ability; `ctx:chosen_by_summon()` tells which (2-017R).
  `on_ally_chosen_by_opponent` runs on the source for each Character its
  controller controls that the opponent chooses; `ctx:chosen_target()`
  (2-136R). Both resolve immediately, like `on_chosen_by_opponent`.
- `on_attack_2` / `on_block_2` are a second printed auto-ability with the
  same trigger; each goes on the stack as its own trigger (2-078R).
- `global_leave` handlers can read `ctx:left_was_backup()`,
  `ctx:left_broken()`, `ctx:left_cause_kind()` (`"summon"`, `"ability"`,
  ...) and `ctx:left_cause_controller()` (2-041H).

**Choices.**

- `ctx:select_mode(labels, available)` is "Select 1 of the N following
  actions". The mode is declared when the Summon/ability goes on the stack
  and replayed on resolution, like targets. `available` (parallel booleans,
  e.g. `ctx:has_target(spec)`) leaves out modes whose "choose" has no legal
  choice; returns 0 when none is available. `game.mode_selector(game,
  controller, source, labels) -> index` picks (default the first).
- `ctx:choose_option(labels)` is a choice made on resolution (2-087R "Name
  1 Job or 1 Element"); `ctx:name_job()` asks `game.job_selector` among
  every printed Job. Targets gain `gain_job`, `gain_element`,
  `set_named_job`; call `ctx:enforce_field_limits()` after naming Light or
  Dark.
- `ctx:select_permanent(spec, "mine"|"opponent")` is a select (not a
  choose: no target, "cannot be chosen" does not apply) of the chooser's own
  Character (2-041H, 2-044R).
- `ctx:may_pay(cost)`: "you may pay ..." with `optional_selector` and
  `game.effect_payment_selector` (2-078R); false without asking when it
  cannot be paid.
- `return_card_from_break_zone(spec)` and `has_break_zone_card(spec)` take a
  filter table (`type`, `element`, `job`, `name`, `max_cost`); the pick is
  declared on the stack and announced (2-049H). The string form is
  unchanged.
- `play_from_hand(spec)` / `can_play_from_hand(spec)` accept one filter table
  (`kind`, `element`, `exclude_element`, `job`, `name`, `max_cost`, `dull`,
  `optional`, `scope`) as well as the positional form (2-034R).
  `play_summon_from_hand(max_cost)` casts a chosen Summon for free
  (2-128C); `search_summon_cast()` searches a Summon and casts it for free
  or puts it into the Break Zone (2-142R).
- `ctx:hand_to_bottom(n)` puts hand cards on the bottom of the deck in the
  order `game.hand_selector` picks (2-134C).
- `ctx:cancel_summon_targeting_mine()` only offers Summons whose declared
  targets include your Characters (2-080C).
- Selects of total cost: `choose_targets` accepts `max_total_cost` (2-077L).

**Other target helpers.** `card_name()`, `has_name(name)`, `cost()`,
`is_forward()`, `is_backup()`, `is_source()`, and
`double_power_next_turn()` (power doubles from Main Phase 1 of the
controller's next turn until that turn ends, 2-103H).

The LLM seat (`llm/choices.py`) asks the model for the new `mode`, `job`
and `payment` decisions; target declaration shares every selector hook with
the game copy rather than copying it.

## Opus IV notes (issue #37)

Opus IV added no engine or ctx API (`rules.py` and `abilities.py` were frozen
for the #128 state rewrite). Patterns worth reusing:

- **Search and play: offer only playable cards.** `ctx:play_card` refuses a
  name you already control or a second Light/Dark Character, and a searched
  card refused that way is set aside and lost. Such a card is also not a
  legal find (CR 15.1.1.8.1; so is a Backup while you control 5): pass
  `exclude_name` / `exclude_element` in the search spec (4-064L, 4-054L).
  Generic cards are exempt from the name limit.
- **A second "enters the field" ability** of the same card: watch your own
  entry with `character_enter_filter` and `ctx:entered():is_source()`
  (4-054L).
- **"Remove the first, break the other"** roles are assigned on resolution,
  and a lone remaining target takes the first effect (4-114L).
- **A Monster that "also becomes a Forward"** leaves the Monster zone, so
  `kind = "Monster"` filters and counts no longer see it. When a clause
  must, filter Characters by `target:card().card_type` (4-123H Rage,
  4-147H).

Clauses that need a new shared primitive are named in the header comment of
their script (`BLOCKED (not scripted): ...`); cards whose every clause is
blocked have no script.

## Legacy Collection notes (issue #66)

All 200 `Re-*` codes are slash pairs, so none has a script of its own: the
original's script covers both. Behaviour tests enter or cast the `Re-*` code
(`tests/legacy_support.py`, `tests/test_simulation_legacy_*.py`).

- **Categories:** a multi-category row joins them (`DFF &middot; IX`). The
  card database splits them and gives every printing the categories of all
  its rows (13-048H's own row lacks the XII that `Re-079H/13-048H` has).
- **`ctx.game.state.phase`** is a `str` enum, so Lua sees a plain string:
  compare `phase == "main_1"`, not `phase.value`.
- **Copies of a card are one object.** Lua compares two copies as equal, so
  a "take one, bottom the rest" script must compare positions, not cards.
  `add_to_hand`, `play_card` and the other move helpers also act on whichever
  copy they find first, and after a `search` that deletes a second copy
  (issue #136). `draw`, `mill` and the `search_card_*` helpers are safe.
- **Reading a Python dict from Lua** (`once_per_turn_used`) needs
  `python.as_attrgetter(d).get(key)`.
- **A cost reduced to 0** keeps its Element requirement and then has no
  legal payment, so do not add a `cost_reduction` that reaches 0 (14-095H).
- **Art** is looked up by the printed code (`data/img/Re-079H_eg.jpg`).
  `data/` is local-only; without it the renderer draws a placeholder.
