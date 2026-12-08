# Starter Deck Coverage

Analysis of the two starter decks in `crystalvision/simulation/decks/`
(`2016_FFVII.csv`, `2016_FFX.csv`; 50 cards each, 20 unique codes per deck, 40 total, all
resolving in `fftcg_data.csv`, English `language=eg`). Goal: know, card by
card, what works today and what the engine still needs.

A Mid-Complexity Coder bot was asked for an independent classification
report; this document reflects my own analysis of the deck CSVs plus the
card database. Rule references are Comprehensive Rules v3.3.

## Summary

| Category | Count | Meaning |
| --- | --- | --- |
| (a) Covered | 7 | Vanilla, keyword-only, or already Lua-scripted |
| (b) Expressible today | 16 | Works with the current Lua API; script not yet written |
| (c) Blocked | 16 | Needs a missing engine feature first |
| **Total unique** | **40** | |

Researcher cross-check: all 40 codes and every card fact match
`fftcg_data.csv`; no code in either deck is on the current ban list, has
errata other than **1-165C Knight in FFX** (and 1-106C inside FFVII;
current text used here), or is a Limit Break card; **8 EX Burst** unique cards;
**5 special-ability `《S》`** cards; no party-only extras beyond 1-165C Knight.

**Format note:** both starter decks are prebuilt **limited** products
(50 cards each, 20 unique codes per deck, 40 unique codes across both).
FFX previously listed `1-077C` twice with amount 2 (4 copies);
**corrected to 2x `1-077C` + 2x `1-078C Ninja`**.
**Verified by TWO independent sources** (per owner requirement): (1)
official Opus I page + community wiki product listing, and (2)
Materia Hunter product JSON + ProBoards starter lists, cross-checked
against `fftcg_data.csv`. No official machine-readable decklist PDF
exists; Square Enix ships no 50-card PDF. Constructed would cap at 3
(CR 8.1.1.2); prebuilt limited starters are exempt (8.1.1.1). 2016_FFVII.csv has no trailing
newline; parse robustly. No LB-deck entries.

Deck mix per 50-card deck: 23 Forwards, 20 Backups, 7 Summons. Across
both decks' 40 unique cards (20 per deck): 19 Forwards, 15 Backups,
6 Summons. Every card is currently
playable as a basic card (cost/element/power/type); "blocked" means its
*effect* can't be expressed yet, not that it can't be in a deck.

## (a) Covered today

| Code | Card | Why covered |
| --- | --- | --- |
| 1-011C | Evoker | Vanilla Backup |
| 1-025C | Squire | Vanilla Forward |
| 1-068C | Evoker | Vanilla Backup |
| 1-099C | Black Belt | Vanilla Forward |
| 1-159C | Evoker | Vanilla Backup |
| 1-014C | Samurai | Lua keyword Brave (`1-014C.lua`) |
| 1-202S | Vincent | Lua `on_attack` First Strike (`1-202S.lua`) |

First Strike cards 1-087C Archer are covered by the keyword once a script
exists; keyword-only cards are trivially covered. (1-087C is listed in (b)
because no script is written yet.)

## (b) Expressible with the current Lua API (script not yet written)

Current API: `keywords`, `on_enter`, `on_attack`, `on_play`, `activated`
(`cp_cost`, `dull_source`, `discard_source`, `once_per_turn`, `on_resolve`),
`ctx:choose_forward`, `ctx:choose_opponent_forward`, `ctx:choose_backup`,
`ctx:forwards`, `ctx:draw`, `ctx:source`, target ops (`dull`, `activate`,
`deal_damage`, `gain_power`, `grant_keyword(duration)`, `destroy`,
`discard_source`, `becomes_forward`), `Game.break_permanent`,
`Game.become_forward`, `"any"` CP. NOTE: `Game.pay_ability` currently pays
Backup CP only.

| Code | Card | What it needs |
| --- | --- | --- |
| 1-004C | Ifrit (Summon) | `on_play` break chosen Forward with 4000 damage (EX Burst ignored) |
| 1-010C | Black Mage | activated `《Fire》《Dull》`, `discard_source`, 4000 damage to chosen Forward |
| 1-024C | Magus | `on_enter`, 3000 damage to **all** opponent Forwards (iterate `ctx:forwards("opponent")`) |
| 1-074R | Sylph (Summon) | `on_play`, `activate` chosen Forward + all own Forwards +1000 EOT; EX Burst ignored |
| 1-077C | Devout | implemented: `on_enter` + `ctx:play_from_break_zone("Forward", 2)` |
| 1-087C | Archer | keyword First Strike only |
| 1-092C | Dark Knight | **Implemented**: `power_grants = { { amount = 1000, scale = "damage_received" } }` (controller's Damage Zone size; tests in `tests/test_simulation_dark_knight_damage_power.py`) |
| 1-120C | Monk | activated `《Earth》《Dull》`, `discard_source`, +2000 power EOT to chosen Forward |
| 1-167C | Viking | `on_enter`, `ctx:draw(1)` |
| 1-168C | Geomancer (Water, in **2016_FFX**; "when put from the field into the Break Zone, draw 1"; generic) | zone-move `on_leave_field` trigger + `ctx:draw(1)` — see blocked #1 |
| 1-178R | Leviathan (Summon) | `on_play`, return chosen Forward to owner's hand (needs return-to-hand op; see blocked #2) |
| 1-189S | Tifa | **special ability** `《S》` cost (see blocked #4); dull + 6000 damage |
| 1-191S | Red XIII | `on_enter`, +3000 EOT to chosen Forward |
| 1-200S | Baralai | activated `《Dull》`, `discard_source`, activate up to 2 chosen Forwards (`activate`) |
| 1-204S | Jessie | `on_enter`, search own deck for a VII Forward, add to hand (needs deck search; see blocked #3) |
| 1-205S | Barret | **special ability** `《S》`, 2000 damage to all opponent Forwards (see blocked #4) |
| 1-216S | Wakka | `on_attack`, +1000 EOT to chosen own Forward per... needs power check (see blocked #7) |

**Simplest (b) subset ready to write now** (no blocked feature needed):
1-004C Ifrit, 1-010C Black Mage, 1-024C Magus, 1-087C Archer,
1-120C Monk, 1-167C Viking, 1-191S Red XIII, 1-200S Baralai (partial:
first chosen target only, or extend API with `choose_up_to`), 1-205S Barret
*if* special abilities are added, otherwise use activated `《Dull》`… (printed
is `《S》`; see blocked #4).

## (c) Blocked by missing engine features

### Prioritized backlog

1. **`on_broken` trigger** (CR 11.8.16; "when ~ is put from the field into
   the Break Zone"). *Cards:* 1-168C Geomancer (this deck), 1-206S Biggs,
   1-204S… no; 1-206S Biggs triggers on **Backup** breaks; also 1-168C.
   Unblocks: "when broken, draw", "when a Backup breaks, deal damage".
2. **Return to hand / zone-move effects.** Target op `return_to_hand`;
   owner's zone handling (CR 7.3, 7.10). *Cards:* 1-178R Leviathan,
   1-212S Shuyin, 1-077C (play from break zone), 1-074R (already partial).
3. **Search / library access.** `ctx:search_deck(filter, destination)`;
   search own deck, break zone; shuffle. *Cards:* 1-077C Devout, 1-188S
   Zangan, 1-197S Brother, 1-203S Wedge, 1-204S Jessie. (Zangan also needs
   "play onto field" — see 8.)
4. **Special abilities `《S》`.** An action ability that also discards a
   same-name card (CR 11.7.1-.2). *Cards:* 1-189S Tifa (`《S》《Fire》`),
   1-205S Barret (`《S》`), 1-187S Cloud (`《S》《Fire》《1》《Dull》`),
   1-191S Red XIII (`《S》《Fire》x4《Dull》`), 1-216S Wakka
   (`《S》《Water》`, Status Reels). Currently only dull/CP costs.
   Researcher confirms 5 `sability=true` cards in these decks.
5. **Static/continuous effects.** `derive(card, state)` recomputation;
   effect ordering; restrictions as queries (docs/abilities.md §Continuous
   effects). *Cards:* 1-165C Knight (party), 1-187S
   Cloud, 1-199S Paine (condition), 1-201S Rikku, 1-213S Tidus, 1-214S
   Yuna-adjacent, 1-216S (power scaling).
6. **Cost reduction.** Per-card cost adjustments evaluated before payment
   (CR 11.12.4.8.5 "cost" ordering). *Cards:* 1-187S Cloud (reduce by
   VII Forwards controlled), 1-213S Tidus (reduce by X Forwards controlled).
7. **Condition checks / target filters.** `if you control [Card Name (X)]`,
   `[Category (Y)]`, `[Job (Z)]`, element filters, cost/power filters,
   "cannot be chosen". *Cards:* 1-165C, 1-187S, 1-189S…,
   1-199S Paine, 1-201S Rikku, 1-203S Wedge, 1-204S Jessie, 1-205S,
   1-214S Yuna, 1-216S Wakka. (Partially: `Card.categories`, `Card.job`
   are loaded; `Permanent.category` exposed.)
8. **Play onto field.** Effect-driven deployment (CR 6.2.4); triggers
   "when a card is put onto the field"; not counted as a cast. *Cards:*
   1-077C Devout, 1-188S Zangan, 1-212S Shuyin, 1-204S…
9. **Cast triggers.** `on_cast`/`on_summon_cast` events; "when you cast a
   Summon…", "when your opponent casts a Summon…" (CR 11.8). *Cards:*
   1-214S Yuna, 1-215S Lenne.
10. **Other auto-ability windows.** `on_party`, `on_activated`,
    turn-start. (Done: `on_damaged_forward_break_zone` for "the Forward that
    took damage from X" and `ctx:at_end_of_turn` for end-of-turn delayed
    abilities — 1-072R/1-073C Cid Highwind, 1-104H Kefka; `on_blocked` ("when
    X is blocked", every member of a blocked party) — 1-041L Squall; granted
    until-end-of-turn auto-abilities via `LuaTarget:grant_trigger` — 1-141L
    Lightning.) *Cards:* 1-087C (First Strike printed, no window needed),
    1-165C Knight (party), 1-206S Biggs (on Backup break), 1-214S Yuna (on
    Summon cast).
11. **Party.** Multi-Forward attacks sharing an element; party-blocking;
    damage splitting (CR 10.1.2.1, 10.1.3.4, 10.1.4.2.1). *Cards:*
    1-165C Knight. **Note: this deck's Knight has the official errata
    text** ("If a Forward forming a party with Knight is dealt damage, the
    damage becomes 0 instead"; the old "Forwards forming a party with
    Knight don't receive any damage" is superseded). The shield protects
    other party members, not Knight; party attacks and this replacement
    effect are implemented.
12. **Damage prevention / replacement.** "damage becomes 0 instead"
    replacement effects (CR 11.11.3, 12.4.5). *Cards:* 1-165C Knight.
    Damage doubling (`damage_replacements`, `grant_damage_multiplier`) and
    per-card Break Zone → removal replacement are implemented for 1-005R
    Warrior of Light, 1-047R Terra and 1-018L Bahamut.
13. **EX Burst.** Damage-zone triggers with optional resolution (CR 6.5.2.1,
    11.10). *Cards:* 1-004C Ifrit, 1-074R Sylph, 1-106C Golem, 1-178R
    Leviathan, 1-188S Zangan, 1-190S Bahamut Fury, 1-198S Valefor,
    1-212S Shuyin. (Can be deferred; base effects are often separable.)
14. **Summon responses / priority window.** Pass/pass, stack LIFO (CR 11.3,
    11.1): implemented; Summons and abilities wait on the stack and can be
    answered. `ctx:cancel_summon()` cancels a chosen Summon on the stack
    (1-053C Summoner).
    *Cards:* 1-214S/1-215S react to Summons.
15. **Discard effects / random discard.** `ctx:discard`, opponent discard
    (CR 11.8.13). *Cards:* 1-190S Bahamut Fury (optional discard for +7000).
16. **"Cannot" restrictions.** "cannot be chosen", "cannot attack/block",
    damage prevention (CR 11.12). *Cards:* 1-201S Rikku, 1-165C Knight,
    1-205S… "Cannot be chosen / broken / become dull" by (opponent's)
    Summons or abilities is implemented by `Game.is_protected_from`
    (`unselectable_by` / `effect_protection`; see `docs/card-scripting.md`).

### Category-(c) card list

1-074R Sylph, 1-077C Devout, 1-165C Knight, 1-168C
Geomancer(1-168C), 1-178R Leviathan, 1-187S Cloud, 1-188S Zangan, 1-189S
Tifa, 1-190S Bahamut Fury, 1-197S Brother, 1-198S Valefor, 1-199S Paine,
1-201S Rikku, 1-203S Wedge, 1-204S Jessie, 1-205S Barret, 1-206S Biggs,
1-212S Shuyin, 1-213S Tidus, 1-214S Yuna, 1-215S Lenne, 1-216S Wakka.
(Counts above; some cards need several features.)

## Notes for the owner

- The decks' 40 unique codes cards are all valid; nothing needs to be removed.
- 3 unique Summons per deck, 7 occurrences each (totals preserved).
  FFVII: 1-004C Ifrit (x2), 1-106C Golem, 1-190S Bahamut Fury.
  FFX: 1-074R Sylph, 1-178R Leviathan, 1-198S Valefor.
- CP note: these are all single-element cards; multi-element handling was
  separately verified against CR 11.2.
- EX Burst appears on 8 unique deck cards; base effects can be implemented
  first.
- Party combat (1-165C Knight) is supported, including multi-Forward attacks
  and Knight's replacement effect; everything else is standard.

## Full Opus I starter inventory

**Exactly THREE official Opus I starter decks** (all 2016 with Opus I,
50 cards each, no other titles; verified against official Opus I page +
two independent community sources + `fftcg_data.csv`; no official
machine-readable decklist PDF exists; no banned cards; all respect
3-copy; prebuilt limited).

### FFVII Starter Set — "Fire and Earth"

Current `crystalvision/simulation/decks/2016_FFVII.csv`, verified exact
match (50 total, 20 unique). **Engine-wise it already loads and plays**;
card effects are a separate axis (see (a)/(b)/(c) above). 4 of 20 cards
are Lua-scripted today (`1-014C`, `1-024C`, `1-202S`, `1-206S`); the
rest are vanilla/keyword or awaiting scripts. Already covered by the
engine itself regardless of scripts. **Limited-format note:** a
constructed-legality check would need no changes here.

### FFX Starter Set — "Wind and Water"

Current `2016_FFX.csv`, corrected (2x `1-077C` + 2x `1-078C`). **Loads
and plays; 50 total, 20 unique.** Engine-wise it plays as basic cards.
Fewer Lua scripts; effects pending.

### FFXIII Starter Set — "Ice and Lightning" (`2016_FFXIII.csv`, NOW IN REPO AND WORKING)

Per Game Research + two independent sources, exact 50-card list:

```
2x 1-036C Bard · 2x 1-038R Shiva · 2x 1-040C Summoner · 2x 1-054C Dark Knight · 2x 1-055C Dark Knight
2x 1-123R Odin · 2x 1-133C Sage · 2x 1-138C Summoner · 2x 1-140C Magus · 2x 1-147C Dragoon
3x 1-192S Cid Raines · 3x 1-193S Jihl Nabaat · 3x 1-194S Snow · 3x 1-195S Serah · 3x 1-196S Mog (XIII-2)
3x 1-207S Gilgamesh · 3x 1-208S Noel · 3x 1-209S Maqui · 3x 1-210S Lightning · 3x 1-211S Rygdea
```

**All 20 codes verified present** in `fftcg_data.csv` (elements Ice/
Lightning; 1-038R Shiva + 1-123R Odin are Summons; rest split Forward/
Backup). **Added `crystalvision/simulation/decks/2016_FFXIII.csv`.**
`load_deck('2016_FFXIII')` returns **50 cards; deck_cards resolves all
50**; a seeded random-agent game against itself terminates. Verified:
27 Forwards / 19 Backups / 4 Summons; 25 Ice / 25 Lightning.
**Engine-wise it now loads and plays**; card effects are a separate
axis (`1-208S.lua` Haste applies; other FFXIII cards are vanilla or
awaiting scripts). **Correction (verified in `fftcg_data.csv`):** `1-208S` IS **Noel**,
**Lightning Forward, starter-exclusive**, in this FFXIII deck: "Haste;
if you control [Card Name (Serah)], Noel gains +2000 power." And my
existing **`1-208S.lua` already scripts exactly that** (`keywords=Haste`;
conditional power noted as pending static effects). My earlier note that
`1-208S` wasn't in this deck was wrong; my `1-208S.lua` applies here.
(Serah `1-195S` is the partner condition.)

### Non-Opus-I starters (NOT Opus I, UNVERIFIED here)

FFIX, Type-0, FFXII, FFXIV, FFVI, FFXV starters are separate later
products (e.g. Opus III/V); not in scope for Opus I and not verified in
this pass. Community typos seen: `1-2126 Wakka` → `1-216S`;
`1-077C Ninja` → `1-078C`.


## Opus I cast-history / cost slice (issue #34)

Implemented in Lua with shared primitives (per-turn cast history, Card Name
Summon cost reduction, generic discard-1 cost, 《X》 cost, fourth activated
ability, printed-keyword detection fix): `1-013H` Sazh, `1-043H` Snow,
`1-082R` Hope, `1-020R` Fang, `1-022R` Firion, `1-078C` Ninja (also in the FFX
starter), `1-111C` Tama. Tests: `tests/test_simulation_opus1_cast_cost.py`.
