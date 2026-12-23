"""Which way a card's target choices point: harmful, beneficial or unknown.

The heuristic sub-decision selectors (``SeededSelectors(mode="heuristic")``,
issue #119) need to know whether the effect a card is about to apply to its
chosen target hurts that target (damage, break, dull, freeze, bounce, "cannot
block", ...) or helps it (activate, +power, a granted keyword, a protection).
The selector only sees the source card, so the polarity is per printed card.

The table lives in ``target_polarity.json`` next to this module. It is *data*,
not a runtime parse: :func:`build_table` drafts it from the Lua card scripts
(the effect methods called on the value a ``ctx:choose_*`` helper returned)
and :data:`REVIEWED_OVERRIDES` records every entry a human corrected, with the
reason. ``tests/test_simulation_heuristic_selectors.py`` fails when the file
differs from :func:`build_table` or lacks a targeting Opus I-III code, so a new
card cannot silently fall back. Regenerate with::

    python -m crystalvision.simulation.engine.polarity --write

Polarity values:

``"harmful"``
    The effect hurts the chosen permanent: pick the strongest opposing one.
``"beneficial"``
    The effect helps the chosen permanent: pick the strongest own one.
``"mixed"``
    Different choices of the card point both ways (or it is an own-side
    cost/sacrifice): the selector keeps the default.
``"none"``
    No field-permanent choice goes through the target selector (zone or
    mode choices): the selector keeps the default.

``kinds`` lists the permanent kinds the choices range over (``forward``,
``backup``, ``monster`` or ``character`` for any); the EX Burst / "you may"
rule uses it to see whether an opposing legal target exists.
"""

from __future__ import annotations

import argparse
import json
import re
from functools import lru_cache
from pathlib import Path

POLARITIES = ("harmful", "beneficial", "mixed", "none")
TABLE_PATH = Path(__file__).with_name("target_polarity.json")
CARD_DIR = Path(__file__).resolve().parents[1] / "cards"
OPUSES = ("1", "2", "3")

# A script that chooses targets (see ``engine.scripting._CHOOSES_TARGETS``;
# repeated here so the table tools do not import the Lua runtime).
_CHOOSES_TARGETS = re.compile(
    r"choose_(?!element\b|option\b)\w+|select_mode\b"
    r"|return_card_from_break_zone\b|snapshot\s*=\s*true"
)

_HARM_METHODS = frozenset(
    {
        "deal_damage",
        "destroy",
        "dull",
        "freeze",
        "return_to_hand",
        "put_in_break_zone",
        "remove_from_game",
        "remove_keyword",
        "suppress_abilities",
        "put_on_top_of_deck",
        "set_power",
        "force_block",
        "skip_next_activation",
        "mark_delayed_break",
        "remove_instead_of_break_zone",
        "divide_damage",
    }
)
_GOOD_METHODS = frozenset(
    {
        "activate",
        "prevent_break",
        "prevent_next_damage",
        "reduce_next_damage",
        "double_power_next_turn",
        "gain_element",
        "gain_job",
        "gain_special_abilities_of",
        "allow_attack_twice",
        "grant_trigger",
        "grant_damage_multiplier",
        "set_attack_limit",
    }
)
# ``grant_keyword`` is a buff unless the keyword takes an ability away.
_HARMFUL_KEYWORD = re.compile(r"^(cannot (block|attack)|must block|loses)", re.I)

# Entries a human corrected after reading the script (code -> (polarity,
# reason)). Everything else is the drafted classification.
REVIEWED_OVERRIDES: dict[str, tuple[str, str]] = {
    "1-085R": ("harmful", "Divides damage among the chosen Forwards."),
    "1-102H": ("harmful", "Chooses an opposing Forward to copy; no own choice."),
    "1-104H": ("mixed", "Own Forward gets +5000 power, then is broken."),
    "1-110C": ("beneficial", "Own Forward is dulled to gain break protection."),
    "1-090R": ("mixed", "Own Backups are bounced as a cost-like reset."),
    "1-157C": ("mixed", "Own Forward is returned to hand as a cost-like reset."),
    "1-187S": (
        "harmful",
        "Climhazzard deals damage; the +power is on the attacked Forward.",
    ),
    "1-216S": ("mixed", "Attack buffs an own Forward; the Special Ability hurts."),
    "2-051L": ("beneficial", "Own Forward is activated; own Backup is bounced."),
    "2-093H": ("mixed", "Chooses one own and one opposing Forward."),
    "3-016H": ("harmful", "Divides damage among opposing Forwards."),
    "3-043C": ("mixed", "Own-side removal paid for by putting the source away."),
    "3-067R": ("mixed", "Own Forward is returned to hand as a cost-like reset."),
    "1-133C": ("none", "Chooses a Break Zone card, not a field permanent."),
    "2-095R": ("none", "Chooses a Break Zone card, not a field permanent."),
    "3-012L": ("none", "Mode/option choice only; buffs are not chosen targets."),
    "3-100L": ("none", "Affects all Characters; no target choice."),
    "3-129L": ("none", "Affects all own Forwards; no target choice."),
    "3-130R": ("none", "Affects all opposing Forwards; no target choice."),
    "3-146H": ("none", "Mode choice only."),
    "3-154S": ("none", "Mode choice only."),
}

_KIND_HELPERS = (
    (re.compile(r"choose_(?:opponent_)?forward\w*"), "forward"),
    (re.compile(r"choose_backups?\w*"), "backup"),
    (re.compile(r"choose_character\b"), "character"),
)
_KIND_SPEC = re.compile(r"""kind\s*=\s*["'](\w+)["']""", re.I)


def _bound_variables(source: str) -> set[str]:
    """Names a ``ctx:choose_*`` result (or a loop over it) is bound to."""
    names = set(
        re.findall(
            r"local\s+(\w+)\s*=\s*ctx:(?:choose_(?!element\b|option\b)\w+"
            r"|select_permanent)",
            source,
        )
    )
    names.update(re.findall(r"for\s+_,\s*(\w+)\s+in\s+ipairs\(\s*ctx:choose", source))
    for name in list(names):
        names.update(
            re.findall(rf"for\s+_,\s*(\w+)\s+in\s+ipairs\(\s*{name}\s*\)", source)
        )
    return names


def classify_script(source: str) -> dict:
    """Drafted ``{"polarity", "kinds"}`` for one card script's text."""
    harmful: set[str] = set()
    helpful: set[str] = set()
    for name in _bound_variables(source):
        for method, args in re.findall(rf"\b{name}:(\w+)\(([^)]*)\)", source):
            args = args.strip()
            if method in _HARM_METHODS:
                harmful.add(method)
            elif method in _GOOD_METHODS:
                helpful.add(method)
            elif method == "gain_power":
                (harmful if args.startswith("-") else helpful).add(method)
            elif method == "grant_keyword":
                keyword = re.match(r"""["']([^"']*)["']""", args)
                bad = keyword is not None and _HARMFUL_KEYWORD.match(keyword.group(1))
                (harmful if bad else helpful).add(method)
    if harmful and not helpful:
        polarity = "harmful"
    elif helpful and not harmful:
        polarity = "beneficial"
    elif harmful and helpful:
        polarity = "mixed"
    else:
        polarity = "none"
    kinds = {kind for pattern, kind in _KIND_HELPERS for _ in pattern.finditer(source)}
    kinds.update(kind.lower() for kind in _KIND_SPEC.findall(source))
    kinds &= {"forward", "backup", "monster", "character"}
    return {"polarity": polarity, "kinds": sorted(kinds) or ["character"]}


def targeting_codes(card_dir: Path = CARD_DIR) -> list[str]:
    """Opus I-III card codes whose script chooses targets, sorted."""
    codes = []
    for path in sorted(card_dir.glob("*.lua")):
        code = path.stem
        if code.split("-")[0] not in OPUSES:
            continue
        if _CHOOSES_TARGETS.search(path.read_text(encoding="utf-8")):
            codes.append(code)
    return codes


def build_table(card_dir: Path = CARD_DIR) -> dict[str, dict]:
    """The reviewed table: drafted classifications plus the overrides."""
    table: dict[str, dict] = {}
    for code in targeting_codes(card_dir):
        entry = classify_script((card_dir / f"{code}.lua").read_text(encoding="utf-8"))
        if code in REVIEWED_OVERRIDES:
            entry["polarity"] = REVIEWED_OVERRIDES[code][0]
            entry["reviewed"] = REVIEWED_OVERRIDES[code][1]
        table[code] = entry
    return table


def dump_table(table: dict[str, dict]) -> str:
    return json.dumps(table, indent=1, sort_keys=True) + "\n"


@lru_cache(maxsize=1)
def load_table() -> dict[str, dict]:
    """The committed polarity table (``target_polarity.json``)."""
    return json.loads(TABLE_PATH.read_text(encoding="utf-8"))


def polarity_entry(source) -> dict | None:
    """The table entry of a card or permanent (None when it has none)."""
    card = getattr(source, "card", source)
    # Keyed by script (canonical) code; a reprint shares its original's entry.
    code = getattr(card, "rules_code", None) or getattr(card, "code", None)
    return load_table().get(code) if code else None


def polarity_of(source) -> str | None:
    """ "harmful" / "beneficial" for a card or permanent, else ``None``."""
    entry = polarity_entry(source)
    if entry is None or entry["polarity"] not in ("harmful", "beneficial"):
        return None
    return entry["polarity"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--write", action="store_true", help="rewrite target_polarity.json"
    )
    args = parser.parse_args(argv)
    text = dump_table(build_table())
    if args.write:
        TABLE_PATH.write_text(text, encoding="utf-8")
        print(f"wrote {TABLE_PATH}")
        return 0
    if TABLE_PATH.read_text(encoding="utf-8") != text:
        print(f"{TABLE_PATH} is stale; run with --write")
        return 1
    print("target polarity table is current")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
