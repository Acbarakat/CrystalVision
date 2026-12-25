"""Check the flat-state prototype against the engine, and time both.

Plays random and snapshot games. At every priority point, for both seats, the
state is written into one int32 array and ``core.legal`` lists the actions from
it; the list has to match ``Game.legal_actions()``. ``core.py`` runs compiled and
as plain Python on the same states. Needs Cython, gcc and, for a fair comparison,
a compiled engine (docs/speed.md):

    PYTHONPATH=. python docs/flat-state-prototype/check.py 12
"""

import array
import collections
import importlib.util
import pathlib
import random
import shutil
import subprocess  # nosec B404
import sys
import sysconfig
import tempfile
import time

from crystalvision.simulation.engine import (
    abilities,
    actions,
    cards,
    compiled,
    rules,
    scripting,
    state,
)
from crystalvision.simulation.engine.clone import _PERMANENT_FIELDS, clone
from crystalvision.simulation.envs import pettingzoo
from crystalvision.simulation.learning import bench

HERE = pathlib.Path(__file__).resolve().parent


def build(folder: str) -> None:
    """Compile ``core.py`` and ``drive.pyx`` into ``folder``."""
    include = sysconfig.get_paths()["include"]
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    for name in ("core.pxd", "drive.pyx"):
        shutil.copy(HERE / name, folder)
    # Compiled, the constants are the enum of core.pxd, so the copy leaves them out.
    source = (HERE / "core.py").read_text()
    pathlib.Path(folder, "core.py").write_text(source[source.index("\ndef ") :])
    for name in ("core.py", "drive.pyx"):
        stem = name.split(".")[0]
        subprocess.run(  # nosec B603
            [sys.executable, "-m", "cython", "-3", *FAST, name], cwd=folder, check=True
        )
        subprocess.run(  # nosec B603 B607
            ["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-w", f"-I{include}"]
            + [f"{stem}.c", "-o", stem + suffix],
            cwd=folder,
            check=True,
        )


FAST = [
    part
    for flag in ("boundscheck=False", "wraparound=False", "cdivision=True")
    for part in ("-X", flag)
]
_folder = tempfile.mkdtemp(prefix="flat-state-")
build(_folder)
sys.path.insert(0, _folder)
import drive  # noqa: E402

_spec = importlib.util.spec_from_file_location("core_python", HERE / "core.py")
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)

ELEMENTS = "Fire Ice Wind Earth Lightning Water Light Dark".split()
KINDS = {
    "Forward": core.FORWARD,
    "Backup": 1,
    "Monster": 2,
    "Summon": core.SUMMON,
}
WINDOWS = {None: 0, "": 0, "attack_declaration": 1, "block_response": 2}
SCRIPT_KEYS = {
    "summon_cost_increase": core.SUMMONCOST,
    "opponent_cannot_use_abilities": core.LOCKS,
    "static_grants": core.GRANTS,
    "conditional_keywords": core.CONDKEY,
    "forwards_lose_keywords": core.LOSEKEY,
    "cannot_party": core.CANNOTPARTY,
    "party_any_element": core.PARTYANY,
    "attack_limit": core.ATTACKLIMIT,
    "@attack_phase_start": core.PHASESTART,
    "light_dark_exempt": core.LDEXEMPT,
    "light_dark_limit_exception": core.LDEXC,
    "state_trigger": core.STATETRIGGER,
    "break_zone_at_damage": core.DAMAGEZONE,
}
registry = scripting.get_registry()
# The static table: one row of numbers per printing, shared by all games.
table = array.array("i", [0]) * (6000 * core.Q_SIZE)
printing_ids: dict[str, int] = {}
ability_ids: dict[str, list[str]] = {}
name_ids: dict[str, int] = {}


def name_id(name: str) -> int:
    return name_ids.setdefault(name, len(name_ids))


def elements(values) -> int:
    return sum(1 << ELEMENTS.index(e) for e in set(values) if e in ELEMENTS)


def need(requirements) -> tuple[int, int, bool]:
    """Element and count the payment needs, and whether it is an unusual cost."""
    single = rules._single_element_need(tuple(requirements))
    if single is None:
        return 0, 0, True
    return (ELEMENTS.index(single[0]) if single[0] else 0), single[1], False


def printing(card) -> int:
    """The number of a card's printing; its table row is written on first use."""
    if card.code in printing_ids:
        return printing_ids[card.code]
    number = printing_ids[card.code] = len(printing_ids)
    info = cards.card_info(card, registry)
    element, count, odd = need(info.requirements)
    text = card.text or ""
    flags = 0
    for flag, active in (
        (core.GENERIC, card.multicard),
        (core.HASTE, registry.has_keyword(card.code, "Haste")),
        (core.HASTE, card.has_keyword("Haste")),
        (core.BACKATTACK, info.back_attack),
        (core.OWNCOST, info.own_cost_rules),
        (core.ANYCP, info.any_element_cp),
        (core.FIELDCOST, set(info.keys) & rules.FIELD_COST_KEYS),
        (core.PARTYTEXT, rules._party_any_element_text(text)),
        (core.PARTYTEXT, rules._party_restricted_any_element_text(text)),
        (core.ODDNEED, odd or info.elements is None),
        *((flag, key in info.keys) for key, flag in SCRIPT_KEYS.items()),
    ):
        if active:
            flags |= flag
    names = [name_id(name) for name in info.names]
    row = [flags, int(card.power or 0), KINDS[card.card_type], info.base_cost]
    row += [element, count]
    row += [ELEMENTS.index(info.light_dark) if info.light_dark else -1]
    row += [len(names), len(info.activations)]
    row += [elements(info.elements or ()), elements(info.cp_elements)]
    row += names + [0] * (core.Q_ABIL - core.Q_NAMES - len(names))
    for ability in info.activations:
        row += activation(ability)
    if len(names) > core.Q_ABIL - core.Q_NAMES or len(row) > core.Q_SIZE:
        raise ValueError(f"{card.code} does not fit a table row")
    start = number * core.Q_SIZE
    table[start : start + len(row)] = array.array("i", row)
    ability_ids[card.code] = [ability.id for ability in info.activations]
    return number


def activation(a) -> list[int]:
    element, count, odd = need(a.cp_cost)
    odd = odd or a.sacrifice_forward or a.dull_character_name or a.dull_named
    odd = odd or a.sacrifice_named or a.special_discard_alt
    flags = 0
    for flag, active in (
        (core.A_TURNONLY, a.turn_only),
        (core.A_ONCE, a.once_per_turn),
        (core.A_DULL, a.dull_source),
        (core.A_XCOST, a.x_cost),
        (core.A_SPECIAL, a.special_discard),
        (core.A_SACBACKUP, a.sacrifice_backup),
        (core.A_DISCARD, a.discard_cost),
        (core.A_ODD, odd),
        (core.A_CONDITION, a.condition is not None),
        (core.A_EXCLSAC, a.sacrifice_backup and (a.discard_source or a.remove_source)),
    ):
        if active:
            flags |= flag
    discard = a.discard_cost_name
    return [
        flags,
        WINDOWS.get(a.window, 3),
        element,
        count,
        len(a.cp_cost),
        a.min_controller_damage,
        name_id(discard.strip().lower()) if discard else -1,
    ]


# Fields the prototype reads, or that no rule it covers depends on. A permanent
# with any other field set is marked RARE and left to the engine.
COVERED = set("""
card dull entered_turn attacked_turn attacks_this_turn damage power_bonus frozen
abilities_used_turn abilities_suppressed_turn attack_limit power_override
temporary_forward effect_records damaged_by skip_next_activation
state_trigger_pending cannot_break_turn next_damage_zero_turn power_override_until
auto_abilities_suppressed next_damage_reduction damage_multipliers
break_zone_removal_turn granted_triggers forward_expires_end_of_turn
forward_restore_zone once_per_turn_used unselectable_elements must_block_attacker
power_double_turn power_double_sources
""".split())
RARE_FIELDS = [name for name in _PERMANENT_FIELDS if name not in COVERED]
PHASES = {state.Phase.MAIN_1: 0, state.Phase.ATTACK: 1, state.Phase.MAIN_2: 2}
STEPS = {None: -1, **{step: number for number, step in enumerate(state.Step)}}


def number(value) -> int:
    return -1 if value is None else int(value)


def permanent(p) -> list[int]:
    flags = core.DULL * bool(p.dull) | core.TEMPFORWARD * bool(p.temporary_forward)
    flags |= core.RARE * any(getattr(p, name) for name in RARE_FIELDS)
    return [
        printing(p.card),
        int(p.entered_turn),
        number(p.attacked_turn),
        int(p.attacks_this_turn),
        number(p.abilities_used_turn),
        number(p.abilities_suppressed_turn),
        number(p.attack_limit),
        0,
        int(p.damage),
        int(p.power_bonus),
        number(p.power_override),
        flags,
    ]


def flatten(game) -> array.array:
    """The state of ``game`` as one block of numbers."""
    s, block = game.state, array.array("i", [0]) * core.S_SIZE
    head = [s.turn, s.turn_player, PHASES[s.phase], STEPS[s.step]]
    block[:5] = array.array("i", head + [number(s.response_player)])
    block[core.S_NSTACK] = len(s.stack)
    for seat, player in enumerate(s.players):
        base = core.S_PLAYERS + seat * core.P_SIZE
        for start, count, zone in (
            (core.P_HAND, core.P_NHAND, player.hand),
            (core.P_DECK, core.P_NDECK, player.deck),
            (core.P_BREAK, core.P_NBREAK, player.break_zone),
            (core.P_DZONE, core.P_NDAMAGE, player.damage_zone),
            (core.P_REMOVED, core.P_NREMOVED, player.removed_from_game),
        ):
            ids = array.array("i", [printing(card) for card in zone])
            block[base + count] = len(ids)
            block[base + start : base + start + len(ids)] = ids
        zones = (player.forwards, player.backups, player.monsters)
        for index, zone in enumerate(zones):
            block[base + core.P_NFIELD + index] = len(zone)
            for place, item in enumerate(zone):
                row = base + core.P_FIELD + index * core.FZ + place * core.F_SIZE
                block[row : row + core.F_SIZE] = array.array("i", permanent(item))
    return block


def code(game, action) -> int | None:
    """An engine action as the number the prototype gives it."""
    if isinstance(action, actions.PlayCard):
        return core.PLAY | action.hand_index
    if isinstance(action, actions.Attack):
        return core.ATTACK | action.forward_index
    if isinstance(action, actions.PartyAttack):
        return core.PARTY | sum(1 << i for i in action.forward_indices)
    if isinstance(action, abilities.ActivateAbility):
        if action.ability_id.startswith("granted:"):
            return None
        source = action.source
        zone = ("forwards", "backups", "monsters").index(source.zone)
        item = getattr(game.state.players[source.player], source.zone)[source.index]
        place = ability_ids[item.card.code].index(action.ability_id)
        return core.ABILITY | zone << 16 | source.index << 8 | place
    return core.ENDTURN if isinstance(action, actions.EndTurn) else core.PASS


def legal_python(block) -> tuple[int, list[int]]:
    out = [0] * 256
    return core.legal(block, table, out, [0] * 64, [0] * 16), out


results = collections.Counter()
kept: list = []
rng = random.Random(1)  # nosec B311


def visit(game) -> None:
    if not game._has_priority_point():
        return
    results["priority points"] += 1
    block = flatten(game)
    want = [code(game, action) for action in game.legal_actions()]
    count, out = legal_python(block)
    fast, _, _ = drive.run(block, table, 1)
    if count == -1:
        results["not modelled" if fast is None else "DIFFERENT"] += 1
        return
    # Below -1: the list may hold abilities whose condition only Lua can answer.
    open_conditions, count = divmod(-count - 2, 1000) if count < 0 else (0, count)
    got = out[:count]
    extra = [action for action in got if action not in want]
    same = fast == got and [action for action in got if action in want] == want
    if not same or len(extra) > open_conditions:
        results["DIFFERENT"] += 1
        print("DIFFERENT", want, got, fast)
    elif open_conditions:
        results["identical up to a Lua condition"] += 1
    else:
        results["identical"] += 1
        if rng.random() < 0.03:
            kept.append((clone(game), block, len(want)))


def best(call, times: int) -> float:
    """Shortest of ``times`` runs, in nanoseconds."""
    shortest = float("inf")
    for _ in range(times):
        start = time.perf_counter()
        call()
        shortest = min(shortest, time.perf_counter() - start)
    return shortest * 1e9


def main(games: int) -> None:
    bench.warm_up()
    original = pettingzoo.FFTCGAECEnv.step

    def step(env, action):
        result = original(env, action)
        if not env.game.over:
            visit(env.game)
            if env.game._has_priority_point():
                other = clone(env.game)
                other.state.response_player = 1 - env.game.decision_player
                visit(other)
        return result

    pettingzoo.FFTCGAECEnv.step = step
    for workload in ("random", "snapshot"):
        for task in bench.tasks_for(workload, games):
            bench.play(task)
    pettingzoo.FFTCGAECEnv.step = original
    print("compiled engine:", compiled.active(), dict(results))
    # The game loop may swallow an exception, so every point has to be counted.
    if 2 * results["priority points"] != sum(results.values()):
        raise SystemExit("some priority points were not checked")
    times = collections.defaultdict(list)
    for game, block, count in kept[:400]:
        _, legal, copy = drive.run(block, table, 4000)
        times["copy, flat"].append(copy)
        times["copy, engine"].append(best(lambda: clone(game), 5))
        times["legal actions, flat compiled"].append(legal)
        times["legal actions, flat Python"].append(best(lambda: legal_python(block), 7))
        times["legal actions, engine"].append(best(game.legal_actions, 9))
        times["(actions in the list)"].append(count)
    print(f"{len(kept[:400])} states timed, {core.S_SIZE * 4} bytes each; mean ns:")
    for name, values in times.items():
        print(f"  {name:30} {sum(values) / len(values):10.1f}")
    shutil.rmtree(_folder)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
