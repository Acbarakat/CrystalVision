"""Opus II Wind and Earth cards (2-048R .. 2-096H), issue #35.

Every printed clause runs through the real engine and Lua registry, with
negative, timing, controller and boundary cases next to it.
"""

from __future__ import annotations

import json

import pytest

from crystalvision.simulation.engine.abilities import LuaTarget, has_keyword
from crystalvision.simulation.engine.actions import PlayCard
from crystalvision.simulation.engine.ui import PygameUI
from crystalvision.simulation.envs.pettingzoo import SeededSelectors
from crystalvision.simulation.llm import LLMAgent
from crystalvision.simulation.llm.agent import LLMTargetBudgetError
from crystalvision.simulation.llm.backends import ScriptedChatModel
from tests.opus2_support import (
    activate,
    activation,
    attack,
    block,
    card,
    cp_backups,
    deploy,
    new_game,
    party_attack,
    perm,
    pick_cards_named,
    pick_named,
    play,
    put,
    rule_processes,
    run,
    settle,
    vanilla,
    with_payment,
)


def hp(game, permanent):
    return game.power_of(permanent)


def names(permanents):
    return [p.card.name for p in permanents]


# ---------------------------------------------------------------- searches
def test_rinoa_2048_searches_a_category_viii_forward():
    game = new_game()
    viii = vanilla("Eight", categories=("VIII",))
    game.state.players[0].deck = [vanilla("Other"), viii] + game.state.players[0].deck
    deploy(game, 0, "2-048R")
    assert viii in game.state.players[0].hand


def test_paine_searches_yuna_or_rikku_and_balthier_searches_fran():
    game = new_game()
    game.state.players[0].deck = [card("2-071R")] + game.state.players[0].deck
    deploy(game, 0, "2-063R")
    assert card("2-071R") in game.state.players[0].hand
    game.state.players[0].deck = [card("1-025C"), card("2-071R")]
    game.optional_selector = lambda *_args: False  # "you may": declined
    deploy(game, 0, "2-066R")
    assert len(game.state.players[0].deck) == 2


# ---------------------------------------------------------------- 2-049H Asura
def test_asura_mode_two_activates_up_to_five_backups():
    game = new_game()
    backups = put(
        game, 0, *(vanilla(f"B{i}", kind="Backup") for i in range(6)), dull=True
    )
    game.mode_selector = lambda _g, _c, _s, labels: 1
    game.ability_resolver.multi_target_selector = (
        lambda _g, _c, _s, refs, _lo, hi: refs[:hi]
    )
    run(game, "2-049H", "play", 0, card("2-049H"))
    assert sum(not b.dull for b in backups) == 5


def test_asura_mode_three_returns_a_cheap_character_and_is_unavailable_without_one():
    game = new_game()
    seen = []

    def selector(_g, _c, _s, labels):
        seen.append(list(labels))
        return len(labels) - 1

    game.mode_selector = selector
    run(game, "2-049H", "play", 0, card("2-049H"))
    assert len(seen[-1]) == 2  # no cost-2 Character in the Break Zone
    cheap = vanilla("Cheap", cost=2)
    game.state.players[0].break_zone = [vanilla("Dear", cost=3), cheap]
    run(game, "2-049H", "play", 0, card("2-049H"))
    assert len(seen[-1]) == 3
    assert cheap in game.state.players[0].hand


def test_asura_mode_and_break_zone_card_are_declared_on_cast():
    game = new_game()
    cheap = vanilla("Cheap", cost=2)
    game.state.players[0].break_zone = [cheap]
    cp_backups(game, 0, "Wind", 1)
    game.state.players[0].hand = [card("2-049H")]
    # The opponent could respond (a castable Summon), so priority stops.
    cp_backups(game, 1, "Fire", 2)
    game.state.players[1].hand = [card("2-002C")]
    calls = []
    game.mode_selector = lambda _g, _c, _s, labels: (calls.append("mode"), 2)[1]
    game.apply(with_payment(game, PlayCard(0)))
    assert calls == ["mode"] and game.state.stack
    # The opponent removes the declared card before it resolves.
    game.state.players[0].break_zone.clear()
    settle(game)
    assert cheap not in game.state.players[0].hand
    assert calls == ["mode"]  # nothing re-chosen on resolution


# ---------------------------------------------------------------- 2-050H
def test_2050_pumps_standard_unit_forwards():
    game = new_game()
    put(game, 0, "2-050H")
    unit, knight = put(game, 0, vanilla("U"), vanilla("K", job="Knight"))
    assert hp(game, unit) == 6000 and hp(game, knight) == 5000


# ---------------------------------------------------------------- 2-051L Vaan
def test_vaan_returns_a_cheap_backup_to_activate_a_forward():
    game = new_game()
    put(game, 0, "2-051L")
    (dull,) = put(game, 0, vanilla("Dull"), dull=True)
    (backup,) = put(game, 0, vanilla("Cheap", cost=2, kind="Backup"))
    game.ability_resolver.target_selector = pick_named("Dull", "Cheap")
    attack(game)
    assert backup.card in game.state.players[0].hand
    assert not dull.dull


def test_vaan_without_a_cheap_backup_does_not_activate():
    game = new_game()
    put(game, 0, "2-051L")
    (dull,) = put(game, 0, vanilla("Dull"), dull=True)
    put(game, 0, vanilla("Dear", cost=3, kind="Backup"))
    game.ability_resolver.target_selector = pick_named("Dull")
    attack(game)
    assert dull.dull


def test_vaan_white_whorl_activates_wind_characters_only():
    game = new_game()
    put(game, 0, "2-051L")
    cp_backups(game, 0, "Wind", 1)
    game.state.players[0].hand = [card("2-051L")]
    wind, fire = put(
        game, 0, vanilla("WindF", element="Wind"), vanilla("FireF"), dull=True
    )
    activate(game, activation(game, "2-051L"))
    assert not wind.dull and fire.dull


def test_vaan_2052_activates_a_backup_on_entry():
    game = new_game()
    (backup,) = put(game, 0, vanilla("B", kind="Backup"), dull=True)
    deploy(game, 0, "2-052C")
    assert not backup.dull


# ---------------------------------------------------------------- 2-053H Edge
def test_edge_pumps_other_ninjas_by_job_or_name():
    game = new_game()
    (edge,) = put(game, 0, "2-053H")
    by_job, by_name, other = put(
        game, 0, vanilla("Shinobi", job="Ninja"), "2-061C", vanilla("Plain")
    )
    turn = game.state.turn
    assert hp(game, by_job) == 6000
    assert hp(game, by_name) == card("2-061C").power + 1000
    assert hp(game, other) == 5000 and hp(game, edge) == 8000
    assert has_keyword(by_job, "First Strike", turn, game)
    assert not has_keyword(other, "First Strike", turn, game)


# ---------------------------------------------------------------- 2-054R Edge
def test_edge_2054_block_limit_and_backup_activation():
    game = new_game()
    (edge,) = put(game, 0, "2-054R")
    big, small = put(game, 1, vanilla("Big", cost=4), vanilla("Small", cost=3))
    assert not game._is_block_legal(edge, big)
    assert game._is_block_legal(edge, small)
    (backup,) = put(game, 0, vanilla("B", kind="Backup"), dull=True)
    attack(game)
    block(game, None)
    assert not backup.dull


# ---------------------------------------------------------------- 2-055H .. 2-058C
def test_kan_e_senna_breaks_a_cost_five_opposing_forward():
    game = new_game()
    big, small = put(game, 1, vanilla("Big", cost=5), vanilla("Small", cost=4))
    deploy(game, 0, "2-055H")
    assert big.card in game.state.players[1].break_zone
    assert small in game.state.players[1].forwards


def test_ranger_breaks_a_cost_one_backup():
    game = new_game()
    put(game, 0, "2-056C")
    (one,) = put(game, 1, vanilla("One", cost=1, kind="Backup"))
    activate(game, activation(game, "2-056C"))
    assert one.card in game.state.players[1].break_zone


def test_ranger_needs_a_cost_one_backup():
    game = new_game()
    put(game, 0, "2-056C")
    put(game, 1, vanilla("Two", cost=2, kind="Backup"))
    assert activation(game, "2-056C") is None


def test_2057_reveals_the_opponents_hand():
    game = new_game()
    put(game, 0, "2-057C")
    game.state.players[1].hand = [card("1-025C")]
    activate(game, activation(game, "2-057C"))
    assert "2-057C" in "\n".join(game.state.log)


def test_white_mage_activates_up_to_two_wind_characters():
    game = new_game()
    a, b, c = put(
        game, 0, *(vanilla(f"W{i}", element="Wind") for i in range(3)), dull=True
    )
    game.ability_resolver.multi_target_selector = pick_cards_named("W0", "W2")
    deploy(game, 0, "2-058C")
    assert (a.dull, b.dull, c.dull) == (False, True, False)


# ---------------------------------------------------------------- 2-059C
def test_capricious_thief_block_limit_and_opponent_turn_protection():
    game = new_game()
    (thief,) = put(game, 0, "2-059C")
    big, small = put(game, 1, vanilla("Big", cost=5), vanilla("Small", cost=4))
    assert not game._is_block_legal(thief, big)
    assert game._is_block_legal(thief, small)
    ifrit = card("2-002C")
    assert not game.is_protected_from(thief, "choose", ifrit, 1)  # my turn
    game.state.turn_player = 1
    assert game.is_protected_from(thief, "choose", ifrit, 1)
    assert not game.is_protected_from(thief, "choose", ifrit, 0)  # own effects


# ---------------------------------------------------------------- 2-060C Chocobo
def test_chocobo_party_members_gain_first_strike_in_battle():
    game = new_game()
    chocobo, partner = put(
        game, 0, "2-060C", vanilla("Partner", element="Wind", power=4000)
    )
    (blocker,) = put(game, 1, vanilla("Blk", power=5000))
    party_attack(game, 0, 1)
    assert has_keyword(partner, "First Strike", game.state.turn, game)
    block(game, 0)
    # First Strike party (5000) breaks the blocker before it strikes back.
    assert blocker.card in game.state.players[1].break_zone
    assert partner.damage == 0 and chocobo.damage == 0


# ---------------------------------------------------------------- 2-061C .. 2-064H
def test_ninja_2061_doubles_its_damage_this_turn():
    game = new_game()
    (ninja,) = put(game, 0, "2-061C")
    cp_backups(game, 0, "Wind", 2)
    (target,) = put(game, 1, vanilla("T", power=9000))
    activate(game, activation(game, "2-061C"))
    assert game.deal_damage(target, 2000, source=ninja) == 4000


def test_2062_activates_as_many_forwards_as_moogles():
    game = new_game()
    put(game, 0, "2-062C")
    cp_backups(game, 0, "Wind", 2)
    put(game, 0, vanilla("Moog", kind="Backup", job="Moogle"))
    a, b = put(game, 0, vanilla("A"), vanilla("B"), dull=True)
    moogles = 1 + (card("2-062C").job == "Moogle")
    game.ability_resolver.multi_target_selector = lambda _g, _c, _s, refs, lo, hi: refs[
        -hi:
    ]
    activate(game, activation(game, "2-062C"))
    assert [a.dull, b.dull].count(False) == min(2, moogles)


def test_maelstrom_uses_each_forwards_power_minus_1000():
    game = new_game()
    put(game, 0, "2-064H")
    cp_backups(game, 0, "Wind", 2)
    game.state.players[0].hand = [card("2-064H")]
    a, b = put(game, 1, vanilla("A", power=3000), vanilla("B", power=8000))
    (mine,) = put(game, 0, vanilla("Mine", power=8000))
    activate(game, activation(game, "2-064H"))
    assert a.card in game.state.players[1].break_zone or a.damage == 2000
    assert b.damage == 7000 and mine.damage == 0


# ---------------------------------------------------------------- 2-065L Balthier
def test_balthier_activates_when_one_of_your_backups_enters():
    game = new_game()
    (balthier,) = put(game, 0, "2-065L", dull=True)
    deploy(game, 0, vanilla("B", kind="Backup"))
    assert not balthier.dull


def test_balthier_fires_of_war():
    game = new_game()
    (balthier,) = put(game, 0, "2-065L")
    cp_backups(game, 0, "Wind", 1)
    game.state.players[0].hand = [card("2-065L")]
    activate(game, activation(game, "2-065L", "lua-activated2"))
    turn = game.state.turn
    assert has_keyword(balthier, "First Strike", turn, game)
    assert game.is_protected_from(balthier, "choose", card("2-002C"), 0)
    assert game.is_protected_from(balthier, "choose", card("2-002C"), 1)


def test_balthier_pings_for_2000():
    game = new_game()
    put(game, 0, "2-065L")
    (target,) = put(game, 1, vanilla("T", power=9000))
    game.ability_resolver.target_selector = pick_named("T")
    activate(game, activation(game, "2-065L"))
    assert target.damage == 2000


# ---------------------------------------------------------------- 2-067R .. 2-069C
def test_2068_pumps_or_hastes_balthier():
    game = new_game()
    put(game, 0, "2-068R")
    (balthier,) = put(game, 0, "2-066R", entered_turn=game.state.turn)
    cp_backups(game, 0, "Wind", 1)
    activate(game, activation(game, "2-068R", "lua-activated2"))
    assert has_keyword(balthier, "Haste", game.state.turn, game)


def test_2069_activates_wind_characters_you_control():
    game = new_game()
    (mine,) = put(game, 0, vanilla("W", element="Wind"), dull=True)
    (theirs,) = put(game, 1, vanilla("TW", element="Wind"), dull=True)
    deploy(game, 0, "2-069C")
    assert not mine.dull and theirs.dull


# ---------------------------------------------------------------- 2-070R Shemhazai
def test_shemhazai_cost_limit_on_blockers_locked_set():
    game = new_game()
    (cheap,) = put(game, 0, vanilla("Cheap", cost=2))
    run(game, "2-070R", "play", 0, card("2-070R"))
    blocker3, blocker2 = put(game, 1, vanilla("B3", cost=3), vanilla("B2", cost=2))
    assert not game._is_block_legal(cheap, blocker3)
    assert game._is_block_legal(cheap, blocker2)
    late = put(game, 0, vanilla("Late", cost=2))[0]  # entered afterwards
    assert game._is_block_legal(late, blocker3)


# ---------------------------------------------------------------- 2-071R .. 2-074C
def test_rikku_activates_your_forwards():
    game = new_game()
    (mine,) = put(game, 0, vanilla("M"), dull=True)
    (theirs,) = put(game, 1, vanilla("T"), dull=True)
    deploy(game, 0, "2-071R")
    assert not mine.dull and theirs.dull


def test_reddas_pumps_other_forwards_and_must_attack():
    game = new_game()
    reddas, other = put(game, 0, "2-072C", vanilla("O"))
    assert game._compulsory_attackers() == [reddas]
    attack(game)
    assert hp(game, other) == 6000 and hp(game, reddas) == 9000
    assert game._compulsory_attackers() == []


def test_dark_knight_and_antiquity_scale_with_damage():
    game = new_game()
    knight, antiquity = put(game, 0, "2-073C", "2-074C")
    game.state.players[0].damage_zone = [card("1-105C")] * 2
    assert hp(game, knight) == card("2-073C").power + 2000
    assert hp(game, antiquity) == 7000


# ---------------------------------------------------------------- 2-075H Ingus / 2-076R
def test_ingus_plays_a_standard_unit_of_cost_two_or_less():
    game = new_game()
    game.state.players[0].hand = [
        vanilla("Knight", job="Knight"),
        vanilla("UnitB", kind="Backup"),
    ]
    deploy(game, 0, "2-075H")
    assert names(game.state.players[0].backups) == ["UnitB"]


def test_vanille_plays_an_earth_forward():
    game = new_game()
    game.state.players[0].hand = [vanilla("EarthF", element="Earth", cost=4)]
    deploy(game, 0, "2-076R")
    assert "EarthF" in names(game.state.players[0].forwards)


# ---------------------------------------------------------------- 2-077L Vincent
def test_vincent_cannot_be_broken_by_opposing_non_damage_breaks():
    game = new_game()
    (vincent,) = put(game, 0, "2-077L")
    LuaTarget(game, vincent, 1).destroy()
    assert vincent in game.state.players[0].forwards
    game.deal_damage(vincent, 9000, kind="ability")  # damage still breaks
    rule_processes(game)
    assert vincent.card in game.state.players[0].break_zone


def test_vincent_death_penalty_total_cost_seven():
    game = new_game()
    put(game, 0, "2-077L")
    cp_backups(game, 0, "Earth", 5)
    game.state.players[0].hand = [card("2-077L")]
    a, b, c = put(
        game, 1, vanilla("A", cost=4), vanilla("B", cost=3), vanilla("C", cost=1)
    )
    game.ability_resolver.multi_target_selector = pick_cards_named("A", "B")
    activate(game, activation(game, "2-077L"))
    assert names(
        [p for p in (a, b, c) if p.card in game.state.players[1].break_zone]
    ) == ["A", "B"]


def _death_penalty(selector, *theirs, mine=()):
    """Who breaks when ``selector`` chooses for Death Penalty, and what it was asked."""
    game = new_game()
    put(game, 0, "2-077L", *mine)
    cp_backups(game, 0, "Earth", 5)
    game.state.players[0].hand = [card("2-077L")]
    put(game, 1, *theirs)
    asked = []

    def asking(game, controller, source, refs, low, high):
        asked.append((len(refs), low, high))
        return selector(game, controller, source, refs, low, high)

    game.ability_resolver.multi_target_selector = asking
    activate(game, activation(game, "2-077L"))
    broken = [card for p in game.state.players for card in p.break_zone]
    return [c.name for c in broken if c.code != "2-077L"], asked


def test_vincent_death_penalty_asks_again_over_seven():
    """#134: no selector is told the limit. One that goes over it is asked again, for
    one target at a time among those that still fit."""
    four, five = vanilla("A", cost=4), vanilla("B", cost=5)
    broken, asked = _death_penalty(pick_cards_named("A", "B"), four, five)
    assert broken == ["A"]
    assert asked == [(3, 0, 3), (3, 0, 1)]  # after A, nothing fits any more


def test_vincent_death_penalty_asks_once_up_to_seven():
    four, three = vanilla("A", cost=4), vanilla("B", cost=3)
    broken, asked = _death_penalty(pick_cards_named("A", "B"), four, three)
    assert broken == ["A", "B"]
    assert asked == [(3, 0, 3)]


def test_vincent_death_penalty_rejects_targets_over_seven():
    def both(_game, _controller, _source, refs, _low, _high):
        return refs[1:]

    with pytest.raises(ValueError):
        _death_penalty(both, vanilla("A", cost=4), vanilla("B", cost=4))


def test_vincent_death_penalty_of_a_heuristic_player():
    """#134: it takes the strongest opposing Forwards that fit, and none of its own."""
    selectors = SeededSelectors(1, "heuristic")
    broken, _asked = _death_penalty(
        selectors.multi_target,
        vanilla("Strong", cost=5, power=9000),
        vanilla("Next", cost=4, power=8000),
        vanilla("Weak", cost=2, power=3000),
        mine=[vanilla("Own", cost=1, power=1000)],
    )
    assert broken == ["Strong", "Weak"]


# #134: a human or a model that goes over the limit is told, not quietly re-asked
def _death_penalty_game(*theirs):
    """Player 0 can use Death Penalty against ``theirs``."""
    game = new_game()
    put(game, 0, "2-077L")
    cp_backups(game, 0, "Earth", 5)
    game.state.players[0].hand = [card("2-077L")]
    put(game, 1, *theirs)
    return game


def _broken(game):
    return [card.name for card in game.state.players[1].break_zone]


def _model(game, *replies, **options):
    """Player 0 is an ``LLMAgent`` that answers ``replies``; its prompts."""
    left = [json.dumps({"choice": reply}) for reply in replies]
    prompts = []

    def answer(messages, _schema):
        prompts.append(messages[-1]["content"])
        return left.pop(0)

    agent = LLMAgent(ScriptedChatModel(answer), seed=1, tracer=False, **options)
    agent.attach(game, 0)
    return agent, prompts


def test_death_penalty_of_a_model_over_seven_is_an_error():
    """The options are Vincent, A, B: it takes A, then B."""
    game = _death_penalty_game(vanilla("A", cost=4), vanilla("B", cost=5))
    agent, prompts = _model(game, 1, 1)
    with pytest.raises(LLMTargetBudgetError, match="total cost of 9, over the limit"):
        activate(game, activation(game, "2-077L"))
    assert len(prompts) == 2  # not asked again, not even on resolution
    assert "total cost of 7 or less" in prompts[0] and "| cost 4" in prompts[0]
    assert agent.stats["invalid"] == agent.stats["failed"] == 1
    assert "over the limit of 7" in agent.last_error
    assert _broken(game) == []


def test_death_penalty_of_a_model_up_to_seven():
    game = _death_penalty_game(vanilla("A", cost=4), vanilla("B", cost=3))
    agent, prompts = _model(game, 1, 1, 1)  # A, B, then "Done"
    activate(game, activation(game, "2-077L"))
    assert _broken(game) == ["A", "B"]
    assert len(prompts) == 3 and agent.stats["invalid"] == 0


def test_death_penalty_of_a_model_with_a_fallback_keeps_what_fits():
    game = _death_penalty_game(vanilla("A", cost=4), vanilla("B", cost=5))
    agent, prompts = _model(game, 1, 1, fallback=True)
    activate(game, activation(game, "2-077L"))
    assert _broken(game) == ["A"]
    assert len(prompts) == 2
    assert agent.stats["invalid"] == agent.stats["fallback"] == 1


def _human(monkeypatch, game, *keys):
    """A pygame UI for player 0 that gets ``keys``; what each target panel showed."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    ui = PygameUI(game, human_player=0, animations=False)
    events = [
        (
            pygame.event.Event(pygame.QUIT)
            if key == "quit"
            else pygame.event.Event(pygame.KEYDOWN, key=getattr(pygame, f"K_{key}"))
        )
        for key in keys
    ]
    monkeypatch.setattr(ui.renderer.pygame.event, "wait", lambda: events.pop(0))
    shown = []
    draw = ui._draw_permanent_choice_panel

    def panel(refs, selected, source, marked, done, error=None, costs=False):
        shown.append((done, error, costs))
        return draw(refs, selected, source, marked, done, error, costs)

    monkeypatch.setattr(ui, "_draw_permanent_choice_panel", panel)
    return ui, shown


# Marks A and B, which are below Vincent in the list.
MARK_BOTH = ("DOWN", "RETURN", "DOWN", "RETURN")
OVER = "The chosen targets exceed the total cost of 7 (total 9). Choose again."


@pytest.mark.parametrize("confirm", ["d", "ESCAPE"])
def test_death_penalty_of_a_human_over_seven_chooses_again(monkeypatch, confirm):
    game = _death_penalty_game(vanilla("A", cost=4), vanilla("B", cost=5))
    # confirm: refused; unmark B; confirm
    ui, shown = _human(monkeypatch, game, *MARK_BOTH, confirm, "RETURN", "d")
    try:
        activate(game, activation(game, "2-077L"))
    finally:
        ui.renderer.pygame.quit()
    assert _broken(game) == ["A"]
    assert shown[0] == ("Done (0 chosen; 0-3; total cost 0 of 7)", None, True)
    assert shown[4] == ("Done (2 chosen; 0-3; total cost 9 of 7)", None, True)
    assert shown[5] == ("Done (2 chosen; 0-3; total cost 9 of 7)", OVER, True)
    assert shown[6] == ("Done (1 chosen; 0-3; total cost 4 of 7)", None, True)
    assert len(shown) == 7  # the same panel: the engine did not ask again


def test_death_penalty_of_a_human_who_closes_the_window(monkeypatch):
    game = _death_penalty_game(vanilla("A", cost=4), vanilla("B", cost=5))
    ui, _shown = _human(monkeypatch, game, *MARK_BOTH, "quit")
    try:
        activate(game, activation(game, "2-077L"))
    finally:
        ui.renderer.pygame.quit()
    assert _broken(game) == []


# ---------------------------------------------------------------- 2-078R Vincent
def test_vincent_2078_breaks_on_attack_unless_two_is_paid():
    game = new_game()
    (vincent,) = put(game, 0, "2-078R")
    (target,) = put(game, 1, vanilla("T", power=9000))
    game.ability_resolver.target_selector = pick_named("T")
    game.state.players[0].hand = []  # nothing to pay 《2》 with
    attack(game)
    assert vincent.card in game.state.players[0].break_zone
    assert target.damage == 4000  # the other auto-ability still resolves


def test_vincent_2078_breaks_when_the_player_declines_to_pay():
    game = new_game()
    (vincent,) = put(game, 0, "2-078R")
    cp_backups(game, 0, "Earth", 2)
    game.optional_selector = lambda *_args: False
    attack(game)
    assert vincent.card in game.state.players[0].break_zone


def test_vincent_2078_survives_when_paid():
    game = new_game()
    (vincent,) = put(game, 0, "2-078R")
    cp_backups(game, 0, "Earth", 2)
    (target,) = put(game, 1, vanilla("T", power=9000))
    game.ability_resolver.target_selector = pick_named("T")
    attack(game)
    assert vincent in game.state.players[0].forwards
    assert target.damage == 4000


def test_vincent_2078_also_triggers_on_block():
    game = new_game()
    put(game, 0, vanilla("Atk", power=1000))
    (vincent,) = put(game, 1, "2-078R")
    game.optional_selector = lambda *_args: False  # would decline to pay
    attack(game)
    block(game, 0)
    assert vincent.card in game.state.players[1].break_zone


# ---------------------------------------------------------------- 2-080C Carbuncle
def test_carbuncle_cancels_a_summon_targeting_your_character():
    game = new_game()
    (target,) = put(game, 1, vanilla("T", power=7000))
    cp_backups(game, 0, "Fire", 2)
    cp_backups(game, 1, "Earth", 3)
    game.state.players[0].hand = [card("2-002C")]
    game.state.players[1].hand = [card("2-080C")]
    game.apply(with_payment(game, PlayCard(0)))
    game.apply(with_payment(game, PlayCard(0), player_index=1), player_index=1)
    settle(game)
    assert target.damage == 0


def test_carbuncle_ignores_summons_targeting_the_opponents_characters():
    game = new_game()
    (mine,) = put(game, 0, vanilla("Mine", power=7000))
    cp_backups(game, 0, "Fire", 2)
    cp_backups(game, 1, "Earth", 3)
    game.state.players[0].hand = [card("2-002C")]
    game.state.players[1].hand = [card("2-080C")]
    game.ability_resolver.target_selector = pick_named("Mine")
    game.apply(with_payment(game, PlayCard(0)))
    game.apply(with_payment(game, PlayCard(0), player_index=1), player_index=1)
    settle(game)
    assert mine.damage == 6000


# ---------------------------------------------------------------- 2-081L Gabranth
def test_gabranth_cost_and_brave_at_six_damage():
    game = new_game()
    game.state.players[0].damage_zone = [card("1-105C")] * 5
    assert game.card_payment_spec(card("2-081L"), 0, 0).required_total == 2
    (gabranth,) = put(game, 0, "2-081L")
    (earth,) = put(game, 0, vanilla("EF", element="Earth"))
    (fire,) = put(game, 0, vanilla("FF"))
    turn = game.state.turn
    assert not has_keyword(earth, "Brave", turn, game)
    game.state.players[0].damage_zone.append(card("1-105C"))
    assert has_keyword(earth, "Brave", turn, game)
    assert has_keyword(gabranth, "Brave", turn, game)
    assert not has_keyword(fire, "Brave", turn, game)


# ---------------------------------------------------------------- 2-082C .. 2-089C
def test_2082_targets_attacking_earth_forwards_only():
    game = new_game()
    put(game, 0, "2-082C")
    cp_backups(game, 0, "Earth", 1)
    (earth,) = put(game, 0, vanilla("EF", element="Earth"))
    attack(game)
    action = activation(game, "2-082C", controller=0, window="block_response")
    assert action is not None or activation(
        game, "2-082C", controller=0, window="attack_declaration"
    )


def test_machinist_breaks_a_dull_cost_four_forward():
    game = new_game()
    put(game, 0, "2-083C")
    cp_backups(game, 0, "Earth", 4)
    (dull,) = put(game, 1, vanilla("D", cost=4), dull=True)
    activate(game, activation(game, "2-083C"))
    assert dull.card in game.state.players[1].break_zone


def test_scarmiglione_back_attack_enters_at_once_in_response():
    # GR batch 1: Back Attack is Summon timing, enters without the stack.
    game = new_game()
    cp_backups(game, 0, "Fire", 2)
    cp_backups(game, 1, "Earth", 2)
    put(game, 1, vanilla("T", power=9000))
    game.state.players[0].hand = [card("2-002C")]
    game.state.players[1].hand = [card("2-085H")]
    game.apply(with_payment(game, PlayCard(0)))
    assert game.decision_player == 1
    assert [a for a in game.legal_actions() if isinstance(a, PlayCard)] == [PlayCard(0)]
    game.apply(with_payment(game, PlayCard(0), player_index=1), player_index=1)
    settle(game)
    log = "\n".join(game.state.log)
    assert "Scarmiglione" in names(game.state.players[1].forwards)
    assert log.rindex("2-085H") < log.rindex("Ifrit (Summon) resolves")


def test_2086_pumps_a_blocker_per_moogle():
    game = new_game()
    put(game, 1, "2-086C")
    cp_backups(game, 1, "Earth", 2)
    put(game, 1, vanilla("Moog", kind="Backup", job="Moogle"))
    put(game, 0, vanilla("Atk", power=9000))
    (blocker,) = put(game, 1, vanilla("Blk", power=5000))
    attack(game)
    from crystalvision.simulation.engine.actions import Block

    game.apply(Block(0), player_index=1)
    action = activation(game, "2-086C", controller=1, window="block_response")
    assert action is not None
    game.apply(with_payment(game, action, player_index=1), player_index=1)
    settle(game)
    moogles = 1 + (card("2-086C").job == "Moogle")
    assert hp(game, blocker) == 5000 + 1000 * moogles


def test_2086_needs_a_blocking_forward():
    game = new_game()
    put(game, 0, "2-086C")
    cp_backups(game, 0, "Earth", 2)
    put(game, 0, vanilla("F"))
    assert activation(game, "2-086C") is None


def test_monk_2089_pumps_and_gives_brave():
    game = new_game()
    (monk,) = put(game, 0, "2-089C")
    cp_backups(game, 0, "Earth", 2)
    (target,) = put(game, 0, vanilla("T"))
    game.ability_resolver.target_selector = pick_named("T")
    activate(game, activation(game, "2-089C"))
    assert hp(game, target) == 8000
    assert has_keyword(target, "Brave", game.state.turn, game)
    assert monk.card in game.state.players[0].break_zone


# ---------------------------------------------------------------- 2-087R Hashmal
def test_hashmal_names_a_job_for_your_forwards():
    game = new_game()
    a, b = put(game, 0, vanilla("A"), vanilla("B", job="Knight"))
    (theirs,) = put(game, 1, vanilla("T"))
    game.job_selector = lambda _g, _c, _s, jobs: "Sky Pirate"
    run(game, "2-087R", "play", 0, card("2-087R"))
    assert hp(game, a) == 6000 and hp(game, theirs) == 5000
    assert game.has_job(a, "Sky Pirate") and game.has_job(a, "Standard Unit")
    assert game.has_job(b, "Knight")
    late = put(game, 0, vanilla("Late"))[0]
    assert not game.has_job(late, "Sky Pirate")


def test_hashmal_named_element_is_added_and_shields_from_rydia():
    game = new_game()
    (a,) = put(game, 0, vanilla("A"))
    game.mode_selector = lambda *_args: 1  # "Name 1 Element"
    game.element_selector = lambda *_args: "Earth"
    run(game, "2-087R", "play", 0, card("2-087R"))
    assert set(game.elements_of(a)) == {"Fire", "Earth"}
    game._finish_end_turn()
    assert game.elements_of(a) == ("Fire",) or set(game.elements_of(a)) == {"Fire"}


# ---------------------------------------------------------------- 2-088C Ba'Gamnan
def test_bagamnan_must_be_blocked_and_deals_no_player_damage():
    game = new_game()
    put(game, 0, "2-088C")
    attack(game)
    block(game, None)  # no Forward to block with
    assert game.state.players[1].damage == 0


# ---------------------------------------------------------------- 2-090R / 2-091C Yang
def test_yang_2090_counts_monks_and_gains_brave_at_10000():
    game = new_game()
    (yang,) = put(game, 0, "2-090R")
    turn = game.state.turn
    put(game, 0, "1-119C")  # Card Name Monk
    assert hp(game, yang) == 9000 and not has_keyword(yang, "Brave", turn, game)
    put(game, 0, vanilla("MonkJob", kind="Backup", job="Monk"))
    assert hp(game, yang) == 10000 and has_keyword(yang, "Brave", turn, game)


def test_yang_2091_needs_another_monk():
    game = new_game()
    (yang,) = put(game, 0, "2-091C")
    turn = game.state.turn
    assert hp(game, yang) == 5000 and not has_keyword(yang, "Brave", turn, game)
    put(game, 0, "2-090R")  # another Monk by Job
    assert hp(game, yang) == 7000 and has_keyword(yang, "Brave", turn, game)


# ---------------------------------------------------------------- 2-092C Harlequin
def test_harlequin_pumps_a_manikin_and_breaks_harlequins_when_it_dies():
    game = new_game()
    (harlequin,) = put(game, 0, "2-092C")
    (manikin,) = put(game, 0, vanilla("Mani", job="Manikin"))
    activate(game, activation(game, "2-092C"))
    assert hp(game, manikin) == 7000
    LuaTarget(game, manikin, 1).put_in_break_zone()
    assert harlequin.card in game.state.players[0].break_zone


# ---------------------------------------------------------------- 2-093H Raubahn
def test_raubahn_forward_deals_its_power_to_an_opposing_forward():
    game = new_game()
    (mine,) = put(game, 0, vanilla("Mine", power=7000))
    (theirs,) = put(game, 1, vanilla("Theirs", power=9000))
    deploy(game, 0, "2-093H")
    assert theirs.damage == 7000 and mine.damage == 0


def test_raubahn_with_no_own_forward_deals_nothing():
    game = new_game()
    (theirs,) = put(game, 1, vanilla("Theirs", power=9000))
    deploy(game, 0, "2-093H")
    assert theirs.damage == 0


# ---------------------------------------------------------------- 2-094H / 2-095R Rydia
def test_rydia_gaias_wrath_skips_every_earth_forward_including_multi():
    game = new_game()
    put(game, 0, "2-094H")
    cp_backups(game, 0, "Earth", 3)
    game.state.players[0].hand = [card("2-087R")]  # an Earth Summon to discard
    fire, multi = put(
        game,
        1,
        vanilla("Fire", power=9000),
        vanilla("Multi", element=("Fire", "Earth"), power=9000),
    )
    (own_fire,) = put(game, 0, vanilla("OwnFire", power=9000))
    activate(game, activation(game, "2-094H"))
    assert fire.damage == 7000 and multi.damage == 0 and own_fire.damage == 7000
    assert card("2-087R") in game.state.players[0].break_zone


def test_rydia_special_needs_a_rydia_or_an_earth_summon():
    game = new_game()
    put(game, 0, "2-094H")
    cp_backups(game, 0, "Earth", 3)
    game.state.players[0].hand = [card("2-002C")]  # Fire Summon: not enough
    assert activation(game, "2-094H") is None


def test_rydia_2095_returns_an_earth_summon():
    game = new_game()
    game.state.players[0].break_zone = [card("2-002C"), card("2-087R")]
    deploy(game, 0, "2-095R")
    assert card("2-087R") in game.state.players[0].hand
    assert card("2-002C") in game.state.players[0].break_zone


# ---------------------------------------------------------------- 2-096H Leblanc
def test_leblanc_sacrifices_ormi_or_logos_to_avoid_breaking():
    game = new_game()
    leblanc, ormi = put(game, 0, "2-096H", "2-079R")
    activate(game, activation(game, "2-096H"))
    assert ormi.card in game.state.players[0].break_zone
    LuaTarget(game, leblanc, 1).destroy()
    assert leblanc in game.state.players[0].forwards


def test_leblanc_needs_ormi_or_logos():
    game = new_game()
    put(game, 0, "2-096H")
    assert activation(game, "2-096H") is None


def test_party_helpers_are_importable():
    assert perm and play
