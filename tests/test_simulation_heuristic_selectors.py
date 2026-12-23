"""Heuristic sub-decision selectors and payment agent (issue #119, Stage A).

Covers the reviewed per-card polarity table (every targeting Opus I-III
code), the "heuristic" ``SeededSelectors`` mode (targets, multi-target, EX
Burst / "you may", discards), the heuristic payment agent, the per-seat
wiring (harness, ISMCTS simulations, CLI computer seats) and that
"deterministic", "random" and the default payment agent are unchanged.
"""

import json
import random
from dataclasses import replace

import pytest

from crystalvision.simulation.engine import heuristics, polarity
from crystalvision.simulation.engine.abilities import (
    CardEnteredField,
    PermanentRef,
    run_lua_effect,
)
from crystalvision.simulation.engine.agents import RandomAgent
from crystalvision.simulation.engine.cards import Card, load_card_database
from crystalvision.simulation.engine.rules import Game, GameRules
from crystalvision.simulation.engine.scripting import get_registry
from crystalvision.simulation.engine.state import Permanent
from crystalvision.simulation.envs.pettingzoo import (
    SUB_DECISION_SPECS,
    FFTCGAECEnv,
    SeededSelectors,
)
from crystalvision.simulation.learning import harness
from crystalvision.simulation.learning.policies import RandomPolicy

CARDS = load_card_database("fftcg_data.csv")
TABLE = polarity.load_table()
CODES = polarity.targeting_codes()


def make_card(code, *, card_type="Forward", cost=1, power=5000, element="Fire"):
    return Card(
        code=code,
        name=code,
        elements=(element,),
        cost=cost,
        power=power if card_type == "Forward" else 0,
        card_type=card_type,
    )


def make_game(selectors=None, hand=0):
    filler = CARDS.get("1-014C")
    kwargs = selectors.game_kwargs() if selectors is not None else {}
    game = Game(
        [[filler] * 20, [filler] * 20],
        seed=7,
        rules=GameRules(starting_hand=hand),
        **kwargs,
    )
    if selectors is not None:
        selectors.install_multi_target(game)
    for player in game.state.players:
        player.hand.clear()
    return game


def put(game, player, card):
    permanent = Permanent(card, entered_turn=0)
    zone = {"Forward": "forwards", "Backup": "backups", "Monster": "monsters"}
    getattr(game.state.players[player], zone[card.card_type]).append(permanent)
    return permanent


def refs_of(game, player, zone="forwards"):
    return tuple(
        PermanentRef(player, zone, index)
        for index in range(len(getattr(game.state.players[player], zone)))
    )


def heuristic(seed=1, **kwargs):
    return SeededSelectors(seed, mode="heuristic", **kwargs)


# ---------------------------------------------------------------------------
# The reviewed polarity table


def test_table_is_current_and_covers_every_targeting_code():
    assert CODES, "no targeting codes found"
    assert sorted(TABLE) == CODES
    assert polarity.dump_table(polarity.build_table()) == (
        polarity.TABLE_PATH.read_text(encoding="utf-8")
    ), "target_polarity.json is stale: python -m crystalvision.simulation.engine.polarity --write"
    assert {code.split("-")[0] for code in CODES} == {"1", "2", "3"}


def test_table_entries_are_well_formed():
    for code, entry in TABLE.items():
        assert entry["polarity"] in polarity.POLARITIES, code
        assert entry["kinds"] and set(entry["kinds"]) <= {
            "forward",
            "backup",
            "monster",
            "character",
        }, code
        if code in polarity.REVIEWED_OVERRIDES:
            assert entry["polarity"] == polarity.REVIEWED_OVERRIDES[code][0]
            assert entry["reviewed"] == polarity.REVIEWED_OVERRIDES[code][1]
    assert set(polarity.REVIEWED_OVERRIDES) <= set(TABLE)


# Hand-labelled from each card's printed text, independent of the classifier.
HEADLINE = {
    "1-004C": "harmful",  # Ifrit: 4000 damage
    "1-018L": "harmful",  # Bahamut: up to 2 opposing Forwards, 10000 damage
    "1-021H": "harmful",  # Firion: 4000 damage
    "1-023R": "harmful",  # Brynhildr: 7000 damage (EX Burst)
    "1-038R": "harmful",  # Shiva: dull and Freeze
    "1-124R": "harmful",  # Odin: break
    "1-127H": "harmful",  # Kain: -5000 power
    "1-178R": "harmful",  # Leviathan: return to hand
    "1-190S": "harmful",  # Bahamut Fury: 7000 damage
    "1-193S": "harmful",  # Jihl Nabaat: Freeze up to two
    "1-194S": "harmful",  # Snow: dull on block
    "1-211S": "harmful",  # Rygdea: 3000 damage
    "2-011L": "harmful",  # Tifa: cannot block
    "2-014H": "harmful",  # Basch: 9000 to up to 2 Forwards
    "3-005C": "harmful",  # Imaginary Brawler: cannot block
    "3-014C": "harmful",  # Cinque: must block
    "3-033L": "harmful",  # Genesis: dull and Freeze
    "1-019C": "beneficial",  # Chocobo Chick: activate a Backup
    "1-032C": "beneficial",  # Chemist: cannot be broken
    "1-115C": "beneficial",  # Geomancer: Brave
    "1-121C": "beneficial",  # Red Mage: Haste
    "1-161C": "beneficial",  # White Mage: activate a Forward
    "2-009R": "beneficial",  # Selphie: +power on an attacker
    "2-019R": "beneficial",  # Belias: +1000, Haste, First Strike
    "2-130C": "beneficial",  # Astrologian: activate a Forward
    "2-148H": "beneficial",  # Zemus: cannot be blocked
    "3-113R": "beneficial",  # Nine: +power to your Forward
    "1-216S": "mixed",  # Wakka: own buff on attack, damage-free debuff ability
    "2-093H": "mixed",  # Raubahn: one own and one opposing choice
    "1-133C": "none",  # Sage: Break Zone card choice
}


@pytest.mark.parametrize("code,expected", sorted(HEADLINE.items()))
def test_headline_cards_have_the_printed_polarity(code, expected):
    assert TABLE[code]["polarity"] == expected


@pytest.mark.parametrize("code", CODES)
def test_every_targeting_code_is_classified_and_selected_accordingly(code):
    """Table-driven: each code's polarity drives its pick on a contested board.

    Own Forwards are listed first (as the engine does), the opposing one is
    weaker: a harmful effect still goes to the opponent, a beneficial one
    to the strongest own Forward, an unclassified one keeps ``targets[0]``.
    """
    game = make_game()
    put(game, 0, make_card("OWN-WEAK", power=3000, cost=2))
    put(game, 0, make_card("OWN-STRONG", power=9000, cost=5))
    put(game, 1, make_card("OPP", power=4000, cost=3))
    source = make_card(code)
    refs = refs_of(game, 0) + refs_of(game, 1)
    pick = heuristic().target(game, 0, source, refs)
    kind = TABLE[code]["polarity"]
    if kind == "harmful":
        assert pick == PermanentRef(1, "forwards", 0)
    elif kind == "beneficial":
        assert pick == PermanentRef(0, "forwards", 1)
    else:
        assert pick == refs[0]


# ---------------------------------------------------------------------------
# Targets


def test_harmful_effects_never_pick_own_while_an_opposing_target_exists():
    harmful = [code for code in CODES if TABLE[code]["polarity"] == "harmful"]
    rng = random.Random(0)
    for code in harmful:
        for _ in range(3):
            game = make_game()
            own = [
                make_card(f"O{i}", power=rng.randrange(1, 12) * 1000) for i in range(3)
            ]
            opp = [
                make_card(f"P{i}", power=rng.randrange(1, 12) * 1000) for i in range(2)
            ]
            for card in own:
                put(game, 0, card)
            for card in opp:
                put(game, 1, card)
            refs = refs_of(game, 0) + refs_of(game, 1)
            pick = heuristic(rng.randrange(100)).target(game, 0, make_card(code), refs)
            assert pick.player == 1
            strongest = max(card.power for card in opp)
            assert game.power_of(game.resolve_permanent(pick)) == strongest


def test_beneficial_effects_prefer_own_and_pick_the_strongest():
    game = make_game()
    put(game, 0, make_card("A", power=2000))
    put(game, 0, make_card("B", power=8000))
    put(game, 1, make_card("C", power=12000))
    refs = refs_of(game, 0) + refs_of(game, 1)
    code = next(c for c in CODES if TABLE[c]["polarity"] == "beneficial")
    assert heuristic().target(game, 0, make_card(code), refs) == refs[1]


def test_harmful_with_only_own_targets_takes_the_weakest_and_ties_are_seeded():
    game = make_game()
    put(game, 0, make_card("A", power=8000))
    put(game, 0, make_card("B", power=2000))
    put(game, 0, make_card("C", power=2000))
    refs = refs_of(game, 0)
    code = next(c for c in CODES if TABLE[c]["polarity"] == "harmful")
    picks = [heuristic(s).target(game, 0, make_card(code), refs) for s in range(8)]
    assert set(picks) <= {refs[1], refs[2]}
    assert picks == [
        heuristic(s).target(game, 0, make_card(code), refs) for s in range(8)
    ]


def test_unknown_source_keeps_the_default_and_empty_targets_return_none():
    game = make_game()
    put(game, 0, make_card("A"))
    put(game, 1, make_card("B"))
    refs = refs_of(game, 0) + refs_of(game, 1)
    assert heuristic().target(game, 0, make_card("NOT-A-CARD"), refs) == refs[0]
    assert heuristic().target(game, 0, None, refs) == refs[0]
    assert heuristic().target(game, 0, make_card("1-021H"), ()) is None


def test_permanent_sources_are_classified_through_their_card():
    game = make_game()
    put(game, 0, make_card("A", power=9000))
    put(game, 1, make_card("B", power=1000))
    source = put(game, 0, CARDS.get("1-021H"))
    refs = refs_of(game, 0)[:1] + refs_of(game, 1)
    assert heuristic().target(game, 0, source, refs) == refs[1]


def test_firion_enters_and_damages_the_opposing_forward_not_its_own():
    """End to end through the engine: the default hits the first (own) Forward."""
    results = {}
    for name, selectors in (
        ("deterministic", SeededSelectors(1)),
        ("heuristic", heuristic()),
    ):
        game = make_game(selectors)
        own = put(game, 0, make_card("OWN", power=4000))
        opp = put(game, 1, make_card("OPP", power=9000))
        firion = put(game, 0, CARDS.get("1-021H"))
        firion.entered_turn = game.state.turn
        game.ability_resolver.collect(game, CardEnteredField(0, firion))
        game.ability_resolver.resolve_all(game)
        results[name] = (own.damage, opp.damage)
    assert results["deterministic"] == (4000, 0)  # the measured problem
    assert results["heuristic"] == (0, 4000)


def test_summon_with_ex_burst_choice_hits_the_opposing_forward():
    selectors = heuristic()
    game = make_game(selectors)
    own = put(game, 0, make_card("OWN", power=9000))
    opp = put(game, 1, make_card("OPP", power=3000))
    handler = get_registry().handler("1-190S", "play")
    run_lua_effect(game, handler, 0, CARDS.get("1-190S"))
    assert own.damage == 0 and opp.damage == 5000


# ---------------------------------------------------------------------------
# Multi-target


def test_multi_target_up_to_stops_at_the_opposing_side():
    game = make_game()
    put(game, 0, make_card("A", power=9000))
    put(game, 0, make_card("B", power=8000))
    put(game, 1, make_card("C", power=1000))
    refs = refs_of(game, 0) + refs_of(game, 1)
    pick = heuristic().multi_target(game, 0, make_card("1-193S"), refs, 0, 2)
    assert pick == (PermanentRef(1, "forwards", 0),)
    # A required count that the opposing side cannot fill takes the weakest own.
    pick = heuristic().multi_target(game, 0, make_card("1-193S"), refs, 2, 2)
    assert pick == (PermanentRef(1, "forwards", 0), PermanentRef(0, "forwards", 1))


def test_multi_target_orders_by_strength_and_unknown_keeps_the_first_picks():
    game = make_game()
    for power in (1000, 7000, 3000):
        put(game, 1, make_card(f"P{power}", power=power))
    refs = refs_of(game, 1)
    assert heuristic().multi_target(game, 0, make_card("1-193S"), refs, 0, 2) == (
        refs[1],
        refs[2],
    )
    assert heuristic().multi_target(game, 0, make_card("X"), refs, 0, 2) == refs[:2]


def test_up_to_two_freeze_through_the_engine_spares_own_forwards():
    for mode, expected, opp_frozen in (
        ("deterministic", (True, True), False),  # the measured problem
        ("heuristic", (False, False), True),
    ):
        selectors = SeededSelectors(1, mode=mode)
        game = make_game(selectors)
        own = [put(game, 0, make_card(f"O{i}")) for i in range(2)]
        opp = put(game, 1, make_card("OPP"))
        jihl = put(game, 0, CARDS.get("1-193S"))
        jihl.entered_turn = game.state.turn
        game.ability_resolver.collect(game, CardEnteredField(0, jihl))
        game.ability_resolver.resolve_all(game)
        assert tuple(p.frozen for p in own) == expected
        assert opp.frozen is opp_frozen


def test_multi_target_selector_is_only_installed_for_heuristic_seats():
    assert make_game(SeededSelectors(1)).ability_resolver.multi_target_selector is None
    assert (
        make_game(
            SeededSelectors(1, mode="random")
        ).ability_resolver.multi_target_selector
        is None
    )
    mixed = SeededSelectors(1, seat_modes={1: "heuristic"})
    game = make_game(mixed)
    assert game.ability_resolver.multi_target_selector == mixed.multi_target


# ---------------------------------------------------------------------------
# EX Burst, "you may" and discards


def test_ex_burst_and_optional_decline_a_harmful_effect_that_can_only_hit_own():
    game = make_game()
    put(game, 0, make_card("OWN"))
    harmful = CARDS.get("1-004C")  # Ifrit
    beneficial = make_card(
        next(c for c in CODES if TABLE[c]["polarity"] == "beneficial")
    )
    selector = heuristic()
    assert selector.ex_burst(game, 0, harmful) is False
    assert selector.optional(game, 0, harmful) is False
    assert selector.ex_burst(game, 0, beneficial) is True
    assert selector.ex_burst(game, 0, make_card("UNKNOWN")) is True
    put(game, 1, make_card("OPP"))
    assert selector.ex_burst(game, 0, harmful) is True
    assert selector.optional(game, 0, harmful) is True
    # Nothing on either side: no self-harm to avoid, keep the default (yes).
    empty = make_game()
    assert selector.ex_burst(empty, 0, harmful) is True


def test_ex_burst_checks_the_kind_the_effect_targets():
    game = make_game()
    put(game, 0, make_card("OWN"))
    put(game, 1, make_card("OPP-BACKUP", card_type="Backup"))
    forward_effect = CARDS.get("1-004C")
    assert TABLE["1-004C"]["kinds"] == ["forward"]
    assert heuristic().ex_burst(game, 0, forward_effect) is False


def test_discard_takes_the_cheapest_hand_card_with_a_seeded_tiebreak():
    game = make_game()
    hand = (make_card("A", cost=5), make_card("B", cost=1), make_card("C", cost=1))
    picks = [heuristic(s).discard(game, 0, hand) for s in range(10)]
    assert set(picks) == {1, 2}
    assert picks == [heuristic(s).discard(game, 0, hand) for s in range(10)]
    assert heuristic().discard(game, 0, ()) is None
    assert (
        heuristic().discard(game, 0, (make_card("Z", cost=9), make_card("Y", cost=2)))
        == 1
    )


# ---------------------------------------------------------------------------
# Payments


def payment_game(hand_cards, backups):
    game = make_game()
    for card in hand_cards:
        game.state.players[0].hand.append(card)
    for card in backups:
        put(game, 0, card)
    return game


def play_action(game, hand_index):
    from crystalvision.simulation.engine.actions import PlayCard

    return PlayCard(hand_index)


def test_payment_never_discards_when_a_backup_only_payment_exists():
    checked = 0
    for seed in range(20):
        game = payment_game(
            [make_card("TARGET", card_type="Forward", cost=2)]
            + [make_card(f"H{i}", cost=1 + i % 4) for i in range(4)],
            [make_card(f"B{i}", card_type="Backup", cost=1) for i in range(3)],
        )
        action = play_action(game, 0)
        options = game.payment_options_for_action(action)
        backup_only = [p for p in options if not p.discards]
        assert backup_only, "scenario needs a Backup-only payment"
        paid = heuristics.HeuristicPaymentAgent(seed).choose_payment(game, action)
        assert paid.payment in options
        assert not paid.payment.discards
        checked += 1
    assert checked == 20


def test_payment_prefers_fewest_discards_then_lowest_cost_then_fewest_backups():
    game = payment_game(
        [make_card("T", cost=4)]
        + [make_card("CHEAP", cost=1), make_card("DEAR", cost=6)],
        [make_card("B", card_type="Backup", cost=1)],
    )
    action = play_action(game, 0)
    options = game.payment_options_for_action(action)
    scores = [heuristics.payment_score(p, game.state.players[0].hand) for p in options]
    best = min(scores)
    paid = heuristics.HeuristicPaymentAgent(3).choose_payment(game, action).payment
    assert heuristics.payment_score(paid, game.state.players[0].hand) == best
    # Score order is (discards, discarded cost, Backups): spot-check the key.
    hand = game.state.players[0].hand
    cheap, dear = [i for i, c in enumerate(hand) if c.code in ("CHEAP", "DEAR")]
    from crystalvision.simulation.engine.actions import Payment

    assert heuristics.payment_score(Payment(discards=(cheap,)), hand) < (
        heuristics.payment_score(Payment(discards=(dear,)), hand)
    )
    assert heuristics.payment_score(Payment(backups=(0, 1)), hand) < (
        heuristics.payment_score(Payment(discards=(cheap,)), hand)
    )
    assert heuristics.payment_score(Payment(backups=(0,)), hand) < (
        heuristics.payment_score(Payment(backups=(0, 1)), hand)
    )


def test_payment_ties_are_seeded_and_the_default_agent_is_unchanged():
    game = payment_game(
        [make_card("T", cost=2)],
        [make_card(f"B{i}", card_type="Backup", cost=1) for i in range(3)],
    )
    action = play_action(game, 0)
    first = [
        heuristics.HeuristicPaymentAgent(s).choose_payment(game, action)
        for s in range(6)
    ]
    again = [
        heuristics.HeuristicPaymentAgent(s).choose_payment(game, action)
        for s in range(6)
    ]
    assert first == again
    # RandomAgent (the env's payment agent) still draws uniformly from all options.
    options = game.payment_options_for_action(action)
    assert RandomAgent(5).choose_payment(game, action) == replace(
        action, payment=random.Random(5).choice(options)
    )


def test_seat_payments_route_to_the_paying_seat():
    class Tag:
        def __init__(self, tag):
            self.tag = tag

        def choose_payment(self, game, action):
            return self.tag

    game = make_game()
    router = heuristics.SeatPayments([Tag("zero"), Tag("one")])
    assert router.choose_payment(game, play_action(game, 0)) == "zero"
    game.state.turn_player = 1
    game.decision_player_override = None
    if game.decision_player == 1:
        assert router.choose_payment(game, play_action(game, 0)) == "one"


# ---------------------------------------------------------------------------
# Modes, per-seat wiring and byte-identical legacy behaviour


class LegacySelectors:
    """The pre-#119 ``SeededSelectors`` (verbatim logic) as the oracle."""

    def __init__(self, seed, mode):
        self.mode, self.rng = mode, random.Random(seed)

    def target(self, _g, _c, _s, targets):
        if not targets:
            return None
        return targets[0] if self.mode == "deterministic" else self.rng.choice(targets)

    def ex_burst(self, *_):
        return True if self.mode == "deterministic" else self.rng.random() < 0.5

    optional = ex_burst

    def discard(self, _g, _p, hand):
        if not hand:
            return None
        return 0 if self.mode == "deterministic" else self.rng.randrange(len(hand))


@pytest.mark.parametrize("mode", ["deterministic", "random"])
def test_old_modes_are_byte_identical_to_the_previous_implementation(mode):
    game = make_game()
    new, old = SeededSelectors(11, mode=mode), LegacySelectors(11, mode)
    rng = random.Random(4)
    refs = tuple(PermanentRef(i % 2, "forwards", i) for i in range(5))
    hand = tuple(make_card(f"H{i}", cost=i) for i in range(4))
    for step in range(200):
        kind = rng.choice(["target", "ex_burst", "optional", "discard"])
        player = rng.randrange(2)
        if kind == "target":
            args = (game, player, None, refs[: rng.randrange(0, 6)])
        elif kind == "discard":
            args = (game, player, hand[: rng.randrange(0, 5)])
        else:
            args = (game, player, None)
        assert getattr(new, kind)(*args) == getattr(old, kind)(*args), (step, kind)
    assert new.rng.getstate() == old.rng.getstate()


def test_modes_and_per_seat_mapping_are_validated_and_described():
    assert SeededSelectors(1).describe() == {
        "targets": ["deterministic", "deterministic"],
        "payments": ["random", "random"],
    }
    both = SeededSelectors.from_spec(5, "heuristic")
    assert both.describe() == {
        "targets": ["heuristic", "heuristic"],
        "payments": ["heuristic", "heuristic"],
    }
    seat = SeededSelectors.from_spec(5, {1: "heuristic"})
    assert seat.describe() == {
        "targets": ["deterministic", "heuristic"],
        "payments": ["random", "heuristic"],
    }
    assert SeededSelectors(1, seat_modes={0: "random"}).seat_modes == (
        "random",
        "deterministic",
    )
    assert harness.sub_decisions_record() == SeededSelectors(1).describe()
    for bad in (
        lambda: SeededSelectors(1, mode="nope"),
        lambda: SeededSelectors(1, seat_modes=["heuristic"]),
        lambda: SeededSelectors(1, payment_modes="nope"),
        lambda: SeededSelectors.from_spec(1, "nope"),
        lambda: SeededSelectors(1, seat_modes={2: "random"}),
    ):
        with pytest.raises(ValueError):
            bad()
    assert set(SUB_DECISION_SPECS) >= {"deterministic", "random", "heuristic"}


def test_seat_modes_apply_to_the_choosing_seat_only():
    game = make_game()
    put(game, 0, make_card("A", power=9000))
    put(game, 1, make_card("B", power=1000))
    refs = refs_of(game, 0) + refs_of(game, 1)
    source = make_card("1-021H")
    selectors = SeededSelectors(1, seat_modes={1: "heuristic"})
    assert selectors.target(game, 0, source, refs) == refs[0]  # seat 0: default
    seat1 = refs_of(game, 1) + refs_of(game, 0)  # own field first, as the engine does
    assert selectors.target(game, 1, source, seat1) == seat1[1]  # seat 1: heuristic
    assert (
        selectors.discard(game, 0, (make_card("a", cost=3), make_card("b", cost=1)))
        == 0
    )
    assert (
        selectors.discard(game, 1, (make_card("a", cost=3), make_card("b", cost=1)))
        == 1
    )
    assert selectors.needs_reseed and selectors.uses_heuristic
    assert not SeededSelectors(1).needs_reseed
    assert SeededSelectors(1, mode="random").needs_reseed
    assert not SeededSelectors(1, mode="random").uses_heuristic


def decks():
    return harness_decks()


def harness_decks():
    from crystalvision.simulation.learning.decks import starter_decks

    return starter_decks()


def play(seed, **kwargs):
    decks = harness_decks()
    pair = sorted(decks)[:2]
    return harness.play_game(
        decks,
        (pair[0], pair[1]),
        [RandomPolicy(seed), RandomPolicy(seed + 1)],
        seed=seed,
        first_player=seed % 2,
        **kwargs,
    )


def test_play_game_defaults_equal_explicit_deterministic_and_records_the_mode():
    base = play(21)
    explicit = play(21, selectors=SeededSelectors(21))
    named = play(21, sub_decisions="deterministic")
    assert (base.winner, base.steps, base.turns) == (
        explicit.winner,
        explicit.steps,
        explicit.turns,
    )
    assert (base.winner, base.steps, base.turns) == (
        named.winner,
        named.steps,
        named.turns,
    )
    assert base.sub_decisions == SeededSelectors(1).describe()


def test_play_game_heuristic_is_reproducible_records_its_mode_and_differs():
    first = play(21, sub_decisions="heuristic")
    again = play(21, sub_decisions="heuristic")
    assert first == again
    assert first.sub_decisions == SeededSelectors.from_spec(1, "heuristic").describe()
    seat = play(21, sub_decisions={0: "heuristic"})
    assert seat.sub_decisions["targets"] == ["heuristic", "deterministic"]
    with pytest.raises(ValueError):
        play(21, selectors=SeededSelectors(21), sub_decisions="heuristic")
    # At least one of several seeds plays differently under the new mode.
    assert any(
        (play(s).steps, play(s).winner)
        != (
            play(s, sub_decisions="heuristic").steps,
            play(s, sub_decisions="heuristic").winner,
        )
        for s in range(30, 36)
    )


def test_env_payment_agent_follows_the_selectors_payment_modes():
    decks = harness_decks()
    pair = [decks[name] for name in sorted(decks)[:2]]

    def env_with(selectors):
        env = FFTCGAECEnv(pair, seed=3, action_mode="base", selectors=selectors)
        env.reset(seed=3)
        return env

    assert type(env_with(None).payment_agent) is RandomAgent
    assert type(env_with(SeededSelectors(3)).payment_agent) is RandomAgent
    assert (
        type(env_with(SeededSelectors(3, mode="random")).payment_agent) is RandomAgent
    )
    assert (
        type(env_with(SeededSelectors.from_spec(3, "heuristic")).payment_agent)
        is heuristics.HeuristicPaymentAgent
    )
    mixed = env_with(SeededSelectors.from_spec(3, {0: "heuristic"})).payment_agent
    assert type(mixed) is heuristics.SeatPayments
    assert type(mixed.agents[0]) is heuristics.HeuristicPaymentAgent
    assert type(mixed.agents[1]) is RandomAgent


def test_heuristic_selectors_reseed_from_the_game_seed_on_reset():
    decks = harness_decks()
    pair = [decks[name] for name in sorted(decks)[:2]]
    selectors = SeededSelectors.from_spec(0, "heuristic")
    env = FFTCGAECEnv(pair, seed=9, action_mode="base", selectors=selectors)
    env.reset(seed=9)
    state = selectors.rng.getstate()
    selectors.rng.random()
    env.reset(seed=9)
    assert selectors.rng.getstate() == state


# ---------------------------------------------------------------------------
# ISMCTS simulations


def test_ismcts_simulations_use_the_requested_sub_decisions():
    from crystalvision.simulation.learning.ismcts import ISMCTSPolicy

    decks = harness_decks()
    pair = [decks[name] for name in sorted(decks)[:2]]
    env = FFTCGAECEnv(pair, seed=5, action_mode="base", selectors=SeededSelectors(5))
    env.reset(seed=5)

    default = ISMCTSPolicy(iterations=2, seed=1)
    sim = default._simulation_env(env, 0, random.Random(1))
    assert type(sim.payment_agent) is RandomAgent
    assert sim.selectors.describe() == SeededSelectors(1).describe()

    opted = ISMCTSPolicy(iterations=2, seed=1, sim_sub_decisions="heuristic")
    sim = opted._simulation_env(env, 0, random.Random(1))
    assert type(sim.payment_agent) is heuristics.HeuristicPaymentAgent
    assert sim.selectors.describe()["targets"] == ["heuristic", "heuristic"]
    assert sim.game.ability_resolver.multi_target_selector == sim.selectors.multi_target
    assert (
        env.game.ability_resolver.multi_target_selector is None
    )  # live game untouched

    with pytest.raises(ValueError):
        ISMCTSPolicy(iterations=2, sim_sub_decisions="nope")


def test_ismcts_search_with_heuristic_simulations_is_reproducible_and_clean():
    from crystalvision.simulation.learning.ismcts import ISMCTSPolicy

    decks = harness_decks()
    pair = [decks[name] for name in sorted(decks)[:2]]
    picks = []
    for _ in range(2):
        env = FFTCGAECEnv(
            pair, seed=5, action_mode="base", selectors=SeededSelectors(5)
        )
        env.reset(seed=5)
        policy = ISMCTSPolicy(
            iterations=8, seed=2, verify=True, sim_sub_decisions="heuristic"
        )
        seat = env.possible_agents.index(env.agent_selection)
        picks.append(policy.choose_index(env, seat))
        assert policy.stats["contamination"] == 0
    assert picks[0] == picks[1]


# ---------------------------------------------------------------------------
# Metadata and CLI


def test_eval_specs_record_the_sub_decision_mode():
    from crystalvision.simulation.learning import extended

    res = extended.job("same_FFX", 1, 4, 2, 1, 4, (0,), None, weight_average=True)
    assert res["eval_spec"]["sub_decisions"] == harness.sub_decisions_record()
    assert res["eval_spec"]["sub_decisions"]["targets"] == ["deterministic"] * 2


def test_default_greedy_eval_equals_explicit_deterministic_sub_decisions():
    """The learners' eval schedule is unchanged by the new (opt-in) parameter."""
    from crystalvision.simulation.learning import extended
    from crystalvision.simulation.learning.linear_q import LinearQAgent

    def run(**kwargs):
        agent = LinearQAgent(seed=3, weight_average=True)
        return extended.greedy_eval(agent, "starter_mix", 3, (0,), 5_000_000, **kwargs)

    default = run()
    assert default == run(sub_decisions="deterministic")
    assert default == run(sub_decisions=None)


def test_cli_heuristic_choices_wire_computer_seats_only(monkeypatch, tmp_path):
    import crystalvision.simulate as simulate

    seen = {}

    class Spy(simulate.Game):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen["game"] = self

    monkeypatch.setattr(simulate, "Game", Spy)
    base = ["2016_FFVII", "2016_FFX", "--seed", "3", "--max-steps", "5"]
    simulate.main(base + ["--computer-choices", "heuristic"])
    game = seen["game"]
    assert game.ability_resolver.multi_target_selector is not None
    selector = game.ability_resolver.target_selector.__self__
    assert selector.seat_modes == ("heuristic", "heuristic")
    assert selector.payment_modes == ("heuristic", "heuristic")

    simulate.main(base)
    assert seen["game"].ability_resolver.multi_target_selector is None

    # The human seat (seat 1 of the CLI) keeps the engine defaults.
    monkeypatch.setattr(
        "builtins.input", lambda prompt="": "n" if "Mulligan" in prompt else "0"
    )
    simulate.main(base + ["--human", "--computer-choices", "heuristic"])
    selector = seen["game"].ability_resolver.target_selector.__self__
    assert selector.seat_modes == ("deterministic", "heuristic")


def test_cli_heuristic_game_saves_and_resumes(tmp_path):
    import crystalvision.simulate as simulate

    path = tmp_path / "game.json"
    code = simulate.main(
        [
            "2016_FFVII",
            "2016_FFX",
            "--seed",
            "3",
            "--computer-choices",
            "heuristic",
            "--save",
            str(path),
        ]
    )
    assert code == 0 and path.exists()
    assert json.loads(path.read_text())["meta"]["computer_choices"] == "heuristic"
    assert (
        simulate.main(["--resume", str(path), "--computer-choices", "heuristic"]) == 0
    )


# ---------------------------------------------------------------------------
# The pre-registered A/B runner (docs/phase-subdecisions-protocol.md)


def test_ab_protocol_constants_are_the_registered_ones():
    from crystalvision.simulation.learning import phase_subdecisions as ab

    assert ab.CONDITIONS == (
        "starter_mix",
        "random_opus1",
        "same_FFVII",
        "same_FFX",
        "same_FFXIII",
    )
    assert ab.POLICIES == ("random", "snapshot")
    assert ab.ARMS == {
        "control": None,
        "targets": "heuristic-targets",
        "payments": "heuristic-payments",
        "both": "heuristic",
    }
    assert ab.GAMES == 1000 and ab.SPACES == {
        "random": 94_000_000,
        "snapshot": 95_000_000,
    }
    assert (ab.MIN_EFFECT, ab.MIN_POSITIVE_CONDITIONS) == (0.05, 4)
    doc = (
        polarity.TABLE_PATH.parents[3] / "docs" / "phase-subdecisions-protocol.md"
    ).read_text()
    for needle in ("94,000,000", "95,000,000", "1,000 per", "+0.05", "4 of the 5"):
        assert needle in doc


def test_ab_schedule_is_paired_balanced_and_on_fresh_seeds():
    from crystalvision.simulation.learning import extended, phase_subdecisions as ab

    plans = [ab.schedule("random", "same_FFX", i) for i in range(ab.GAMES)]
    assert len({p["seed"] for p in plans}) == ab.GAMES
    combos = {}
    for plan in plans:
        key = (plan["seat_a"], plan["first_player"])
        combos[key] = combos.get(key, 0) + 1
    assert combos == {(0, 0): 250, (1, 0): 250, (0, 1): 250, (1, 1): 250}
    spaces = [
        value
        for name, value in vars(extended).items()
        if name.endswith("_SPACE") and isinstance(value, int)
    ]
    for space in spaces:
        assert space < 90_000_000 or space > 96_000_000
    seeds = {
        ab.schedule(policy, condition, i)["seed"]
        for policy in ab.POLICIES
        for condition in ab.CONDITIONS
        for i in (0, ab.GAMES - 1)
    }
    assert all(94_000_000 <= s < 96_000_000 for s in seeds)


def test_ab_statistics():
    from crystalvision.simulation.learning import phase_subdecisions as ab

    arm = [{"index": i, "aborted": False, "won": i < 6} for i in range(10)]
    ctl = [{"index": i, "aborted": False, "won": i in (0, 1, 2, 7)} for i in range(10)]
    ctl[9] = {"index": 9, "aborted": True}
    assert ab.paired(arm, ctl) == (9, 6, 4, 3, 1)  # game 9 excluded from both
    assert ab.paired_diff(9, 3, 1)[0] == pytest.approx(2 / 9)
    assert ab.paired_diff(0, 0, 0) == (0.0, 0.0, 0.0)
    assert ab.mcnemar_p(0, 0) == 1.0
    assert ab.mcnemar_p(10, 0) == pytest.approx(2 / 1024)
    assert ab.mcnemar_p(5, 5) == 1.0


def test_ab_tiny_run_records_arms_and_control_matches_the_default():
    from crystalvision.simulation.learning import phase_subdecisions as ab

    base = {"policy": "random", "condition": "same_FFX", "start": 0, "stop": 4}
    control = ab.play_cell({**base, "arm": "control"})
    both = ab.play_cell({**base, "arm": "both"})
    assert [g["index"] for g in control["games"]] == [0, 1, 2, 3]
    assert control == ab.play_cell({**base, "arm": "control"})
    raw = {
        "cells": [
            {
                "policy": "random",
                "condition": "same_FFX",
                "arm": arm,
                "games": cell["games"],
            }
            for arm, cell in (("control", control), ("both", both))
        ]
    }
    for cond in ab.CONDITIONS:
        if cond != "same_FFX":
            for arm, cell in (("control", control), ("both", both)):
                raw["cells"].append(
                    {
                        "policy": "random",
                        "condition": cond,
                        "arm": arm,
                        "games": cell["games"],
                    }
                )
    summary = ab.summarize(raw)
    assert "random/both" in summary["pooled"]
    assert summary["pooled"]["random/control"]["diff_vs_control"][0] == 0
    assert "### random" in ab.markdown(summary)


def test_ismcts_clones_a_live_heuristic_env_without_sharing_selectors():
    from crystalvision.simulation.learning.ismcts import ISMCTSPolicy

    decks = harness_decks()
    pair = [decks[name] for name in sorted(decks)[:2]]
    selectors = SeededSelectors.from_spec(5, "heuristic")
    env = FFTCGAECEnv(pair, seed=5, action_mode="base", selectors=selectors)
    env.reset(seed=5)
    sim = ISMCTSPolicy(iterations=2, seed=1)._simulation_env(env, 0, random.Random(1))
    assert sim.selectors is not selectors
    assert sim.game.ability_resolver.multi_target_selector.__self__ is sim.selectors
    assert sim.game.ability_resolver.target_selector.__self__ is sim.selectors
    assert type(sim.payment_agent) is heuristics.HeuristicPaymentAgent
    policy = ISMCTSPolicy(iterations=6, seed=2, verify=True)
    seat = env.possible_agents.index(env.agent_selection)
    policy.choose_index(env, seat)
    assert policy.stats["contamination"] == 0
