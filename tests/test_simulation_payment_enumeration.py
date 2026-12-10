"""Payment enumeration matches the original exhaustive algorithm.

Game.payment_options_for_spec prunes source combinations that cannot
produce a legal payment and skips re-validating the payments it builds.
These tests pin its output, order included (agents pick payments by
index), to the original algorithm kept below, on randomized hands,
Backups and payment specs, and check every listed payment against the
full validator.
"""

import itertools
import random

import pytest

from crystalvision.simulation.engine.actions import Payment, PaymentSpec
from crystalvision.simulation.engine.cards import load_card_database
from crystalvision.simulation.engine.rules import LIGHT_DARK, Game, GameRules
from crystalvision.simulation.engine.state import Permanent

pytest.importorskip("lupa")

CARDS = load_card_database()
OPUS1 = [card for card in CARDS if card.code.startswith("1-")]
LIGHT_OR_DARK = [card for card in OPUS1 if set(card.elements) & LIGHT_DARK]
MULTI_ELEMENT = [card for card in CARDS if len(card.elements) > 1]
# any-Element Backups (1-183H, 1-184H), copied/gained Elements (1-103C,
# 1-107L) and a script without payment data (1-081R).
SCRIPTED = [
    CARDS.get(code) for code in ("1-183H", "1-184H", "1-103C", "1-107L", "1-081R")
]
ELEMENTS = ["Fire", "Ice", "Wind", "Earth", "Lightning", "Water", "Light", "Dark"]


def _reference_payment_options(
    self,
    spec: PaymentSpec,
    *,
    include_extra_sources: bool = False,
    limit: int | None = None,
    player_index: int | None = None,
) -> list[Payment]:
    """Game.payment_options_for_spec as it was before the pruning (8a0bd0d).

    One change since: spent CP is iterated in first-seen order, as the
    engine now does, instead of hash-seed-dependent set order.
    """
    player = (
        self.active_player()
        if player_index is None
        else self.state.players[player_index]
    )
    backups = [
        index
        for index, source in enumerate(player.backups)
        if not source.dull and index != spec.excluded_backup
    ]
    discards = [
        index
        for index, card in enumerate(player.hand)
        if index != spec.excluded_hand and not set(card.elements) & LIGHT_DARK
    ]
    special_indices = (
        [
            index
            for index, card in enumerate(player.hand)
            if (
                card.name == spec.special_discard_name
                if spec.special_discard_name is not None
                else card.code == spec.special_discard_code
            )
            and index != spec.excluded_hand
        ]
        if spec.special_discard_code is not None
        or spec.special_discard_name is not None
        else [None]
    )
    sacrifice_indices = (
        list(range(len(player.backups))) if spec.sacrifice_backup else [None]
    )
    cost_discard_indices: list[int | None] = (
        list(range(len(player.hand))) if spec.discard_cost else [None]  # type: ignore[list-item]
    )
    options: list[Payment] = []
    # Memoize per-backup data that cannot change during this call:
    # avoids recomputing _script_flag + elements_of inside nested
    # itertools.combinations/products (which re-scan per generated combo).
    backup_any_element = {
        index: self._script_flag(player.backups[index], "backup_any_element")
        for index in backups
    }
    backup_elements_cache = {
        index: self.elements_of(player.backups[index])
        for index in backups
        if not backup_any_element[index]
    }
    ANY_ELEMENTS = ("Fire", "Ice", "Wind", "Earth", "Lightning", "Water")
    for backup_count in range(len(backups) + 1):
        for backup_indices in itertools.combinations(backups, backup_count):
            backup_elements_options = itertools.product(
                *(
                    (
                        ANY_ELEMENTS
                        if backup_any_element[index]
                        else backup_elements_cache[index]
                    )
                    for index in backup_indices
                )
            )
            for backup_elements in backup_elements_options:
                for discard_count in range(len(discards) + 1):
                    for discard_indices in itertools.combinations(
                        discards, discard_count
                    ):
                        for discard_elements in itertools.product(
                            *(player.hand[index].elements for index in discard_indices)
                        ):
                            generated = list(backup_elements)
                            for element in discard_elements:
                                generated.extend([element] * self.rules.cp_per_discard)
                            if len(generated) < spec.required_total:
                                continue
                            if (
                                not include_extra_sources
                                and not spec.x_cost
                                and len(generated) > spec.required_total + 1
                            ):
                                continue
                            if spec.x_cost:
                                spend_sizes = range(
                                    spec.required_total,
                                    min(
                                        len(generated),
                                        spec.required_total
                                        + (
                                            spec.x_max
                                            if spec.x_max is not None
                                            else len(generated)
                                        ),
                                    )
                                    + 1,
                                )
                            else:
                                spend_sizes = (spec.required_total,)
                            spent_options = dict.fromkeys(
                                tuple(sorted(generated[token] for token in token_ids))
                                for size in spend_sizes
                                for token_ids in itertools.combinations(
                                    range(len(generated)), size
                                )
                            )
                            for spent_cp in spent_options:
                                if not self._covers_requirements(
                                    spent_cp, spec.required_elements
                                ):
                                    continue
                                for special_discard in special_indices:
                                    if (
                                        special_discard is not None
                                        and special_discard in discard_indices
                                    ):
                                        continue
                                    for sacrifice_backup in sacrifice_indices:
                                        if sacrifice_backup in backup_indices:
                                            continue
                                        for cost_discard in cost_discard_indices:
                                            if cost_discard is not None and (
                                                cost_discard in discard_indices
                                                or cost_discard == special_discard
                                                or cost_discard == spec.excluded_hand
                                            ):
                                                continue
                                            payment = Payment(
                                                backups=backup_indices,
                                                discards=discard_indices,
                                                backup_elements=tuple(backup_elements),
                                                discard_elements=tuple(
                                                    discard_elements
                                                ),
                                                spent_cp=spent_cp,
                                                special_discard=special_discard,
                                                sacrifice_backup=sacrifice_backup,
                                                cost_discard=cost_discard,
                                            )
                                            if self._can_pay_spec(
                                                spec, payment, player_index
                                            ):
                                                if payment not in options:
                                                    options.append(payment)
                                                    if (
                                                        limit is not None
                                                        and len(options) >= limit
                                                    ):
                                                        return options
    return options


def _random_card(rng):
    roll = rng.random()
    if roll < 0.1:
        return rng.choice(LIGHT_OR_DARK)
    if roll < 0.25:
        return rng.choice(MULTI_ELEMENT)
    if roll < 0.35:
        return rng.choice(SCRIPTED)
    return rng.choice(OPUS1)


def _random_case(rng, affordable):
    filler = OPUS1[0]
    game = Game(
        [[filler] * 20, [filler] * 20],
        seed=rng.randrange(10**6),
        rules=GameRules(starting_hand=0, cp_per_discard=rng.choice([2, 2, 2, 1, 3, 0])),
    )
    turn = game.state.turn
    for seat in (0, 1):
        player = game.state.players[seat]
        player.hand = [_random_card(rng) for _ in range(rng.randint(0, 5))]
        player.backups = []
        for _ in range(rng.randint(0, 4)):
            backup = Permanent(_random_card(rng), dull=rng.random() < 0.25)
            if rng.random() < 0.1:
                backup.named_element = rng.choice(ELEMENTS)
                backup.named_element_turn = turn if rng.random() < 0.7 else turn - 1
            if rng.random() < 0.08:
                backup.abilities_suppressed_turn = turn
            player.backups.append(backup)
        player.forwards = [
            Permanent(_random_card(rng)) for _ in range(rng.randint(0, 3))
        ]
    payer = rng.choice([None, 0, 1])
    player = game.state.players[game.state.turn_player if payer is None else payer]
    x_cost = rng.random() < 0.15
    extra = rng.random() < 0.2
    if x_cost or extra:  # keep the exhaustive reference fast
        player.hand = player.hand[:4]
        player.backups = player.backups[:3]
    held = [e for c in player.hand for e in c.elements]
    held += [e for b in player.backups for e in b.card.elements]
    pool = (held or ELEMENTS[:6]) if affordable else ELEMENTS[:6]
    special_code = special_name = None
    roll = rng.random()
    if roll < 0.15 and player.hand:
        special_code = rng.choice(player.hand).code
    elif roll < 0.25 and player.hand:
        special_name = rng.choice(player.hand).name
    elif roll < 0.28:
        special_code = "NOPE-000"
    spec = PaymentSpec(
        required_total=rng.randint(0, 3 if affordable else 6),
        required_elements=tuple(
            rng.choice(pool + ["any", "any"]) for _ in range(rng.randint(0, 3))
        ),
        excluded_hand=rng.choice([None, None, *range(len(player.hand))]),
        excluded_backup=rng.choice([None, None, *range(len(player.backups))]),
        special_discard_code=special_code,
        special_discard_name=special_name,
        sacrifice_backup=rng.random() < 0.15,
        discard_cost=rng.random() < 0.15,
        x_cost=x_cost,
        x_max=rng.choice([None, 0, 1, 2, 4]) if x_cost else None,
    )
    options = {
        "include_extra_sources": extra,
        "limit": rng.choice([None, 1, 1, 2, 5, 256]),
        "player_index": payer,
    }
    return game, spec, options


@pytest.mark.parametrize("affordable", [False, True])
def test_payment_options_match_the_exhaustive_reference(affordable):
    rng = random.Random(20261209 + affordable)
    listed = 0
    for _ in range(400):
        game, spec, options = _random_case(rng, affordable)
        expected = _reference_payment_options(game, spec, **options)
        assert game.payment_options_for_spec(spec, **options) == expected, (
            spec,
            options,
        )
        listed += len(expected)
    assert listed > 500  # the cases exercise real payment lists


def test_every_listed_payment_passes_the_full_validator():
    rng = random.Random(7)
    for _ in range(300):
        game, spec, options = _random_case(rng, affordable=True)
        for payment in game.payment_options_for_spec(spec, **options):
            assert game._can_pay_spec(spec, payment, options["player_index"]), (
                spec,
                payment,
            )
