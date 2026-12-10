"""Sequential party-attack selection in the AEC env (Phase 0 overflow fix).

The engine lists one PartyAttack per legal party: 2^N - N - 1 of them for
N same-Element Forwards, 1013 at N = 10, which pushed base-mode action
lists past MAX_ACTIONS. The env bundles them into one PartyStart and lets
the player pick members one at a time.
"""

import itertools

import numpy as np
import pytest

pytest.importorskip("pettingzoo")

from crystalvision.simulation.engine.actions import Attack, PartyAttack
from crystalvision.simulation.engine.state import Permanent
from crystalvision.simulation.envs.pettingzoo import (
    MAX_ACTIONS,
    FFTCGAECEnv,
    PartyAdd,
    PartyDeclare,
    PartyStart,
)
from crystalvision.simulation.learning.features import (
    FEATURE_NAMES,
    action_features,
)

from .test_simulation_ui import make_card, make_deck


def env_with_forwards(elements, *, action_mode="base", **kwargs):
    aec = FFTCGAECEnv(
        [make_deck("A"), make_deck("B")], seed=1, action_mode=action_mode, **kwargs
    )
    aec.reset(seed=1)
    player = aec.game.state.players[aec.game.state.turn_player]
    player.forwards = [
        Permanent(make_card(f"F{i}", element=element, power=1000 * (i + 1)), 0)
        for i, element in enumerate(elements)
    ]
    aec._actions = aec._decision_actions()
    return aec


def engine_parties(aec):
    return {
        tuple(sorted(a.forward_indices))
        for a in aec.game.legal_actions()
        if isinstance(a, PartyAttack)
    }


def index_of(aec, kind, **fields):
    return next(
        i
        for i, a in enumerate(aec.legal_actions)
        if isinstance(a, kind) and all(getattr(a, k) == v for k, v in fields.items())
    )


@pytest.mark.parametrize("action_mode", ["base", "payment"])
def test_ten_same_element_forwards_fit_the_action_space(action_mode):
    aec = env_with_forwards(["Fire"] * 10, action_mode=action_mode)
    assert len(engine_parties(aec)) == 2**10 - 10 - 1  # 1013
    actions = aec.legal_actions
    assert len(actions) <= MAX_ACTIONS
    assert sum(isinstance(a, PartyStart) for a in actions) == 1
    assert not any(isinstance(a, PartyAttack) for a in actions)
    assert sum(isinstance(a, Attack) for a in actions) == 10


def test_party_is_built_member_by_member_then_declared():
    aec = env_with_forwards(["Fire"] * 10)
    aec.step(index_of(aec, PartyStart))
    # Nothing declarable yet: a party needs two members.
    assert [a.forward_index for a in aec.legal_actions] == list(range(10))
    assert all(isinstance(a, PartyAdd) for a in aec.legal_actions)
    seat = aec.agent_selection

    aec.step(index_of(aec, PartyAdd, forward_index=3))
    assert aec.agent_selection == seat
    assert not any(isinstance(a, PartyDeclare) for a in aec.legal_actions)
    assert 3 not in [a.forward_index for a in aec.legal_actions]

    aec.step(index_of(aec, PartyAdd, forward_index=7))
    assert PartyDeclare((3, 7)) in aec.legal_actions
    assert len(aec.legal_actions) == 9  # 8 more members or declare

    aec.step(index_of(aec, PartyDeclare))
    state = aec.game.state
    forwards = state.players[state.turn_player].forwards
    declared = [id(member) for member in state.party]
    assert state.intent == ("attack", PartyAttack((3, 7))) or sorted(
        declared
    ) == sorted(id(forwards[i]) for i in (3, 7))
    assert aec._party_pick is None
    assert not any(isinstance(a, (PartyAdd, PartyDeclare)) for a in aec.legal_actions)


@pytest.mark.parametrize("count", range(1, 10))
def test_every_legal_party_is_reachable_and_nothing_else(count):
    """1-9 Forwards: the declarable parties equal the engine's parties."""
    aec = env_with_forwards(["Ice"] * count)
    expected = engine_parties(aec)
    has_start = any(isinstance(a, PartyStart) for a in aec.legal_actions)
    assert has_start == (count >= 2)
    if not has_start:
        return
    declared = set()

    def walk(picked):
        aec._party_pick = list(picked)
        actions = aec._party_build_actions()
        assert actions, f"dead end at {picked}"
        assert len(actions) <= count + 1
        for action in actions:
            if isinstance(action, PartyDeclare):
                declared.add(action.forward_indices)
            elif action.forward_index > max(picked, default=-1):
                walk(picked + [action.forward_index])

    walk([])
    aec._party_pick = None
    assert declared == expected
    assert len(declared) == 2**count - count - 1


def test_mixed_elements_only_offer_members_that_still_share_an_element():
    aec = env_with_forwards(["Fire", "Fire", "Ice", "Fire", "Ice"])
    assert engine_parties(aec) == {
        p
        for size in range(2, 6)
        for p in itertools.combinations(range(5), size)
        if len({("Fire", "Fire", "Ice", "Fire", "Ice")[i] for i in p}) == 1
    }
    aec.step(index_of(aec, PartyStart))
    assert [a.forward_index for a in aec.legal_actions] == [0, 1, 2, 3, 4]
    aec.step(index_of(aec, PartyAdd, forward_index=2))  # Ice
    assert [type(a) for a in aec.legal_actions] == [PartyAdd]
    assert aec.legal_actions[0].forward_index == 4


def test_disabled_keeps_the_engine_party_list():
    aec = env_with_forwards(["Fire"] * 4, sequential_parties=False)
    parties = [a for a in aec.legal_actions if isinstance(a, PartyAttack)]
    assert len(parties) == 2**4 - 4 - 1
    assert not any(isinstance(a, PartyStart) for a in aec.legal_actions)


def test_reset_clears_a_party_in_progress():
    aec = env_with_forwards(["Fire"] * 3)
    aec.step(index_of(aec, PartyStart))
    aec.reset(seed=2)
    assert aec._party_pick is None
    assert not any(isinstance(a, PartyAdd) for a in aec.legal_actions)


def test_sequential_party_actions_have_party_features():
    aec = env_with_forwards(["Fire"] * 3)
    seat = aec.game.state.turn_player
    party = FEATURE_NAMES.index("party_attack")
    margin = FEATURE_NAMES.index("power_margin")
    start = aec.legal_actions[index_of(aec, PartyStart)]
    assert start.forward_indices == (0, 1, 2)
    aec.step(index_of(aec, PartyStart))
    aec.step(index_of(aec, PartyAdd, forward_index=0))
    add = aec.legal_actions[index_of(aec, PartyAdd, forward_index=2)]
    assert add.forward_indices == (0, 2)
    phis = {
        name: action_features(aec.game, seat, action)
        for name, action in (
            ("start", start),
            ("add", add),
            ("declare", PartyDeclare((0, 1))),
        )
    }
    for phi in phis.values():
        assert np.all(np.isfinite(phi))
        assert phi[party] == 1.0
    # Powers 1000/2000/3000, no opposing Forwards.
    assert phis["start"][margin] == pytest.approx(0.6)
    assert phis["add"][margin] == pytest.approx(0.4)
    assert phis["declare"][margin] == pytest.approx(0.3)


def test_random_policy_keeps_random_agent_party_odds():
    """RandomPolicy picks each party as often as RandomAgent would from the
    engine's full list (one PartyAttack per party)."""
    from collections import Counter

    from crystalvision.simulation.learning.policies import RandomPolicy

    policy = RandomPolicy(7)
    counts = Counter()
    trials = 3000
    for _ in range(trials):
        aec = env_with_forwards(["Fire"] * 4)
        engine_total = len(aec.game.legal_actions())  # 11 parties + others
        while True:
            action = aec.legal_actions[policy.choose_index(aec, 0)]
            if isinstance(action, (PartyStart, PartyAdd)):
                aec.step(aec.legal_actions.index(action))
                continue
            break
        counts[action] += 1
    parties = {k: v for k, v in counts.items() if isinstance(k, PartyDeclare)}
    assert len(parties) == 11
    expected = trials / engine_total
    assert all(0.6 * expected < v < 1.4 * expected for v in counts.values()), counts
