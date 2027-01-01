"""Single-observer Information Set MCTS (SO-ISMCTS) over the base-action env.

ISMCTS plans instead of learning weights: before each decision it runs a
fixed number of iterations, each on a fresh *determinization* of the current
information set, and plays the action visited most at the root (Cowling,
Powley and Whitehouse 2012, Algorithm 3). It uses the rules engine itself as
the model, so it needs no training and no hand-made features.

One iteration:

1. **Copy** the live env with ``env.copy_to_simulate()``, which never touches
   the original game. If the game is played on its block, that is all that is
   copied, and the copy of an earlier iteration is used again where possible
   (``env.start_again``). The copy starts with an empty log; the search never
   reads the log.
2. **Determinize** for the deciding seat (the observer) with
   :func:`determinize`. Under ``reveal=forget`` the observer knows its own
   Hand and the public zones only, so the copy redistributes, uniformly at
   random, the observer's own Main Deck order and the opponent's Hand and
   Main Deck together (Hand count kept). Under ``persist`` the opponent Hand
   cards the observer legally saw (``HiddenZone.known_to``) stay in place.
   The pool is sorted by card code before it is shuffled, so the result
   depends on the hidden cards only through their multiset (the decklist
   minus every public card), never on which hidden card is where. This is
   an *open-decklist* information model: the searcher is assumed to know
   which cards the opponent's deck contains, not where they are. (The
   linear-Q features carry no opponent-decklist information; in the mirror
   conditions the opponent's decklist is the searcher's own.) The copy's
   engine RNG and payment agent are reseeded from the search RNG.
3. **Select** down the tree with UCB1 over the actions legal in this
   determinization, using availability counts (a child's exploration term
   uses how often it was available, not its parent's visits). Opponent
   decisions are tree nodes too, chosen to maximise the opponent's reward.
4. **Expand** one untried legal action, chosen uniformly.
5. **Roll out** to the end of the game with :class:`policies.RandomPolicy`
   for both seats (``MAX_SIM_STEPS`` cap; a capped rollout counts as a
   draw).
6. **Back-propagate** the result: each node on the path adds 1 for a win,
   0.5 for a draw and 0 for a loss of the seat that chose its action.

Actions are keyed so that the same observable action shares a node across
determinizations: ``PlayCard`` and ``DiscardOne`` by the chosen card's code
(Hand indices differ between determinizations); every other env action
(attack, block, ability, party steps, pass, end turn) by the action itself,
whose indices refer to public zones. Payments, targets, EX Burst, optional
effects and effect discards are delegated exactly as for the linear-Q
learners: the env's seeded payment agent and the game's selectors.

The policy implements ``choose_index(env, seat)`` like every other policy
in this package and never trains (``training`` is always ``False``). A
decision with one legal action is returned without a search. After each
search the Lua runtime gets one full garbage collection (the lupa <= 2.8
stopgap stops automatic collection; see ``engine/scripting.py``).
"""

from __future__ import annotations

import math
import random
import threading
import time

from ..engine.actions import PlayCard
from ..engine.agents import RandomAgent
from ..engine.clone import summary
from ..engine.draws import pick, shuffle
from ..engine.memory import fewer_gc_passes
from ..envs.pettingzoo import DiscardOne, SeededSelectors
from .policies import RandomPolicy, play_out

try:
    from ..engine.scripting import get_registry as _get_registry
except ImportError:  # lupa (simulation group) is not installed
    _get_registry = None

ITERATIONS = 50
EXPLORATION = 0.7
MAX_SIM_STEPS = 5000
REVEAL_MODES = ("forget", "persist")


def determinize(game, observer: int, rng: random.Random, reveal_mode="forget") -> int:
    """Resample, in place, what seat ``observer`` cannot see.

    The observer's own Main Deck is reordered; the opponent's unknown Hand
    cards and Main Deck are pooled and redealt (Hand slots and sizes kept).
    Every public zone, the observer's Hand and, under ``persist``, the
    opponent Hand cards the observer legally saw are left as they are. The
    pool is sorted by card code before shuffling, so the outcome depends only
    on the multiset of hidden cards and ``rng``. Returns how many opponent
    Hand cards were kept as known (always 0 under ``forget``).
    """
    if reveal_mode not in REVEAL_MODES:
        raise ValueError(f"reveal_mode must be one of {REVEAL_MODES}")
    mine = game.state.players[observer]
    theirs = game.state.players[1 - observer]

    deck = sorted(mine.deck, key=lambda card: card.code)
    shuffle(rng, deck)
    mine.deck[:] = deck

    known = theirs.hand.known_to(observer) if reveal_mode == "persist" else frozenset()
    slots = [id(card) in known for card in theirs.hand]
    pool = [card for card, kept in zip(theirs.hand, slots) if not kept]
    pool.extend(theirs.deck)
    pool.sort(key=lambda card: card.code)
    shuffle(rng, pool)
    dealt = iter(pool)
    hand = [card if kept else next(dealt) for card, kept in zip(theirs.hand, slots)]
    theirs.hand[:] = hand
    theirs.deck[:] = list(dealt)
    return sum(slots)


def action_key(env, action) -> tuple:
    """The node key of ``action`` for the seat deciding in ``env``."""
    seat = env.decision_player
    if isinstance(action, PlayCard):
        return (seat, "PlayCard", env.hand_card(seat, action.hand_index).code)
    if isinstance(action, DiscardOne):
        return (seat, "DiscardOne", env.hand_card(seat, action.hand_index).code)
    return (seat, action)


def card_choice(env, action) -> tuple[str, str] | None:
    """``(kind, code)`` for a chosen ``PlayCard``/``DiscardOne``, else None."""
    if not isinstance(action, (PlayCard, DiscardOne)):
        return None
    _seat, kind, code = action_key(env, action)
    return kind, code


#: Each key that was ever used, and its number. A search uses the numbers.
KEYS: list[tuple] = []
_NUMBERS: dict[tuple, int] = {}
_NEW_KEY = threading.Lock()


def _number(key: tuple) -> int:
    found = _NUMBERS.get(key)
    if found is None:
        with _NEW_KEY:
            found = _NUMBERS.get(key)
            if found is None:
                KEYS.append(key)
                found = _NUMBERS[key] = len(KEYS) - 1
    return found


def key_numbers(env) -> list[int]:
    """The number of the ``action_key`` of every legal action."""
    codes = env.choice_codes()
    if codes is None:
        return [_number(action_key(env, action)) for action in env.legal_actions]
    known: dict = env.printings.keys
    numbers = [known.get(code) for code in codes]
    if None in numbers:
        actions = env.look_at_actions()
        for index, code in enumerate(codes):
            if numbers[index] is None:
                key = action_key(env, actions[index])
                numbers[index] = known[code] = _number(key)
    return numbers


def _first_indices(numbers: list[int]) -> dict[int, int]:
    """``{key: first index}`` in action order (duplicate cards share a key)."""
    keys: dict = {}
    for index, number in enumerate(numbers):
        if number not in keys:
            keys[number] = index
    return keys


def _leader_settled(root, keys, remaining: int) -> bool:
    """Whether ``remaining`` more iterations cannot change the chosen move.

    Each iteration adds exactly one visit to exactly one root child, so a
    key gains at most ``remaining`` visits. When the most-visited of the
    live ``keys`` leads the next one by more than that, it stays the unique
    most-visited key and the final choice (most visits first) is fixed.
    """
    first = second = 0
    for key in keys:
        child = root.children.get(key)
        visits = child.visits if child is not None else 0
        if visits > first:
            first, second = visits, first
        elif visits > second:
            second = visits
    return first > second + remaining


class Node:
    """One action node: visits, availability count and summed reward of the
    seat that chose the action."""

    __slots__ = ("children", "visits", "available", "reward")

    def __init__(self) -> None:
        self.children: dict = {}
        self.visits = 0
        self.available = 0
        self.reward = 0.0


class ISMCTSPolicy:
    """SO-ISMCTS player for the base-action env (see the module docstring)."""

    name = "ismcts"

    def __init__(
        self,
        iterations: int = ITERATIONS,
        exploration: float = EXPLORATION,
        seed: int | None = None,
        reveal_mode: str = "forget",
        max_sim_steps: int = MAX_SIM_STEPS,
        verify: bool = False,
        early_stop: bool = False,
        sim_sub_decisions=None,
    ) -> None:
        if iterations < 1:
            raise ValueError("iterations must be >= 1")
        if reveal_mode not in REVEAL_MODES:
            raise ValueError(f"reveal_mode must be one of {REVEAL_MODES}")
        self.iterations = int(iterations)
        self.exploration = float(exploration)
        self.seed = seed
        self.rng = random.Random(seed)
        self.reveal_mode = reveal_mode
        self.max_sim_steps = int(max_sim_steps)
        # Check after every search that the live game is unchanged.
        self.verify = verify
        # Stop a search once its move is settled (see _leader_settled). The
        # chosen move, and so every game, is the same as without it; only
        # the iteration and simulated-step counts are smaller.
        self.early_stop = bool(early_stop)
        # Opt-in (issue #119): sub-decision policy of the simulations' own
        # selectors and payment agent for *both* seats (a key of
        # ``SUB_DECISION_SPECS``, e.g. "heuristic"). None (default): the
        # live env's selectors, and a seeded RandomAgent for payments, as
        # before.
        if sim_sub_decisions is not None:
            SeededSelectors.from_spec(None, sim_sub_decisions)  # validates
        self.sim_sub_decisions = sim_sub_decisions
        self.last_root: dict | None = None
        # Copies whose simulation is over and that can be the next one.
        self._copies: list = []
        self.stats = {
            "decisions": 0,
            "searches": 0,
            "single_action": 0,
            "iterations": 0,
            "sim_steps": 0,
            "rollout_truncations": 0,
            "search_seconds": 0.0,
            "verified_searches": 0,
            "contamination": 0,
            "known_opponent_cards_kept": 0,
        }
        # Codes of the cards this policy chose to play / discard (per-card
        # reporting; read from its own Hand, which it sees).
        self.card_log: dict[str, dict[str, int]] = {"PlayCard": {}, "DiscardOne": {}}

    @property
    def training(self) -> bool:
        return False

    @training.setter
    def training(self, value) -> None:
        if value:
            raise ValueError("ISMCTSPolicy plans per decision and never trains")

    def observe_outcome(self, *_args, **_kwargs) -> None:
        return None

    def choose_index(self, env, seat: int) -> int:
        with fewer_gc_passes():
            try:
                index = self._search(env, seat)
            finally:
                self._end_search()
        choice = card_choice(env, env.look_at_actions()[index])
        if choice is not None:
            counts = self.card_log[choice[0]]
            counts[choice[1]] = counts.get(choice[1], 0) + 1
        return index

    def _search(self, env, seat: int) -> int:
        if env.render_mode is not None:
            raise ValueError("ISMCTS searches a headless env (render_mode=None)")
        self.stats["decisions"] += 1
        if env.count_actions() == 1:
            self.stats["single_action"] += 1
            self.last_root = None
            return 0
        start = time.perf_counter()
        before = summary(env.game) if self.verify else None
        root = Node()
        keys = _first_indices(key_numbers(env))
        ran = 0
        while ran < self.iterations:
            self._iterate(env, seat, root)
            ran += 1
            if self.early_stop and _leader_settled(root, keys, self.iterations - ran):
                break
        skipped = self.iterations - ran
        for _ in range(skipped):
            # The one draw each skipped iteration would have taken, so the
            # policy's RNG, and every later search, is as if it had run.
            self.rng.getrandbits(64)
        best_key = max(
            keys,
            key=lambda key: (
                root.children[key].visits if key in root.children else 0,
                (
                    (root.children[key].reward / root.children[key].visits)
                    if key in root.children and root.children[key].visits
                    else 0.0
                ),
                -keys[key],
            ),
        )
        self.last_root = {
            repr(KEYS[key]): (child.visits, child.reward)
            for key, child in root.children.items()
        }
        if self.verify:
            self.stats["verified_searches"] += 1
            if summary(env.game) != before:
                self.stats["contamination"] += 1
                raise RuntimeError("ISMCTS search changed the live game")
        if _get_registry is not None:
            _get_registry().full_gc()
        self.stats["searches"] += 1
        self.stats["iterations"] += ran
        if self.early_stop:
            self.stats["iterations_skipped"] = (
                self.stats.get("iterations_skipped", 0) + skipped
            )
        self.stats["search_seconds"] += time.perf_counter() - start
        return keys[best_key]

    # ------------------------------------------------------------------
    def _simulation_env(self, env, observer: int, rng: random.Random):
        sim = self._copies.pop() if self._copies else None
        again = sim is not None and sim.start_again(env)
        if not again:
            sim = env.copy_to_simulate()
        kept = sim.redeal(observer, rng, self.reveal_mode)
        if kept is None:
            kept = determinize(sim.game, observer, rng, self.reveal_mode)
        self.stats["known_opponent_cards_kept"] += kept
        game_seed = rng.getrandbits(64)
        payment_seed = rng.getrandbits(64)
        selectors, others = sim.selectors, None
        if self.sim_sub_decisions is not None and not again:
            selectors = others = SeededSelectors.from_spec(
                rng.getrandbits(64), self.sim_sub_decisions
            )
        elif self.sim_sub_decisions is not None or (
            selectors is not None and selectors.needs_reseed
        ):
            selectors.reseed(rng.getrandbits(64))
            if self.sim_sub_decisions is not None:
                # A reused copy has the live game's choosers on its block.
                others = selectors
        agent = (
            RandomAgent(payment_seed)
            if selectors is None
            else selectors.make_payment_agent(payment_seed)
        )
        sim.choose_with(game_seed, others, agent)
        return sim

    def _end_simulation(self, sim) -> None:
        if sim.has_no_objects():
            self._copies.append(sim)
        else:
            sim.discard()

    def _end_search(self) -> None:
        """Copies are only good for one position."""
        while self._copies:
            self._copies.pop().discard()

    def _iterate(self, env, observer: int, root: Node) -> None:
        rng = random.Random(self.rng.getrandbits(64))
        sim = self._simulation_env(env, observer, rng)
        node: Node = root
        child: Node | None
        path: list[tuple[Node, int]] = []
        steps = 0
        while not sim.over:
            seat = sim.decision_player
            keys = _first_indices(key_numbers(sim))
            if not keys:
                raise RuntimeError("no legal action in a live simulated game")
            untried = [key for key in keys if key not in node.children]
            for key in keys:
                child = node.children.get(key)
                if child is not None:
                    child.available += 1
            if untried:
                key = untried[pick(rng, len(untried))]
                child = Node()
                child.available = 1
                node.children[key] = child
                sim.advance(keys[key])
                steps += 1
                path.append((child, seat))
                break
            log_scale = self.exploration
            key = max(
                keys,
                key=lambda k: (
                    node.children[k].reward / node.children[k].visits
                    + log_scale
                    * math.sqrt(
                        math.log(node.children[k].available) / node.children[k].visits
                    )
                ),
            )
            child = node.children[key]
            sim.advance(keys[key])
            steps += 1
            path.append((child, seat))
            node = child
        steps, outcome = self._rollout(sim, rng, steps)
        self.stats["sim_steps"] += steps
        for visited, seat in path:
            visited.visits += 1
            visited.reward += outcome if seat == 0 else 1.0 - outcome
        self._end_simulation(sim)

    def _rollout(self, sim, rng: random.Random, steps: int) -> tuple[int, float]:
        """Play the simulation out; ``(steps, reward of seat 0)``.

        The reward is 1 for a seat-0 win, 0 for a seat-1 win and 0.5 for a
        draw or a rollout capped at ``max_sim_steps`` (so seat 1 gets
        ``1 - reward``). Subclasses replace the rollout policy or cut the
        rollout short with a leaf evaluator (``ismcts_v2``, issue #121).
        """
        rollout = (
            RandomPolicy(rng.getrandbits(64)),
            RandomPolicy(rng.getrandbits(64)),
        )
        steps = play_out(sim, rollout, steps, self.max_sim_steps)
        if not sim.over:
            self.stats["rollout_truncations"] += 1
        winner = sim.winner
        return steps, 0.5 if winner is None else float(winner == 0)
