"""Network-guided SO-ISMCTS (issue #122, Stage 2).

The same single-observer ISMCTS as :mod:`ismcts` (clone, determinize, a tree
of action keys shared across determinizations, availability counts), with
the distillation network in two places:

* **Priors.** The first time a node is reached (and again whenever a
  determinization shows legal keys it has no prior for, as happens at
  opponent nodes whose Hand differs between determinizations) the network
  scores the legal actions of that state from the deciding seat's own view
  (:func:`encoder.encode_decision`), and the softmax over actions, summed per
  key, is the node's prior. Below the root, children are selected by PUCT:
  ``Q + c_puct * P * sqrt(available) / (1 + visits)``, with unvisited
  children valued at the node's own network value (first-play urgency).
* **Leaf values.** A newly reached node is not rolled out: its network value
  (P(win) for the seat deciding there) is backed up, flipped for the other
  seat. A finished game backs up its result (1 / 0.5 / 0).
* **Root.** With ``root="gumbel"`` (the default) the root uses Gumbel
  sequential halving (Danihelka et al., ICLR 2022): sample Gumbel noise per
  root key, keep the ``m`` best by noise + prior logit, then halve the
  candidates over ``log2(m)`` phases by noise + logit + sigma(q), spending the
  budget equally in each phase. The move is the best remaining candidate by
  the same score. ``root="puct"`` uses PUCT at the root and plays the
  most-visited key.

Every iteration is one network evaluation (plus the occasional extra prior
evaluation), so the budget counts network calls, not rollouts. The candidates of
a halving phase share nothing, so the network gets their positions together. The search
never reads hidden cards: the network only sees the deciding seat's view of
the determinized copy, and the copy's hidden cards come from the multiset
(``ismcts.determinize``). Everything is seeded, so a search is a pure
function of the state, the seed and the network.
"""

from __future__ import annotations

import math
import random
import time

from .lazy import np

from . import encoder as enc
from ..engine.clone import summary
from .ismcts import KEYS, ISMCTSPolicy, _first_indices, _get_registry, key_numbers

ROOT_MODES = ("gumbel", "puct")
C_PUCT = 1.25
GUMBEL_M = 16
C_VISIT = 50.0
C_SCALE = 1.0


class GNode:
    """A guided-search node: action-key children, a network prior and value."""

    __slots__ = (
        "children",
        "visits",
        "available",
        "reward",
        "prior",
        "value",
        "value_seat",
    )

    def __init__(self) -> None:
        self.children: dict = {}
        self.visits = 0
        self.available = 0
        self.reward = 0.0
        self.prior: dict | None = None
        self.value: float | None = None
        self.value_seat: int | None = None


def _softmax(logits: np.ndarray) -> list[float]:
    z = logits.astype(np.float64)
    e = np.exp(z - np.maximum.reduce(z))
    return (e / np.add.reduce(e)).tolist()


def _fastest_softmax():
    """The one of ``_forward.pyx`` if it gives the same bits here. NumPy has a method of
    its own for some CPUs."""
    try:
        from ._forward import softmax
    except ImportError:  # the Python engine, or a CPU that it is not made for
        return _softmax
    rng = random.Random(128)
    for n in range(1, 129):
        logits = np.array([0.1 * n * rng.gauss() for _ in range(n)], np.float32)
        if softmax(logits) != _softmax(logits):
            return _softmax
    return softmax


_probabilities = _fastest_softmax()


class GuidedISMCTSPolicy(ISMCTSPolicy):
    """SO-ISMCTS guided by a :class:`network.NetworkEvaluator`."""

    name = "guided_ismcts"

    def __init__(
        self,
        evaluator,
        iterations: int = 50,
        c_puct: float = C_PUCT,
        seed: int | None = None,
        reveal_mode: str = "forget",
        verify: bool = False,
        root: str = "gumbel",
        gumbel_m: int = GUMBEL_M,
        max_sim_steps: int = 5000,
    ) -> None:
        super().__init__(
            iterations=iterations,
            seed=seed,
            reveal_mode=reveal_mode,
            verify=verify,
            max_sim_steps=max_sim_steps,
        )
        if root not in ROOT_MODES:
            raise ValueError(f"root must be one of {ROOT_MODES}")
        self.evaluator = evaluator
        self.c_puct = float(c_puct)
        self.root_mode = root
        self.gumbel_m = int(gumbel_m)
        self.stats["network_calls"] = 0

    # ------------------------------------------------------------------
    def _ask(self, encodings: list) -> list:
        """What the network says about each position: the same as one at a time."""
        self.stats["network_calls"] += len(encodings)
        many = getattr(self.evaluator, "evaluate_many", None)
        if many is None or len(encodings) == 1:
            return [self.evaluator.evaluate(encoding) for encoding in encodings]
        return many(encodings)

    @staticmethod
    def _priors(answer: tuple, numbers: list) -> tuple[dict, float]:
        """``(prior per key, P(win) for the seat that decides)`` of what the network said.
        ``numbers``: the key of each action."""
        logits, value = answer
        few = len(logits) <= 128
        probs = _probabilities(logits) if few else _softmax(logits)
        prior: dict = {}
        for key, probability in zip(numbers, probs):
            # Copies of one card share a key; their probabilities add up.
            prior[key] = prior.get(key, 0.0) + probability
        return prior, float(value)

    def _node_value_for(self, node: GNode, seat: int) -> float:
        if node.value is None:
            return 0.5
        return node.value if node.value_seat == seat else 1.0 - node.value

    def _select(self, node: GNode, keys: dict, seat: int):
        fpu = self._node_value_for(node, seat)
        child: GNode | None
        best_key, best_score = None, -math.inf
        for key in keys:  # legal-action order: ties go to the lower index
            child = node.children.get(key)
            prior = node.prior.get(key, 0.0)
            if child is None or child.visits == 0:
                q = fpu
                visits = 0
                available = child.available if child is not None else 1
            else:
                q = child.reward / child.visits
                visits = child.visits
                available = child.available
            score = q + self.c_puct * prior * math.sqrt(max(1, available)) / (
                1 + visits
            )
            if score > best_score:
                best_key, best_score = key, score
        return best_key

    def _visit(self, env, seat: int, root: GNode, order: list) -> None:
        """An iteration for each root key in ``order``.

        Below two root keys are two trees, and every iteration has its own seed. So the
        keys can take turns wherever the network is asked, and it gets a position of each
        at once: that is faster, and the result is that of one iteration after the other.
        """
        seeds: dict = {}
        for key in order:
            seeds.setdefault(key, []).append(self.rng.getrandbits(64))
        self._take_turns(
            [self._iterations(env, seat, root, own, key) for key, own in seeds.items()]
        )

    def _take_turns(self, lanes: list) -> None:
        """Run generators of positions, each of which gets the answers to its own."""
        answers: list = [None] * len(lanes)
        while lanes:
            asked, going = [], []
            for lane, answer in zip(lanes, answers):
                try:
                    asked.append(lane.send(answer))
                except StopIteration:
                    continue
                going.append(lane)
            lanes = going
            if asked:
                answers = self._ask(asked)

    def _iterations(self, env, observer: int, root: GNode, seeds: list, forced=None):
        """One iteration for each seed; ``forced`` fixes the root key (Gumbel halving).
        Yields positions for the network and gets what it says."""
        for seed in seeds:
            yield from self._iterate_guided(env, observer, root, seed, forced)

    def _iterate_guided(self, env, observer: int, root: GNode, seed: int, forced):
        rng = random.Random(seed)
        sim = self._simulation_env(env, observer, rng)
        node: GNode = root
        child: GNode | None
        path: list[tuple[GNode, int]] = []
        steps = 0
        leaf = None  # (value, seat)
        while not sim.over:
            seat = sim.decision_player
            numbers = key_numbers(sim)
            keys = _first_indices(numbers)
            if not keys:
                raise RuntimeError("no legal action in a live simulated game")
            if node.prior is None or any(key not in node.prior for key in keys):
                answer = yield enc.encode_decision(sim, seat)
                prior, value = self._priors(answer, numbers)
                fresh = node.prior is None
                if fresh:
                    node.prior, node.value, node.value_seat = prior, value, seat
                else:
                    for key, p in prior.items():
                        node.prior.setdefault(key, p)
                if fresh and node is not root:
                    leaf = (value, seat)
                    break
            for key in keys:
                child = node.children.get(key)
                if child is not None:
                    child.available += 1
            if node is root and forced is not None:
                key = forced
            else:
                key = self._select(node, keys, seat)
            child = node.children.get(key)
            if child is None:
                child = GNode()
                child.available = 1
                node.children[key] = child
            sim.advance(keys[key])
            steps += 1
            path.append((child, seat))
            node = child
            if steps >= self.max_sim_steps:
                break
        if leaf is None:
            if sim.over:
                winner = sim.winner
                for child, seat in path:
                    child.visits += 1
                    child.reward += 0.5 if winner is None else float(winner == seat)
                self.stats["sim_steps"] += steps
                self._end_simulation(sim)
                return
            self.stats["rollout_truncations"] += 1
            leaf = (0.5, 0)
        value, leaf_seat = leaf
        for child, seat in path:
            child.visits += 1
            child.reward += value if seat == leaf_seat else 1.0 - value
        self.stats["sim_steps"] += steps
        self._end_simulation(sim)

    # ------------------------------------------------------------------
    def _search(self, env, seat: int) -> int:
        if env.render_mode is not None:
            raise ValueError("guided ISMCTS searches a headless env (render_mode=None)")
        self.stats["decisions"] += 1
        if env.count_actions() == 1:
            self.stats["single_action"] += 1
            self.last_root = None
            return 0
        start = time.perf_counter()
        before = summary(env.game) if self.verify else None
        numbers = key_numbers(env)
        keys = _first_indices(numbers)
        root = GNode()
        answer = self._ask([enc.encode_decision(env, seat)])[0]
        prior, value = self._priors(answer, numbers)
        root.prior, root.value, root.value_seat = prior, value, seat
        key_logit = {}
        for key in keys:
            key_logit[key] = math.log(max(prior.get(key, 0.0), 1e-12))
        if self.root_mode == "gumbel" and len(keys) > 1:
            best_key = self._gumbel_root(env, seat, root, keys, key_logit)
        else:
            seeds = [self.rng.getrandbits(64) for _ in range(self.iterations)]
            self._take_turns([self._iterations(env, seat, root, seeds)])
            best_key = max(
                keys,
                key=lambda key: (
                    root.children[key].visits if key in root.children else 0,
                    (
                        root.children[key].reward / root.children[key].visits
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
                raise RuntimeError("guided search changed the live game")
        if _get_registry is not None:
            _get_registry().full_gc()
        self.stats["searches"] += 1
        self.stats["iterations"] += self.iterations
        self.stats["search_seconds"] += time.perf_counter() - start
        return keys[best_key]

    def _sigma(self, root: GNode, key) -> float:
        child: GNode | None = root.children.get(key)
        max_visits = max((c.visits for c in root.children.values()), default=0)
        if child is None or child.visits == 0:
            q = self._node_value_for(root, root.value_seat)
        else:
            q = child.reward / child.visits
        return (C_VISIT + max_visits) * C_SCALE * q

    def _gumbel_root(self, env, seat, root: GNode, keys: dict, key_logit: dict):
        """Gumbel sequential halving over the root keys (exactly
        ``self.iterations`` iterations)."""
        rng = random.Random(self.rng.getrandbits(64))
        gumbel = {key: -math.log(-math.log(max(rng.random(), 1e-300))) for key in keys}
        order = list(keys)  # legal-action order for ties
        ranked = sorted(order, key=lambda k: (-(gumbel[k] + key_logit[k]), keys[k]))
        m = min(self.gumbel_m, len(order))
        remaining = ranked[:m]
        budget = self.iterations
        phases = max(1, math.ceil(math.log2(m))) if m > 1 else 1
        used = 0
        for phase in range(phases):
            if len(remaining) == 1 or used >= budget:
                break
            left_phases = phases - phase
            per = max(1, (budget - used) // (left_phases * len(remaining)))
            turn = [key for key in remaining for _ in range(per)][: budget - used]
            self._visit(env, seat, root, turn)
            used += len(turn)
            remaining = sorted(
                remaining,
                key=lambda k: (
                    -(gumbel[k] + key_logit[k] + self._sigma(root, k)),
                    keys[k],
                ),
            )[: max(1, math.ceil(len(remaining) / 2))]
        # Spend what is left of the budget on the survivor(s), in turn.
        rest = [remaining[k % len(remaining)] for k in range(budget - used)]
        self._visit(env, seat, root, rest)
        return max(
            remaining,
            key=lambda k: (gumbel[k] + key_logit[k] + self._sigma(root, k), -keys[k]),
        )
