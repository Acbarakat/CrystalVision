"""Visual-only effects for the pygame board (no gameplay or rules changes).

:class:`FxDirector` watches a :class:`~crystalvision.simulation.engine.rules.Game`
from the outside. Every frame :meth:`FxDirector.observe` takes a cheap snapshot
of the read-only state (field permanents, damage, power, stack, attack step,
Break Zones, phase) and diffs it against the previous snapshot; each
difference spawns a short timed effect (attack lunge, clash flash, damage
pop, enter sparkle, shatter + slide to the Break Zone, cast trail, target
arrow, resolve burst, phase banner, CP crystals, ...). Nothing here ever
mutates the game, and a snapshot the director cannot read simply produces no
effect.

Drawing is split from the diff so both stay testable without a display:

* ``observe`` / ``offset_for`` / ``active_effects`` are pure Python and are
  driven by an injectable ``clock`` (milliseconds).
* ``paint`` (world layer, called by ``FFTCGRender.render_game``) and
  ``paint_overlay`` (banner, side glow, EX Burst stamp) import pygame lazily
  and use the renderer's recorded rectangles (``permanent_rects``,
  ``anchors``). All glow/icon/text surfaces are cached, so a steady frame
  allocates nothing beyond the pygame draw calls themselves.

Effects are only created for a director that exists: ``FFTCGRender`` without
one draws exactly as before, which keeps the ``rgb_array`` / RL paths and the
existing snapshot tests unchanged.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Callable

from .abilities import has_keyword
from .state import Phase, Step

FONT = os.path.join("font", "Minecraft.ttf")

# Keywords that get a floating badge on the card they currently affect.
KEYWORD_BADGES = {
    "Haste": ("H", (255, 150, 60)),
    "Brave": ("B", (90, 165, 255)),
    "First Strike": ("F", (250, 232, 90)),
}
FIELD_ZONES = ("forwards", "backups", "monsters")

# Colours
GOLD = (255, 214, 102)
RED = (255, 120, 100)
BUFF = (120, 255, 160)
DEBUFF = (190, 100, 255)
ICE = (140, 215, 255)
SELECT = (255, 244, 170)
USABLE = (110, 225, 255)
CRYSTAL = (150, 225, 255)

PHASE_TITLES = {
    Phase.ACTIVE: "ACTIVE PHASE",
    Phase.DRAW: "DRAW PHASE",
    Phase.MAIN_1: "MAIN PHASE 1",
    Phase.ATTACK: "ATTACK PHASE",
    Phase.MAIN_2: "MAIN PHASE 2",
    Phase.END: "END PHASE",
}

# Timings (milliseconds).
LUNGE_OUT = 170
LUNGE_BACK = 260
LUNGE_DISTANCE = 30
SHAKE_MS = 340
ENTER_MS = 460
POP_MS = 900
HIT_MS = 260
GHOST_MS = 650
CAST_MS = 480
BURST_MS = 480
TARGET_MS = 800
BANNER_MS = 1300
STAMP_MS = 1500
CP_MS = 700
BAR_MS = 320
AMBIENT_INTERVAL_MS = 100
ACTIVE_INTERVAL_MS = 33
# Effect kinds painted elsewhere (card cues, overlay layer) or not at all.
WORLD_SKIP = frozenset(
    {"lunge", "shake", "enter", "hit", "target", "banner", "stamp", "hold"}
)
MAX_EFFECTS = 160
MAX_TEXT_CACHE = 256


def _ease_out(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return 1.0 - (1.0 - t) ** 3


def _hash01(seed: int, index: int) -> float:
    """Deterministic pseudo-random value in [0, 1) (no per-particle state)."""
    value = (seed * 73856093 ^ index * 19349663) & 0xFFFFFFFF
    value = (value ^ (value >> 13)) * 1274126177 & 0xFFFFFFFF
    return (value ^ (value >> 16)) / 4294967296.0


@dataclass(slots=True)
class Fx:
    """One timed visual effect. ``data`` is kind-specific (see the spawners)."""

    kind: str
    t0: int
    dur: int
    key: int | None = None
    seat: int = 0
    data: dict[str, Any] = field(default_factory=dict)

    def progress(self, now: int) -> float:
        return (now - self.t0) / self.dur if self.dur else 1.0


@dataclass(slots=True)
class PermInfo:
    """Read-only per-permanent facts used for diffing and cues."""

    key: int
    seat: int
    zone: str
    code: str
    dull: bool
    damage: int
    power: int
    forward: bool
    frozen: bool
    attacks: int
    keywords: tuple[str, ...] = ()
    buff: bool = False
    debuff: bool = False


@dataclass(slots=True)
class Snapshot:
    turn: int
    phase: Phase
    step: Step | None
    turn_player: int
    perms: dict[int, PermInfo]
    hand_counts: tuple[int, ...]
    break_counts: tuple[int, ...]
    damage_counts: tuple[int, ...]
    stack: dict[int, Any]
    attackers: tuple[int, ...]
    blocker: int | None
    started: bool = True


class FxDirector:
    """Diffs game state into timed effects and paints them (visual only)."""

    def __init__(
        self,
        game=None,
        clock: Callable[[], int] | None = None,
        *,
        static_cues: bool = True,
        strict: bool = False,
    ) -> None:
        self.game = game
        self._clock = clock
        self.static_cues = static_cues
        # ``strict`` re-raises visual errors (tests); otherwise a failure
        # disables effects instead of interrupting play.
        self.strict = strict
        self.enabled = True
        self.effects: list[Fx] = []
        self._by_key: dict[int, list[Fx]] = {}
        self.perms: dict[int, PermInfo] = {}
        self._prev: Snapshot | None = None
        # Recorded by the renderer each frame (previous frame's at observe).
        self.rects: dict[int, Any] = {}
        self.anchors: dict[tuple[str, int], tuple[int, int]] = {}
        self.stack_anchor: tuple[int, int] = (0, 0)
        self.screen_size: tuple[int, int] = (0, 0)
        # Selection / usability focus set by the UI each frame.
        self.selected_perm: int | None = None
        self.usable_perms: frozenset[int] = frozenset()
        self.selected_hand: tuple[int, int] | None = None  # (seat, index)
        self.usable_hand: frozenset[tuple[int, int]] = frozenset()
        self.human_seat: int | None = None
        self._ambient = False
        self._banner: Fx | None = None
        self._stamps: list[Fx] = []
        self._bars: dict[int, tuple[float, float, int]] = {}
        self._text_cache: dict[tuple, Any] = {}
        self._glow_cache: dict[tuple, Any] = {}
        self._icon_cache: dict[tuple, Any] = {}
        self._misc_cache: dict[tuple, Any] = {}
        self._seq = 0
        self.errors = 0

    # ------------------------------------------------------------------
    # Time / activity
    # ------------------------------------------------------------------
    def now(self) -> int:
        if self._clock is not None:
            return int(self._clock())
        import pygame

        return int(pygame.time.get_ticks())

    def active(self, now: int | None = None) -> bool:
        """Whether a transient effect is still running (needs fast redraws)."""
        if not self.enabled:
            return False
        now = self.now() if now is None else now
        return any(not self._expired(fx, now) for fx in self.effects)

    def frame_interval(self, now: int | None = None) -> int:
        """Milliseconds until the next redraw is wanted; 0 when idle."""
        if not self.enabled:
            return 0
        now = self.now() if now is None else now
        if self.active(now):
            return ACTIVE_INTERVAL_MS
        if self.static_cues and self._ambient:
            return AMBIENT_INTERVAL_MS
        return 0

    @staticmethod
    def _expired(fx: Fx, now: int) -> bool:
        if fx.kind == "lunge":
            release = fx.data.get("release")
            return release is not None and now >= release + LUNGE_BACK
        return now >= fx.t0 + fx.dur

    def _add(self, fx: Fx) -> Fx:
        if len(self.effects) >= MAX_EFFECTS:
            self.effects.pop(0)
        self.effects.append(fx)
        if fx.key is not None:
            self._by_key.setdefault(fx.key, []).append(fx)
        return fx

    def _prune(self, now: int) -> None:
        if not any(self._expired(fx, now) for fx in self.effects):
            return
        self.effects = [fx for fx in self.effects if not self._expired(fx, now)]
        self._by_key = {}
        for fx in self.effects:
            if fx.key is not None:
                self._by_key.setdefault(fx.key, []).append(fx)
        if self._banner is not None and self._expired(self._banner, now):
            self._banner = None
        self._stamps = [fx for fx in self._stamps if not self._expired(fx, now)]

    def reset(self) -> None:
        """Forget all effects and the baseline (e.g. a new game)."""
        self.effects.clear()
        self._by_key.clear()
        self._stamps.clear()
        self._banner = None
        self._prev = None
        self._bars.clear()

    def keep_active(self, duration: int, now: int | None = None) -> None:
        """Ask for fast redraws for ``duration`` ms (e.g. a dialogue stamp)."""
        if self.enabled:
            now = self.now() if now is None else now
            self._add(Fx("hold", now, duration))

    def kinds(self) -> list[str]:
        """Kinds of the effects currently alive (for tests)."""
        return [fx.kind for fx in self.effects]

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------
    def observe(self, game=None, now: int | None = None) -> None:
        """Snapshot ``game`` and spawn effects for what changed since last."""
        if not self.enabled:
            return
        game = game or self.game
        if game is None:
            return
        now = self.now() if now is None else now
        try:
            snap = self._snapshot(game)
            prev, self._prev = self._prev, snap
            self.perms = snap.perms
            self._ambient = any(
                info.buff or info.debuff or info.frozen or info.keywords
                for info in snap.perms.values()
            )
            if prev is not None:
                self._diff(prev, snap, now)
            self._prune(now)
        except Exception:  # noqa: BLE001 - visuals must never break play
            self.errors += 1
            if self.strict:
                raise
            self.enabled = False

    def _snapshot(self, game) -> Snapshot:
        state = game.state
        perms: dict[int, PermInfo] = {}
        turn = state.turn
        for seat, player in enumerate(state.players):
            for zone in FIELD_ZONES:
                for permanent in getattr(player, zone):
                    perms[id(permanent)] = self._info(
                        game, state, seat, zone, permanent, turn
                    )
        party = getattr(state, "party", None) or []
        attackers = [id(p) for p in party]
        if state.attacker is not None and id(state.attacker) not in attackers:
            attackers.append(id(state.attacker))
        return Snapshot(
            turn=turn,
            phase=state.phase,
            step=state.step,
            turn_player=state.turn_player,
            perms=perms,
            hand_counts=tuple(len(p.hand) for p in state.players),
            break_counts=tuple(len(p.break_zone) for p in state.players),
            damage_counts=tuple(len(p.damage_zone) for p in state.players),
            stack={id(item): item for item in (getattr(state, "stack", None) or [])},
            attackers=tuple(attackers),
            blocker=None if state.blocker is None else id(state.blocker),
            started=bool(getattr(game, "started", True)),
        )

    @staticmethod
    def _info(game, state, seat, zone, permanent, turn) -> PermInfo:
        forward = permanent.is_forward
        power = game.power_of(permanent) if forward else 0
        keywords = tuple(
            word for word in KEYWORD_BADGES if has_keyword(permanent, word, turn, game)
        )
        buff = debuff = False
        for effect in game.applied_effects(permanent):
            if effect.kind == "power":
                if (effect.amount or 0) > 0:
                    buff = True
                elif (effect.amount or 0) < 0:
                    debuff = True
            elif effect.kind in ("keyword", "override"):
                buff = True
        if any(expiry == turn for expiry in permanent.lost_keywords.values()):
            debuff = True
        return PermInfo(
            key=id(permanent),
            seat=seat,
            zone=zone,
            code=permanent.card.code,
            dull=permanent.dull,
            damage=permanent.damage,
            power=power,
            forward=forward,
            frozen=bool(permanent.frozen),
            attacks=permanent.attacks_this_turn,
            keywords=keywords,
            buff=buff,
            debuff=debuff,
        )

    # -- diff ------------------------------------------------------------
    def _center(self, key: int | None):
        rect = self.rects.get(key) if key is not None else None
        return None if rect is None else rect.center

    def _hand_point(self, seat: int) -> tuple[int, int]:
        return self.anchors.get(("hand", seat), self._fallback(seat, 0.9))

    def _break_point(self, seat: int) -> tuple[int, int]:
        return self.anchors.get(("break", seat), self._fallback(seat, 0.6))

    def _fallback(self, seat: int, fraction: float) -> tuple[int, int]:
        width, height = self.screen_size
        y = height * fraction if seat == 0 else height * (1 - fraction)
        return (width // 2, int(y))

    def _diff(self, prev: Snapshot, snap: Snapshot, now: int) -> None:
        self._diff_phase(prev, snap, now)
        entered = [snap.perms[k] for k in snap.perms if k not in prev.perms]
        left = [prev.perms[k] for k in prev.perms if k not in snap.perms]
        stack_added = [k for k in snap.stack if k not in prev.stack]
        stack_removed = [k for k in prev.stack if k not in snap.stack]

        # --- Break Zone arrivals and departed field cards ----------------
        new_break: list[list] = []
        players = self.game.state.players if self.game is not None else ()
        for seat, count in enumerate(snap.break_counts):
            before = prev.break_counts[seat] if seat < len(prev.break_counts) else count
            cards = []
            if count > before and seat < len(players):
                cards = list(players[seat].break_zone[before:])
            new_break.append(cards)
        for info in left:
            self._leave(info, new_break, now)
        for seat, cards in enumerate(new_break):
            for card in cards:
                self._card_to_break(seat, card, prev, snap, stack_removed, now)

        # --- Field arrivals ------------------------------------------------
        for info in entered:
            self._add(Fx("enter", now, ENTER_MS, key=info.key, seat=info.seat, data={}))
        # --- Stack -----------------------------------------------------------
        for sid in stack_added:
            self._stack_in(snap.stack[sid], now)
        for sid in stack_removed:
            self._stack_out(prev.stack[sid], now)

        # --- Per-permanent changes ---------------------------------------
        for key, info in snap.perms.items():
            old = prev.perms.get(key)
            if old is None:
                continue
            if info.damage > old.damage:
                self._hit(info, info.damage - old.damage, old, now)
            elif info.damage < old.damage:
                self._bars[key] = (self._bar_ratio(info), self._bar_ratio(info), now)
            if info.forward and old.forward and info.power != old.power:
                delta = info.power - old.power
                self._pop(
                    key,
                    info.seat,
                    f"{delta:+,}",
                    BUFF if delta > 0 else DEBUFF,
                    now,
                )
            if info.zone == "backups" and info.dull and not old.dull:
                self._cp(info, now, snap, entered, stack_added)
        # --- Attack / block motion ---------------------------------------
        self._diff_attack(prev, snap, now)
        # --- Player damage ---------------------------------------------------
        for seat, count in enumerate(snap.damage_counts):
            before = prev.damage_counts[seat] if seat < len(prev.damage_counts) else 0
            if count > before:
                point = self.anchors.get(("damage", seat), self._fallback(seat, 0.55))
                self._add(
                    Fx(
                        "pop",
                        now,
                        POP_MS,
                        seat=seat,
                        data={
                            "text": f"-{count - before} HP",
                            "color": RED,
                            "point": point,
                        },
                    )
                )

    def _diff_phase(self, prev: Snapshot, snap: Snapshot, now: int) -> None:
        if (snap.turn, snap.phase) == (prev.turn, prev.phase):
            return
        new_turn = snap.turn != prev.turn or snap.turn_player != prev.turn_player
        title = f"TURN {snap.turn}" if new_turn else PHASE_TITLES.get(snap.phase, "")
        name = ""
        if self.game is not None:
            name = self.game.state.players[snap.turn_player].name
        sub = f"{name}  -  {PHASE_TITLES.get(snap.phase, '')}" if new_turn else ""
        self._banner = Fx(
            "banner",
            now,
            BANNER_MS,
            seat=snap.turn_player,
            data={"title": title, "sub": sub, "name": name, "new_turn": new_turn},
        )
        self._add(self._banner)

    def _bar_ratio(self, info: PermInfo) -> float:
        if not info.forward or info.power <= 0:
            return 0.0
        return min(1.0, info.damage / info.power)

    def _hit(self, info: PermInfo, amount: int, old: PermInfo, now: int) -> None:
        self._add(Fx("hit", now, HIT_MS, key=info.key, seat=info.seat))
        self._add(Fx("shake", now, SHAKE_MS, key=info.key, seat=info.seat))
        self._pop(info.key, info.seat, f"-{amount:,}", RED, now)
        self._bars[info.key] = (self._bar_ratio(old), self._bar_ratio(info), now)

    def _pop(self, key, seat, text, color, now) -> None:
        self._add(
            Fx(
                "pop",
                now,
                POP_MS,
                key=key,
                seat=seat,
                data={"text": text, "color": color},
            )
        )

    def _leave(self, info: PermInfo, new_break: list[list], now: int) -> None:
        cards = new_break[info.seat] if info.seat < len(new_break) else []
        broke = False
        for index, card in enumerate(cards):
            if card.code == info.code:
                del cards[index]
                broke = True
                break
        rect = self.rects.get(info.key)
        data = {
            "code": info.code,
            "rect": None if rect is None else rect.copy(),
            "broke": broke,
            "dest": (
                self._break_point(info.seat) if broke else self._hand_point(info.seat)
            ),
        }
        self._add(Fx("ghost", now, GHOST_MS, seat=info.seat, data=data))

    def _card_to_break(self, seat, card, prev, snap, stack_removed, now) -> None:
        """A non-field card (Summon, discard) lands in the Break Zone."""
        origin = self._hand_point(seat)
        for sid in stack_removed:
            item = prev.stack[sid]
            if getattr(item, "card", None) is card:
                origin = self.stack_anchor
                break
        self._add(
            Fx(
                "slide",
                now,
                GHOST_MS,
                seat=seat,
                data={
                    "card": card,
                    "from": origin,
                    "to": self._break_point(seat),
                },
            )
        )

    def _stack_in(self, item, now: int) -> None:
        controller = getattr(item, "controller", 0)
        source = getattr(item, "source", None)
        start = self._center(None if source is None else id(source))
        if start is None:
            start = self._hand_point(controller)
        self._add(
            Fx(
                "cast",
                now,
                CAST_MS,
                seat=controller,
                data={"from": start, "to": self.stack_anchor},
            )
        )
        for target in getattr(item, "targets", ()) or ():
            self._add(Fx("target", now, TARGET_MS, key=id(target), seat=controller))

    def _stack_out(self, item, now: int) -> None:
        controller = getattr(item, "controller", 0)
        self._add(
            Fx("burst", now, BURST_MS, seat=controller, data={"at": self.stack_anchor})
        )
        for target in getattr(item, "targets", ()) or ():
            self._add(Fx("burst", now, BURST_MS, key=id(target), seat=controller))

    def _cp(self, info, now, snap, entered, stack_added) -> None:
        """CP crystals from a Backup that was just dulled for its CP."""
        dest = None
        if stack_added:
            dest = ("point", self.stack_anchor)
        elif entered:
            dest = ("key", entered[0].key)
        self._add(
            Fx("cp", now, CP_MS, key=info.key, seat=info.seat, data={"dest": dest})
        )

    def _diff_attack(self, prev: Snapshot, snap: Snapshot, now: int) -> None:
        # Release lunges of cards that are no longer attacking/blocking.
        for key, fxs in self._by_key.items():
            for fx in fxs:
                if fx.kind != "lunge" or fx.data.get("release") is not None:
                    continue
                role = fx.data["role"]
                still = (
                    key in snap.attackers if role == "attack" else key == snap.blocker
                )
                if not still:
                    fx.data["release"] = now
        # New attackers lunge toward the blocker (if any) or the other side.
        for key in snap.attackers:
            if key not in prev.attackers and key in snap.perms:
                self._lunge(key, snap, "attack", now)
        if snap.blocker is not None and snap.blocker != prev.blocker:
            if snap.blocker in snap.perms:
                self._lunge(snap.blocker, snap, "block", now)
                self._clash(snap, now)
        # An attack that ran to completion between two frames never showed an
        # attacker; still play a quick strike so it is not invisible.
        if not snap.attackers:
            for key, info in snap.perms.items():
                old = prev.perms.get(key)
                if old is not None and info.attacks > old.attacks:
                    self._lunge(key, snap, "attack", now, quick=True)

    def _lunge(self, key, snap, role, now, quick: bool = False) -> None:
        info = snap.perms[key]
        if role == "attack":
            target = snap.blocker
        else:
            target = snap.attackers[0] if snap.attackers else None
        fx = Fx(
            "lunge",
            now,
            LUNGE_OUT,
            key=key,
            seat=info.seat,
            data={
                "role": role,
                "target": target,
                "release": now + LUNGE_OUT if quick else None,
            },
        )
        self._add(fx)

    def _clash(self, snap, now: int) -> None:
        attacker = snap.attackers[0] if snap.attackers else None
        a = self._center(attacker)
        b = self._center(snap.blocker)
        if a is None or b is None:
            return
        point = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
        self._add(Fx("clash", now, HIT_MS * 2, data={"at": point}))
        for key in (attacker, snap.blocker):
            info = snap.perms.get(key)
            if info is not None:
                self._add(Fx("shake", now, SHAKE_MS, key=key, seat=info.seat))

    # ------------------------------------------------------------------
    # EX Burst / external triggers
    # ------------------------------------------------------------------
    def ex_burst(self, card=None, seat: int = 0, now: int | None = None) -> None:
        """Stamp "BURST" on the board (an EX Burst was triggered)."""
        if not self.enabled:
            return
        now = self.now() if now is None else now
        stamp = Fx(
            "stamp",
            now,
            STAMP_MS,
            seat=seat,
            data={"text": "BURST", "name": getattr(card, "name", "")},
        )
        self._stamps.append(stamp)
        self._add(stamp)

    # ------------------------------------------------------------------
    # Focus (selected / usable cards), set by the UI before each render
    # ------------------------------------------------------------------
    def set_focus(
        self,
        selected_perm=None,
        usable_perms=(),
        selected_hand=None,
        usable_hand=(),
    ) -> None:
        self.selected_perm = None if selected_perm is None else id(selected_perm)
        self.usable_perms = frozenset(id(p) for p in usable_perms)
        self.selected_hand = selected_hand
        self.usable_hand = frozenset(usable_hand)
        if self.selected_perm is not None or self.selected_hand is not None:
            self._ambient = True
        elif self.usable_perms or self.usable_hand:
            self._ambient = True

    # ------------------------------------------------------------------
    # Motion offsets (applied by the renderer when it positions a card)
    # ------------------------------------------------------------------
    def offset_for(self, key: int, now: int | None = None) -> tuple[int, int]:
        """Pixel offset of a field card from lunge / shake / enter slides."""
        if not self.enabled:
            return (0, 0)
        fxs = self._by_key.get(key)
        if not fxs:
            return (0, 0)
        now = self.now() if now is None else now
        dx = dy = 0.0
        for fx in fxs:
            if self._expired(fx, now):
                continue
            if fx.kind == "lunge":
                ox, oy = self._lunge_offset(fx, now)
                dx += ox
                dy += oy
            elif fx.kind == "shake":
                t = fx.progress(now)
                dx += math.sin(t * 38) * 6 * (1 - t)
            elif fx.kind == "enter":
                t = fx.progress(now)
                side = 1 if fx.seat == 0 else -1
                dy += side * 90 * (1 - _ease_out(t * 1.6))
        return (int(round(dx)), int(round(dy)))

    def _lunge_offset(self, fx: Fx, now: int) -> tuple[float, float]:
        release = fx.data.get("release")
        if release is not None and now >= release:
            p = 1.0 - _ease_out((now - release) / LUNGE_BACK)
        else:
            p = _ease_out((now - fx.t0) / LUNGE_OUT)
        mine = self._center(fx.key)
        theirs = self._center(fx.data.get("target"))
        if mine is not None and theirs is not None:
            vx, vy = theirs[0] - mine[0], theirs[1] - mine[1]
            length = math.hypot(vx, vy) or 1.0
            reach = min(LUNGE_DISTANCE, length * 0.45)
            vx, vy = vx / length * reach, vy / length * reach
        else:
            vx, vy = 0.0, -LUNGE_DISTANCE if fx.seat == 0 else LUNGE_DISTANCE
        return vx * p, vy * p

    # ------------------------------------------------------------------
    # Painting: shared helpers
    # ------------------------------------------------------------------
    def _font(self, inner, size: int):
        return inner.get_font(FONT, size)

    def _text(self, inner, text: str, size: int, color) -> Any:
        cache_key = (text, size, color)
        surf = self._text_cache.get(cache_key)
        if surf is None:
            if len(self._text_cache) >= MAX_TEXT_CACHE:
                self._text_cache.clear()
            surf = self._font(inner, size).render(text, True, color)
            self._text_cache[cache_key] = surf
        return surf

    def _glow(self, w: int, h: int, rgb, spread: int = 7):
        import pygame

        cache_key = (w, h, rgb, spread)
        surf = self._glow_cache.get(cache_key)
        if surf is None:
            surf = pygame.Surface((w + 2 * spread, h + 2 * spread), pygame.SRCALPHA)
            for i in range(spread):
                rect = pygame.Rect(i, i, w + 2 * (spread - i), h + 2 * (spread - i))
                alpha = int(190 * ((i + 1) / spread) ** 2)
                pygame.draw.rect(
                    surf,
                    (*rgb, alpha),
                    rect,
                    width=2,
                    border_radius=4 + spread - i,
                )
            self._glow_cache[cache_key] = surf
        return surf

    def _blit_glow(self, screen, rect, rgb, alpha: float, spread: int = 7) -> None:
        glow = self._glow(rect.width, rect.height, rgb, spread)
        glow.set_alpha(max(0, min(255, int(alpha))))
        screen.blit(glow, (rect.x - spread, rect.y - spread))

    def _pulse(self, now: int, period: float = 700.0) -> float:
        return (math.sin(now * 2 * math.pi / period) + 1) / 2

    def _badge(self, inner, word: str, size: int):
        import pygame

        cache_key = ("badge", word, size)
        surf = self._icon_cache.get(cache_key)
        if surf is None:
            letter, color = KEYWORD_BADGES.get(
                word, (word[:1].upper(), (200, 200, 200))
            )
            surf = pygame.Surface((size, size), pygame.SRCALPHA)
            pygame.draw.circle(
                surf, (14, 22, 30, 230), (size // 2, size // 2), size // 2
            )
            pygame.draw.circle(
                surf, (*color, 255), (size // 2, size // 2), size // 2, width=2
            )
            glyph = self._font(inner, max(8, size - 5)).render(letter, True, color)
            surf.blit(
                glyph,
                ((size - glyph.get_width()) // 2, (size - glyph.get_height()) // 2),
            )
            self._icon_cache[cache_key] = surf
        return surf

    # ------------------------------------------------------------------
    # Painting: per card cues (called by the renderer while drawing a card)
    # ------------------------------------------------------------------
    def paint_permanent(self, inner, permanent, rect, now: int | None = None) -> None:
        """Aura, status, keyword badges, damage bar and focus ring."""
        if not self.enabled:
            return
        now = self.now() if now is None else now
        info = self.perms.get(id(permanent))
        if info is None:
            return
        try:
            self._paint_permanent(inner, info, rect, now)
        except Exception:  # noqa: BLE001
            self.errors += 1
            if self.strict:
                raise
            self.enabled = False

    def _paint_permanent(self, inner, info: PermInfo, rect, now: int) -> None:
        import pygame

        screen = inner.screen
        pulse = self._pulse(now)
        if self.static_cues:
            if info.buff and info.debuff:
                rgb = BUFF if int(now / 600) % 2 == 0 else DEBUFF
            elif info.buff:
                rgb = BUFF
            elif info.debuff:
                rgb = DEBUFF
            else:
                rgb = None
            if rgb is not None:
                self._blit_glow(screen, rect, rgb, 110 + 120 * pulse)
                pygame.draw.rect(screen, rgb, rect, width=2, border_radius=3)
            if info.frozen:
                tint = self._misc("ice", rect.size)
                screen.blit(tint, rect.topleft)
                self._blit_glow(screen, rect, ICE, 120 + 80 * pulse, spread=5)
                label = self._text(inner, "FREEZE", 11, ICE)
                screen.blit(
                    label,
                    (rect.centerx - label.get_width() // 2, rect.centery - 6),
                )
            if info.keywords:
                size = max(11, min(17, rect.width // 3))
                x = rect.right - size - 2
                y = rect.y + 2
                for word in info.keywords:
                    # Small float: bob a pixel or two.
                    bob = int(round(math.sin(now / 260 + len(word)) * 1.5))
                    screen.blit(self._badge(inner, word, size), (x, y + bob))
                    y += size + 2
            if info.forward and info.damage and info.power > 0:
                self._paint_bar(screen, info, rect, now)
        key = info.key
        if key == self.selected_perm:
            self._blit_glow(screen, rect, SELECT, 150 + 105 * pulse, spread=9)
            pygame.draw.rect(screen, SELECT, rect, width=3, border_radius=3)
        elif key in self.usable_perms and self.static_cues:
            self._blit_glow(screen, rect, USABLE, 70 + 70 * pulse, spread=5)
        self._paint_flash(screen, key, rect, now)

    def _paint_bar(self, screen, info: PermInfo, rect, now: int) -> None:
        import pygame

        shown = self._bar_ratio(info)
        anim = self._bars.get(info.key)
        if anim is not None:
            start, end, t0 = anim
            t = (now - t0) / BAR_MS
            if t >= 1:
                del self._bars[info.key]
            else:
                shown = start + (end - start) * _ease_out(t)
        height = 5
        bar = pygame.Rect(rect.x + 2, rect.bottom - height - 2, rect.width - 4, height)
        pygame.draw.rect(screen, (30, 10, 10), bar)
        fill = bar.copy()
        fill.width = int(bar.width * shown)
        pygame.draw.rect(screen, (235, 70, 70), fill)
        # One tick per 1000 power so every damage counter reads as a notch.
        notches = max(1, info.power // 1000)
        for n in range(1, min(notches, 12)):
            x = bar.x + bar.width * n // notches
            pygame.draw.line(screen, (20, 20, 20), (x, bar.y), (x, bar.bottom - 1))
        pygame.draw.rect(screen, (255, 200, 200), bar, width=1)

    def _paint_flash(self, screen, key: int, rect, now: int) -> None:
        for fx in self._by_key.get(key, ()):
            if fx.kind == "hit":
                t = fx.progress(now)
                if 0 <= t < 1:
                    flash = self._misc("flash", rect.size)
                    flash.set_alpha(int(210 * (1 - t)))
                    screen.blit(flash, rect.topleft)
            elif fx.kind == "enter":
                t = fx.progress(now)
                if 0 <= t < 1:
                    self._sparkle(screen, rect, fx, t)
            elif fx.kind == "target":
                t = fx.progress(now)
                if 0 <= t < 1:
                    grow = int(14 * t)
                    ring = rect.inflate(grow, grow)
                    self._blit_glow(
                        screen,
                        ring,
                        (255, 90, 90),
                        255 * (1 - t) * (0.6 + 0.4 * self._pulse(now, 160)),
                        spread=8,
                    )
                    import pygame

                    pygame.draw.rect(
                        screen, (255, 120, 120), ring, width=2, border_radius=4
                    )

    def _sparkle(self, screen, rect, fx: Fx, t: float) -> None:
        import pygame

        seed = fx.t0 & 0xFFFF
        for i in range(10):
            angle = _hash01(seed, i) * math.tau
            speed = 0.4 + _hash01(seed, i + 40) * 0.8
            radius = (min(rect.size) * 0.55 + 22 * speed) * _ease_out(t)
            cx = rect.centerx + math.cos(angle) * radius * 1.1
            cy = rect.centery + math.sin(angle) * radius
            size = max(1, int(4 * (1 - t) * (0.6 + speed / 2)))
            c = (255, 245, 170)
            pygame.draw.line(screen, c, (cx - size, cy), (cx + size, cy), 1)
            pygame.draw.line(screen, c, (cx, cy - size), (cx, cy + size), 1)

    def _misc(self, name: str, size):
        import pygame

        cache_key = (name, tuple(size))
        surf = self._misc_cache.get(cache_key)
        if surf is None:
            surf = pygame.Surface(size, pygame.SRCALPHA)
            if name == "flash":
                surf.fill((255, 255, 255, 255))
            elif name == "ice":
                surf.fill((120, 200, 255, 60))
                w, h = size
                for x in range(-h, w, 9):
                    pygame.draw.line(surf, (220, 245, 255, 90), (x, h), (x + h, 0), 1)
            elif name == "shadow":
                surf.fill((0, 0, 0, 0))
                pygame.draw.ellipse(surf, (0, 0, 0, 110), surf.get_rect())
            self._misc_cache[cache_key] = surf
        return surf

    def paint_hand_card(
        self, inner, seat: int, index: int, rect, now: int | None = None
    ) -> None:
        """Selected / usable highlight on a hand card."""
        if not self.enabled:
            return
        now = self.now() if now is None else now
        pulse = self._pulse(now)
        slot = (seat, index)
        import pygame

        if slot == self.selected_hand:
            self._blit_glow(inner.screen, rect, SELECT, 150 + 105 * pulse, spread=9)
            pygame.draw.rect(inner.screen, SELECT, rect, width=3, border_radius=3)
        elif slot in self.usable_hand and self.static_cues:
            self._blit_glow(inner.screen, rect, USABLE, 70 + 70 * pulse, spread=5)

    def paint_lift_shadow(self, inner, rect) -> None:
        if not self.enabled:
            return
        shadow = self._misc("shadow", (rect.width, max(6, rect.height // 8)))
        inner.screen.blit(shadow, (rect.x, rect.bottom - shadow.get_height() // 2))

    # ------------------------------------------------------------------
    # Painting: world layer (after the board) and overlay layer
    # ------------------------------------------------------------------
    def paint(self, inner, now: int | None = None) -> None:
        """Ghosts, pops, trails, arrows, bursts, CP crystals, stack chips."""
        if not self.enabled:
            return
        now = self.now() if now is None else now
        self.rects = inner.permanent_rects
        self.anchors = inner.anchors
        self.stack_anchor = inner.stack_anchor
        self.screen_size = (inner.screen_width, inner.screen_height)
        try:
            self._paint_world(inner, now)
        except Exception:  # noqa: BLE001
            self.errors += 1
            if self.strict:
                raise
            self.enabled = False

    def _paint_world(self, inner, now: int) -> None:
        screen = inner.screen
        self._paint_stack(inner, now)
        for fx in tuple(self.effects):
            t = fx.progress(now)
            if fx.kind in WORLD_SKIP:
                continue
            if not 0 <= t < 1:
                continue
            method = getattr(self, f"_paint_{fx.kind}", None)
            if method is not None:
                method(inner, screen, fx, t, now)

    # -- stack ---------------------------------------------------------------
    def _paint_stack(self, inner, now: int) -> None:
        import pygame

        stack = list(self._prev.stack.values()) if self._prev is not None else []
        if not stack:
            return
        screen = inner.screen
        ax, ay = self.stack_anchor
        pulse = self._pulse(now, 900)
        chip_h = 22
        for index, item in enumerate(stack[-5:]):
            controller = getattr(item, "controller", 0)
            color = self._seat_color(controller)
            label = str(getattr(item, "label", ""))[:34]
            text = self._text(inner, label, 14, color)
            chip = pygame.Rect(0, 0, text.get_width() + 20, chip_h)
            chip.midbottom = (ax, ay - 24 - index * (chip_h + 3))
            top = index == len(stack[-5:]) - 1
            pygame.draw.rect(screen, (14, 24, 34), chip, border_radius=6)
            pygame.draw.rect(
                screen,
                color,
                chip,
                width=2 if top else 1,
                border_radius=6,
            )
            screen.blit(text, (chip.x + 10, chip.y + (chip_h - text.get_height()) // 2))
        pygame.draw.circle(screen, GOLD, (ax, ay), int(5 + 3 * pulse), width=2)
        # Target arrows from each stack object's source to its targets.
        for item in stack:
            controller = getattr(item, "controller", 0)
            source = getattr(item, "source", None)
            start = self._center(None if source is None else id(source))
            if start is None:
                start = self.stack_anchor
            for target in getattr(item, "targets", ()) or ():
                end = self._center(id(target))
                if end is not None:
                    self._arrow(screen, start, end, self._seat_color(controller), now)

    def _seat_color(self, seat: int):
        """Gold for the human seat (seat 0 when no human is set), else red."""
        mine = seat == (0 if self.human_seat is None else self.human_seat)
        return GOLD if mine else RED

    def _arrow(self, screen, start, end, color, now: int) -> None:
        import pygame

        sx, sy = start
        ex, ey = end
        dx, dy = ex - sx, ey - sy
        length = math.hypot(dx, dy)
        if length < 8:
            return
        ux, uy = dx / length, dy / length
        pygame.draw.line(screen, (*color,), (sx, sy), (ex, ey), 2)
        spacing = 22
        offset = (now / 28) % spacing
        d = offset
        while d < length - 12:
            pygame.draw.circle(
                screen, (255, 255, 255), (int(sx + ux * d), int(sy + uy * d)), 3
            )
            d += spacing
        head = 12
        px, py = -uy, ux
        tip = (ex, ey)
        base = (ex - ux * head, ey - uy * head)
        pygame.draw.polygon(
            screen,
            color,
            [
                tip,
                (base[0] + px * 7, base[1] + py * 7),
                (base[0] - px * 7, base[1] - py * 7),
            ],
        )

    # -- individual effect painters ---------------------------------------------
    def _paint_pop(self, inner, screen, fx: Fx, t: float, now: int) -> None:
        point = fx.data.get("point")
        if point is None:
            rect = self.rects.get(fx.key)
            if rect is None:
                return
            point = (rect.centerx, rect.y)
        text = self._text(inner, fx.data["text"], 22, fx.data["color"])
        shadow = self._text(inner, fx.data["text"], 22, (10, 10, 10))
        scale_in = min(1.0, t * 6)
        rise = int(34 * _ease_out(t))
        x = point[0] - text.get_width() // 2
        y = point[1] - rise - int(8 * (1 - scale_in))
        alpha = int(255 * (1 - max(0.0, (t - 0.55) / 0.45)))
        for surf, ox, oy in ((shadow, 2, 2), (text, 0, 0)):
            surf.set_alpha(alpha)
            screen.blit(surf, (x + ox, y + oy))
            surf.set_alpha(255)

    def _paint_ghost(self, inner, screen, fx: Fx, t: float, now: int) -> None:
        import pygame

        rect = fx.data.get("rect")
        if rect is None:
            return
        height = rect.height
        image = inner.get_scaled_card_image(fx.data["code"], height)
        w, h = image.get_size()
        if fx.data["broke"]:
            # Shatter: six shards fly apart while the rest slides to the
            # Break Zone, shrinking and fading.
            shard_t = _ease_out(min(1.0, t / 0.4))
            alpha = int(255 * (1 - shard_t))
            cols, rows = 3, 2
            sw, sh = w // cols, h // rows
            seed = fx.t0 & 0xFFFF
            if alpha > 0:
                for r in range(rows):
                    for c in range(cols):
                        i = r * cols + c
                        ang = _hash01(seed, i) * 1.2 - 0.6 + (c - 1) * 0.9
                        away = (18 + 26 * _hash01(seed, i + 9)) * shard_t
                        sx = rect.x + c * sw + math.sin(ang) * away
                        sy = rect.y + r * sh + (r - 0.5) * away - 8 * shard_t
                        piece = image.subsurface((c * sw, r * sh, sw, sh))
                        piece.set_alpha(alpha)
                        screen.blit(piece, (int(sx), int(sy)))
            slide = _ease_out(max(0.0, (t - 0.15) / 0.85))
            dest = fx.data["dest"]
            scale = 1 - 0.55 * slide
            fade = int(150 * (1 - slide))
        else:
            slide = _ease_out(t)
            dest = (
                rect.centerx,
                rect.centery - 40 if fx.seat == 0 else rect.centery + 40,
            )
            dest = fx.data["dest"] if fx.data["dest"] else dest
            scale = 1 - 0.3 * slide
            fade = int(220 * (1 - slide))
        if fade > 0:
            size = (max(1, int(w * scale)), max(1, int(h * scale)))
            moving = (
                pygame.transform.smoothscale(image, size)
                if scale < 0.99
                else image.copy()
            )
            moving.set_alpha(fade)
            cx = rect.centerx + (dest[0] - rect.centerx) * slide
            cy = rect.centery + (dest[1] - rect.centery) * slide
            screen.blit(moving, (int(cx - size[0] / 2), int(cy - size[1] / 2)))

    def _paint_slide(self, inner, screen, fx: Fx, t: float, now: int) -> None:
        """A Summon / discarded card gliding into the Break Zone."""
        import pygame

        card = fx.data["card"]
        height = 54
        if inner.card_identity_visible(fx.seat, "break_zone", card):
            image = inner.get_scaled_card_image(card.code, height)
        else:
            image = inner.get_card_back(height)
        e = _ease_out(t)
        sx, sy = fx.data["from"]
        dx, dy = fx.data["to"]
        scale = 1.15 - 0.15 * e
        size = (max(1, int(image.get_width() * scale)), max(1, int(height * scale)))
        moving = pygame.transform.smoothscale(image, size)
        moving.set_alpha(int(255 * (1 - 0.5 * e)))
        screen.blit(
            moving,
            (
                int(sx + (dx - sx) * e - size[0] / 2),
                int(sy + (dy - sy) * e - size[1] / 2),
            ),
        )

    def _paint_cast(self, inner, screen, fx: Fx, t: float, now: int) -> None:
        import pygame

        sx, sy = fx.data["from"]
        ex, ey = fx.data["to"]
        color = self._seat_color(fx.seat)
        for i in range(8):
            tt = max(0.0, _ease_out(t) - i * 0.045)
            # Arc the path a little so it reads as a trail, not a line.
            arc = math.sin(tt * math.pi) * 40 * (-1 if fx.seat == 0 else 1)
            x = sx + (ex - sx) * tt
            y = sy + (ey - sy) * tt + arc
            radius = max(1, int(7 - i * 0.8))
            c = tuple(int(v * (1 - i / 9)) for v in color)
            pygame.draw.circle(screen, c, (int(x), int(y)), radius)

    def _paint_burst(self, inner, screen, fx: Fx, t: float, now: int) -> None:
        import pygame

        if fx.key is not None:
            rect = self.rects.get(fx.key)
            if rect is None:
                return
            center = rect.center
            base = max(rect.size) // 2
        else:
            center = fx.data["at"]
            base = 18
        e = _ease_out(t)
        radius = int(base + 46 * e)
        color = self._seat_color(fx.seat)
        fade = 1 - t
        c = tuple(int(v * fade + 40 * (1 - fade)) for v in color)
        pygame.draw.circle(screen, c, center, radius, width=max(1, int(5 * fade)))
        for i in range(10):
            angle = i * math.tau / 10 + fx.t0 * 0.001
            inner_r = radius * 0.55
            pygame.draw.line(
                screen,
                (255, 245, 200),
                (
                    center[0] + math.cos(angle) * inner_r,
                    center[1] + math.sin(angle) * inner_r,
                ),
                (
                    center[0] + math.cos(angle) * radius,
                    center[1] + math.sin(angle) * radius,
                ),
                2,
            )

    def _paint_clash(self, inner, screen, fx: Fx, t: float, now: int) -> None:
        import pygame

        x, y = fx.data["at"]
        r = int(10 + 34 * _ease_out(t))
        fade = 1 - t
        white = (255, int(240 * fade + 15), int(200 * fade + 15))
        pygame.draw.circle(screen, white, (x, y), r, width=max(2, int(6 * fade)))
        for i in range(8):
            angle = i * math.tau / 8 + 0.4
            pygame.draw.line(
                screen,
                (255, 255, 255),
                (x + math.cos(angle) * r * 0.4, y + math.sin(angle) * r * 0.4),
                (x + math.cos(angle) * r * 1.3, y + math.sin(angle) * r * 1.3),
                3,
            )

    def _paint_cp(self, inner, screen, fx: Fx, t: float, now: int) -> None:
        import pygame

        rect = self.rects.get(fx.key)
        if rect is None:
            return
        dest = fx.data.get("dest")
        end = None
        if dest is not None:
            end = dest[1] if dest[0] == "point" else self._center(dest[1])
        seed = fx.t0 & 0xFFFF
        e = _ease_out(t)
        for i in range(5):
            jitter = (_hash01(seed, i) - 0.5) * rect.width
            sx, sy = rect.centerx + jitter, rect.centery
            if end is None:
                x = sx + (_hash01(seed, i + 20) - 0.5) * 20 * e
                y = sy - 46 * e
            else:
                delay = i * 0.08
                p = _ease_out(min(1.0, max(0.0, (t - delay) / (1 - delay))))
                x = sx + (end[0] - sx) * p
                y = sy + (end[1] - sy) * p - math.sin(p * math.pi) * 24
            size = max(2, int(7 * (1 - t * 0.6)))
            alpha_c = tuple(int(v * (1 - 0.5 * t)) for v in CRYSTAL)
            pygame.draw.polygon(
                screen,
                alpha_c,
                [
                    (x, y - size),
                    (x + size * 0.7, y),
                    (x, y + size),
                    (x - size * 0.7, y),
                ],
            )
            pygame.draw.polygon(
                screen,
                (255, 255, 255),
                [
                    (x, y - size),
                    (x + size * 0.7, y),
                    (x, y + size),
                    (x - size * 0.7, y),
                ],
                1,
            )

    # -- overlay layer -----------------------------------------------------------
    def paint_overlay(self, inner, now: int | None = None) -> None:
        """Active-player side glow, phase banner and the BURST stamp."""
        if not self.enabled:
            return
        now = self.now() if now is None else now
        try:
            if self.static_cues and self._prev is not None and self._prev.started:
                self._paint_side_glow(inner, now)
            banner = self._banner
            if banner is not None and 0 <= banner.progress(now) < 1:
                self._paint_banner(inner, banner, now)
            for stamp in self._stamps:
                t = stamp.progress(now)
                if 0 <= t < 1:
                    self._paint_stamp(inner, stamp, t)
        except Exception:  # noqa: BLE001
            self.errors += 1
            if self.strict:
                raise
            self.enabled = False

    def _paint_side_glow(self, inner, now: int) -> None:
        import pygame

        width, height = inner.screen_width, inner.screen_height
        seat = self._prev.turn_player
        rgb = self._seat_color(seat)
        band = max(24, height // 24)
        cache_key = ("sideglow", width, band, rgb)
        surf = self._misc_cache.get(cache_key)
        if surf is None:
            surf = pygame.Surface((width, band), pygame.SRCALPHA)
            for row in range(band):
                alpha = int(150 * (row / band) ** 2)
                pygame.draw.line(surf, (*rgb, alpha), (0, row), (width, row))
            self._misc_cache[cache_key] = surf
        surf.set_alpha(int(120 + 120 * self._pulse(now, 1800)))
        screen = inner.screen
        # Seat 0 is drawn at the bottom (see ``_row_y``).
        if seat == 0:
            screen.blit(self._flipped(surf, cache_key), (0, height - band))
        else:
            screen.blit(surf, (0, 0))

    def _flipped(self, surf, base_key):
        import pygame

        cache_key = (*base_key, "flip")
        out = self._misc_cache.get(cache_key)
        if out is None:
            out = pygame.transform.flip(surf, False, True)
            self._misc_cache[cache_key] = out
        out.set_alpha(surf.get_alpha())
        return out

    def _paint_banner(self, inner, fx: Fx, now: int) -> None:
        import pygame

        screen = inner.screen
        width, height = inner.screen_width, inner.screen_height
        t = fx.progress(now)
        slide_in = _ease_out(t / 0.18)
        slide_out = _ease_out((t - 0.78) / 0.22)
        rgb = self._seat_color(fx.seat)
        new_turn = fx.data["new_turn"]
        band_h = 104 if new_turn else 84
        y = int(height * 0.40 - band_h // 2)
        title = self._text(inner, fx.data["title"], 44 if new_turn else 32, rgb)
        sub_text = fx.data["sub"] or fx.data["name"]
        sub = self._text(inner, sub_text, 20, (235, 235, 235)) if sub_text else None
        label_w = max(title.get_width(), sub.get_width() if sub else 0) + 160
        cache_key = ("banner", label_w, band_h, rgb)
        band = self._misc_cache.get(cache_key)
        if band is None:
            band = pygame.Surface((label_w, band_h), pygame.SRCALPHA)
            for x in range(label_w):
                edge = min(x, label_w - 1 - x) / (label_w * 0.28)
                alpha = int(215 * min(1.0, edge))
                pygame.draw.line(band, (8, 18, 28, alpha), (x, 0), (x, band_h))
            pygame.draw.line(
                band, (*rgb, 255), (label_w * 0.12, 3), (label_w * 0.88, 3), 3
            )
            pygame.draw.line(
                band,
                (*rgb, 255),
                (label_w * 0.12, band_h - 4),
                (label_w * 0.88, band_h - 4),
                3,
            )
            self._misc_cache[cache_key] = band
        travel = width // 2 + label_w
        x = (
            width // 2
            - label_w // 2
            - int((1 - slide_in) * travel)
            + int(slide_out * travel)
        )
        alpha = int(255 * min(1.0, slide_in) * (1 - slide_out))
        band.set_alpha(alpha)
        screen.blit(band, (x, y))
        title.set_alpha(alpha)
        screen.blit(
            title,
            (
                x + (label_w - title.get_width()) // 2,
                y + (10 if sub else (band_h - title.get_height()) // 2),
            ),
        )
        title.set_alpha(255)
        if sub is not None:
            sub.set_alpha(alpha)
            screen.blit(
                sub,
                (
                    x + (label_w - sub.get_width()) // 2,
                    y + band_h - sub.get_height() - 12,
                ),
            )
            sub.set_alpha(255)

    def _paint_stamp(self, inner, fx: Fx, t: float) -> None:
        self.draw_burst_stamp(
            inner,
            (inner.screen_width // 2, inner.screen_height // 2),
            t,
            fx.data.get("name", ""),
        )

    def draw_burst_stamp(
        self, inner, center, t: float, name: str = "", scale: float = 1.0
    ) -> None:
        """ "BURST" slammed on the board: scale-in, hold, fade (``t`` in 0..1)."""
        import pygame

        cache_key = ("stamp", "BURST")
        stamp = self._misc_cache.get(cache_key)
        if stamp is None:
            font = self._font(inner, 96)
            text = font.render("BURST", True, (255, 214, 102))
            outline = font.render("BURST", True, (150, 30, 20))
            pad = 24
            base = pygame.Surface(
                (text.get_width() + 2 * pad, text.get_height() + 2 * pad),
                pygame.SRCALPHA,
            )
            for ox, oy in ((-3, 0), (3, 0), (0, -3), (0, 3), (3, 3), (-3, -3)):
                base.blit(outline, (pad + ox, pad + oy))
            base.blit(text, (pad, pad))
            pygame.draw.rect(
                base, (255, 214, 102), base.get_rect(), width=5, border_radius=10
            )
            stamp = pygame.transform.rotate(base, 8)
            self._misc_cache[cache_key] = stamp
        slam = _ease_out(t / 0.12)
        scale *= 1.0 + 1.4 * (1 - slam)
        fade = 1 - max(0.0, (t - 0.7) / 0.3)
        size = (
            max(1, int(stamp.get_width() * scale)),
            max(1, int(stamp.get_height() * scale)),
        )
        drawn = (
            stamp
            if size == stamp.get_size()
            else pygame.transform.smoothscale(stamp, size)
        )
        drawn.set_alpha(int(255 * fade * min(1.0, slam * 1.5)))
        inner.screen.blit(drawn, drawn.get_rect(center=center))
        if name:
            label = self._text(inner, name, 24, (255, 244, 200))
            label.set_alpha(int(255 * fade))
            inner.screen.blit(
                label,
                label.get_rect(
                    center=(center[0], center[1] + stamp.get_height() // 2 + 8)
                ),
            )
            label.set_alpha(255)
