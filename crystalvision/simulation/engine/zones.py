"""The zones of a player that are more than a list.

These two classes stay Python in the compiled engine (``engine/compiled.py``)
too: Cython does not let a typed subclass of ``list`` override methods such as
``append``, and turns ``list.append(self, card)`` in one into a call of the
override itself. Compiled code still reads them as fast as any list.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .cards import Card


class HiddenZone(list):
    """A hidden Zone (Hand or Main Deck) that remembers who saw which cards.

    Issue #19 "persist" mode: ``reveal_to(viewer, cards)`` records that seat
    ``viewer`` legally saw those card *instances* in this zone. Knowledge
    lapses for a card as soon as it leaves the zone by any list operation
    (CR 7.4: a card that moves is a new card), so a card that later comes
    back, or a newly drawn copy of the same card, is unknown. Adding cards
    or reordering (CR 7.11.2) never erases what survivors are known.

    Knowledge is per instance and per viewer; it says nothing about slot
    positions. Replacing the whole list (``player.hand = [...]``) starts a
    new zone with no knowledge.
    """

    __slots__ = ("_known",)

    def __init__(self, iterable=()):
        super().__init__(iterable)
        self._known: dict[int, dict[int, Card]] = {}

    def _holds(self, card) -> bool:
        return any(entry is card for entry in self)

    def reveal_to(self, viewer: int, cards) -> None:
        """Seat ``viewer`` now knows these cards while they stay here."""
        known = self._known.setdefault(int(viewer), {})
        for card in cards:
            if self._holds(card):
                known[id(card)] = card

    def known_to(self, viewer) -> frozenset[int]:
        """Ids of the cards in this zone that ``viewer`` knows."""
        known = self._known.get(viewer, {})
        return frozenset(key for key, card in known.items() if self._holds(card))

    def knows(self, viewer, card) -> bool:
        return self._known.get(viewer, {}).get(id(card)) is card

    def _forget(self, cards) -> None:
        if not self._known:
            return  # nobody has seen a card here
        for card in cards:
            if self._holds(card):
                continue  # still here (the instance is listed twice)
            for known in self._known.values():
                if known.get(id(card)) is card:
                    del known[id(card)]

    def pop(self, index=-1):
        card = super().pop(index)
        self._forget([card])
        return card

    def remove(self, value) -> None:
        index = next(
            (i for i, card in enumerate(self) if card is value),
            None,
        )
        if index is None:
            super().remove(value)  # equality fallback; raises if absent
            self._forget([value])
            return
        self.pop(index)

    def clear(self) -> None:
        removed = list(self)
        super().clear()
        self._forget(removed)

    def __delitem__(self, index) -> None:
        removed = self[index] if isinstance(index, slice) else [self[index]]
        super().__delitem__(index)
        self._forget(removed)

    def __setitem__(self, index, value) -> None:
        removed = self[index] if isinstance(index, slice) else [self[index]]
        super().__setitem__(index, value)
        self._forget(removed)

    def __reduce_ex__(self, protocol):
        return (type(self), (list(self),), {"_known": self._known})

    def __setstate__(self, state) -> None:
        self._known = state.get("_known", {})


class FieldZone(list):
    """Forwards, Backups or Monsters: a list that tells its player's
    ``FieldIndex`` (``state.py``) when its cards change.

    ``PlayerState`` makes every field zone, with the index its zones share.
    """

    __slots__ = ("field_index",)

    def __init__(self, iterable=(), index=None) -> None:
        super().__init__(iterable)
        self.field_index = index
        if index is not None:
            index.registry = None

    def append(self, value) -> None:
        list.append(self, value)
        self.field_index.registry = None

    def extend(self, values) -> None:
        list.extend(self, values)
        self.field_index.registry = None

    def insert(self, position, value) -> None:
        list.insert(self, position, value)
        self.field_index.registry = None

    def pop(self, position=-1):
        self.field_index.registry = None
        return list.pop(self, position)

    def remove(self, value) -> None:
        self.field_index.registry = None
        list.remove(self, value)

    def clear(self) -> None:
        self.field_index.registry = None
        list.clear(self)

    def sort(self, **options) -> None:
        self.field_index.registry = None
        list.sort(self, **options)

    def reverse(self) -> None:
        self.field_index.registry = None
        list.reverse(self)

    def __setitem__(self, position, value) -> None:
        self.field_index.registry = None
        list.__setitem__(self, position, value)

    def __delitem__(self, position) -> None:
        self.field_index.registry = None
        list.__delitem__(self, position)

    def __iadd__(self, values):
        self.extend(values)
        return self

    def __imul__(self, count):
        self.field_index.registry = None
        return list.__imul__(self, count)

    def __reduce_ex__(self, protocol):
        # Zones of one player share its index, in a copy too.
        return (type(self), (list(self),), {"field_index": self.field_index})

    def __setstate__(self, state) -> None:
        self.field_index = state["field_index"]
        self.field_index.registry = None
