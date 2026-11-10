"""Where knowledge meets the live app: small adapters the composition root (app.py) uses so that every
trial starts with whatever the knowledge base holds at that moment - no restart, no manual step.

    LearnedRegistry     the map registry as the localizer and the match model see it: each map with the
                        generator / exit-gate spots learned from play merged in (read fresh per lookup)
    learned_turn_rate   degrees per mouse count for the player's current game settings, if learned
"""

from __future__ import annotations

import logging

from ..world.map_model import MapData
from ..world.map_registry import MapRegistry
from .store import KnowledgeStore

log = logging.getLogger(__name__)


class LearnedRegistry(MapRegistry):
    """A ``MapRegistry`` whose ``get`` adds the spots learned from the player's own trials.

    Only ``get`` differs: lists, name matching and counts still describe the shipped map data, so the
    dashboard keeps showing what is authored and what is learned separately. A failure while reading
    the knowledge base returns the shipped map (learning must never break a trial)."""

    def __init__(self, base: MapRegistry, store: KnowledgeStore) -> None:
        # A VIEW of the base registry, not a copy: it shares the base's tables, so there is one source
        # of truth for the shipped maps.
        self._maps = base._maps
        self._alias_index = base._alias_index
        self._log_index = base._log_index
        self.store = store

    def get(self, map_id: str) -> MapData:
        m = super().get(map_id)
        if m.status == "synthetic":
            return m  # test maps are complete by construction
        try:
            from .learners.map_layout import learned_map

            return learned_map(self.store, m)
        except Exception:
            log.exception("could not merge learned spots into %s - using the shipped map", map_id)
            return m


def learned_turn_rate(store: KnowledgeStore, game_settings: dict[str, str]) -> tuple[float, float] | None:
    """(deg per mouse count, relative 1-sigma) learned for these game settings (mouse sensitivity and
    field of view decide which record applies), or None when nothing usable is known yet."""
    try:
        from .learners.mouse_yaw import learned_yaw

        got = learned_yaw(store, game_settings)
    except Exception:
        log.exception("could not read the learned mouse turn rate")
        return None
    return None if got is None else (got[0], got[1])
