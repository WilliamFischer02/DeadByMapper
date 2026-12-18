"""Placing a trial's route on the map - the contract between the dashboard and map learning.

A recorded trial yields a ROUTE: the dead-reckoned path with the stops where the player worked on
something. Its shape is right; where it sits on the map (offset + rotation) is unknown until either
the automatic alignment is confident or the player drops it onto the map once, after the trial.
Every placed route turns its stops into landmark observations in map coordinates
(``learning/learners/map_layout.py``), which is what makes later trials lock on by themselves.

    trial_routes(store, registry)   routes that can be shown / placed (newest first)
    place_trial(store, ...)         the player's placement -> an ``alignment`` manual label + re-learn
    unplace_trial(store, ...)       undo it
    reject_trial(store, ...)        the recording is no good: nothing is learned from it (``on=False``: use it again)

The label is ``{"kind": "alignment", "trial": i, "x0": m, "y0": m, "psi_deg": deg}`` in
``knowledge/labels/<session>.review.json`` (owner "review"; schema in ``learning/labels.py``):
the route's origin (the spawn) sits at (x0, y0) metres on the map and the route is turned clockwise
by psi_deg.  map = R(psi_deg) @ route_point + (x0, y0),  with +y down and headings clockwise.

Keyframes on top of that: ``"anchors": [Anchor.to_json()]`` (``localization/route_edit.py``: "I was HERE at t", map
metres), with ``"joins": [[t, t, ...]]`` / ``"splits": [t, ...]`` for the stops the player said are one object or
not. The route is solved through them (``localization/route_solve.py``); a keyframe on a stop is the player's word for
that very spot, keyframes with source "auto" are never learned from. Old labels carry ``"pins": [{"t", "what", "x",
"y"}]`` (moved stops): they are read as anchors where they still match a stop. An older app ignores the new keys.

UI rules: placing happens OUTSIDE a trial (dashboard), never in the pane, and is always optional.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from ..localization.old_labels import Pin
from ..localization.route_edit import Anchor
from ..world.map_registry import MapRegistry
from .store import KnowledgeStore

REVIEW_OWNER = "review"
log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RouteStop:
    x: float  # metres, route frame
    y: float
    what: str  # "generator" | "exit_gate" | "heal" | "hook" | "interact?" ... (player-facing kinds)
    seconds: float


@dataclass(frozen=True, slots=True)
class TrialRoute:
    session: str  # session folder name
    trial: int  # index inside the session
    map_id: str
    started_unix: float | None  # when the session was recorded (for "today 23:40" labels)
    duration_s: float
    length_m: float
    route: tuple[tuple[float, float], ...]  # metres, route frame (origin = spawn, +y down), thinned for display
    stops: tuple[RouteStop, ...]
    # (x0, y0, psi_deg) proposed by the automatic alignment and how much to trust it (0..1); None when
    # it has no opinion. The UI pre-positions the route there; the player confirms or drags.
    suggestion: tuple[float, float, float] | None = None
    suggestion_confidence: float = 0.0
    placed: tuple[float, float, float] | None = None  # the player's placement, if any
    auto_placed: bool = False  # True: learning already uses this trial through a confident automatic alignment
    scale: float = 1.0  # the size the player gave the route: map = scale * R(psi) @ route + (x0, y0)
    dpc: float | None = None  # turn rate this route is drawn with; handed back with the placement
    pins: tuple[Pin, ...] = ()  # stops the player moved one by one (map metres)
    lost_pins: int = 0  # moved stops that match no stop any more (analysed again): not used, gone with the next save
    on_map: tuple[tuple[float, float], ...] | None = None  # the solved line on the map; None = only placed as a whole
    anchors: tuple[Anchor, ...] = ()  # the player's keyframes (old pins arrive here too) - route_edit.RouteEdit
    joins: tuple[tuple[float, ...], ...] = ()  # stop times the player said are one object
    splits: tuple[float, ...] = ()  # ... and the ones they said are not
    rejected: bool = False  # the player rejected this recording: shown, never learned from (learning/rejected.py)
    guess: bool = False  # ``placed`` is the program's own guess, accepted without moving anything


def trial_routes(store: KnowledgeStore, registry: MapRegistry, *, limit: int = 20) -> list[TrialRoute]:
    """Trials whose route can be drawn on their map (the map is known and has an outline)."""
    from ..localization.layout_learning import routes_for_placement  # implemented by the localization lane

    return routes_for_placement(store, registry, limit=limit)


def place_trial(
    store: KnowledgeStore,
    session: str,
    trial: int,
    x0: float,
    y0: float,
    psi_deg: float,
    *,
    scale: float = 1.0,
    dpc: float | None = None,
    pins: Sequence[Pin] = (),
    anchors: Sequence[Anchor] = (),
    joins: Sequence[Sequence[float]] = (),
    splits: Sequence[float] = (),
    origin: str | None = None,
) -> None:
    """Record the player's placement and re-learn the map layout from all evidence. ``origin`` "proposal": they
    accepted the program's guess as it was (it then teaches like an automatic placement, not like their word)."""
    from ..localization.layout_learning import apply_placement

    apply_placement(
        store, session, trial, (float(x0), float(y0), float(psi_deg) % 360.0), scale=scale, dpc=dpc, pins=pins,
        anchors=anchors, joins=joins, splits=splits, origin=origin,
    )  # fmt: skip


def unplace_trial(store: KnowledgeStore, session: str, trial: int) -> None:
    from ..localization.layout_learning import apply_placement

    apply_placement(store, session, trial, None)


def reject_trial(store: KnowledgeStore, session: str, trial: int, on: bool = True) -> None:
    """Leave a trial out of everything that is learned, or take that back. Its map is re-learned now; the other sections
    follow in the background (``rejected.owed``). Its recording and the player's placement stay where they are."""
    from ..localization.layout_learning import relearn_map
    from . import rejected

    before = rejected.keys(store, strict=True)
    rejected.set_rejected(store, session, trial, on)
    after = rejected.keys(store, strict=True)
    map_id = next(
        (
            str(t.get("map_id") or "")
            for t in (store.evidence_doc("trial_tracks", session) or {}).get("items", [])
            if t.get("kind") == "track" and int(t.get("trial", -1)) == int(trial)
        ),
        "",
    )
    if map_id:
        try:
            # (says so in the section: the worker does not rebuild all of map_layout again, review of M19)
            relearn_map(store, map_id, rejected=(before, after))
        except Exception:  # the rejection stands; the digest rebuilds the section
            log.exception("could not re-learn %s after a rejection", map_id)
