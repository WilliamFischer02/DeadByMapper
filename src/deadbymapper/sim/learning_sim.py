"""Simulated trials -> the same track evidence the trial_tracks learner extracts from recordings."""

from __future__ import annotations

import numpy as np

from ..core.events import InteractionKind, InteractionObserved, Tick
from ..localization.input_trace import InputTrace
from ..localization.layout_learning import TrackInput
from ..localization.track import find_stops, integrate, sample_trace
from .simulator import SimResult


def track_from_sim(
    res: SimResult,
    deg_per_count_believed: float,
    key: str,
    *,
    label_from_interactions: bool = True,
    placed_by_player: np.random.Generator | None = None,
) -> TrackInput:
    """Route + stops of one simulated trial in its trial frame (as a learner would see it).

    Stops are labelled 'generator' when a perceived repair (InteractionObserved) started inside them -
    the role the vision lane's trial_timeline plays for real recordings; otherwise input-only.
    ``placed_by_player`` (an rng) emulates the player dragging the finished route onto the map after
    the trial (an ``alignment`` label): the true start pose, sloppy by ~1 m / 2 degrees."""
    ticks = [e.ts_ns for e in res.events if isinstance(e, Tick)]
    start, end = ticks[0], ticks[-1]
    trace = InputTrace.from_events(res.events)
    samples = sample_trace(trace, start, end)
    route = integrate(samples, deg_per_count_believed)
    repairs = [
        (e.ts_ns - start) / 1e9
        for e in res.events
        if isinstance(e, InteractionObserved) and e.active and e.kind == InteractionKind.GENERATOR
    ]
    stops = []
    for st in find_stops(samples):
        hit = any(st.t0_s - 1.0 <= t <= st.t1_s for t in repairs)
        if label_from_interactions and hit:
            kind, conf = "generator", 1.0
        elif st.looks_like_interaction:
            kind, conf = "generator", 0.5
        else:
            continue
        i = st.i0
        stops.append(((float(route.x[i]), float(route.y[i])), float(route.length[i]), kind, conf))
    alignment = None
    if placed_by_player is not None:
        g = placed_by_player
        _t, x0, y0, cam = res.truth[0]
        alignment = (x0 + float(g.normal(0, 1.0)), y0 + float(g.normal(0, 1.0)), cam + float(g.normal(0, 2.0)))
    return TrackInput(key, np.stack([route.x, route.y], axis=1), route.length, stops, alignment)
