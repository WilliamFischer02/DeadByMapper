"""Simulated trials -> the same track evidence the trial_tracks learner extracts from recordings."""

from __future__ import annotations

import numpy as np

from ..core.events import (
    GenCounterObserved,
    InteractionKind,
    InteractionObserved,
    PlayerStatusObserved,
    Tick,
    TrialCue,
    TrialCueObserved,
    UserMark,
)
from ..localization.input_trace import InputTrace
from ..localization.layout_learning import TrackInput, TrialData
from ..localization.track import find_stops, integrate, sample_trace
from .simulator import SimResult


def track_from_sim(
    res: SimResult,
    deg_per_count_believed: float,
    key: str,
    *,
    label_from_interactions: bool = True,
    placed_by_player: np.random.Generator | None = None,
    k_sigma: float = 0.03,
) -> TrackInput:
    """Route + stops of one simulated trial in its trial frame (as a learner would see it).

    Stops are labelled 'generator' / 'exit_gate' when a perceived interaction (InteractionObserved)
    started inside them - the role the vision lane's trial_timeline plays for real recordings; otherwise
    input-only. Player statuses (carried / hooked / downed) are kept like trial_tracks keeps them.
    ``placed_by_player`` (an rng) emulates the player dragging the finished route onto the map after
    the trial (an ``alignment`` label): the true start pose, sloppy by ~1 m / 2 degrees."""
    ticks = [e.ts_ns for e in res.events if isinstance(e, Tick)]
    start, end = ticks[0], ticks[-1]
    trace = InputTrace.from_events(res.events)
    samples = sample_trace(trace, start, end)
    statuses = [((e.ts_ns - start) / 1e9, e.status.value) for e in res.events if isinstance(e, PlayerStatusObserved)]
    route = integrate(samples, deg_per_count_believed, statuses=statuses)
    acts = [
        ((e.ts_ns - start) / 1e9, e.kind)
        for e in res.events
        if isinstance(e, InteractionObserved)
        and e.active
        and e.kind in (InteractionKind.GENERATOR, InteractionKind.EXIT_GATE)
    ]
    stops = []
    stop_dicts = []
    for st in find_stops(samples):
        hit = next((k for t, k in acts if st.t0_s - 1.0 <= t <= st.t1_s), None)
        if label_from_interactions and hit is not None:
            kind, conf = hit.value, 1.0
        elif st.looks_like_interaction:
            kind, conf = "interact?", 0.5
        else:
            continue
        i = st.i0
        stops.append(((float(route.x[i]), float(route.y[i])), float(route.length[i]), kind, conf))
        stop_dicts.append({"t0_s": st.t0_s, "t1_s": st.t1_s, "what": kind, "conf": conf})
    alignment = None
    if placed_by_player is not None:
        g = placed_by_player
        _t, x0, y0, cam = res.truth[0]
        alignment = (x0 + float(g.normal(0, 1.0)), y0 + float(g.normal(0, 1.0)), cam + float(g.normal(0, 2.0)))
    # exit moments (exit_tail.EXIT_TICK_KINDS) as the trial timeline / marks would give them
    cue_kind = {TrialCue.EXIT_GATES_POWERED: "gates_powered", TrialCue.EXIT_GATE_OPENED: "gate_opened"}
    cues = [((e.ts_ns - start) / 1e9, cue_kind[e.cue]) for e in res.events
            if isinstance(e, TrialCueObserved) and e.cue in cue_kind]  # fmt: skip
    cues += [((e.ts_ns - start) / 1e9, "mark_exit_gate") for e in res.events
             if isinstance(e, UserMark) and e.kind == "exit_gate"]  # fmt: skip
    counter = [((e.ts_ns - start) / 1e9, int(e.remaining)) for e in res.events if isinstance(e, GenCounterObserved)]
    data = TrialData(
        key, samples, stop_dicts, deg_per_count_believed, k_sigma, statuses, cues=sorted(cues), counter=counter
    )
    return TrackInput(key, np.stack([route.x, route.y], axis=1), route.length, stops, alignment, data)
