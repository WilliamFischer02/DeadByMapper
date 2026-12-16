"""Stretches between two moved generators: what the counted path got wrong, and why (localization/leg_review.py)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from deadbymapper.learning.learners import mouse_yaw
from deadbymapper.localization import leg_review as lr
from deadbymapper.localization.route_bend import Pin
from deadbymapper.localization.track import K_CONTROL, K_FWD, K_M1, K_SPRINT, TrackSamples, integrate

DPC = 0.1
HZ = 20


def build(plan: list[tuple[str, float, float]]) -> tuple[TrackSamples, list[tuple[float, str]]]:
    """``plan``: ("walk", seconds, turn deg at its start) / ("stop", seconds, 0) - a stop is a generator repair.
    Returns the samples and the generator stops (start times)."""
    keys, yaw, stops = [], [], []
    cur = 0
    t = 0.0
    for kind, secs, turn in plan:
        n = int(round(secs * HZ))
        if kind == "walk":
            cur += int(round(turn / DPC))
            keys += [K_FWD | K_SPRINT | K_CONTROL] * n
        else:
            stops.append((round(t, 2), "generator"))
            keys += [K_M1 | K_CONTROL] * n
        yaw += [cur] * n
        t += n / HZ
    tm = (np.arange(len(keys)) * 1000 // HZ).astype(np.int64)
    return TrackSamples(tm, np.array(yaw, dtype=np.int64), np.array(keys, dtype=np.int64)), stops


ZIGZAG = [
    ("walk", 3, 0), ("stop", 4, 0), ("walk", 9, 100), ("stop", 4, 0), ("walk", 9, 120), ("stop", 4, 0),
    ("walk", 9, 110), ("stop", 4, 0), ("walk", 9, 130), ("stop", 4, 0), ("walk", 9, -90), ("stop", 4, 0),
]  # fmt: skip


def truth_pins(samples, stops, *, dpc_true=DPC, speed=1.0, rotate_after=None, shift_after=None, noise=0.0, seed=1):
    """Where the stops really were: the same keys integrated at the TRUE turn rate / speed; ``rotate_after``
    (t, deg): the camera turned by deg at t without counts (a carry); ``shift_after`` (t, dx, dy): moved."""
    yaw = samples.yaw.astype(np.float64).copy()
    if rotate_after is not None:
        t_s = samples.t_ms / 1000.0
        yaw[t_s >= rotate_after[0]] += rotate_after[1] / dpc_true
    tr = integrate(TrackSamples(samples.t_ms, yaw.round().astype(np.int64), samples.keys), dpc_true, speed_scale=speed)
    g = np.random.default_rng(seed)
    out = []
    for t0, what in stops:
        i = int(np.searchsorted(tr.t_s, t0))
        x, y = float(tr.x[i]), float(tr.y[i])
        if shift_after is not None and t0 >= shift_after[0]:
            x, y = x + shift_after[1], y + shift_after[2]
        out.append(Pin(t0, what, x + float(g.normal(0, noise)), y + float(g.normal(0, noise))))
    return out


def review(samples, stops, pins, ctx=None, placement=(0.0, 0.0, 0.0, 1.0)):
    route = integrate(samples, DPC, statuses=list(ctx.statuses) if ctx else None)
    return lr.review_trial(route, samples, DPC, stops, pins, placement, ctx)


def test_constants_match_the_learner_they_mirror():
    assert lr.STATUS_MARGIN_S == mouse_yaw.STATUS_MARGIN_S
    assert lr.OWN_STATUSES == mouse_yaw.CAMERA_OWN_STATUSES


def test_a_clean_route_with_honest_pins_is_ok_everywhere():
    s, stops = build(ZIGZAG)
    rv = review(s, stops, truth_pins(s, stops, noise=1.0))
    assert len(rv.legs) == len(stops) - 1
    assert [lg.cause for lg in rv.legs] == ["ok"] * len(rv.legs)
    assert all(lg.sure for lg in rv.legs)
    assert rv.legs[0].from_label == "generator 1" and rv.legs[-1].to_label == f"generator {len(stops)}"
    assert "right" in rv.legs[0].text
    assert rv.speed_scale is not None and rv.speed_scale[0] == pytest.approx(1.0, abs=0.08)


LONG = [("walk", 3, 0), ("stop", 4, 0)] + [x for _ in range(11) for x in (("walk", 9, 130), ("stop", 4, 0))]


def test_a_wrong_turn_rate_is_found_and_measured():
    s, stops = build(LONG)
    rv = review(s, stops, truth_pins(s, stops, dpc_true=DPC * 1.10))
    assert rv.turn_rate is not None and rv.turn_rate.significant
    assert rv.turn_rate.eps == pytest.approx(0.10, abs=0.01)
    # a wrong turn rate is not found where there is none
    clean = review(s, stops, truth_pins(s, stops, noise=lr.PIN_SIGMA_M))
    assert clean.turn_rate is not None and not clean.turn_rate.significant
    causes = [lg.cause for lg in rv.legs]
    assert "turn_rate" in causes and "carried" not in causes
    assert "turn rate" in next(lg.text for lg in rv.legs if lg.cause == "turn_rate")


def test_a_carry_that_turned_the_camera_is_named_and_later_stretches_inherit_it():
    s, stops = build([*ZIGZAG, ("walk", 9, 100), ("stop", 4, 0), ("walk", 9, -120), ("stop", 4, 0)])
    t_carry = (stops[2][0] + stops[3][0]) / 2  # in the walk between generator 3 and 4
    statuses = [(t_carry - 1.0, "downed"), (t_carry, "carried"), (t_carry + 1.5, "injured")]
    pins = truth_pins(s, stops, rotate_after=(t_carry, 60.0), shift_after=(t_carry, 4.0, -3.0))
    rv = review(s, stops, pins, lr.LegContext(statuses=statuses))
    by = {lg.to_label: lg for lg in rv.legs}
    leg = by["generator 4"]
    assert leg.cause == "carried" and leg.turn_cause == "carried"
    assert "carried" in leg.text and "degrees" in leg.text
    assert by["generator 5"].cause in ("inherited", "carried")  # its window still reaches back to the carry
    assert by["generator 6"].cause == "inherited"
    assert by["generator 2"].cause == "ok" and by["generator 3"].cause == "ok"
    # the carry starts a new counted frame: its size is measured between the stretches around it
    assert rv.gap_turns and rv.gap_turns[0]["kinds"] == ["carried", "downed"]
    assert rv.gap_turns[0]["turn_deg"] == pytest.approx(60.0, abs=3.0)  # the carry's turn, measured


def test_an_unexplained_error_says_unknown():
    s, stops = build(ZIGZAG)
    t_jump = (stops[3][0] + stops[4][0]) / 2
    rv = review(s, stops, truth_pins(s, stops, rotate_after=(t_jump, 35.0)))
    leg = next(lg for lg in rv.legs if lg.to_label == "generator 5")
    assert leg.cause == "unknown" and "nothing in the recording explains it" in leg.text


def test_a_starved_recording_is_named():
    s, stops = build(ZIGZAG)
    t_jump = (stops[3][0] + stops[4][0]) / 2
    ctx = lr.LegContext(starved=[(stops[3][0], stops[4][0])])
    rv = review(s, stops, truth_pins(s, stops, rotate_after=(t_jump, 35.0)), ctx)
    leg = next(lg for lg in rv.legs if lg.to_label == "generator 5")
    assert leg.cause == "starved" and leg.evidence["starved_frac"] > 0.5


def test_speed_error_shows_as_stretch_and_floor_marks_explain_a_short_one():
    s, stops = build(ZIGZAG)
    rv = review(s, stops, truth_pins(s, stops, speed=1.35))
    assert all(lg.stretch_cause == "unknown" and lg.stretch == pytest.approx(1.35, abs=0.12) for lg in rv.legs[1:])
    assert "longer than counted" in rv.legs[1].text
    rv2 = review(s, stops, truth_pins(s, stops, speed=0.55), lr.LegContext(floor_marks=[stops[2][0] + 3.0]))
    assert next(lg for lg in rv2.legs if lg.to_label == "generator 4").cause == "floor"


def test_a_short_stretch_says_nothing_and_unmoved_stops_are_skipped():
    s, stops = build([("walk", 3, 0), ("stop", 4, 0), ("walk", 1, 90), ("stop", 4, 0), ("walk", 9, 90), ("stop", 4, 0)])
    pins = truth_pins(s, stops)
    rv = review(s, stops, pins)
    assert rv.legs[0].cause == "too_short" and not rv.legs[0].sure and rv.legs[0].turn_deg is None
    assert "too short" in rv.legs[0].text
    # only generators 1 and 3 moved: ONE stretch, from 1 to 3 (both ends are the player's word)
    rv = review(s, stops, [pins[0], pins[2]])
    assert len(rv.legs) == 1 and (rv.legs[0].from_label, rv.legs[0].to_label) == ("generator 1", "generator 3")
    assert review(s, stops, [pins[1]]).legs == []


def test_pin_noise_gives_honest_sigmas():
    """Over many noisy pin sets the turn error stays within 2.5 sigma >= 95 % of the time."""
    s, stops = build(ZIGZAG)
    inside, total = 0, 0
    for seed in range(40):
        rv = review(s, stops, truth_pins(s, stops, noise=lr.PIN_SIGMA_M, seed=seed))
        for lg in rv.legs:
            if lg.turn_deg is not None:
                total += 1
                inside += abs(lg.turn_deg) <= 2.5 * lg.sigma_turn_deg
    assert inside / total >= 0.95


def test_placement_rotation_is_the_reference_for_turn():
    s, stops = build(ZIGZAG)
    pins = truth_pins(s, stops)
    r = math.radians(30.0)
    turned = [
        Pin(p.t, p.what, math.cos(r) * p.x - math.sin(r) * p.y, math.sin(r) * p.x + math.cos(r) * p.y) for p in pins
    ]
    rv = review(s, stops, turned, placement=(0.0, 0.0, 30.0, 1.0))
    assert all(lg.cause == "ok" and abs(lg.turn_deg or 0.0) < 1.0 for lg in rv.legs)
    rv = review(s, stops, turned)  # placed unturned: every stretch is 30 deg off - the first says so, the rest inherit
    assert rv.legs[0].turn_deg == pytest.approx(30.0, abs=1.0) and rv.legs[0].cause == "unknown"
    assert all(lg.cause == "inherited" for lg in rv.legs[1:])
    js = rv.legs[0].to_json()
    assert {"t0", "t1", "cause", "text", "turn_deg", "stretch", "sure"} <= set(js)


def test_generators_are_numbered_like_the_routes_page_when_two_stops_share_one_knot():
    # two repairs with no walk between them are ONE knot (route_bend.SAME_STOP_M) but two generator stops on the
    # page (ui.playback.load_playback counts every generator stop): the stop after them is generator 4, not 3
    plan = [("walk", 3, 0), ("stop", 4, 0), ("walk", 9, 100), ("stop", 4, 0), ("stop", 4, 0), ("walk", 9, 120),
            ("stop", 4, 0), ("walk", 9, -60), ("stop", 4, 0)]  # fmt: skip
    s, stops = build(plan)
    assert len(stops) == 5
    pins = truth_pins(s, stops)
    pins = [p for k, p in enumerate(pins) if k != 2]  # the second stop of the shared knot is not moved
    rv = review(s, stops, pins)
    assert [(lg.from_label, lg.to_label) for lg in rv.legs] == [
        ("generator 1", "generator 2"),
        ("generator 2", "generator 4"),
        ("generator 4", "generator 5"),
    ]
    assert "generator 4" in rv.legs[1].text
