"""The learned mouse turn rate (round m9, 2026-11-11): own camera only, auditable closures, starved
recordings out, and an aggregate that one measurement cannot flip.

On 2026-11-11 one Treatment Theatre closure (0.1161 deg/count, "sigma 0.6 %") and a route fit from a
starved recording moved the live turn rate by +8.6 % through a weighted median that flips between two
modes; three closures each claiming < 1 % disagreed by 11 %. Synthetic data only (drawn views)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from deadbymapper.core.events import ServiceHealth
from deadbymapper.learning.learners import mouse_yaw as my
from deadbymapper.localization import yaw_calibration as yc
from deadbymapper.sim.camera_views import CylinderScene

S = 1_000_000_000
KEY = "SurvivorMouseSensitivity=50|FieldOfView=95"


# --------------------------------------------------------------------------- whose camera is it
def _own(ts_s: float, iv: list[tuple[int, int]]) -> bool:
    return not bool(my.inside_any(np.array([int(ts_s * S)]), iv)[0])


def test_carry_hook_and_their_transitions_are_not_the_players_camera():
    # the Treatment Theatre sequence of 2026-11-11 (seconds since the trial start)
    st = [(0, "healthy"), (574, "injured"), (614, "downed"), (620, "carried"), (627, "hooked"), (645, "injured")]
    iv = my.foreign_camera_intervals([(t * S, s) for t, s in st], 0, 800 * S)
    assert not _own(3.0, iv)  # intro fly-by: the game's camera
    assert _own(12.0, iv) and _own(574.0, iv)  # healthy -> injured moves nothing
    assert _own(608.0, iv) and not _own(609.5, iv)  # STATUS_MARGIN_S before the fall
    for t in (614, 617, 620, 623, 627, 640, 645, 649.5):
        assert not _own(t, iv), t  # downed, pickup, carried, hooked, unhook
    assert _own(650.5, iv)
    # a trial that ENDS carried / hooked stays foreign to its end
    iv2 = my.foreign_camera_intervals([(0, "healthy"), (100 * S, "carried")], 0, 200 * S)
    assert not _own(199.0, iv2) and _own(94.0, iv2)


def test_a_false_status_flicker_costs_a_few_seconds_and_unknown_keeps_the_last_status():
    iv = my.foreign_camera_intervals([(0, "healthy"), (300 * S, "carried"), (int(300.2 * S), "healthy")], 0, 900 * S)
    lost = sum(b - a for a, b in iv if a > 20 * S) / S
    assert 10.0 <= lost <= 11.0  # 2 x STATUS_MARGIN_S + the flicker: the safe side, not more
    # the HUD unreadable in the middle of a carry: still the killer's camera
    iv = my.foreign_camera_intervals([(0, "healthy"), (100 * S, "carried"), (110 * S, "unknown")], 0, 200 * S)
    assert not _own(150.0, iv)
    iv = my.foreign_camera_intervals(
        [(0, "healthy"), (100 * S, "carried"), (110 * S, "unknown"), (130 * S, "healthy")], 0, 200 * S
    )
    assert not _own(120.0, iv) and _own(136.0, iv)
    # in a locker the camera turns to face out
    iv = my.foreign_camera_intervals([(0, "healthy"), (50 * S, "in_locker"), (60 * S, "healthy")], 0, 99 * S)
    assert not _own(55.0, iv) and not _own(64.0, iv) and _own(66.0, iv)


class _FakeSession:
    def __init__(self, events):
        self._events = events

    def events_of(self, kind, start_ns=None, end_ns=None):
        return [e for e in self._events if isinstance(e, kind)]


def test_starved_stretches_come_from_the_sessions_own_capture_reports():
    def rep(t: float, fps: float) -> ServiceHealth:
        return ServiceHealth(
            ts_ns=int(t * S), service="capture.wgc", status="ok", detail=f"WGC 1920x1080 -> 1280x720, {fps} fps"
        )

    evs = [rep(0, 29.8), rep(2, 29.7), rep(4, 4.1), rep(6, 6.0), rep(8, 29.9), rep(10, 30.0)]
    evs.append(ServiceHealth(ts_ns=int(1 * S), service="capture.wgc", status="ok", detail="WGC attached"))
    iv, frac = my.starved_intervals(_FakeSession(evs), 0, 10 * S)  # type: ignore[arg-type]
    assert iv == [(4 * S, 8 * S)] and frac == pytest.approx(0.4)
    assert my.starved_intervals(_FakeSession([]), 0, 10 * S) == ([], 0.0)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- closures on drawn views
DPC = 0.1
F_HFOV = 95.0


def _closure_inputs(yaw_deg: np.ndarray, counts: np.ndarray, own: np.ndarray):
    scene = CylinderScene(seed=5, pano_w=2048, pano_h=512)
    f = yc.focal_from_hfov(F_HFOV, yc.WORK_WIDTH)
    maps = None
    thumbs: list[np.ndarray | None] = []
    bands: dict[int, np.ndarray] = {}
    for i, y in enumerate(yaw_deg):
        g = yc.prepare_gray(scene.render(float(y), hfov_deg=F_HFOV, width=640, height=360))
        if maps is None:
            maps = yc.cylindrical_maps(float(f), g.shape[1], g.shape[0])
        c = yc.to_cylinder(g, maps)
        thumbs.append(yc.closure_descriptor(c) if own[i] else None)
        if own[i]:
            bands[i] = c.astype(np.float16)
    fts = (np.arange(len(yaw_deg)) * (S // 15)).astype(np.int64)
    return my.true_runs(own), thumbs, bands, counts.astype(float), fts, f, maps.phi


def _turn_with_carry(carry_deg: float):
    """Standing still and turning right 2 deg / frame for 400 deg; in the middle the killer turns the
    camera by ``carry_deg`` over 45 frames while the counts stand still."""
    steps = [2.0] * 90 + [carry_deg / 45.0] * 45 + [2.0] * 110
    cnt_steps = [2.0 / DPC] * 90 + [0.0] * 45 + [2.0 / DPC] * 110
    yaw = np.concatenate([[0.0], np.cumsum(steps)])
    counts = np.concatenate([[0.0], np.cumsum(cnt_steps)])
    carried = np.zeros(len(yaw), bool)
    carried[91:136] = True
    return yaw, counts, carried


def test_a_clean_full_turn_gives_the_turn_rate_without_any_flow_gain():
    yaw = np.concatenate([[0.0], np.cumsum([2.0] * 199)])  # 398 deg in 200 frames
    counts = yaw / DPC
    own = np.ones(len(yaw), bool)
    runs, thumbs, bands, cnt, fts, f, phi = _closure_inputs(yaw, counts, own)
    # c360_guess deliberately 30 % off (a flow gain of 0.73): the result must not depend on it
    found = my.find_closures(runs, thumbs, bands, cnt, fts, 360.0 / (0.73 * DPC), f, phi)
    assert found and found[0]["accepted"]
    assert found[0]["dpc"] == pytest.approx(DPC, rel=0.01)
    assert found[0]["p_ns"] < found[0]["q_ns"] and found[0]["pairs"] >= 5


def test_a_closure_across_a_carry_is_biased_and_excluding_the_carry_rejects_it():
    yaw, counts, carried = _turn_with_carry(40.0)
    own_all = np.ones(len(yaw), bool)
    runs, thumbs, bands, cnt, fts, f, phi = _closure_inputs(yaw, counts, own_all)
    naive = [c for c in my.find_closures(runs, thumbs, bands, cnt, fts, 360.0 / DPC, f, phi) if c["accepted"]]
    # what v3 did: the killer's 40 deg read as the player's -> deg/count 360/320 = 12.5 % too high
    assert naive and naive[0]["dpc"] == pytest.approx(DPC * 360 / 320, rel=0.015)
    # v4: the carry (and its margin, here 0) splits the window; no half can close a full turn
    iv = [(int(fts[91]), int(fts[135]))]
    own = ~my.inside_any(fts, iv)
    runs, thumbs, bands, cnt, fts, f, phi = _closure_inputs(yaw, counts, own)
    found = my.find_closures(runs, thumbs, bands, cnt, fts, 360.0 / DPC, f, phi)
    assert not [c for c in found if c["accepted"]]


# --------------------------------------------------------------------------- combining trials
def _closure(v: float, sigma: float, session: str, **kw) -> dict:
    return {
        "kind": "yaw_estimate",
        "settings": KEY,
        "deg_per_count": v,
        "closure_deg_per_count": v,
        "closure_sigma": sigma,
        "flow_deg_per_count": 0.75 * v,
        "flow_sigma": 0.1 * v,
        "_session": session,
        "trial": 0,
        **kw,
    }


REAL = [  # the owner's three closures of 2026-11-09..11 as they were stored (v3)
    _closure(0.10172, 0.007983, "2026-11-09_225642"),
    _closure(0.104335, 0.000603, "2026-11-10_165507"),
    _closure(0.116116, 0.000671, "2026-11-11_174648"),
]
TOBA_ROUTE = {"settings": KEY, "dpc": 0.1132964, "sigma": 0.031 * 0.1132964, "session": "toba", "trial": 0}


def _agg(ev, routes=None) -> dict:
    return my.aggregate_yaw(ev, routes)["by_settings"][KEY]


def test_two_tight_trials_eleven_percent_apart_cannot_claim_three_percent():
    got = my.combine_trials([0.104335, 0.116116], [0.000603, 0.000671])
    assert got is not None and got["rel_sigma"] >= 0.045
    assert 0.104335 < got["value"] < 0.116116
    one = my.combine_trials([0.104335], [0.000603])
    assert one is not None and one["rel_sigma"] >= 0.05  # one trial says nothing about between-trial scatter


def test_one_closure_is_usable_but_never_settled():
    one = _agg(REAL[1:2])
    assert one["usable"] and not one["settled"] and one["basis"] == "absolute"
    two = _agg(REAL[:2])
    assert two["settled"] and two["closure_trials"] == 2


def test_no_single_measurement_flips_the_learned_rate():
    base = _agg(REAL)["deg_per_count"]
    for i in range(len(REAL)):
        loo = _agg([e for j, e in enumerate(REAL) if j != i])["deg_per_count"]
        assert abs(loo / base - 1) <= 0.05, i
    # adding one closure ANYWHERE (claimed 0.5 %) moves the value by at most ~1 posterior sigma
    rel = _agg(REAL)["rel_sigma"]
    worst = 0.0
    for v in np.geomspace(0.05, 0.2, 61):
        got = _agg([*REAL, _closure(float(v), 0.005 * float(v), "x")])["deg_per_count"]
        worst = max(worst, abs(got / base - 1))
    assert worst <= max(0.05, 1.1 * rel)


def test_the_learned_rate_is_continuous_in_every_input():
    vals = []
    for v in np.linspace(0.100, 0.120, 81):
        ev = [*REAL[:2], _closure(float(v), 0.00067, "c")]
        vals.append(_agg(ev)["deg_per_count"])
    steps = np.abs(np.diff(vals))
    assert steps.max() <= 0.0008  # input step 0.00025: no jump (the weighted median jumped 0.0118 here)


def test_starved_recordings_give_no_route_turn_scale():
    ev = [*REAL, {"kind": "yaw_estimate", "settings": KEY, "trial": 0, "_session": "toba", "starved_frac": 0.8}]
    starved = _agg(ev, [TOBA_ROUTE])
    assert starved["route_trials"] == 0
    clean = _agg([*REAL, {**ev[-1], "starved_frac": 0.0}], [TOBA_ROUTE])
    assert clean["route_trials"] == 1
    assert starved["deg_per_count"] == pytest.approx(_agg(REAL)["deg_per_count"], rel=1e-9)


def test_flow_is_relative_and_does_not_count_the_closures_again():
    flow_only = {
        "kind": "yaw_estimate",
        "settings": KEY,
        "deg_per_count": 0.06,
        "flow_deg_per_count": 0.06,
        "flow_sigma": 0.001,
        "_session": "f",
        "trial": 0,
    }
    with_flow = _agg([*REAL, *[{**flow_only, "_session": f"f{i}"} for i in range(8)]])
    assert with_flow["deg_per_count"] == pytest.approx(_agg(REAL)["deg_per_count"], rel=1e-9)
    assert with_flow["basis"] == "absolute" and with_flow["flow_only_trials"] == 8
    alone = _agg([flow_only])
    assert alone["basis"] == "flow" and not alone["settled"]


def test_closure_records_carry_session_clock_times_and_status_context():
    t0 = 1000 * S
    c = {"a_ns": t0 + 100 * S, "b_ns": t0 + 130 * S, "p_ns": t0 + 101 * S, "q_ns": t0 + 120 * S, "accepted": True}
    st = [(t0 + 50 * S, "healthy"), (t0 + 90 * S, "injured"), (t0 + 155 * S, "downed"), (t0 + 400 * S, "carried")]
    out = my._closure_context(c, st, t0)
    assert out["a_s"] == 100.0 and out["q_s"] == 120.0
    assert out["status"] == "injured"
    assert out["status_reads"] == [[90.0, "injured"], [155.0, "downed"]]
    assert math.isfinite(out["p_s"])
