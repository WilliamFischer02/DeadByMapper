"""Round 7 (lane m12/motion): whose camera is it - counts made while hooked are no heading (live and offline,
one rule), the carry radius without the lift and the hook animation, the disturbance hook, the heading lost at
a carry's end in its measured form (keep 0). docs/research/2026-12-15/1_camera_and_falls.md A1-A3."""

from __future__ import annotations

import numpy as np
import pytest

from deadbymapper.core.events import PlayerStatus, PlayerStatusObserved
from deadbymapper.localization import camera_owner, global_match, grid_feed
from deadbymapper.localization.camera_owner import CameraCounts, camera_counts, carry_radius, is_clamped
from deadbymapper.localization.track import Carry, TrackSamples, integrate
from deadbymapper.sim.maps import azarov_like, strip_landmarks

DPC = 0.05


def test_only_the_hooked_camera_is_clamped():
    assert is_clamped(PlayerStatus.HOOKED) and is_clamped("hooked")
    for s in (PlayerStatus.DOWNED, PlayerStatus.CARRIED, PlayerStatus.INJURED, PlayerStatus.HEALTHY, None, "x"):
        assert not is_clamped(s)


def test_live_and_offline_drop_the_same_counts():
    rng = np.random.default_rng(3)
    raw = np.cumsum(rng.integers(-40, 40, 400))
    clamped = np.zeros(400, dtype=bool)
    clamped[100:180] = True
    clamped[300:310] = True
    off = camera_counts(raw, clamped)
    cc = CameraCounts()
    cc.reset(int(raw[0]))
    live = [int(raw[0])]
    for i in range(1, 400):
        live.append(cc.update(int(raw[i]), bool(clamped[i])))  # the status when the counts are read
    assert np.array_equal(off, np.array(live, dtype=np.float64))
    assert off[99] == raw[99] and off[179] == off[99]  # nothing moved while hooked
    assert off[250] - off[200] == raw[250] - raw[200]  # afterwards counts add again


def test_hooked_count_switches_are_off_live_and_offline():
    assert camera_owner.DROP_CLAMPED_LIVE is False  # bench: docs/LOCALIZATION.md "Round 7"
    assert camera_owner.DROP_CLAMPED_OFFLINE is False  # real-trial check: same section


def test_integrate_ignores_the_counts_of_a_hook(monkeypatch):
    monkeypatch.setattr(camera_owner, "DROP_CLAMPED_OFFLINE", True)
    n = 300
    t_ms = np.arange(n) * 100
    yaw = np.zeros(n, dtype=np.int64)
    yaw[100:200] = np.linspace(0, 1800, 100).astype(np.int64)  # 90 deg of counts while hooked
    yaw[200:] = 1800
    keys = np.zeros(n, dtype=np.int64)
    from deadbymapper.localization.track import K_CONTROL, K_FWD

    keys[:] = K_CONTROL | K_FWD
    tr = TrackSamples(t_ms, yaw, keys)
    hooked = [(9.95, "hooked"), (20.05, "healthy")]
    r = integrate(tr, DPC, statuses=hooked)
    # before and after the hook the route runs straight up (heading 0): the hook's counts were dropped
    dx = r.x[-1] - r.x[205]
    dy = r.y[-1] - r.y[205]
    assert abs(dx) < 1e-6 and dy < 0
    r_old = integrate(tr, DPC, statuses=[(9.95, "carried"), (20.05, "healthy")])  # carried: counts kept
    assert abs(r_old.x[-1] - r_old.x[205]) > 1.0
    monkeypatch.setattr(camera_owner, "DROP_CLAMPED_OFFLINE", False)
    r_off = integrate(tr, DPC, statuses=hooked)  # the switch off: the hook's counts turn the route
    assert abs(r_off.x[-1] - r_off.x[205]) > 1.0


def test_carry_radius_leaves_out_the_lift_and_the_hook_animation(monkeypatch):
    assert camera_owner.MEASURED_CARRY_RADIUS is False  # built, OFF with the hooked counts (Round 7)
    assert carry_radius(3.68, 9.1, ended_on_hook=True) == pytest.approx(3.68 * 9.1)
    monkeypatch.setattr(camera_owner, "MEASURED_CARRY_RADIUS", True)
    assert camera_owner.CARRY_LIFT_S == 2.0 and camera_owner.HOOK_CUT_S == 1.34
    assert carry_radius(3.68, 9.1, ended_on_hook=True) == pytest.approx(3.68 * (9.1 - 3.34))
    assert carry_radius(3.68, 9.1, ended_on_hook=False) == pytest.approx(3.68 * 7.1)
    assert carry_radius(3.68, 1.5, ended_on_hook=True) == 0.0
    assert Carry(0, 10, 9.1, on_hook=True).radius_m() == pytest.approx(carry_radius(3.68, 9.1, ended_on_hook=True))


def test_carry_heading_loss_in_its_measured_form_and_still_off():
    assert grid_feed.CARRY_LOSES_HEADING is False  # bench rows in docs/LOCALIZATION.md "Round 7"
    assert global_match.CARRY_PSI_KEEP == 0.0  # measured: unknown -> uniform


def _localizer(m, *, n: int = 1500, seed: int = 0):
    from deadbymapper.core.bus import EventBus
    from deadbymapper.core.clock import ManualClock
    from deadbymapper.localization.localizer import Localizer
    from deadbymapper.world.map_registry import MapRegistry

    clock = ManualClock()
    bus = EventBus(synchronous=True)
    loc = Localizer(clock, MapRegistry({m.id: m}), deg_per_count=DPC, n_particles=n, seed=seed)
    loc.attach(bus)
    return clock, bus, loc


def test_live_heading_counts_stand_still_while_hooked(monkeypatch):
    from deadbymapper.core.events import MouseDelta

    monkeypatch.setattr(camera_owner, "DROP_CLAMPED_LIVE", True)

    m = strip_landmarks(azarov_like())
    clock, bus, loc = _localizer(m)
    bus.publish(MouseDelta(ts_ns=1, dx=200, dy=0))
    assert loc._snap().yaw_counts == 200
    bus.publish(PlayerStatusObserved(ts_ns=2, status=PlayerStatus.HOOKED))
    loc._snap()
    bus.publish(MouseDelta(ts_ns=3, dx=3000, dy=0))
    assert loc._snap().yaw_counts == 200  # the hooked camera is clamped
    bus.publish(PlayerStatusObserved(ts_ns=4, status=PlayerStatus.INJURED))
    loc._snap()
    bus.publish(MouseDelta(ts_ns=5, dx=50, dy=0))
    assert loc._snap().yaw_counts == 250
    assert bus.error_count == 0


def test_disturb_hook_breaks_the_frame_and_can_lose_the_heading():

    from deadbymapper.core.events import MapIdentified, MapSource, MatchState, MatchStateChanged, Tick

    m = strip_landmarks(azarov_like())
    clock, bus, loc = _localizer(m)
    bus.publish(MapIdentified(ts_ns=0, map_id=m.id, source=MapSource.MANUAL, confidence=1.0))
    bus.publish(MatchStateChanged(ts_ns=1, state=MatchState.IN_MATCH))
    for i in range(1, 20):
        clock.set_ns(i * 50_000_000)
        bus.publish(Tick(ts_ns=clock.now_ns()))
    assert loc.feed is not None
    n_before = len(loc._carries)
    loc.disturb(radius_m=0.0)  # keep everything: only the frame break is recorded
    assert len(loc._carries) == n_before + 1
    g = loc.feed.best.grid
    g.logp[:] = -40.0
    g.logp[100, 0] = 0.0
    loc.disturb(psi_keep=0.0, radius_m=0.0)
    loc.feed.flush_all()
    p = loc.feed.best.grid.posterior()
    assert p[100].max() == pytest.approx(p[100].min(), rel=1e-3)  # every heading equally likely
    assert bus.error_count == 0


def test_sim_measured_camera_is_opt_in_and_clamps_the_hooked_camera():
    from deadbymapper.core.events import MouseDelta
    from deadbymapper.sim.simulator import Realism, TrialPlan, run_trial_scenario

    assert not Realism.from_names([]).measured_camera  # "all switches" stays what it was
    rz = Realism.from_names(["measured-camera"])
    assert rz.measured_camera and rz.carry_turn
    truth = azarov_like(with_objects=True)
    plan = TrialPlan(duration_s=120, carry_at_s=30.0)
    res = run_trial_scenario(truth, seed=11, plan=plan, deg_per_count_true=DPC, realism=rz)
    t_hook = next(
        e.ts_ns for e in res.events if isinstance(e, PlayerStatusObserved) and e.status == PlayerStatus.HOOKED
    )
    t_off = next(
        e.ts_ns
        for e in res.events
        if isinstance(e, PlayerStatusObserved) and e.status == PlayerStatus.INJURED and e.ts_ns > t_hook
    )
    counts = sum(abs(e.dx) for e in res.events if isinstance(e, MouseDelta) and t_hook < e.ts_ns < t_off)
    assert counts * DPC > 30.0  # the player looks around on the hook ...
    cams = [h for t, _x, _y, h in res.truth if t_hook / 1e9 + 0.1 < t < t_off / 1e9 - 0.1]
    assert max(cams) - min(cams) < 1e-6  # ... the camera does not follow
    assert any(k[0] == "unhook_heading" for k in res.realism_log)
