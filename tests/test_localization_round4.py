"""Round 4 (lane m10/display-governor): simulator realism switches, the display governor, the
k-consistent route read-out, heading loss across carries (docs/LOCALIZATION.md "Round 4")."""

from __future__ import annotations

import itertools
import math

import pytest

from deadbymapper.core.events import MouseDelta, PlayerStatus, PlayerStatusObserved, Tick
from deadbymapper.sim.simulator import (
    REALISM_SWITCHES,
    Realism,
    TrialPlan,
    run_gen_scenario,
    run_trial_scenario,
)
from deadbymapper.world.map_registry import MapRegistry

ARENA = "test_realm.test_arena"


@pytest.fixture(scope="module")
def arena():
    return MapRegistry.load().get(ARENA)


def _trial(arena, realism: Realism | None, *, seed: int = 11, duration: float = 60.0, carry_at: float | None = None):
    plan = TrialPlan(duration_s=duration, carry_at_s=carry_at, carry_s=(6.0, 8.0), hooked_s=3.0)
    return run_trial_scenario(arena, seed=seed, plan=plan, realism=realism)


def _counted_vs_truth(res, dpc: float) -> list[tuple[float, float]]:
    """Per tick: (t, truth heading - heading integrated from the mouse counts), unwrapped."""
    counts = 0
    at_tick = []
    for e in res.events:
        if isinstance(e, MouseDelta):
            counts += e.dx
        elif isinstance(e, Tick) and e.ts_ns > 0:  # (the preamble's Tick at 0 has no truth row)
            at_tick.append(counts)
    out = []
    d0 = None
    for (t, _x, _y, h), c in zip(res.truth, at_tick, strict=False):
        d = h - c * dpc
        d0 = d if d0 is None else d0
        out.append((t, (d - d0 + 180.0) % 360.0 - 180.0))
    return out


# ---------------------------------------------------------------- realism: off by default, each switch
def test_realism_is_off_by_default_and_changes_nothing(arena):
    assert not Realism().any
    a = _trial(arena, None, duration=40.0)
    b = _trial(arena, Realism(), duration=40.0)
    assert a.events == b.events
    assert a.truth == b.truth
    assert a.realism_log == [] and a.dpc_true == pytest.approx(0.05)


def test_realism_names_bundle_all_switches():
    every = Realism.from_names([])
    assert every.heading_jump_every_s > 0 and every.carry_turn and every.turn_offset_sigma > 0
    assert every.burst_frac > 0 and every.obstacle_every_s > 0 and every.speed_burst_every_s > 0
    for name in REALISM_SWITCHES:
        one = Realism.from_names([name])
        assert one.any and one != every
    with pytest.raises(ValueError):
        Realism.from_names(["teleport"])


def test_heading_jumps_turn_the_camera_without_counts(arena):
    res = _trial(arena, Realism(heading_jump_every_s=8.0), duration=60.0)
    jumps = [r for r in res.realism_log if r[0] == "heading_jump"]
    assert len(jumps) >= 3
    # the counted heading parts from the truth by exactly the jumps (count rounding stays < 0.1 deg)
    diff = _counted_vs_truth(res, res.dpc_true)
    final = diff[-1][1]
    expected = (sum(j[2] for j in jumps) + 180.0) % 360.0 - 180.0
    assert abs(((final - expected) + 180.0) % 360.0 - 180.0) < 0.5
    before_first = [d for t, d in diff if t < jumps[0][1] - 0.05]
    assert max(abs(d) for d in before_first) < 0.5


def test_carry_turns_the_camera_while_the_counts_are_zero(arena):
    res = _trial(arena, Realism(carry_turn=True, carry_turn_deg=120.0), duration=60.0, carry_at=10.0)
    carries = [r for r in res.realism_log if r[0] == "carry"]
    assert len(carries) == 1
    _, t0, t1, turned = carries[0]
    assert turned == pytest.approx(120.0, abs=1.0)
    assert not any(isinstance(e, MouseDelta) and t0 * 1e9 < e.ts_ns < t1 * 1e9 for e in res.events)
    statuses = [e.status for e in res.events if isinstance(e, PlayerStatusObserved)]
    assert PlayerStatus.CARRIED in statuses and PlayerStatus.HOOKED in statuses
    # random killer path: the camera still turns (some amount) with no counts
    rnd = _trial(arena, Realism(carry_turn=True), duration=60.0, carry_at=10.0, seed=12)
    assert [r for r in rnd.realism_log if r[0] == "carry"]
    # and without the switch the carry does not turn the camera at all
    plain = _trial(arena, None, duration=60.0, carry_at=10.0)
    diff = dict(_counted_vs_truth(plain, plain.dpc_true))
    assert max(abs(d) for d in diff.values()) < 0.5


def test_turn_offset_changes_the_true_rate_per_trial(arena):
    rates = {_trial(arena, Realism(turn_offset_sigma=0.05), seed=s, duration=20.0).dpc_true for s in (1, 2, 3)}
    assert len(rates) == 3
    assert all(0.04 < r < 0.06 for r in rates)
    res = _trial(arena, Realism(turn_offset_sigma=0.05), seed=4, duration=30.0)
    diff = _counted_vs_truth(res, res.dpc_true)
    assert max(abs(d) for _t, d in diff) < 0.5  # the counts follow the TRUE rate of that trial


def test_count_bursts_deliver_the_same_counts_late(arena):
    plain = _trial(arena, None, duration=60.0)
    late = _trial(arena, Realism(burst_frac=0.3), duration=60.0)
    assert plain.truth == late.truth  # the route is the same: only the delivery is late
    assert sum(e.dx for e in plain.events if isinstance(e, MouseDelta)) == sum(
        e.dx for e in late.events if isinstance(e, MouseDelta)
    )
    bursts = [r for r in late.realism_log if r[0] == "count_burst"]
    assert bursts
    assert all(0.0 < t1 - t0 <= 0.9 + 1e-6 for _k, t0, t1, _c in bursts)


def test_unmapped_obstacles_stop_the_player_while_the_keys_push(arena):
    res = _trial(arena, Realism(obstacle_every_s=6.0), duration=60.0)
    blocks = [r for r in res.realism_log if r[0] == "obstacle"]
    assert len(blocks) >= 2
    _, t0, t1 = blocks[0]
    inside = [(x, y) for t, x, y, _h in res.truth if t0 + 0.05 < t < t1 - 0.05]
    assert inside and max(math.hypot(x - inside[0][0], y - inside[0][1]) for x, y in inside) < 1e-9


def test_speed_bursts_make_the_player_faster(arena):
    res = run_gen_scenario(arena, n_visits=2, seed=5, realism=Realism(speed_burst_every_s=5.0))
    bursts = [r for r in res.realism_log if r[0] == "speed_burst"]
    assert bursts
    tr = res.truth
    fastest = max(math.hypot(b[1] - a[1], b[2] - a[2]) / (b[0] - a[0]) for a, b in itertools.pairwise(tr))
    assert fastest > 4.0 * 1.4
