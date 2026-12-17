"""learning/forecast.py: how many matches until the next one is likely on a map the app can follow."""

from __future__ import annotations

import time

import pytest

from deadbymapper.learning.forecast import (
    forecast,
    map_draw,
    map_state,
    routes_to_areas,
    uniform_check,
    with_placed,
)
from deadbymapper.learning.readiness import STAGES, FitMeasure, Pace, ReadinessInput

MAPS = [f"realm.map_{i:02d}" for i in range(40)]


def _inp(m: str, trials: int = 2, placed: int = 1, spots: tuple[int, ...] = (1, 1, 1), **kw) -> ReadinessInput:
    return ReadinessInput(
        map_id=m,
        has_outline=True,
        trials=trials,
        placed_by_hand=placed,
        spots_agree=spots,
        spot_sigma_m=(2.0,) * len(spots),
        turn_rough=False,
        **kw,
    )


def _owner_like() -> list[ReadinessInput]:
    return [_inp(m, trials=1 + i % 4, placed=i % 3, spots=(1,) * (i % 5)) for i, m in enumerate(MAPS[:30])]


def test_the_chances_sum_to_one_and_cover_every_stage():
    f = forecast(_owner_like(), Pace(), MAPS)
    assert set(f.chance) == set(STAGES)
    assert sum(f.chance.values()) == pytest.approx(1.0)
    p, _ = map_draw(MAPS, {m: 3 for m in MAPS[:5]})
    assert sum(p.values()) == pytest.approx(1.0)
    assert all(v > 0 for v in p.values())  # a map never played still comes up


def test_an_empty_knowledge_base_gives_an_honest_text():
    f = forecast([], Pace(), MAPS)
    assert f.trials == 0
    assert "Nothing learned yet" in f.headline
    assert f.chance["Outline only"] == pytest.approx(1.0)
    assert all(r.places_none is None for r in f.reach)
    g = forecast([], Pace(), [])
    assert g.maps_in_play == 0 and g.headline


def test_unknown_maps_are_ignored_by_the_draw_and_unplayed_maps_count():
    p, _ = map_draw(MAPS[:3], {"not.a_map": 50, MAPS[0]: 1})
    assert set(p) == set(MAPS[:3])
    f = forecast([_inp("not.in_play", trials=9)], Pace(), MAPS[:3])
    assert {s.map_id for s in f.states} == set(MAPS[:3])


def test_a_two_floor_map_is_never_capable():
    fit = FitMeasure(trials_scored=9, correct_locks=9, false_locks=0)
    two = _inp(MAPS[0], trials=30, placed=30, spots=(3,) * 10, multi_floor=True, fit=fit)
    one = _inp(MAPS[1], trials=30, placed=30, spots=(3,) * 10, fit=fit)
    f = forecast([two, one], Pace(), MAPS[:2])
    st = {s.map_id: s for s in f.states}
    assert st[MAPS[0]].stage != "Locks on"
    assert st[MAPS[1]].stage == "Locks on"
    assert f.place_first is None or not f.place_first.multi_floor


def test_more_placed_routes_never_lower_the_chance():
    base = _owner_like()
    before = forecast(base, Pace(), MAPS)
    for i in range(len(base)):
        more = list(base)
        more[i] = with_placed(more[i], 5)
        after = forecast(more, Pace(), MAPS)
        good = ("Finds areas", "Locks on")
        assert sum(after.chance[s] for s in good) >= sum(before.chance[s] for s in good) - 1e-12
        sa = {s.map_id: s for s in after.states}[base[i].map_id]
        sb = {s.map_id: s for s in before.states}[base[i].map_id]
        if sb.need is not None:
            assert sa.need is not None and sa.need <= sb.need


def test_ranges_are_ordered_and_locks_on_is_not_reachable_today():
    f = forecast(_owner_like(), Pace(confirmed_per_route=0.5, routes=6, maps=3, measured=True), MAPS)
    for s in f.states:
        if s.need_lo is not None and s.need is not None:
            assert s.need_lo <= s.need
        if s.need is not None and s.need_hi is not None:
            assert s.need <= s.need_hi
    areas = [r for r in f.reach if r.stage == "Finds areas"]
    assert [r.target for r in areas] == [0.25, 0.5]
    for r in areas:
        if r.places_every is not None and r.places_every[1] >= 0:
            assert r.places_every[0] <= r.places_every[1]
        assert r.places_none is None  # without placing, nothing advances
    a, b = areas
    if a.places_every and b.places_every and b.places_every[1] >= 0:
        assert a.places_every[0] <= b.places_every[0]
    locks = [r for r in f.reach if r.stage == "Locks on"]
    assert locks and all(r.places_every is None and r.places_none is None for r in locks)
    assert "today's method" in locks[0].why


def test_a_faster_pace_needs_fewer_routes():
    inp = _inp(MAPS[0], trials=2, placed=1, spots=(1, 1))
    slow, fast = routes_to_areas(inp, 0.3), routes_to_areas(inp, 1.5)
    assert fast is not None and (slow is None or fast <= slow)
    assert routes_to_areas(_inp(MAPS[0], trials=6, placed=6, spots=(3,) * 7), 1.0) == 0


def test_place_first_names_a_route_and_the_map_closest_to_ready():
    near = _inp(MAPS[0], trials=4, placed=3, spots=(3, 2))
    far = _inp(MAPS[1], trials=1, placed=0, spots=())
    f = forecast(
        [near, far],
        Pace(confirmed_per_route=1.0, routes=4, maps=2, measured=True),
        MAPS[:10],
        unplaced={MAPS[0]: ("2026-12-16_130138#0",), MAPS[1]: ("2026-12-15_101010#0",)},
    )
    assert f.place_first is not None and f.place_first.map_id == MAPS[0]
    assert f.place_key == "2026-12-16_130138#0"
    assert f.closest[0].map_id == MAPS[0]
    assert f.closest[0].lacks


def test_uniform_counts_are_recognised_as_uniform():
    import numpy as np

    zs = []
    for seed in range(20):  # 66 matches drawn evenly from 47 maps
        c = np.bincount(np.random.default_rng(seed).integers(0, 47, 66), minlength=47)
        zs.append(uniform_check(47, c.tolist())[2])
    assert sum(abs(z) < 2 for z in zs) >= 17
    # the owner's own 66 trials on 37 of 47 maps (2026-12-16): 5, 4, 3 x 6, 2 x 10, 1 x 19
    obs, exp, z = uniform_check(47, [5, 4] + [3] * 6 + [2] * 10 + [1] * 19)
    assert obs == 44 and abs(z) < 1
    _, _, z2 = uniform_check(47, [40, 20, 6])
    assert z2 > 2


def test_the_map_state_of_a_map_never_played():
    s = map_state(ReadinessInput(map_id=MAPS[0], has_outline=True), Pace())
    assert s.stage == "Outline only"


def test_it_is_fast():
    inputs = _owner_like()
    forecast(inputs, Pace(), MAPS)
    t0 = time.perf_counter()
    forecast(inputs, Pace(), MAPS)
    assert time.perf_counter() - t0 < 0.25  # budget 50 ms; generous for a loaded test machine


def test_the_card_data_from_a_map_layout_section_names_an_unplaced_route():
    from deadbymapper.learning.forecast import forecast_dict, trial_words
    from deadbymapper.learning.view import map_progress, training_pace

    section = {
        "by_map": {
            MAPS[0]: {
                "trials": 3,
                "aligned": 2,
                "alignments": {
                    "2026-12-14_100000#0": {"source": "manual", "conf": 1.0},
                    "2026-12-15_100000#0": {"source": "manual", "conf": 1.0},
                    "2026-12-16_204650#0": {"source": "outline", "conf": 0.04},
                },
                "generators": [{"trials": 2, "sigma": 3.0}, {"trials": 1, "sigma": 3.0}],
            }
        }
    }
    prog = map_progress(section)
    assert prog[0].unplaced == ("2026-12-16_204650#0",)
    inputs = [p.basis for p in prog if p.basis is not None]
    d = forecast_dict(forecast(inputs, training_pace(prog), MAPS[:5], unplaced={p.map_id: p.unplaced for p in prog}))
    assert d["action"]["key"] == "2026-12-16_204650#0"
    assert "16 Dec, 20:46" in d["action"]["text"] == f"Place the route of {MAPS[0]}, 16 Dec, 20:46"
    assert sum(b["chance"] for b in d["bars"]) == pytest.approx(1.0, abs=1e-3)
    assert trial_words("odd") == "odd"


def test_routes_with_points_set_the_pace_and_the_old_pace_does_not():
    from deadbymapper.learning.forecast import POINTS_PACE_FAST, POINTS_PACE_SLOW, points_pace

    inputs = _owner_like()
    (fast, _mid, slow), measured = points_pace(inputs, {MAPS[0]: 1})
    assert not measured and (fast, slow) == (POINTS_PACE_FAST, POINTS_PACE_SLOW)
    a = forecast(inputs, Pace(confirmed_per_route=0.05, routes=9, maps=4, measured=True), MAPS)
    b = forecast(inputs, Pace(confirmed_per_route=3.0, routes=9, maps=4, measured=True), MAPS)
    assert [s.need for s in a.states] == [s.need for s in b.states]  # the old kind's pace is only reported
    assert "simulated pace" in a.basis


def test_matches_already_recorded_can_be_placed_and_the_card_says_how_many():
    from deadbymapper.learning.forecast import forecast_dict

    near = _inp(MAPS[0], trials=6, placed=2, spots=(2, 2, 1))
    keys = tuple(f"2026-12-16_1{i:05d}#0" for i in range(40))
    f = forecast([near], Pace(), MAPS[:4], waiting={MAPS[0]: keys})
    assert f.waiting == 40
    lo, hi = f.backlog
    assert 0.0 <= lo <= hi <= 1.0 and hi > 0
    d = forecast_dict(f)
    assert d["waiting"] == "40 recorded matches can be placed now"
    g = forecast([near], Pace(), MAPS[:4], waiting={})
    assert g.waiting == 0 and g.backlog == (0.0, 0.0) and forecast_dict(g)["waiting"] == ""


def test_the_headline_counts_matches_and_keeps_the_two_truths():
    f = forecast(_owner_like(), Pace(), MAPS)
    assert "if you place each route" in f.headline
    assert "never if no route is placed" in f.detail and "not reachable with today's method" in f.detail


def _prog(map_id: str, unplaced=(), placed=()):
    from deadbymapper.learning.view import MapProgress

    return MapProgress(
        map_id=map_id, trials=len(unplaced) + len(placed), unplaced=tuple(unplaced), placed_keys=tuple(placed)
    )


def test_an_odd_label_entry_is_skipped_not_the_card(tmp_path):
    import json

    from deadbymapper.ui.views.learning import route_sources

    labels = tmp_path / "labels"
    labels.mkdir()
    pl = [{"source": "player"}] * 3
    (labels / "2026-12-16_130138.review.json").write_text(
        json.dumps(
            [{"kind": "alignment", "trial": "x", "anchors": pl}, {"kind": "alignment", "trial": 0, "anchors": pl}]
        ),
        encoding="utf-8",
    )
    pts, _ = route_sources((_prog(MAPS[0], placed=("2026-12-16_130138#0",)),), labels, tmp_path / "rec")
    assert pts == {MAPS[0]: 1}


def test_the_stamp_changes_when_a_video_goes_or_a_label_is_written(tmp_path):
    from deadbymapper.ui.views.learning import forecast_stamp

    rec, labels = tmp_path / "rec", tmp_path / "labels"
    (rec / "2026-12-16_204650").mkdir(parents=True)
    labels.mkdir()
    video = rec / "2026-12-16_204650" / "frames_000.mp4"
    video.write_bytes(b"0")
    prog = (_prog(MAPS[0], unplaced=("2026-12-16_204650#0",)),)
    a = forecast_stamp(prog, labels, rec)
    video.unlink()
    b = forecast_stamp(prog, labels, rec)
    assert a != b
    (labels / "2026-12-16_204650.review.json").write_text("[]", encoding="utf-8")
    assert forecast_stamp(prog, labels, rec) != b


def test_the_stamp_sees_the_video_go_when_the_first_segment_was_already_dropped(tmp_path):
    from deadbymapper.ui.views.learning import forecast_stamp

    d = tmp_path / "rec" / "2026-12-16_204650"
    d.mkdir(parents=True)
    video = d / "frames_003.mp4"  # it began in the menus: the idle segments 0-2 are gone
    video.write_bytes(b"0")
    prog = (_prog(MAPS[0], unplaced=("2026-12-16_204650#0",)),)
    a = forecast_stamp(prog, None, tmp_path / "rec")
    video.unlink()
    assert forecast_stamp(prog, None, tmp_path / "rec") != a


def test_percentiles_round_up_not_down():
    import numpy as np

    from deadbymapper.learning.forecast import _sim_reach

    r = _sim_reach(np.array([1.0]), np.array([1]), [0.5], runs=2000)[0]
    assert r is not None and r[0] >= 1  # a match is at least one match


def test_matches_already_recorded_are_a_head_start():
    near = _inp(MAPS[0], trials=6, placed=2, spots=(2, 2, 1))
    others = [_inp(m, trials=2, placed=1, spots=(1, 1)) for m in MAPS[1:4]]
    keys = tuple(f"2026-12-16_1{i:05d}#0" for i in range(5))
    a = forecast([near, *others], Pace(), MAPS[:4], waiting={})
    b = forecast([near, *others], Pace(), MAPS[:4], waiting={MAPS[0]: keys})
    ra = next(r for r in a.reach if r.stage == "Finds areas").places_every
    rb = next(r for r in b.reach if r.stage == "Finds areas").places_every
    assert ra is not None and rb is not None and rb[0] <= ra[0]
    assert "you already have" in b.headline
