"""Map training (learning/readiness.py, docs/LEARNING.md "Map training"): honest by construction.

An untouched map is 0, no map reaches "Locks on" without measured correct locks on real trials, agreeing
data never lowers the score, two floors cap it, and "what is left" always says what it rests on.
"""

from __future__ import annotations

import itertools
from dataclasses import replace

from deadbymapper.learning.readiness import (
    AREAS_AT,
    LOCKS_AT,
    FitMeasure,
    Pace,
    ReadinessInput,
    input_from_entry,
    pace_from,
    readiness,
)


def _inp(**kw) -> ReadinessInput:
    base = {"map_id": "m", "has_outline": True, "turn_rough": False}
    base.update(kw)
    return ReadinessInput(**base)


def test_untouched_and_outline_less_maps_are_zero_with_their_own_words():
    r = readiness(ReadinessInput(map_id="m"))
    assert r.score == 0.0 and r.stage == "No data"
    r = readiness(_inp())
    assert r.score == 0.0 and r.stage == "Outline only" and "learn mode" in r.left
    # played, but no outline: still nothing learned there
    r = readiness(_inp(has_outline=False, trials=4))
    assert r.score == 0.0 and r.stage == "No data" and "outline" in r.limit.lower()


def test_never_locks_on_without_measured_correct_locks():
    huge = _inp(trials=60, placed_by_hand=40, spots_agree=(9,) * 20, spot_sigma_m=(1.0,) * 20, verified=True)
    r = readiness(huge)
    assert r.stage == "Finds areas" and r.score < LOCKS_AT
    assert "checked" in r.limit.lower()
    assert r.left == "unknown" and "nobody can say" in r.basis
    # measured, but one wrong lock: still not
    bad = replace(huge, fit=FitMeasure(trials_scored=10, correct_locks=9, false_locks=1))
    assert readiness(bad).stage == "Finds areas" and "wrong" in readiness(bad).limit
    # too few checked trials
    few = replace(huge, fit=FitMeasure(trials_scored=2, correct_locks=2))
    assert readiness(few).stage == "Finds areas"
    good = replace(huge, fit=FitMeasure(trials_scored=4, correct_locks=4))
    r = readiness(good)
    assert r.stage == "Locks on" and LOCKS_AT <= r.score <= 1.0 and "measured" in r.basis


def test_two_floors_cap_at_finds_areas_even_with_measured_locks():
    two = _inp(
        trials=40,
        placed_by_hand=30,
        spots_agree=(5,) * 10,
        spot_sigma_m=(1.5,) * 10,
        multi_floor=True,
        fit=FitMeasure(trials_scored=9, correct_locks=9),
    )
    r = readiness(two)
    assert r.score < LOCKS_AT and r.stage != "Locks on"
    assert "floor" in r.limit.lower() and "floor" in r.left


def test_finds_areas_needs_three_confirmed_spots_and_a_settled_turn_rate():
    rich = _inp(trials=30, placed_by_hand=20, spots_agree=(2, 2, 3) + (1,) * 10, spot_sigma_m=(1.5,) * 13)
    # 0.6 + 0.6 + 1.0 = 2.2 confirmed < 3: held under Finds areas whatever the rest says
    assert readiness(rich).score < AREAS_AT
    ok = replace(rich, spots_agree=(3, 3, 3, 3) + (1,) * 9)
    assert readiness(ok).stage == "Finds areas"
    rough = replace(ok, turn_rough=True)
    r = readiness(rough)
    assert r.score < AREAS_AT and "turn rate" in r.limit.lower()


def test_agreeing_data_never_lowers_the_score():
    """Every step that ADDS agreeing evidence: one more trial, one more placed route, an accepted automatic
    fit, a once-seen spot confirmed by a second trial, a confirmed spot seen a third time."""
    start = _inp(trials=3, placed_by_hand=1, spots_agree=(1, 1, 1, 2), spot_sigma_m=(1.5,) * 4)

    def steps(x: ReadinessInput) -> list[ReadinessInput]:
        out = [replace(x, trials=x.trials + 1), replace(x, placed_by_hand=x.placed_by_hand + 1)]
        out.append(replace(x, fit_conf=(*x.fit_conf, 0.8)))
        out.append(replace(x, spots_agree=(*x.spots_agree, 1), spot_sigma_m=(*x.spot_sigma_m, 1.5)))
        for i, n in enumerate(x.spots_agree):
            up = list(x.spots_agree)
            up[i] = n + 1
            out.append(replace(x, spots_agree=tuple(up)))
        return out

    # also past the confirmed-spot target (7): confirming one more once-seen spot must not cost anything
    saturated = _inp(trials=20, placed_by_hand=9, spots_agree=(3,) * 8 + (1,) * 3, spot_sigma_m=(1.5,) * 11)
    frontier = [start, saturated]
    for _ in range(4):
        nxt = []
        for x in frontier:
            s0 = readiness(x).score
            for y in steps(x):
                assert readiness(y).score >= s0 - 1e-9, (x, y)
                nxt.append(y)
        frontier = nxt[:40]


def test_spots_that_disagree_may_lower_it_and_say_so():
    tight = _inp(trials=8, placed_by_hand=4, spots_agree=(3,) * 5, spot_sigma_m=(1.5,) * 5)
    loose = replace(tight, spot_sigma_m=(6.0,) * 5)
    assert readiness(loose).score < readiness(tight).score
    assert "disagree" in readiness(loose).limit


def test_what_is_left_states_its_basis_and_uses_the_players_own_pace_when_measured():
    m = _inp(trials=2, placed_by_hand=1, spots_agree=(1, 1, 1), spot_sigma_m=(1.5,) * 3)
    guess = readiness(m, Pace())
    assert guess.left.startswith("about ") and "placed trial" in guess.left
    assert guess.basis.startswith("a guess")
    fast = readiness(m, Pace(confirmed_per_route=3.0, routes=6, maps=3, measured=True))
    slow = readiness(m, Pace(confirmed_per_route=0.2, routes=6, maps=3, measured=True))
    assert "your pace" in fast.basis and "6 on 3 maps" in fast.basis

    def n(r):
        return int(r.left.split()[1]) if r.left.startswith("about ") else 99

    assert n(fast) < n(slow)


def test_the_knowledge_entry_is_read_as_it_is_stored():
    entry = {
        "trials": 5,
        "aligned": 3,
        "alignments": {
            "a": {"conf": 1.0, "source": "manual"},
            "b": {"conf": 1.0, "source": "manual"},
            "c": {"conf": 0.36, "source": "outline+spots"},  # not accepted (< 0.75): the fits compete
            "d": {"conf": 0.9, "source": "outline"},
        },
        "generators": [
            {"trials": 2, "sigma": 1.5},
            {"trials": 1, "sigma": 3.0},
            {"trials": 3, "sigma": 1.5},
        ],
    }
    inp = input_from_entry("x", entry, has_outline=True)
    assert inp.placed_by_hand == 2 and inp.fit_conf == (0.9,) and inp.best_rejected_conf == 0.36
    assert inp.spots_agree == (2, 1, 3) and inp.trials == 5
    assert input_from_entry("x", {"waiting_for": "floors"}, has_outline=True).multi_floor
    assert not input_from_entry("x", {"waiting_for": "map outline"}, has_outline=True).has_outline
    # the pace pools maps with two or more placed routes only
    p = pace_from({"x": entry, "y": {"trials": 1, "alignments": {"a": {"conf": 1.0, "source": "manual"}}}})
    assert p.maps == 1 and p.routes == 2 and not p.measured  # 2 < 3 routes: too few to be the player's own


def test_scores_are_bounded_and_stages_follow_the_score():
    for trials, routes, n_spots, agree in itertools.product((0, 1, 5, 40), (0, 1, 4, 30), (0, 3, 12), (1, 2, 4)):
        inp = _inp(
            trials=trials,
            placed_by_hand=routes,
            spots_agree=(agree,) * n_spots,
            spot_sigma_m=(1.5,) * n_spots,
        )
        r = readiness(inp)
        assert 0.0 <= r.score < LOCKS_AT
        if trials == 0:
            assert r.score == 0.0 and r.stage == "Outline only"
        elif r.score >= AREAS_AT:
            assert r.stage == "Finds areas"
        else:
            assert r.stage == "Learning"


def test_the_bridge_gives_every_map_its_training_from_the_map_data():
    """bridge.map_training: a stub map is No data, an unplayed partial map Outline only, a two-floor map
    is marked by its floors even without a knowledge entry saying so, and a rough turn rate holds the gate."""
    from deadbymapper.learning.view import map_progress
    from deadbymapper.ui.bridge import map_training
    from deadbymapper.world.map_registry import MapRegistry

    reg = MapRegistry.load()
    maps = reg.available()
    stub = next(m for m in maps if m.status == "stub")
    partial = next(m for m in maps if m.status == "partial" and not m.is_multi_floor)
    floors = next((m for m in maps if m.is_multi_floor), None)
    section = {
        "by_map": {
            partial.id: {
                "trials": 9,
                "alignments": {f"t{i}": {"conf": 1.0, "source": "manual"} for i in range(6)},
                "generators": [{"trials": 3, "sigma": 1.5}] * 5,
            }
        }
    }
    prog = map_progress(section)
    settled = map_training(maps, prog, turn_rough=False)
    rough = map_training(maps, prog, turn_rough=True)
    assert settled[stub.id]["stage"] == "No data" and settled[stub.id]["score"] == 0.0
    other = next(m for m in maps if m.status == "partial" and m.id != partial.id and not m.is_multi_floor)
    assert settled[other.id]["stage"] == "Outline only" and settled[other.id]["score"] == 0.0
    assert settled[partial.id]["stage"] == "Finds areas"
    assert rough[partial.id]["stage"] == "Learning" and "turn rate" in rough[partial.id]["limit"].lower()
    assert all(v["stage"] != "Locks on" for v in settled.values())
    if floors is not None:
        assert settled[floors.id]["stage"] in {"Outline only", "No data"}
