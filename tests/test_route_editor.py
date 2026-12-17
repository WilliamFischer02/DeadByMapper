"""The Routes page's editor (ui/route_editor.py, M16): gestures on one route, without a window.

The owner's words (2026-12-16): "keyframe my location while in a corner, then walk to another corner and add a keyframe
there"; "more finite controls ... address specific points along the route"; "using it doesn't accidentally create
artifacted routes"; one generator worked on from two sides is ONE generator; at most two gates, in the outer wall."""

from __future__ import annotations

import math
import time
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from deadbymapper.localization import route_edit as re_
from deadbymapper.localization.route_edit import Anchor, Proposal, RouteEdit
from deadbymapper.ui import route_editor as red

OUTLINE = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 80.0], [0.0, 80.0]])


def _walk(corners, speed=4.0, hz=10.0):
    xs, ys = [corners[0][0]], [corners[0][1]]
    for (ax, ay), (bx, by) in pairwise(corners):
        n = max(int(math.hypot(bx - ax, by - ay) / speed * hz), 1)
        xs += list(np.linspace(ax, bx, n + 1)[1:])
        ys += list(np.linspace(ay, by, n + 1)[1:])
    x, y = np.array(xs), np.array(ys)
    t = np.arange(len(x)) / hz
    return t, x, y


def _data(*, carry=None, stops=()):
    """A walked route in its own frame (spawn at 0,0), as PlaybackData carries it."""
    t, x, y = _walk([(0, 0), (40, 0), (40, 30), (70, 30), (70, 50)])
    length = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    statuses = [(0.5, "healthy")]
    if carry:
        statuses += [(carry[0], "carried"), (carry[1], "healthy")]
    path = [(round(float(a), 2), round(float(b), 2), round(float(c), 2)) for a, b, c in zip(x, y, t, strict=True)]
    return SimpleNamespace(
        path=path,
        t=t,
        x=x,
        y=y,
        length=length,
        statuses=statuses,
        duration=float(t[-1]),
        stops=[{"t": s[0], "secs": s[1], "what": s[2]} for s in stops],
    )


def _session(data=None, saved=None, **kw):
    data = data or _data()
    return red.EditSession(
        "s#0", red.input_from_playback(data), True, OUTLINE, saved, origin="placed" if saved else "centre", **kw
    )


def _at(view, t, data):
    pt = np.array([p[2] for p in data.path])
    return float(np.interp(t, pt, view["xs"])), float(np.interp(t, pt, view["ys"]))


def test_two_corner_keyframes_place_turn_and_size_the_route():
    """Pause in a corner, "I was here", drag it there; again in a second corner: the route falls into place."""
    data = _data()
    s = _session(saved=RouteEdit(10.0, 10.0, 0.0, 1.0))

    # the truth: the route turned 90 deg, 1.2x larger, spawn at (90, 5)
    def truth(t):
        x, y = float(np.interp(t, data.t, data.x)), float(np.interp(t, data.t, data.y))
        return red.similarity(1.2 * x, 1.2 * y, dx=90.0, dy=5.0, dpsi=90.0, k=1.0, px=0.0, py=0.0)

    for t in (2.0, 20.0):
        s.apply("add_key", {"t": t})
        assert s.view()["select"] == f"anchor:{t}"
        s.apply("begin", {"words": "move the keyframe"})
        x, y = truth(t)
        s.apply("move_anchor", {"t": t, "x": x, "y": y, "snap": False, "rel": "gesture"})
        s.apply("end")
    v = s.view()
    assert v["autoSize"] is True and v["placement"]["scale"] == pytest.approx(1.2, abs=0.01)
    assert v["sizeWord"] == "from your keyframes"
    for t in (0.0, 10.0, 25.0, 30.0):
        assert _at(v, t, data) == pytest.approx(truth(t), abs=0.6)
    assert v["undoWords"] == "Undo: move the keyframe" and v["dirty"]


def test_a_drag_is_one_undo_step_with_words_and_cancel_restores():
    s = _session(saved=RouteEdit(10.0, 10.0, 0.0, 1.0))
    s.apply("add_key", {"t": 5.0})
    s.apply("begin", {"words": "move the corner at 0:05"})
    for k in range(1, 8):
        s.apply("move_anchor", {"t": 5.0, "x": 20.0 + k, "y": 30.0, "snap": False, "rel": "gesture"})
    s.apply("end")
    assert [w for w, _ in s.undo_stack] == ["add a keyframe at 0:05", "move the corner at 0:05"]
    s.apply("undo")
    assert s.view()["redoWords"] == "Redo: move the corner at 0:05"
    s.apply("redo")
    assert s.edit.anchors[0].x == 27.0
    s.apply("begin", {"words": "x"})
    s.apply("move_anchor", {"t": 5.0, "x": 60.0, "y": 60.0, "snap": False, "rel": "gesture"})
    s.apply("cancel")
    assert s.edit.anchors[0].x == 27.0 and len(s.undo_stack) == 2


def test_a_locked_keyframe_never_moves_and_the_route_turns_about_it():
    s = _session(saved=RouteEdit(10.0, 10.0, 0.0, 1.0))
    s.apply("add_key", {"t": 5.0})
    a = s.edit.anchors[0]
    s.apply("set_anchor", {"t": 5.0, "locked": True})
    assert s.edit.anchors[0].locked
    for op, args in (
        ("move_anchor", {"t": 5.0, "x": 1, "y": 1}),
        ("delete_anchor", {"t": 5.0}),
        ("transform", {"target": "route", "dx": 3.0}),
        ("transform", {"target": "anchor:5.0", "dx": 3.0}),
    ):
        s.apply(op, args)
        assert "locked" in s.message and (s.edit.anchors[0].x, s.edit.anchors[0].y) == (a.x, a.y)
    v0 = s.view()
    s.apply("transform", {"target": "route", "dpsi": 30.0, "px": 0.0, "py": 0.0})  # pivot forced to the lock
    v1 = s.view()
    assert s.message == "" and v1["placement"]["psi"] == pytest.approx((v0["placement"]["psi"] + 30) % 360)
    assert _at(v1, 5.0, _data()) == pytest.approx((a.x, a.y), abs=0.05)


def test_a_piece_after_a_carry_turns_without_touching_the_part_before_it():
    data = _data(carry=(12.0, 15.0))
    s = _session(data, saved=RouteEdit(10.0, 10.0, 0.0, 1.0))
    v0 = s.view()
    assert len(v0["pieces"]) == 2 and len(v0["links"]) == 1 and v0["links"][0]["why"] == "carry"
    assert v0["links"][0]["label"].startswith("Carried 3 s")
    p = v0["pieces"][1]
    s.apply("transform", {"target": "piece:1", "dpsi": 40.0, "px": p["px"], "py": p["py"]})
    v1 = s.view()
    i1 = v0["pieces"][0]["i1"]
    assert np.allclose(v1["xs"][:i1], v0["xs"][:i1]) and np.allclose(v1["ys"][:i1], v0["ys"][:i1])
    assert not np.allclose(v1["xs"][p["i0"] :], v0["xs"][p["i0"] :])
    assert v1["pieces"][1]["handles"] == 2 and v1["undoWords"] == "Undo: turn piece 2"
    s.apply("transform", {"target": "piece:1", "k": 1.1})
    assert "whole route" in s.message  # size is one number


def test_one_generator_from_two_sides_is_one_marker_dragged_as_one_and_can_be_split_and_joined():
    # three visits: the first two 1 m apart (two sides of one generator), the third elsewhere
    data = _data(stops=((9.0, 3.0, "generator"), (9.5, 3.0, "generator"), (20.0, 4.0, "generator")))
    s = _session(data, saved=RouteEdit(10.0, 10.0, 0.0, 1.0))
    objs = s.view()["objects"]
    assert [o["count"] for o in objs] == [2, 1] and objs[0]["label"] == "Generator 1 · visited 2 times"
    gx, gy = objs[0]["x"], objs[0]["y"]
    s.apply("object_move", {"t": 9.5, "x": gx + 3.0, "y": gy + 2.0, "snap": False})
    v = s.view()
    p9, p95 = _at(v, 9.0, data), _at(v, 9.5, data)
    assert math.dist(p9, p95) < 2.5  # re-tethered: both sides of it go together
    assert math.dist(p95, (gx + 3.0, gy + 2.0)) < math.dist((gx, gy), (gx + 3.0, gy + 2.0))  # towards the hand
    assert v["undoWords"] == "Undo: move generator 1"
    s.apply("merge", {"a": 20.0, "b": 9.0})
    v = s.view()
    assert (
        len(v["objects"]) == 1
        and v["objects"][0]["count"] == 3
        and v["undoWords"] == "Undo: join generator 2 and generator 1"
    )
    assert (v["objects"][0]["x"], v["objects"][0]["y"]) == pytest.approx(
        (gx + 3.0, gy + 2.0)
    )  # the one dropped onto stays
    s.apply("split", {"t": 20.0})
    assert len(s.view()["objects"]) == 2


def test_gates_go_on_the_wall_and_a_third_gate_is_said_with_its_fix():
    data = _data(stops=((3.0, 2.0, "exit_gate"), (15.0, 2.0, "exit_gate"), (30.0, 2.0, "exit_gate")))
    s = _session(data, saved=RouteEdit(10.0, 10.0, 0.0, 1.0))
    v = s.view()
    kinds = [i["kind"] for i in v["issues"]]
    assert "third_gate" in kinds and "gate_off_wall" in kinds
    off = next(i for i in v["issues"] if i["kind"] == "gate_off_wall")
    assert off["action"]["op"] == "gate_to_wall" and off["action"]["label"] == "Put it on the wall"
    s.apply(off["action"]["op"], off["action"]["args"])
    g = next(o for o in s.view()["objects"] if o["id"] == off["action"]["args"]["t"])
    assert g["atWall"] is True and g["wallD"] < 0.01
    # counting (route_objects) joined the likeliest two and says so at the place; "keep them apart" stays one click
    third = next(i for i in s.view()["issues"] if i["kind"] == "third_gate")
    gid = float(third["action"]["select"].split(":")[1])
    q = next(o for o in s.view()["objects"] if o["id"] == gid)
    assert q["count"] == 2 and third["text"].startswith("Only two exit gates")
    s.apply("keep_apart", {"t": gid})
    gates = [o for o in s.view()["objects"] if o["kind"] == "exit_gate"]
    assert s.view()["undoWords"].startswith("Undo: keep the visits")
    assert not any(3.0 in g["visits"] and 15.0 in g["visits"] for g in gates)  # apart, as the player said
    assert len(gates) == 2  # still two gates: counting pairs the third with the other one now, and says so


def test_a_grouping_the_evidence_does_not_decide_is_asked_yes_and_no_alike(monkeypatch):
    """route_objects.APPLY_SURE: below it a merge is a proposal - drawn apart, "Same generator? Yes / No"."""
    from deadbymapper.localization import route_edit as re_mod
    from deadbymapper.localization.route_edit import ObjectGroup

    data = _data(stops=((3.0, 2.0, "generator"), (25.0, 2.0, "generator")))
    real = re_mod.group_objects

    def unsure(inp, edit=None):
        got = real(inp, edit)
        if any(len(j) > 1 for j in (edit.joins if edit else ())) or (edit and edit.splits):
            return got
        return (ObjectGroup("generator", (3.0, 25.0), 0.55, "About 6 m apart after 90 m walked."),)

    monkeypatch.setattr(re_mod, "group_objects", unsure)
    s = _session(data, saved=RouteEdit(10.0, 10.0, 0.0, 1.0))
    q = s.view()["objects"][0]
    assert q["question"] and q["ask"] == "Same generator?" and [p["t"] for p in q["parts"]] == [3.0, 25.0]
    assert q["parts"][0] != q["parts"][1]  # each visit where the route has it
    s.apply("join", {"t": 3.0})  # Yes
    assert s.view()["undoWords"].startswith("Undo: ") and s.edit.joins
    s.apply("undo")
    s.apply("keep_apart", {"t": 3.0})  # No
    assert s.edit.splits and s.view()["undoWords"].startswith("Undo: keep the visits")


def test_a_dragged_keyframe_snaps_to_a_corner_and_to_a_wall_unless_told_not_to():
    s = _session(saved=RouteEdit(10.0, 10.0, 0.0, 1.0))
    s.apply("add_key", {"t": 5.0})
    s.apply("move_anchor", {"t": 5.0, "x": 98.5, "y": 1.2, "snap": True, "snapM": 3.0})
    assert (s.edit.anchors[0].x, s.edit.anchors[0].y) == (100.0, 0.0) and s.view()["snap"]["what"] == "corner"
    s.apply("move_anchor", {"t": 5.0, "x": 50.0, "y": 78.5, "snap": True, "snapM": 3.0})
    assert (s.edit.anchors[0].x, s.edit.anchors[0].y) == (50.0, 80.0)
    s.apply("move_anchor", {"t": 5.0, "x": 50.0, "y": 78.5, "snap": False, "snapM": 3.0})
    assert s.edit.anchors[0].y == 78.5
    assert len(red.corners_of(np.array([[0, 0], [50, 0], [100, 0], [100, 80], [0, 80]], float))) == 4


def test_unsaved_work_survives_a_reload_and_a_save_read_back_with_fewer_fields_is_not_news():
    s = _session(saved=RouteEdit(10.0, 10.0, 0.0, 1.0))
    s.apply("add_key", {"t": 5.0})
    s.apply("move_anchor", {"t": 5.0, "x": 33.0, "y": 44.0, "snap": False})
    s.reopen(RouteEdit(80.0, 20.0, 90.0, 1.0), "placed")  # the digest has another opinion: the player's work stays
    assert s.edit.anchors[0].x == 33.0 and s.dirty
    s.mark_saved()
    args = s.save_args()
    back = RouteEdit(args["x0"], args["y0"], args["psi"], args["scale"])  # an older backend keeps no keyframes
    s.reopen(back, "placed")
    assert not s.dirty and s.edit.anchors[0].x == 33.0


def test_compare_shows_the_saved_route_and_changes_nothing():
    s = _session(saved=RouteEdit(10.0, 10.0, 0.0, 1.0))
    s.apply("transform", {"target": "route", "dx": 5.0})
    s.apply("compare", {"on": True})
    v = s.view()
    assert v["compare"] and v["placement"]["x0"] == 10.0
    s.apply("transform", {"target": "route", "dx": 5.0})
    assert "Compare" in s.message
    s.apply("compare", {"on": False})
    assert s.view()["placement"]["x0"] == 15.0


def test_a_route_nobody_placed_opens_on_the_best_guess_and_keeps_the_players_keyframes():
    s = _session()
    s.set_proposals(
        (
            Proposal(RouteEdit(30, 20, 45), 0.7, ("5 of 6 generators on known places",)),
            Proposal(RouteEdit(60, 60, 180), 0.2),
        )
    )
    v = s.view()
    assert v["origin"] == "proposal" and v["placement"]["x0"] == 30 and not v["dirty"]
    assert v["proposals"][0]["word"] == "a guess" and v["proposals"][0]["active"]  # 0.7: right 40 % (placer bench)
    s.apply("add_key", {"t": 5.0})
    s.apply("proposal", {"i": 1})
    assert s.edit.x0 == 60 and len(s.edit.anchors) == 1 and s.view()["undoWords"] == "Undo: use guess 2"
    i = int(np.argmin(np.abs(s.inp.t - 5.0)))  # nobody had moved it: it went along to guess 2
    assert math.dist((s.edit.anchors[0].x, s.edit.anchors[0].y), (s.solved().x[i], s.solved().y[i])) < 0.6
    assert s.save_args()["origin"] == "proposal"
    s.apply("move_anchor", {"t": 5.0, "x": 70.0, "y": 50.0, "snap": False})
    s.apply("best_fit")
    assert s.view()["undoWords"] == "Undo: fit the route to your keyframes"


def test_suggestions_become_proposals_and_old_pins_become_anchors():
    ps = red.proposals_from_suggestions(
        [{"x0": 1, "y0": 2, "psi": 370, "mass": 0.2}, {"x0": 5, "y0": 6, "psi": 3, "mass": 0.6}]
    )
    assert [p.edit.x0 for p in ps] == [5, 1] and ps[0].share == pytest.approx(0.75) and ps[1].edit.psi == 10
    e = red.edit_from_start(
        {"x0": 1, "y0": 2, "psi": 3, "scale": 1.1, "pins": [{"t": 9.0, "what": "generator", "x": 4, "y": 5}]}
    )
    assert e.anchors == (Anchor(9.0, "generator", 4.0, 5.0, red.SIGMA_OBJECT),) and e.scale == 1.1


def test_a_failing_solver_never_breaks_the_page(monkeypatch):
    s = _session(saved=RouteEdit(10.0, 10.0, 0.0, 1.0))

    def boom(*a, **k):
        raise RuntimeError("x")

    monkeypatch.setattr(red.re_, "solve", boom)
    v = s.view()
    assert v["ok"] and v["issues"][0]["kind"] == "solve_failed" and len(v["xs"]) == len(_data().path)


def test_a_drag_round_trip_is_fast_at_1500_points():
    t, x, y = _walk([(0, 0), (400, 0), (400, 300), (0, 300), (0, 100)], speed=1.0, hz=1.0)
    t = t[:1500]
    data = SimpleNamespace(
        path=[(float(a), float(b), float(c)) for a, b, c in zip(x[:1500], y[:1500], t, strict=True)],
        t=t,
        x=x[:1500],
        y=y[:1500],
        length=np.arange(1500.0),
        statuses=[(200.0, "carried"), (230.0, "healthy")],
        duration=float(t[-1]),
        stops=[{"t": float(k), "secs": 5.0, "what": "generator"} for k in (100, 400, 900)],
    )
    s = _session(data, saved=RouteEdit(10.0, 10.0, 0.0, 1.0))
    for k in (50.0, 600.0, 1200.0):
        s.apply("add_key", {"t": k})
    s.apply("begin", {"words": "drag"})
    ms = []
    for k in range(60):
        t0 = time.perf_counter()
        s.apply(
            "move_anchor", {"t": 600.0, "x": 200.0 + k * 0.3, "y": 150.0, "snap": True, "snapM": 2.0, "rel": "gesture"}
        )
        s.view()
        ms.append((time.perf_counter() - t0) * 1000)
    s.apply("end")
    assert float(np.percentile(ms, 95)) < 60.0  # loose here (a shared machine); measured and reported by the lane


def test_a_snap_never_answers_the_wall_question_the_player_does_in_one_click():
    """The outline is published, not verified: a snap says nothing about the real wall (lead, 2026-12-16)."""
    s = _session(saved=RouteEdit(10.0, 10.0, 0.0, 1.0))
    s.apply("add_key", {"t": 5.0})
    s.apply("move_anchor", {"t": 5.0, "x": 98.5, "y": 1.2, "snap": True, "snapM": 3.0})
    a = s.view()["anchors"][0]
    assert a["snapped"] and a["wall"] == "" and a["askWall"]
    s.apply("set_anchor", {"t": 5.0, "wall": "outer"})
    a = s.view()["anchors"][0]
    assert a["wall"] == "outer" and not a["askWall"] and s.view()["undoWords"].endswith("is at the outer wall")
    s.apply("move_anchor", {"t": 5.0, "x": 50.0, "y": 50.0, "snap": True, "snapM": 3.0})
    assert s.edit.anchors[0].snapped is False and s.edit.anchors[0].wall == "outer"  # the player's word stays
    s.apply("add_key", {"t": 20.0})
    s.apply("move_anchor", {"t": 20.0, "x": 1.0, "y": 40.0, "snap": True, "snapM": 3.0})
    s.apply("wall_later", {"t": 20.0})
    assert not next(x for x in s.view()["anchors"] if x["t"] == 20.0)["askWall"]
    assert s.save_args()["anchors"][1].get("snapped") is True and "wall" not in s.save_args()["anchors"][1]


def test_help_me_place_it_asks_blind_one_moment_at_a_time():
    """Two good points per piece take a route from ~43 m to 4-6 m (outlook.md 4.1); the program's route is HIDDEN
    while a question is open, or the answer only repeats its guess (4.2)."""
    data = _data()
    s = _session(saved=RouteEdit(10.0, 10.0, 0.0, 1.0), showable=((0.0, 30.0),))
    assert s.view()["guide"]["canStart"] and not s.view()["guide"]["blind"]
    s.apply("guide_start")
    v = s.view()
    g = v["guide"]
    assert g["on"] and g["blind"] and 0.0 <= g["t"] <= 5.0 and "start" in g["why"]
    assert v["xs"] == [] and v["objects"] == [] and v["proposals"] == [] and v["placement"]["x0"] == 0.0
    assert g["from"] <= g["t"] <= g["to"] and g["to"] - g["from"] <= 2 * red.GUIDE_SCRUB_S

    def truth(t):
        x, y = float(np.interp(t, data.t, data.x)), float(np.interp(t, data.t, data.y))
        return red.similarity(x, y, dx=20.0, dy=15.0, dpsi=30.0, k=1.0, px=0.0, py=0.0)

    t1 = g["t"]
    s.apply("guide_answer", dict(zip(("x", "y"), truth(t1), strict=True)))
    a = s.edit.anchors[0]
    assert a.blind and a.source == "player" and a.t == t1
    assert s.view()["undoWords"] == f"Undo: say where you were at {red.fmt_t(t1)}"
    g = s.view()["guide"]
    assert "end" in g["why"] and "can still turn" in g["pieces"][0]
    t_end = g["t"]
    s.apply("guide_skip")  # "Not sure, another one": never asked again ...
    g = s.view()["guide"]
    assert abs(g["t"] - t_end) >= red.GUIDE_APART_S and g["canBack"]
    s.apply("guide_back")  # ... unless the player goes back to it
    assert s.view()["guide"]["t"] == t_end
    s.apply("guide_answer", dict(zip(("x", "y"), truth(s.guide_q.t), strict=True)))
    g = s.view()["guide"]
    assert g["enough"] and g["pieces"][0].startswith("Piece 1: within about")
    s.apply("guide_stop")
    v = s.view()
    assert not v["guide"]["blind"] and len(v["xs"]) == len(data.path)
    for t in (t1, s.edit.anchors[-1].t):  # the route went where the answers are
        assert math.dist(_at(v, t, data), truth(t)) < 1.0
    # moved later with the route shown: no longer blind (only blind keyframes may score the program)
    s.apply("move_anchor", {"t": t1, "x": a.x + 3.0, "y": a.y, "snap": False})
    assert s._anchor(s.state, t1).blind is False
    assert s.save_args()["anchors"][1].get("blind") is True and "blind" not in s.save_args()["anchors"][0]


def test_the_asker_answers_for_the_question_asked_and_nothing_left_means_good_enough():
    s = _session(saved=RouteEdit(10.0, 10.0, 0.0, 1.0), showable=((0.0, 30.0),), external_asker=True)
    s.apply("guide_start")
    assert s.view()["guide"]["wait"] and s.view()["guide"]["blind"] and s.view()["xs"] == []
    seq = s.guide_seq
    assert not s.set_question(seq - 1, red.Question(12.0, "old", 30.0))
    assert s.set_question(seq, red.Question(12.0, "Where the placements part most.", 30.0))
    g = s.view()["guide"]
    assert g["t"] == 12.0 and g["lead"] == "within about 30 m" and not g["enough"]
    s.apply("guide_answer", {"x": 50.0, "y": 40.0})
    assert s.set_question(s.guide_seq, None)  # ask_next has nothing that would help
    g = s.view()["guide"]
    assert g["end"] == "good" and not g["blind"]
    s.apply("guide_start")
    s.set_question(s.guide_seq, red.Question(50.0, "outside the picture", 9.0))  # not showable: the page's own order
    assert 0.0 <= s.view()["guide"]["t"] <= 30.0


def test_no_picture_no_questions_and_the_counted_yaw_drops_the_hook():
    s = _session(saved=RouteEdit(10.0, 10.0, 0.0, 1.0))
    s.apply("guide_start")
    assert not s.guide_on and "no picture" in s.view()["message"]
    t = np.arange(0.0, 10.0, 0.1)
    cam = (t * 50.0) % 360.0  # 50 deg/s, wrapping
    d = SimpleNamespace(t=t, cam=cam, statuses=[(0.0, "healthy"), (4.0, "hooked"), (6.0, "healthy")])
    yaw = red._counted_yaw(d, np.array([0.0, 4.0, 6.0, 9.9]))
    # the live rule (camera_owner.camera_counts, review 11): a step is charged to the status at its END, so the step
    # that ends at 4.0 s is the hook's and the one that ends at 6.0 s the player's again
    assert yaw is not None and yaw[1] == pytest.approx(195.0, abs=1.0)
    assert yaw[2] == pytest.approx(yaw[1] + 5.0, abs=1.0)  # the hooked camera's turns are not the player's
    assert yaw[3] - yaw[2] == pytest.approx(195.0, abs=1.0)  # signed, unwrapped past 360
    frames = [(0, 0, 10**9 + int(v * 1e9)) for v in (*np.arange(0, 5, 0.1), *np.arange(8, 12, 0.1))]
    assert red.showable_from(SimpleNamespace(frames=frames, start_ns=10**9)) == ((0.0, 4.9), (8.0, 11.9))


def test_a_guess_is_one_calm_line_until_the_player_touches_a_piece_then_only_its_issues_worst_first():
    """Coordinator, after the renders: a guess opened with four warnings nobody had earned."""
    data = _data(carry=(12.0, 15.0), stops=((3.0, 2.0, "exit_gate"), (30.0, 2.0, "exit_gate")))
    s = _session(data)  # nobody placed it: it opens where it starts (a guess)
    s.set_opening(RouteEdit(80.0, 70.0, 0.0, 1.0))  # half of it off the map
    v = s.view()
    assert v["issues"] == [] and v["guessLine"].startswith("A guess. Put two or three keyframes on each piece")
    assert v["links"][0]["label"] == "Carried 3 s"  # no metres: the pieces lie where they happen to lie
    assert v["links"][0]["ok"] is True and v["links"][0]["known"] is False
    s.apply("add_key", {"t": 20.0})  # a keyframe in piece 2
    v = s.view()
    assert v["guessLine"] == "" and v["issues"] and {i["piece"] for i in v["issues"]} == {1}
    ranks = [red.ISSUE_RANK.get(i["kind"], 9) for i in v["issues"]]
    assert ranks == sorted(ranks)
    s.apply("add_key", {"t": 5.0})  # and one in piece 1: now the carry's metres mean something
    lk = s.view()["links"][0]
    assert lk["known"] is True and lk["label"].startswith("Carried 3 s · ") and lk["label"].endswith(" m")
    s.apply("undo")
    s.apply("undo")
    s.apply(
        "transform", {"target": "route", "dx": 5.0, "dy": 0.0}
    )  # the whole route moved by hand: all of it is theirs
    v = s.view()
    assert v["guessLine"] == "" and v["touched"] == [-1] and v["issues"]


def test_the_route_input_says_when_it_may_leave_the_map_and_whether_the_trial_was_escaped():
    data = _data()
    data.statuses = [(0.5, "healthy"), (25.0, "escaped")]
    data.ticks = [{"t": 10.0, "kind": "gates_powered"}]
    data.counter = [(0.0, 5), (9.0, 0)]
    inp = red.input_from_playback(data)
    assert inp.escaped is True
    from deadbymapper.localization.exit_tail import exit_from_ticks

    assert inp.exit_t == exit_from_ticks(data.ticks, data.statuses, data.counter)


def test_the_placer_contract_is_called_with_exclude_and_a_type_error_is_not_swallowed(monkeypatch):
    """propose(inp, map, learned, edit, 5, exclude=) / ask_next(..., showable=, exclude=): a trial placed before may not
    vote for its own placement; another signature is a broken contract (logged, raised for tests)."""
    import sys
    import types

    seen = {}

    def propose(inp, mp, learned, edit, limit, *, exclude=None):
        seen["propose"] = (edit, limit, exclude)
        return []

    def ask_next(inp, mp, learned, edit, proposals, *, showable=(), exclude=None):
        seen["ask"] = exclude

    mod = types.ModuleType("deadbymapper.localization.route_autoplace")
    mod.propose, mod.ask_next = propose, ask_next
    monkeypatch.setitem(sys.modules, "deadbymapper.localization.route_autoplace", mod)
    import deadbymapper.localization as loc

    monkeypatch.setattr(loc, "route_autoplace", mod, raising=False)
    inp = red.input_from_playback(_data())
    assert red.placer_proposals(inp, None, {}, ("s", 7), strict=True) == ()
    assert seen["propose"] == (None, 5, ("s", 7))
    red.next_question(inp, None, {}, RouteEdit(0.0, 0.0, 0.0, 1.0), (), ((0.0, 9.0),), ("s", 7))
    assert seen["ask"] == ("s", 7)
    mod.propose = lambda inp, mp, learned, edit=None, limit=5: []  # the old signature: no exclude
    with pytest.raises(TypeError):
        red.placer_proposals(inp, None, {}, ("s", 7), strict=True)


def test_the_real_placer_takes_the_contract():
    """Once lane placer is merged: its propose / ask_next take exactly what the page passes (no silent fallback)."""
    ap = pytest.importorskip("deadbymapper.localization.route_autoplace")
    import inspect

    assert "exclude" in inspect.signature(ap.propose).parameters
    assert {"showable", "exclude"} <= set(inspect.signature(ap.ask_next).parameters)


def test_dragging_one_generator_bends_its_neighbourhood_only():
    """The solver (lane solver) bends through keyframes; one moved generator must not carry its whole piece along: the
    stops next to it and the piece's ends are held where they were drawn."""
    data = _data(stops=((20.0, 3.0, "generator"), (40.0, 3.0, "generator")))
    s = _session(data, saved=RouteEdit(10.0, 10.0, 0.0, 1.0))
    v0 = s.view()
    g = v0["objects"][0]
    s.apply("begin", {"words": "move generator 1"})
    s.apply("object_move", {"t": g["id"], "x": g["x"] + 6.0, "y": g["y"] + 4.0})
    s.apply("end", {})
    v1 = s.view()
    moved = np.hypot(np.subtract(v1["xs"], v0["xs"]), np.subtract(v1["ys"], v0["ys"]))
    drag = math.hypot(6.0, 4.0)
    i_gen = int(np.searchsorted([p[2] for p in data.path], g["id"]))
    assert moved[i_gen] > 0.5 * drag  # the generator's own stretch follows the hand
    assert moved[0] < 0.3 * drag and moved[-1] < 0.3 * drag  # the rest stays where it was
    assert s.view()["undoWords"].startswith("Undo: move generator")
    s.apply("undo")
    assert s.view()["xs"] == v0["xs"]  # the holds go with the gesture


def test_strain_is_shown_only_clearly_above_one_and_a_whole_piece_says_where_a_keyframe_would_settle_it():
    data = _data()
    inp = red.input_from_playback(data)
    n = len(inp.t)
    calm = np.full(n, 0.9)
    assert red._stretches(calm, inp, []) == []  # at the limit of dead reckoning: nothing to say
    local = calm.copy()
    local[100:140] = 2.8
    (sx,) = red._stretches(local, inp, [])
    assert (sx["i0"], sx["i1"]) == (100, 139)
    assert sx["words"] == "Stretched 2.8 × more than walking explains: one more keyframe here would settle it."
    whole = np.full(n, 2.8)  # the piece's size: where the keyframes are farthest apart
    t = inp.t
    (sx,) = red._stretches(whole, inp, [float(t[20]), float(t[60])])
    assert sx["t0"] == pytest.approx(float(t[60]), abs=0.2) and sx["t1"] == pytest.approx(float(t[-1]), abs=0.2)
    assert sx["words"].startswith("Piece 1 had to bend 2.8 × more than walking explains: one more keyframe between")


def test_the_same_strain_on_every_piece_is_the_size_said_once_not_a_place():
    data = _data(carry=(12.0, 15.0))
    inp = red.input_from_playback(data)
    alike = np.full(len(inp.t), 2.8)
    line = red.size_strain(alike, inp, {"length": 1.53})  # Coal Tower: drawn 1.53 x what the walking explains
    assert line.startswith("This trial's route is drawn 53 % too large for its walking")
    assert red.size_strain(alike, inp, {"length": 0.8}).startswith("This trial's route is drawn 20 % too small")
    assert red.size_strain(alike, inp, {}).startswith("Every piece bends about the same")
    one = alike.copy()
    i0, i1 = inp.pieces[0]
    one[i0:i1] = 0.5  # only the second piece: that one is said, not the size
    assert red.size_strain(one, inp, {"length": 1.53}) == ""
    assert [sx["piece"] for sx in red._stretches(one, inp, [])] == [1]


def test_the_solver_scales_are_said_in_its_own_units():
    """route_solve's turn is k (heading error = k x counted turn, 0 = right) and its length is a size in walking
    units (walking = 1): k = 0.003 says nothing (it once said "100 % too large")."""
    assert red.scale_words({"turn": 0.003, "length": 1.01}) == ""
    assert red.scale_words({"turn": 0.05}) == "This trial's turns were counted 5 % too small."
    assert red.scale_words({"turn": -0.05, "length": 1.25}) == (
        "This trial's turns were counted 5 % too large, its distances 25 % too short."
    )


def test_a_saved_route_opens_as_saved_even_when_its_keyframes_would_size_it():
    """Coal Tower (2026-12-16): the saved placement had scale 1.0 and keyframes that tell 1.53; opening it resized it
    and it said "Changed - not saved" before anybody touched it. The size follows keyframes only after a change."""
    data = _data()
    probe = _session(saved=RouteEdit(10.0, 10.0, 0.0, 1.0))
    (ax, ay), (bx, by) = _at(probe.view(), 2.0, data), _at(probe.view(), 20.0, data)
    keys = (
        Anchor(2.0, "point", ax, ay, 1.0, source="player"),
        Anchor(20.0, "point", ax + 1.5 * (bx - ax), ay + 1.5 * (by - ay), 1.0, source="player"),
    )
    saved = RouteEdit(10.0, 10.0, 0.0, 1.0, anchors=keys)
    s = _session(saved=saved)
    v = s.view()
    assert not v["dirty"] and v["placement"]["scale"] == 1.0 and v["autoSize"] is False
    s.apply("reset", {"target": "route"})
    assert not s.view()["dirty"]


def test_share_words_never_overclaim():
    """Lane placer round 2, calibrated shares on 600 cases: below 0.2 right 3 %, 0.2-0.5 31 %, 0.5-0.8 75 %, 0.8 and
    more 51 %: two words, never "likely" or "sure"; "fits your keyframes" only as a measured fact."""
    assert [red.share_word(x) for x in (0.95, 0.8, 0.5, 0.49, 0.1)] == ["a guess"] * 3 + ["a wild guess"] * 2
    assert red.share_word(0.1, 1.2) == "fits your keyframes within 2 m" and red.share_word(0.9, 8.0) == "a guess"
    words = " ".join(red.share_word(x / 20, f) for x in range(21) for f in (None, 0.5, 9.0))
    assert "sure" not in words and "likely" not in words


def test_a_guess_that_passes_through_the_players_keyframes_says_so_as_a_fact():
    s = _session()
    key = Anchor(5.0, "point", 40.0, 30.0)
    s.apply("add_key", {"t": 5.0})
    far = Proposal(RouteEdit(70.0, 40.0, 90.0, 1.0, (key,)), 0.9)
    s.set_proposals((far,))
    fit = s.proposal_fit[0]
    assert fit is not None
    word = s.view()["proposals"][0]["word"]
    assert word == (f"fits your keyframes within {max(1, math.ceil(fit))} m" if fit <= red.FITS_KEYS_M else "a guess")


_LATE = (Proposal(RouteEdit(70.0, 40.0, 90.0), 0.85), Proposal(RouteEdit(20.0, 20.0, 0.0), 0.1))


def test_a_late_placement_lands_by_itself_only_on_an_untouched_route_with_nothing_to_undo():
    s = _session()
    s.looking = True
    assert s.view()["guessLine"] == red.LOOKING_LINE  # one calm line while it is worked out
    assert s.set_proposals(_LATE) is True
    s.looking = False
    v = s.view()
    assert v["origin"] == "proposal" and v["placement"]["x0"] == 70.0 and v["fitSeq"] == 1
    assert s.undo_stack == [] and not v["canUndo"] and not v["dirty"]
    # ... and our own guess is not saved with one click: the player changes it or vouches for it
    assert v["canSave"] is False and v["canAccept"] is True
    s.apply("accept")
    v = s.view()
    assert v["canSave"] is True and v["canAccept"] is False and s.undo_stack == []


@pytest.mark.parametrize("first", ["touch", "add_key", "guide_start", "transform"])
def test_a_late_placement_after_any_interaction_only_fills_the_cards(first):
    s = _session()
    before = s.edit
    args = (
        {"t": 5.0} if first == "add_key" else {"target": "route", "dx": 0.0, "dy": 0.0} if first == "transform" else {}
    )
    s.apply(first, args)
    moved = s.edit
    assert s.set_proposals(_LATE) is False
    v = s.view()
    assert (s.edit.x0, s.edit.y0, s.edit.psi) == (moved.x0, moved.y0, moved.psi) and v["fitSeq"] == 0
    assert len(v["proposals"]) == 2 and v["origin"] != "proposal"
    assert (before.x0, before.y0) == (moved.x0, moved.y0) or first == "transform"


def test_a_late_placement_in_the_middle_of_a_drag_moves_nothing():
    s = _session()
    s.apply("begin", {"words": "move the whole route"})
    s.apply(
        "transform",
        {"target": "route", "rel": "gesture", "dx": 4.0, "dy": 0.0, "dpsi": 0.0, "k": 1.0, "px": 0.0, "py": 0.0},
    )
    mid = s.edit
    assert s.set_proposals(_LATE) is False and s.edit == mid
    s.apply(
        "transform",
        {"target": "route", "rel": "gesture", "dx": 8.0, "dy": 0.0, "dpsi": 0.0, "k": 1.0, "px": 0.0, "py": 0.0},
    )
    s.apply("end")
    assert s.edit.x0 == pytest.approx(mid.x0 + 4.0) and s.view()["undoWords"] == "Undo: move the whole route"
    assert s.view()["canSave"] is True  # a change of the player's may be saved


def test_placements_that_agree_do_not_end_the_questions_while_a_piece_has_no_point_of_the_players():
    """ask_next says None when the automatic placements agree; that does not make them right (shares under 0.5 on
    real trials): a piece the player has not placed is still asked, in the page's own order."""
    s = _session(saved=RouteEdit(10.0, 10.0, 0.0, 1.0), showable=((0.0, 30.0),), external_asker=True)
    s.apply("guide_start")
    assert s.set_question(s.guide_seq, None)
    g = s.view()["guide"]
    assert g["end"] != "good" and g["t"] >= 0.0 and g["blind"]


def test_a_guesss_own_points_are_not_keyframes_and_the_players_word_replaces_one():
    auto = tuple(Anchor(float(t), "point", 10.0 + t, 20.0, 4.0, None, "auto") for t in (5.0, 12.0, 20.0, 28.0))
    s = _session()
    assert s.set_proposals((Proposal(RouteEdit(30.0, 20.0, 0.0, 1.0, anchors=auto), 0.3),))
    v = s.view()
    autos = [a for a in v["anchors"] if a["source"] == "auto"]
    assert autos and all(a["hidden"] for a in autos) and v["playerKeys"] == 0
    t = autos[0]["t"]
    s.apply("add_key", {"t": t})  # on the guess's own point: the player's keyframe replaces it
    assert [a.source for a in s.edit.anchors if abs(a.t - t) < 0.01] == [red.DRAFT]


# ---- a guess never argues with the player (lead, 2026-12-16: 30 hidden points held a wrong guess 150 m off two perfect
# keyframes on a 300 m piece, strain 0.6, no warning)
def _wander(carry: tuple[float, float] | None = None):
    rng = np.random.default_rng(3)
    n = 1200
    t = np.arange(n) * 0.25
    h = np.cumsum(rng.normal(0, 4, n))
    x, y = np.cumsum(np.sin(np.radians(h))), np.cumsum(-np.cos(np.radians(h)))
    gaps = (re_.Gap(carry[0], carry[1], "carry", 200.0),) if carry else ()  # far from its limit
    return re_.RouteInput(t, x, y, np.arange(n) * 1.0, gaps)


def _turned(inp, psi, x0, y0):
    c, s = math.cos(math.radians(psi)), math.sin(math.radians(psi))
    return c * inp.x - s * inp.y + x0, s * inp.x + c * inp.y + y0


_BIG = np.array([(-600, -600), (900, -600), (900, 900), (-600, 900)], float)


def _wrong_guess(inp):
    gx, gy = _turned(inp, 25, 80, 20)
    idx = np.linspace(60, len(inp.t) - 60, 30).astype(int)
    auto = tuple(Anchor(round(float(inp.t[i]), 2), "point", float(gx[i]), float(gy[i]), 4.0, None, "auto") for i in idx)
    s = red.EditSession("w#0", inp, True, _BIG, None, origin="centre")
    assert s.set_proposals((Proposal(RouteEdit(80.0, 20.0, 25.0, 1.0, auto), 0.3),))
    return s


@pytest.mark.parametrize("k", [2, 3])
def test_two_keyframes_at_the_truth_win_over_a_wrong_guess(k):
    inp = _wander()
    s = _wrong_guess(inp)
    tx, ty = _turned(inp, 0, 50, 50)
    for i in (100, 600, 1100) if k == 3 else (400, 800):
        t = round(float(inp.t[i]), 2)
        s.apply("add_key", {"t": t})
        s.apply("move_anchor", {"t": t, "x": float(tx[i]), "y": float(ty[i]), "snap": False})
    sol = s.solved()
    assert float(np.median(np.hypot(sol.x - tx, sol.y - ty))) < 1.0  # 150 m before


def test_keyframes_where_the_route_is_drawn_move_nothing():
    inp = _wander(carry=(140.0, 150.0))
    s = _wrong_guess(inp)
    first = s.solved()
    for t in (40.0, 100.0, 200.0):  # 1, 2 (piece 1), 3 (one in piece 2)
        s.apply("add_key", {"t": t})
        sol = s.solved()
        assert float(np.max(np.hypot(sol.x - first.x, sol.y - first.y))) <= 0.5, t


def test_the_only_keyframe_of_a_piece_dragged_10_m_moves_that_piece_10_m_and_nothing_else():
    inp = _wander(carry=(140.0, 150.0))
    s = _wrong_guess(inp)
    (a0, a1), (b0, b1) = inp.pieces
    s.apply("add_key", {"t": 200.0})
    before = s.solved()
    k = next(a for a in s.edit.anchors if a.source == red.DRAFT)
    s.apply("move_anchor", {"t": k.t, "x": k.x + 10.0, "y": k.y, "snap": False})
    sol = s.solved()
    dx, dy = sol.x[b0:b1] - before.x[b0:b1], sol.y[b0:b1] - before.y[b0:b1]
    assert np.allclose(dx, 10.0, atol=0.5) and np.allclose(dy, 0.0, atol=0.5)  # translated, its turn unchanged
    assert float(np.max(np.hypot(sol.x[a0:a1] - before.x[a0:a1], sol.y[a0:a1] - before.y[a0:a1]))) <= 0.5


def test_removing_a_keyframe_or_undo_gives_the_state_before():
    inp = _wander(carry=(140.0, 150.0))
    s = _wrong_guess(inp)
    first = s.solved()
    s.apply("add_key", {"t": 200.0})
    k = next(a for a in s.edit.anchors if a.source == red.DRAFT)
    s.apply("move_anchor", {"t": k.t, "x": k.x + 25.0, "y": k.y - 10.0, "snap": False})
    s.apply("delete_anchor", {"t": k.t})
    assert np.array_equal(s.solved().x, first.x) and np.array_equal(s.solved().y, first.y)
    s.apply("undo")
    s.apply("undo")
    s.apply("undo")
    assert np.array_equal(s.solved().x, first.x) and not s.undo_stack


def test_holds_never_outvote_two_keyframes_after_many_generator_drags():
    """The page's holds (generator drags in a touched piece) are dropped in a piece the player has put two keyframes
    in, and never saved as the player's word (a hold on a stop must never be learned as an exact spot)."""
    inp = _wander()
    s = _wrong_guess(inp)
    tx, ty = _turned(inp, 0, 50, 50)
    st = s.state
    holds = tuple(
        Anchor(
            round(float(inp.t[i]), 2),
            "point",
            float(s.solved().x[i]),
            float(s.solved().y[i]),
            red.SIGMA_HOLD,
            None,
            red.HOLD,
        )
        for i in range(50, 1150, 60)
    )
    s.state = replace(st, edit=replace(st.edit, anchors=st.edit.anchors + holds), handles=frozenset(h.t for h in holds))
    s._cache = None
    for i in (400, 800):
        t = round(float(inp.t[i]), 2)
        s.apply("add_key", {"t": t})
        s.apply("move_anchor", {"t": t, "x": float(tx[i]), "y": float(ty[i]), "snap": False})
    sol = s.solved()
    assert float(np.median(np.hypot(sol.x - tx, sol.y - ty))) < 1.0
    saved = s.save_args()["anchors"]
    assert not any(a.get("source") == "player" for a in saved if round(a["t"], 2) in s.state.handles)


@pytest.mark.parametrize("per_piece", [2, 3])
def test_a_guess_of_the_right_shape_at_the_wrong_size_follows_the_keyframes_by_itself(per_piece):
    """The solver takes the size as given: the page fits it from the player's keyframes (auto size, switched on by the
    change that first lets two of them tell it). Right shape, 1.3 x too large, three pieces: after the last keyframe the
    route is where the keyframes say, nothing pressed."""
    rng = np.random.default_rng(3)
    n = 1200
    t = np.arange(n) * 0.25
    h = np.cumsum(rng.normal(0, 4, n))
    x, y = np.cumsum(np.sin(np.radians(h))), np.cumsum(-np.cos(np.radians(h)))
    gaps = (re_.Gap(95.0, 100.0, "carry", 40.0), re_.Gap(195.0, 200.0, "carry", 40.0))
    inp = re_.RouteInput(t, x, y, np.arange(n) * 1.0, gaps)
    assert len(inp.pieces) == 3
    tx, ty = _turned(inp, 10, 300, 300)  # the truth at size 1
    gx, gy = 1.3 * (tx - 300) + 300, 1.3 * (ty - 300) + 300  # the guess: right shape, 1.3 x
    idx = np.linspace(20, n - 20, 30).astype(int)
    auto = tuple(Anchor(round(float(t[i]), 2), "point", float(gx[i]), float(gy[i]), 4.0, None, "auto") for i in idx)
    s = red.EditSession("z#0", inp, True, _BIG, None, origin="centre")
    assert s.set_proposals((Proposal(RouteEdit(300.0, 300.0, 10.0, 1.3, auto), 0.3),))
    for i0, i1 in inp.pieces:
        for f in np.linspace(0.15, 0.85, per_piece):
            i = int(i0 + f * (i1 - 1 - i0))
            k = round(float(t[i]), 2)
            s.apply("add_key", {"t": k})
            s.apply("move_anchor", {"t": k, "x": float(tx[i]), "y": float(ty[i]), "snap": False})
    sol = s.solved()
    assert s.state.auto_size and abs(s.edit.scale - 1.0) < 0.01
    assert float(np.median(np.hypot(sol.x - tx, sol.y - ty))) < 1.0


# ---- review 13: whose word an anchor is (player / hold / draft / auto)
def test_a_generator_drag_holds_its_neighbours_as_the_pages_holds_never_as_the_players_word():
    data = _data(stops=((20.0, 3.0, "generator"), (40.0, 3.0, "generator")))
    s = _session(data, saved=RouteEdit(10.0, 10.0, 0.0, 1.0))
    g = s.view()["objects"][0]
    s.apply("object_move", {"t": g["id"], "x": g["x"] + 6.0, "y": g["y"] + 4.0})
    holds = [a for a in s.edit.anchors if a.t in s.state.handles]
    assert holds and all(a.source == red.HOLD for a in holds)
    saved = s.save_args()
    by_source = {}
    for a in saved["anchors"]:
        by_source.setdefault(a.get("source", "player"), []).append(a["t"])
    assert len(by_source[red.PLAYER]) == 1 and len(by_source[red.HOLD]) == len(holds)
    assert [p.t for p in saved["pins"]] == by_source[red.PLAYER]  # older apps: only the player's own exact word
    back = red._state_of(red.edit_from_start(saved))  # read back: holds again, still nobody's word
    assert back.handles == s.state.handles and all(
        a.source == red.HOLD for a in back.edit.anchors if a.t in back.handles
    )


def test_a_pin_for_older_apps_only_for_the_players_exact_word():
    ok = Anchor(20.0, "generator", 1.0, 2.0, red.SIGMA_OBJECT)
    assert red._old_pin_ok(ok)
    assert not red._old_pin_ok(replace(ok, sigma_m=red.SIGMA_ABOUT))
    assert not red._old_pin_ok(replace(ok, source=red.HOLD)) and not red._old_pin_ok(replace(ok, source=red.DRAFT))


def test_i_was_here_is_a_draft_until_moved_locked_or_confirmed():
    s = _session(saved=RouteEdit(10.0, 10.0, 0.0, 1.0))
    for t in (5.0, 12.0, 20.0):
        s.apply("add_key", {"t": t})
    assert all(a.source == red.DRAFT for a in s.edit.anchors)
    v = s.view()
    assert all(a["draft"] for a in v["anchors"]) and v["playerKeys"] == 0
    a5 = s._anchor(s.state, 5.0)
    s.apply("move_anchor", {"t": 5.0, "x": a5.x + 3.0, "y": a5.y, "snap": False})
    s.apply("set_anchor", {"t": 12.0, "locked": True})
    s.apply("set_anchor", {"t": 20.0, "confirm": True})
    assert [a.source for a in s.edit.anchors] == [red.PLAYER] * 3
    assert s.view()["undoWords"] == "Undo: confirm the keyframe at 0:20"
    s.apply("undo")
    assert s._anchor(s.state, 20.0).source == red.DRAFT


def test_this_is_right_on_an_untouched_guess_saves_whose_guess_it_was():
    auto = tuple(Anchor(float(t), "point", 10.0 + t, 20.0, 4.0, None, "auto") for t in (5.0, 12.0, 20.0, 28.0))
    s = _session()
    assert s.set_proposals((Proposal(RouteEdit(30.0, 20.0, 0.0, 1.0, anchors=auto), 0.3),))
    assert not s.can_save
    s.apply("accept", {})
    assert s.can_save and s.save_args()["origin"] == "proposal"


def _ask_case():
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from test_route_autoplace import GENS, TRUTH, lmap, turned, walk

    t, x, y, length = walk(TRUTH)
    rx, ry = turned(x - x[0], y - y[0], 130.0)
    stops = []
    for gx, gy in GENS:
        i = int(np.argmin(np.hypot(x - gx, y - gy)))
        stops.append((float(t[i]), float(t[i]) + 10.0, "generator"))
    return re_.RouteInput(t, rx, ry, length, (), tuple(stops)), lmap(), ((0.0, float(t[-1])),)


def test_help_me_place_it_gets_a_question_from_the_real_asker():
    """Review 13: the windows went to ask_next as a tuple, it called showable(t), the TypeError was swallowed and
    the page said "good" without ever asking."""
    inp, mp, win = _ask_case()
    q = red.next_question(inp, mp, [], RouteEdit(), (), win, None)
    assert isinstance(q, red.Question) and red._in_windows(q.t, win)


def test_an_asker_that_fails_is_logged_and_the_page_hears_it(monkeypatch, caplog):
    from deadbymapper.localization import route_autoplace

    def boom(*a, **k):
        raise RuntimeError("asker broke")

    monkeypatch.setattr(route_autoplace, "ask_next", boom)
    inp, mp, win = _ask_case()
    job = red.QuestionJob()
    with caplog.at_level("ERROR"):
        job.run("k", 3, inp, mp, [], RouteEdit(), (), win, None)
    assert job.take() == ("k", 3, None, False)
    assert "choosing the next question failed" in caplog.text and "asker broke" in caplog.text


def test_a_piece_the_solver_could_not_bend_is_said_like_a_keyframe_conflict(monkeypatch):
    s = _session(saved=RouteEdit(10.0, 10.0, 0.0, 1.0))
    real = red.re_.solve

    def rigid(inp, edit, outline=None, warm=None):
        sol = real(inp, edit, outline)
        text = "This piece could not bend to its keyframes; it is shown placed as a whole."
        return replace(sol, issues=(*sol.issues, re_.Issue(12.0, "rigid_fallback", text)))

    monkeypatch.setattr(red.re_, "solve", rigid)
    s._cache = None
    got = [i for i in s.view()["issues"] if i["kind"] == "rigid_fallback"]
    assert len(got) == 1 and got[0]["text"].startswith("This piece could not bend")
    assert got[0]["action"]["label"] == "Look at it" and got[0]["action"]["seek"] == 12.0


def _guess_case():
    auto = tuple(Anchor(float(t), "point", 10.0 + t, 20.0, 4.0, None, "auto") for t in (5.0, 12.0, 20.0, 28.0))
    far = tuple(replace(a, x=a.x + 25.0, y=a.y + 15.0) for a in auto)
    two = (
        Proposal(RouteEdit(30.0, 20.0, 0.0, 1.0, anchors=auto), 0.3),
        Proposal(RouteEdit(55.0, 35.0, 0.0, 1.0, anchors=far), 0.2),
    )
    s = _session()
    assert s.set_proposals(two)
    return s


def test_no_click_turns_a_guess_into_the_players_word():
    """Review 13, second pass: "I was here" without moving it, or choosing guess 2, saved the program's own placement
    at the player's full weight, and nothing in the label said so."""
    s = _guess_case()
    s.apply("accept", {})
    s.apply("add_key", {"t": 12.0})
    assert s.dirty and s.save_args()["origin"] == "proposal"
    s.apply("add_key", {"t": 25.0})
    s.apply("best_fit", {})  # nothing of the player's to fit to: refused, the route stays
    assert s.message and s.save_args()["origin"] == "proposal"
    s = _guess_case()
    s.apply("proposal", {"i": 1})
    assert s.can_save and s.save_args()["origin"] == "proposal"
    assert red.save_args_of_draft(red.draft_of(s))["origin"] == "proposal"


def test_a_saved_guess_opened_again_stays_a_guess_until_something_is_moved():
    s = _guess_case()
    s.apply("accept", {})
    edit = s.edit
    s.mark_saved()
    assert s.saved_guess
    again = red.EditSession(s.key, s.inp, True, s.outline, edit, origin="placed", saved_guess=True)
    again.apply("add_key", {"t": 12.0})
    assert again.save_args()["origin"] == "proposal"
    key = next(a for a in again.edit.anchors if a.source == "draft")
    again.apply("move_anchor", {"t": key.t, "x": key.x + 9.0, "y": key.y, "snap": False})
    assert any(a.source == "player" for a in again.edit.anchors), again.message
    assert "origin" not in again.save_args()
    again.mark_saved()
    assert not again.saved_guess


def test_a_guess_moved_as_a_whole_is_the_players():
    s = _guess_case()
    s.apply("transform", {"target": "route", "dx": 12.0})
    assert s.dirty, s.message
    assert "origin" not in s.save_args()


def test_an_older_save_of_a_route_never_lands_after_a_newer_one():
    from deadbymapper.ui.views.routes import RoutesJob

    job, wrote = RoutesJob(None, None), []
    a, b = job.next_seq(), job.next_seq()
    job.run(lambda: wrote.append("new"), "s#0", b)
    job.run(lambda: wrote.append("old"), "s#0", a)
    job.run(lambda: wrote.append("other"), "s#1", a)
    assert wrote == ["new", "other"] and job.take_saves() == [("s#0", True), ("s#0", True), ("s#1", True)]


def test_a_guess_chosen_before_the_placer_was_ready_is_still_a_guess():
    """The cards are replaced when the automatic placement arrives 0.5-3 s later; the one chosen is still ours."""
    s = _guess_case()
    s.apply("proposal", {"i": 1})
    s.set_proposals((Proposal(RouteEdit(90.0, 10.0, 70.0), 0.4),))
    assert s.edit.x0 == 55.0 and s.save_args()["origin"] == "proposal"
