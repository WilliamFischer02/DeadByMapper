"""Watching back (ui/playback.py ``hidden_spans``): a stretch without picture is said in words, and the words must be
TRUE for each case (review of M19): a segment deleted for space is not "never recorded", and the picture hidden after
the player's own death is not "a menu"."""

from __future__ import annotations

S = 1_000_000_000
START = 100 * S
END = START + 300 * S


def _frames(t0_s: float, t1_s: float, seg: int = 0, fps: float = 1.0) -> list[tuple[int, int, int]]:
    n = int((t1_s - t0_s) * fps)
    return [(seg, i, START + int((t0_s + i / fps) * S)) for i in range(n)]


def _state(t_s: float, state: str) -> dict:
    return {"kind": "state", "t_ns": START + int(t_s * S), "state": state, "conf": 0.9}


def _spans(frames, windows, recorded=None, timeline=None):
    from deadbymapper.ui.playback import hidden_spans

    return hidden_spans(frames, windows, START, END, recorded=recorded, timeline=timeline)


WHOLE = [(START, END - 4 * S)]


def test_a_segment_deleted_for_space_says_so_and_never_recorded_says_that():
    recorded = _frames(0, 100, 0) + _frames(100, 200, 1) + _frames(240, 296, 2)  # nothing at all 200-240 s
    kept = _frames(0, 100, 0) + _frames(240, 296, 2)  # segment 1 pruned
    spans = _spans(kept, WHOLE, recorded=recorded, timeline=[_state(0, "in_match")])
    assert [(s["why"], round(s["t1"])) for s in spans] == [("pruned", 199), ("missing", 240)]
    assert spans[0]["line"] == "Picture deleted to stay within the footage budget, until 3:19"
    assert spans[1]["line"] == "No picture was recorded until 4:00"


def test_hidden_after_the_own_death_is_not_called_a_menu():
    timeline = [
        _state(0, "in_match"),
        {"kind": "status", "t_ns": START + 200 * S, "status": "dead", "conf": 0.9},
        _state(205, "post_match"),
    ]
    frames = _frames(0, 197)
    spans = _spans(frames, [(START, START + 197 * S)], recorded=frames, timeline=timeline)
    assert len(spans) == 1 and spans[0]["why"] == "private"
    assert spans[0]["line"] == "Picture hidden to the end: after your death the screen shows other players"


def test_an_esc_menu_and_the_results_screen_each_get_their_own_words():
    timeline = [_state(0, "in_match"), _state(120, "menu"), _state(150, "in_match"), _state(290, "post_match")]
    frames = _frames(0, 117) + _frames(153, 287)
    windows = [(START, START + 117 * S), (START + 153 * S, START + 287 * S)]
    spans = _spans(frames, windows, recorded=frames, timeline=timeline)
    assert [s["line"] for s in spans] == [
        "Picture hidden until 2:33: a menu was on screen, which can show other players' names",
        "Picture hidden to the end: the results screen shows other players' names",
    ]


def test_a_hidden_stretch_nothing_explains_says_it_is_not_certain():
    frames = _frames(0, 100)
    spans = _spans(frames, [(START, START + 100 * S)], recorded=frames, timeline=[_state(0, "in_match")])
    assert spans[-1]["line"] == "Picture hidden to the end: where your own trial picture ends is not certain"
