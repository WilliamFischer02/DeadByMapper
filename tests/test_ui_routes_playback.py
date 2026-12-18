"""Routes page, round 6 (m11/routes-playback): watching a trial back while placing its route.

The owner's words: "while watching back a trial I should see the minimap with an indicator of the
player's position along the route based on the timecode of the video". So: the indicator's route index
follows the playback time (after a seek, at 4x), only frames of the TRIAL SPAN are ever decoded (lobby
and scoreboard frames show other players' names), a pruned video still opens, the placement check says
in one line how a placement sits, and the footage budget is saved by the app. Everything is synthesised
in code: a drawn video (flat colours, no game art), a walked track, marks in an events file."""

from __future__ import annotations

import json
import os
import shutil
import time

import numpy as np
import pytest

SID = "2026-12-01_120000"
START_NS = 1_000_000_000_000
DUR_S = 60.0
END_NS = START_NS + int(DUR_S * 1e9)
FPS = 15.0
PAD_S = 5.0  # video recorded before and after the trial (lobby / scoreboard): must never be played
TALLY_S = 1.0  # the trial span ENDS on the second reading of the scoreboard: its last second shows it
TALLY_NS = END_NS - int(TALLY_S * 1e9)  # first scoreboard reading (the timeline's post_match state)
SHOW_END_NS = TALLY_NS - 3_000_000_000  # playback.EDGE_BEFORE_S before it: the last frame that may be shown
IN_SPAN_BGR = (40, 160, 40)  # what a trial frame looks like in the synthetic video
OUT_SPAN_BGR = (0, 0, 220)  # ... and a lobby / scoreboard frame
DPC = 0.1
ARENA = "test_realm.test_arena"


# ---------------------------------------------------------------------------------------- fixtures
def _track_item() -> dict:
    """60 s walking forward at 20 Hz; the camera turns 90 degrees right between 30 and 31 s; carried
    40-45 s; one generator stop at 10-20 s, one exit-gate stop at 52 s."""
    from deadbymapper.localization.track import K_CONTROL, K_FWD, TrackSamples

    t_ms = np.arange(0, int(DUR_S * 1000) + 1, 50, dtype=np.int64)
    yaw = np.where(t_ms < 30_000, 0, np.where(t_ms < 31_000, (t_ms - 30_000) * 900 // 1000, 900)).astype(np.int64)
    keys = np.full(len(t_ms), K_CONTROL | K_FWD, dtype=np.int64)
    samples = TrackSamples(t_ms, yaw, keys)
    return {
        "kind": "track",
        "trial": 0,
        "map_id": ARENA,
        "start_ns": START_NS,
        "end_ns": END_NS,
        "duration_s": DUR_S,
        "hz": 20.0,
        "samples": samples.to_json(),
        "stops": [
            {"t0_s": 10.0, "t1_s": 20.0, "what": "generator", "conf": 0.9},
            {"t0_s": 52.0, "t1_s": 55.0, "what": "exit_gate", "conf": 0.9},
            {"t0_s": 25.0, "t1_s": 27.0, "what": "idle", "conf": 0.3},
        ],
        "statuses": [
            {"t_s": 1.0, "status": "healthy"},
            {"t_s": 40.0, "status": "carried"},
            {"t_s": 45.0, "status": "healthy"},
        ],
        "settings": "",
        "dpc_used": DPC,
        "dpc_source": "learned",
    }


def _write_knowledge(store) -> None:
    store.write_evidence("trial_tracks", SID, 3, [_track_item()])
    store.write_evidence(
        "trial_timeline",
        SID,
        3,
        [
            {"kind": "state", "t_ns": START_NS - 20_000_000_000, "state": "loading", "conf": 0.9},
            {"kind": "state", "t_ns": START_NS, "state": "in_match", "conf": 0.9},
            {"kind": "state", "t_ns": TALLY_NS, "state": "post_match", "conf": 0.9},
            {"kind": "gen_counter", "t_ns": START_NS + 2_000_000_000, "remaining": 5, "conf": 0.9},
            {"kind": "gen_counter", "t_ns": START_NS + 21_000_000_000, "remaining": 4, "conf": 0.9},
            {"kind": "cue", "t_ns": START_NS + 50_000_000_000, "cue": "exit_gates_powered", "conf": 0.7},
            {"kind": "gen_counter", "t_ns": START_NS - 9_000_000_000, "remaining": 3, "conf": 0.9},  # not this trial
        ],
    )


def _write_session(root, *, video: bool = True):
    """A session folder: events with three marks (one outside the trial) and, optionally, a video that
    starts 5 s before the trial and ends 5 s after it."""
    import cv2

    d = root / SID
    d.mkdir(parents=True, exist_ok=True)
    marks = [
        (START_NS - 2_000_000_000, "generator"),
        (START_NS + 12_000_000_000, "generator"),
        (START_NS + 53_000_000_000, "exit_gate"),
    ]
    with (d / "events.jsonl").open("w", encoding="utf-8") as fh:
        fh.write(
            json.dumps({"type": "ServiceHealth", "ts_ns": START_NS - 1, "service": "x", "status": "ok", "detail": ""})
            + "\n"
        )
        for ts, kind in marks:
            fh.write(json.dumps({"type": "UserMark", "ts_ns": ts, "kind": kind, "note": ""}) + "\n")
    if video:
        w, h = 64, 40
        writer = cv2.VideoWriter(str(d / "frames_000.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
        lines = []
        n = int((DUR_S + 2 * PAD_S) * FPS)
        for i in range(n):
            ts = START_NS - int(PAD_S * 1e9) + int(i * 1e9 / FPS)
            img = np.zeros((h, w, 3), np.uint8)
            img[:] = IN_SPAN_BGR if START_NS <= ts < TALLY_NS else OUT_SPAN_BGR
            writer.write(img)
            lines.append(f"0,{i},{ts}")
        writer.release()
        (d / "frames.idx").write_text("\n".join(lines) + "\n", encoding="ascii")
    return d


@pytest.fixture
def store(tmp_path):
    from deadbymapper.learning.store import KnowledgeStore

    s = KnowledgeStore(tmp_path / "knowledge")
    _write_knowledge(s)
    return s


# ---------------------------------------------------------------------------------------- pure
def test_the_indicator_index_follows_the_time_and_hides_a_heading_that_is_not_the_players(store, tmp_path):
    from deadbymapper.ui.playback import cursor_at, load_playback

    _write_session(tmp_path / "rec", video=False)
    data = load_playback(store, tmp_path / "rec", SID, 0)
    pt = data.path_t
    assert len(data.path) > 20 and pt[0] == 0.0 and abs(pt[-1] - DUR_S) < 0.1
    for t in (0.0, 3.3, 10.0, 29.9, 35.0, 59.0):
        c = cursor_at(data, t, pt)
        assert pt[c["i"]] <= t + 1e-6 and (c["i"] == len(pt) - 1 or pt[c["i"] + 1] > t)  # the walked part ends here
    early, late = cursor_at(data, 10.0), cursor_at(data, 35.0)
    assert early["heading"] == 0.0 and late["heading"] == 90.0  # the camera's heading in the route frame
    assert early["y"] < 0 and abs(early["x"]) < 0.01  # walked "up" first ...
    carried = cursor_at(data, 42.0)
    assert carried["heading"] == -1.0 and carried["note"] == "Carried"  # ... never a guessed heading
    assert cursor_at(data, -5)["t"] == 0.0 and cursor_at(data, 999)["t"] == DUR_S  # clamped to the trial


def test_the_timeline_holds_marks_stops_spans_and_cues_of_this_trial_only(store, tmp_path):
    from deadbymapper.ui.playback import load_playback, playback_view, step_target

    _write_session(tmp_path / "rec", video=False)
    data = load_playback(store, tmp_path / "rec", SID, 0)
    kinds = [(round(k["t"]), k["kind"]) for k in data.ticks]
    assert (10, "stop_generator") in kinds and (52, "stop_exit_gate") in kinds
    assert (12, "mark_generator") in kinds and (53, "mark_exit_gate") in kinds
    assert all(k["t"] >= 0 for k in data.ticks)  # the mark from the lobby is not part of the trial
    assert (21, "gen_done") in kinds and (50, "gates_powered") in kinds
    assert not any(k == "stop_idle" for _t, k in kinds)
    assert data.spans == [{"t0": 40.0, "t1": 45.0, "kind": "carried", "label": "Carried"}]
    assert data.stops[0]["n"] == 1 and data.stops[0]["label"] == "Generator · 10 s"
    assert step_target(data.ticks, 11.0, 1) == pytest.approx(12.0)
    assert step_target(data.ticks, 12.2, -1) == pytest.approx(10.0)  # one just behind the playhead is skipped
    v = playback_view(data)
    assert (
        v["state"] == "ready" and v["hasVideo"] is False and v["videoNote"] == "No video was recorded for this trial."
    )
    shutil.rmtree(tmp_path / "rec" / SID)  # the whole session folder is gone: the route still opens
    gone = playback_view(load_playback(store, tmp_path / "rec", SID, 0))
    assert gone["state"] == "ready" and "gone" in gone["videoNote"]
    assert all(type(p["t"]) is float for p in v["path"])


def test_only_frames_inside_the_trial_span_are_ever_offered(store, tmp_path):
    from deadbymapper.recording.media import read_frames_index
    from deadbymapper.ui.playback import in_span_frames, load_playback

    d = _write_session(tmp_path / "rec")
    everything = read_frames_index(d)
    data = load_playback(store, tmp_path / "rec", SID, 0)
    assert len(everything) > len(data.frames) > 0
    # the span's own last second is the scoreboard (two end readings): the picture ends well before it
    assert all(START_NS <= f[2] <= SHOW_END_NS for f in data.frames)
    assert in_span_frames(everything, START_NS, SHOW_END_NS) == data.frames
    assert (data.frame_w, data.frame_h) == (64, 40) and data.video_note == ""
    assert data.name_mask  # and the name column is blacked out again on every frame shown


def test_the_trial_picture_ends_before_the_scoreboard_the_builder_saw(tmp_path):
    """Review 10: the pipeline ends a trial on the SECOND end reading, so the trial span's end is a
    frame already read as the scoreboard, and the unreadable frames between the two readings (the
    fade) are inside the span too. Built with the real TimelineBuilder, none of them may be shown."""
    from types import SimpleNamespace

    from deadbymapper.perception.pipeline import FrameResult
    from deadbymapper.perception.state_classifier import ScreenReading
    from deadbymapper.perception.timeline import TimelineBuilder
    from deadbymapper.ui.playback import frames_in_windows, safe_video_windows

    step = 500_000_000
    seq = [("loading", False)] * 4 + [("in_match", True)] * 200
    seq += [("tally", True), ("unknown", True), ("unknown", True), ("tally", False)] + [("tally", False)] * 4
    pipe = SimpleNamespace(trial_start_ns=None, title=SimpleNamespace(reads=[]), heart=None)
    tb = TimelineBuilder()
    stamped = []
    for n, (label, in_trial) in enumerate(seq):
        ts = START_NS + n * step
        stamped.append((ts, label))
        tb.feed(
            FrameResult(reading=ScreenReading(ts_ns=ts, label=label, confidence=0.9), events=[], in_trial=in_trial),
            pipe,
        )
    items = tb.finish()
    trial = next(i for i in items if i["kind"] == "trial")
    first_tally = next(ts for ts, label in stamped if label == "tally")
    assert trial["end_ns"] >= first_tally  # the span itself DOES reach into the scoreboard
    windows = safe_video_windows(items, trial["start_ns"], trial["end_ns"])
    shown = {f[2] for f in frames_in_windows([(0, n, ts) for n, (ts, _l) in enumerate(stamped)], windows)}
    assert shown and all(label == "in_match" for ts, label in stamped if ts in shown)
    assert max(shown) <= first_tally - 3_000_000_000
    assert len(shown) > 180  # ... and the trial itself is all there


def test_spectating_an_esc_menu_and_a_missing_timeline_are_never_shown():
    from deadbymapper.ui.playback import safe_video_windows

    s = 1_000_000_000
    end = {"kind": "state", "t_ns": END_NS - s, "state": "post_match"}
    begin = [
        {"kind": "state", "t_ns": START_NS - 30 * s, "state": "loading"},
        {"kind": "state", "t_ns": START_NS, "state": "in_match"},
    ]
    base = [*begin, end]
    assert safe_video_windows(base, START_NS, END_NS) == [(START_NS, END_NS - 4 * s)]
    # the end screen's first reading may come a little AFTER the span's end: still the evidence
    late = [*begin, {"kind": "state", "t_ns": END_NS + 2 * s + 1, "state": "post_match"}]
    assert safe_video_windows(late, START_NS, END_NS) == [(START_NS, END_NS - 3 * s)]
    # NOTHING was read after the trial picture (no OCR, the app closed mid-trial): where the picture
    # stopped is not known, so nothing is shown - the scoreboard and the lobby would be inside (10b)
    assert safe_video_windows(begin, START_NS, END_NS) == []
    assert safe_video_windows([*base, {"kind": "eval", "ocr": False}], START_NS, END_NS) == []
    assert safe_video_windows([*base, {"kind": "eval", "ocr": True}], START_NS, END_NS) != []
    # a "trial" that begins right after a scoreboard is the SPECTATE view (or a trial resumed after a
    # misread): never shown. Nor one with nothing known before it, nor one out of a lobby or a menu.
    for prev in ("post_match", "lobby", "menu", None):
        pre = [] if prev is None else [{"kind": "state", "t_ns": START_NS - 9 * s, "state": prev}]
        spect = [*pre, {"kind": "state", "t_ns": START_NS, "state": "in_match"}, end]
        assert safe_video_windows(spect, START_NS, END_NS) == [], prev
    # ... while the intro itself is a beginning on screen, whatever was read before it
    intro = [
        {"kind": "state", "t_ns": START_NS - 40 * s, "state": "lobby"},
        {"kind": "state", "t_ns": START_NS, "state": "intro"},
        {"kind": "state", "t_ns": START_NS + 7 * s, "state": "in_match"},
        end,
    ]
    assert safe_video_windows(intro, START_NS, END_NS) == [(START_NS, END_NS - 4 * s)]
    # the opening state's own first reading, not the span's start, opens the window
    lag = [begin[0], {"kind": "state", "t_ns": START_NS + s, "state": "in_match"}, end]
    assert safe_video_windows(lag, START_NS, END_NS) == [(START_NS + s, END_NS - 4 * s)]
    # own death / escape: nothing from 3 s before it on, although the span runs on
    dead = [*base, {"kind": "status", "t_ns": START_NS + 30 * s, "status": "dead"}]
    assert safe_video_windows(dead, START_NS, END_NS) == [(START_NS, START_NS + 27 * s)]
    esc = [*base, {"kind": "status", "t_ns": START_NS + 50 * s, "status": "escaped"}]
    assert safe_video_windows(esc, START_NS, END_NS) == [(START_NS, START_NS + 47 * s)]
    # the Esc menu ends it: a scoreboard misread as the menu, then SPECTATE, reads the same (review 10c)
    alive = [
        {"kind": "status", "t_ns": START_NS + 5 * s, "status": "healthy"},
        {"kind": "gen_counter", "t_ns": START_NS + 5 * s, "remaining": 3},
    ]
    menu = [
        *begin,
        *alive,
        {"kind": "state", "t_ns": START_NS + 20 * s, "state": "menu"},
        {"kind": "state", "t_ns": START_NS + 26 * s, "state": "in_match"},
        end,
    ]
    assert safe_video_windows(menu, START_NS, END_NS) == [(START_NS, START_NS + 17 * s)]
    # ... unless the player's own forward key says that their trial went on

    def keys(held):  # 20 Hz, the trial's 60 s; held: (from, to) seconds with the key down
        from deadbymapper.localization.track import K_FWD, K_LEFT, TrackSamples

        t = np.arange(0, int(DUR_S * 1000), 50, dtype=np.int64)
        k = np.full(len(t), K_LEFT, np.int64)  # (a sideways key may switch the spectated player: no proof)
        for a, b in held:
            k[(t >= a * 1000) & (t < b * 1000)] |= K_FWD
        return TrackSamples(t, np.zeros_like(t), k)

    both = [(START_NS, START_NS + 17 * s), (START_NS + 27 * s, END_NS - 4 * s)]
    assert safe_video_windows(menu, START_NS, END_NS, keys([(0, 20), (30, 39)])) == both
    # walked before the menu only / tapped the key / walked while the menu was read: SPECTATE for all we know
    for held in ([(0, 20)], [(0, 20), (30, 32), (50, 52)], [(10, 26)]):
        assert safe_video_windows(menu, START_NS, END_NS, keys(held)) == both[:1]
    walking = keys([(0, 60)])
    # walked on, but the trial may have been over when the "menu" came (a misread scoreboard, then SPECTATE
    # with W held; review 11): downed or hooked last, the gates powered, or nothing read at all
    on = keys([(0, 20), (30, 39)])
    at = START_NS + 15 * s
    for extra in (
        {"kind": "status", "t_ns": at, "status": "injured"},  # a real death was read like this (010429)
        {"kind": "status", "t_ns": START_NS + 5 * s, "status": "downed"},  # same time as "healthy"
        {"kind": "status", "t_ns": at, "status": "downed"},
        {"kind": "status", "t_ns": at, "status": "hooked"},
        {"kind": "gen_counter", "t_ns": at, "remaining": 0},
        {"kind": "cue", "t_ns": at, "cue": "exit_gates_powered"},
    ):
        assert safe_video_windows([*menu, extra], START_NS, END_NS, on) == both[:1], extra
        # the same thing read AFTER the menu says nothing about the moment the menu came
        later = {**extra, "t_ns": START_NS + 40 * s}
        assert safe_video_windows([*menu, later], START_NS, END_NS, on) == both, later
    for kind in ("status", "gen_counter"):
        unread = [i for i in menu if i["kind"] != kind]
        assert safe_video_windows(unread, START_NS, END_NS, on) == both[:1], kind
    # ... or they were hooked then, and the result screen at the end says ESCAPED: the trial went on (2026-12-17_115841,
    # 823 s of picture gone for 2 s of Esc menu). Walking on is still needed, and one "dead" after the menu ends it.
    hooked = [*menu, {"kind": "status", "t_ns": at, "status": "hooked"}]
    esc = {"kind": "status", "t_ns": END_NS, "status": "escaped"}
    assert safe_video_windows([*hooked, esc], START_NS, END_NS, on) == both
    assert safe_video_windows([*hooked, esc], START_NS, END_NS, keys([(0, 20)])) == both[:1]
    for end_word in ("dead", "injured"):
        told = {**esc, "status": end_word}
        assert safe_video_windows([*hooked, told], START_NS, END_NS, on) == both[:1], end_word
    died = {"kind": "status", "t_ns": START_NS + 30 * s, "status": "dead"}
    assert safe_video_windows([*hooked, died, esc], START_NS, END_NS, on) == both[:1]
    # they may have ESCAPED before the "menu" (the closing scene misread), then spectated with W held: the result at the
    # end says ESCAPED too. Gates powered, no generator left or no counter read = stays closed (review of M19)
    powered = {"kind": "cue", "t_ns": at, "cue": "exit_gates_powered"}
    none_left = {"kind": "gen_counter", "t_ns": at, "remaining": 0}
    for extra in (powered, none_left):
        assert safe_video_windows([*hooked, esc, extra], START_NS, END_NS, on) == both[:1], extra
        after = {**extra, "t_ns": START_NS + 40 * s}  # powered only after the menu: they were still in the trial
        assert safe_video_windows([*hooked, esc, after], START_NS, END_NS, on) == both, after
    unread = [i for i in hooked if i["kind"] != "gen_counter"]
    assert safe_video_windows([*unread, esc], START_NS, END_NS, on) == both[:1]
    never_back = [*begin, {"kind": "state", "t_ns": START_NS + 20 * s, "state": "menu"}]
    assert safe_video_windows(never_back, START_NS, END_NS) == [(START_NS, START_NS + 17 * s)]
    # a scoreboard, then "in_match" again inside ONE span (a label drawn across both): SPECTATING - the
    # window does not open again, not even through a menu after it
    again = [
        *begin,
        {"kind": "state", "t_ns": START_NS + 20 * s, "state": "post_match"},
        {"kind": "state", "t_ns": START_NS + 24 * s, "state": "menu"},
        {"kind": "state", "t_ns": START_NS + 26 * s, "state": "in_match"},
        end,
    ]
    assert safe_video_windows(again, START_NS, END_NS, walking) == [(START_NS, START_NS + 17 * s)]
    # fail closed: no timeline, or one that never says the trial picture was on
    assert safe_video_windows([], START_NS, END_NS) == []
    assert safe_video_windows(None, START_NS, END_NS) == []
    assert safe_video_windows([{"kind": "gen_counter", "t_ns": START_NS + s, "remaining": 5}], START_NS, END_NS) == []


def test_the_name_column_is_blacked_out_again_on_every_frame_shown():
    from deadbymapper.capture.regions import privacy_mask_rects
    from deadbymapper.perception.screen_text import NAME_REGIONS
    from deadbymapper.ui.playback import blacken, name_mask_rects

    for w, h in ((1280, 720), (1280, 800), (1024, 768)):
        rects = name_mask_rects(w, h)
        assert rects
        img = blacken(np.full((h, w, 3), 200, np.uint8), rects)
        for x, y, rw, rh in rects:
            assert not img[int(y * h) : int((y + rh) * h), int(x * w) : int((x + rw) * w)].any()
        assert 0.02 < float((img == 0).all(axis=2).mean()) < 0.6  # a column, not the picture
        # at least what the recorder masked, at EVERY HUD scale it can have used (10b: the column moves
        # with the scale; the masks for 100 % and 150 % do not cover 70 %, 80 % or 125 %)
        for hud in (0.5, 0.7, 0.8, 1.0, 1.25, 1.5):
            for x, y, rw, rh in privacy_mask_rects(NAME_REGIONS, w, h, hud):
                x0, y0 = max(0, int(x * w)), max(0, int(y * h))
                x1, y1 = min(w, int(np.ceil((x + rw) * w))), min(h, int(np.ceil((y + rh) * h)))
                assert not img[y0:y1, x0:x1].any(), (w, h, hud)


def test_the_name_mask_is_small_when_the_trials_hud_scale_is_known(tmp_path, monkeypatch):
    """The owner, 2026-12-15: "a big black box blocking about 30 % of the screen" - the mask for EVERY HUD
    scale. The session's meta says which one was played; only without it does the whole range count."""
    from deadbymapper.capture.regions import privacy_mask_rects
    from deadbymapper.gamelink import game_config
    from deadbymapper.perception.screen_text import NAME_REGIONS
    from deadbymapper.ui.playback import name_mask_rects, recorded_hud_scales

    def session(name, hud, seen=()):
        d = tmp_path / name
        d.mkdir()
        events = [{"type": "GameSettingsObserved", "ts_ns": 1, "values": {"HudScaleFactor": v}} for v in seen]
        (d / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
        settings = {} if hud is None else {"HudScaleFactor": hud}
        (d / "meta.json").write_text(json.dumps({"game_settings": settings}), encoding="utf-8")
        return d

    now = {"HudScaleFactor": "100"}
    monkeypatch.setattr(game_config, "read_perception_settings", lambda *_a, **_k: now)
    a, b, c = session("2026-01-01_100000", "100"), session("2026-01-01_110000", "100"), session("2026-01-02", "80")
    assert recorded_hud_scales(a) == pytest.approx((0.95, 1.0, 1.05))
    changed = recorded_hud_scales(b)  # the next session was played at 80 %: the change may fall into this one
    assert min(changed) <= 0.75 + 1e-6 and max(changed) >= 1.05 - 1e-6 and 0.9 in changed
    assert max(recorded_hud_scales(c)) >= 1.05 - 1e-6  # the newest: the game's settings now (100 %)
    for hud in (None, "abc", "0", "400"):  # not known for certain: the whole range
        d = session(f"2026-01-03_{hud}", hud)
        assert recorded_hud_scales(d) == ()
    assert recorded_hud_scales(tmp_path / "missing") == ()
    steady = session("2026-01-04_100000", "100", seen=("100", "100"))
    there_and_back = session("2026-01-04_110000", "100", seen=("100", "80", "100"))  # in the Esc menu
    session("2026-01-04_120000", "100")
    assert recorded_hud_scales(steady) == pytest.approx((0.95, 1.0, 1.05))
    assert recorded_hud_scales(there_and_back) == ()
    for w, h in ((1280, 720), (1280, 800)):
        small, wide = name_mask_rects(w, h, recorded_hud_scales(a)), name_mask_rects(w, h)
        assert sum(r[2] * r[3] for r in small) < 0.1 < sum(r[2] * r[3] for r in wide)
        for sx, sy, sw, sh in privacy_mask_rects(NAME_REGIONS, w, h, 1.0):  # still all the recorder masks
            assert any(x <= sx and y <= sy and x + rw >= sx + sw and y + rh >= sy + sh for x, y, rw, rh in small)


def test_a_pruned_video_still_opens_from_the_events(store, tmp_path):
    from deadbymapper.ui.playback import load_playback

    d = _write_session(tmp_path / "rec")
    (d / "frames_000.mp4").unlink()  # the footage budget took it; the index lines stay behind
    data = load_playback(store, tmp_path / "rec", SID, 0)
    assert data.frames == [] and "footage budget" in data.video_note and len(data.path) > 20


def test_a_trial_that_is_not_learned_yet_is_a_lookup_error(store, tmp_path):
    from deadbymapper.ui.playback import load_playback

    with pytest.raises(LookupError):
        load_playback(store, tmp_path / "rec", SID, 7)


def test_the_player_seeks_fast_and_never_shows_a_frame_from_outside_the_trial(store, tmp_path):
    from deadbymapper.ui.playback import FrameStore, TrialPlayer, load_playback

    pytest.importorskip("PySide6.QtGui")
    _write_session(tmp_path / "rec")
    data = load_playback(store, tmp_path / "rec", SID, 0)
    fs = FrameStore()
    player = TrialPlayer(fs)
    try:
        player.open(data)
        for target in (30.0, 5.0, 58.0, -20.0, 500.0, 17.5):
            player.seek(target)
            want = player.frame_for(min(max(target, 0.0), DUR_S))
            t0 = time.monotonic()
            while fs.k != want and time.monotonic() - t0 < 2.0:
                time.sleep(0.005)
            assert fs.k == want, target
            assert time.monotonic() - t0 < 0.3  # "seek within about 0.3 s"
            img = fs.image()
            px = img.pixelColor(img.width() // 2, img.height() // 2)
            assert px.green() > 100 and px.red() < 100  # a trial frame (green), never a lobby frame (red)
        player.seek(0.0)
        player.set_speed(4.0)
        player.set_playing(True)
        time.sleep(0.5)
        pos, playing, speed = player.state()
        assert playing and speed == 4.0 and 1.4 < pos < 3.0
    finally:
        player.close()
    assert not player.is_open and fs.image() is None


def test_the_placement_check_sums_up_in_one_line():
    from deadbymapper.ui.playback import placement_check

    box = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 80.0], [0.0, 80.0]])
    gens = np.array([[10.0, 10.0], [20.0, 20.0], [200.0, 10.0]])
    gates = np.array([[0.0, 30.0]])
    path = np.array([[x, 10.0] for x in range(0, 200, 5)], dtype=float)
    res = placement_check(box, gens, gates, path, 0.0, 0.0, 0.0)
    assert res["line"].startswith("The route is larger than the map - make it smaller; 2 of 3 generator stops")
    assert "the exit gate mark is at the outer wall" in res["line"] and res["level"] == "warn"
    assert "part of the route leaves the outline" in res["line"]
    assert res["outside"] and res["outside"][0][1] == len(path) - 1  # the run that leaves, up to the end
    moved = placement_check(box, gens[:2], gates, path[:15], 30.0, 0.0, 0.0)  # 30 m to the right
    assert moved["gate"]["d"] == pytest.approx(30.0) and moved["gate"]["atWall"] is False
    assert "the exit gate mark is 30 m from the outer wall" in moved["line"]
    turned = placement_check(box, np.array([[10.0, 0.0]]), np.zeros((0, 2)), np.zeros((0, 2)), 50.0, 40.0, 90.0)
    assert turned["line"] == "The generator stop is inside the map." and turned["level"] == "ok"
    assert placement_check(np.zeros((0, 2)), gens, gates, path, 0, 0, 0)["line"] == ""
    small = placement_check(box, gens, gates, path, 0.0, 0.0, 0.0, 0.4)  # the same route, sized down
    assert small["gensIn"] == 3 and small["outside"] == [] and "larger than the map" not in small["line"]


def test_an_escape_may_leave_the_map_through_the_outer_wall():
    """The owner, 2026-12-15: the end of a route trails off the map when the player leaves by an exit gate."""
    from types import SimpleNamespace

    from deadbymapper.ui.playback import exit_from, placement_check

    box = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 80.0], [0.0, 80.0]])
    none = np.zeros((0, 2))
    path = np.array([[x, 40.0] for x in range(40, 121, 5)], dtype=float)  # out through the right wall, 20 m past it
    check = lambda p, leave: placement_check(box, none, none, p, 0.0, 0.0, 0.0, leave_from=leave)  # noqa: E731
    ok = check(path, 8)
    assert ok["outside"] == [] and ok["level"] == "ok" and "as an escape does" in ok["line"]
    assert check(path, -1)["level"] == "warn"  # the gates never had power
    assert check(path, 16)["level"] == "warn"  # it was outside before they had
    far = np.array([[x, 40.0] for x in range(40, 161, 5)], dtype=float)
    assert check(far, 8)["level"] == "warn"  # 60 m past the wall is a wrong placement
    back = np.vstack([path, [[60.0, 40.0]]])
    # out through an open gate's passage and back in: allowed from exit_t on (RouteInput.exit_t, the M16 contract)
    assert check(back, 8)["outside"] == []
    assert check(back, -1)["level"] == "warn"  # ... but not before the gates had power
    assert check(path + np.array([200.0, 0.0]), 0)["level"] == "warn"  # never inside at all

    drawn = [(float(i), 0.0, float(i)) for i in range(10)]
    tick = {"t": 5.0, "kind": "gates_powered"}

    def leave(ticks, statuses=(), counter=()):
        return exit_from(SimpleNamespace(statuses=list(statuses), ticks=ticks, path=drawn, counter=list(counter)))

    assert leave([tick]) == 5
    assert leave([tick], statuses=[(9.0, "dead")]) == -1
    assert leave([{"t": 1.0, "kind": "mark_generator"}]) == -1
    f10 = {"t": 2.0, "kind": "mark_exit_gate"}  # pressed at a switch long before the gates have power
    assert leave([f10, tick]) == 5
    assert leave([f10], counter=[(1.0, 3)]) == -1
    assert leave([f10], counter=[(1.0, 3), (7.0, 0)]) == 7  # the counter at 0 is power
    assert leave([f10]) == 2  # the counter was never read: the mark is all there is


# ---------------------------------------------------------------------------------------- GUI
@pytest.fixture
def qt(monkeypatch):
    pytest.importorskip("PySide6.QtQuick")
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    monkeypatch.setenv("QT_QUICK_BACKEND", "software")
    from PySide6.QtGui import QGuiApplication

    return QGuiApplication.instance() or QGuiApplication([])


@pytest.fixture
def live(monkeypatch):
    import deadbymapper.app as app_mod
    from deadbymapper.config.settings import Settings

    monkeypatch.setattr(app_mod.App, "_build_live", lambda self: None)
    app = app_mod.App("live", Settings())
    # The digest is HELD, as by a trial: these tests write a session and its evidence BY HAND. A real digest of that
    # drawn session (a worker process, started as soon as the service sees the folder) replaces the route with what it
    # extracts from no video - nothing - under the page being tested; whether it came in time was a race (3-5 of 20
    # route-editor tests, a different set each run, 2026-12-17). Held, the service still counts what is pending and
    # says "waiting": the pages read that. A test that needs the digest's result writes it (``_review_like_...``).
    app.digest.busy = lambda: True
    app.start()
    yield app
    app.stop()


def _route_item():
    from deadbymapper.learning.placement import RouteStop, TrialRoute

    return TrialRoute(
        session=SID,
        trial=0,
        map_id=ARENA,
        started_unix=1_700_000_000.0,
        duration_s=DUR_S,
        length_m=120.0,
        route=((0.0, 0.0), (0.0, -60.0), (40.0, -60.0)),
        stops=(RouteStop(0.0, -22.6, "generator", 10.0),),
        suggestion=(30.0, 90.0, 0.0),
        suggestion_confidence=0.5,
    )


def _pump(qapp, bridge, n=1):
    for _ in range(n):
        qapp.processEvents()
        bridge.refresh()
        time.sleep(0.03)


def _wait(qapp, bridge, cond, timeout=4.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        _pump(qapp, bridge)
        if cond():
            return True
    return False


def _window(qapp, title):
    return [w for w in qapp.topLevelWindows() if w.title() == title][-1]


@pytest.mark.gui
def test_watching_back_moves_you_along_the_route_with_the_video(qt, live, monkeypatch):
    from PySide6.QtCore import QObject, QUrl
    from PySide6.QtQml import QQmlApplicationEngine

    from deadbymapper.config.paths import qml_dir, recordings_dir
    from deadbymapper.learning import placement
    from deadbymapper.ui.bridge import AppBridge
    from deadbymapper.ui.theme import theme

    _write_knowledge(live.knowledge)
    _write_session(recordings_dir())
    monkeypatch.setattr(placement, "trial_routes", lambda _s, _r, *, limit=20: [_route_item()])
    bridge = AppBridge(live)
    engine = QQmlApplicationEngine()
    warnings: list[str] = []
    engine.warnings.connect(lambda ws: warnings.extend(w.toString() for w in ws))
    engine.rootContext().setContextProperty("bridge", bridge)
    engine.rootContext().setContextProperty("theme", theme())
    bridge.install_frame_provider(engine)
    engine.load(QUrl.fromLocalFile(str(qml_dir() / "Main.qml")))
    try:
        assert engine.rootObjects(), warnings
        assert _wait(qt, bridge, lambda: bridge.routes.get("state") == "ready")
        dash = _window(qt, "DeadByMapper")
        dash.setProperty("page", "routes")
        assert _wait(qt, bridge, lambda: bridge.playback.get("state") == "ready")
        assert _wait(qt, bridge, lambda: bridge.playFrame > 0)  # the first frame is on screen
        # the automatic placement (0.5-3 s) may turn this unplaced route when it lands: wait for it, never race it
        key = bridge.playback["key"]
        assert _wait(qt, bridge, lambda: key in bridge._editors and not bridge._editors[key].looking, 15.0)
        psi = bridge.routeEdit(key, "view", {})["placement"]["psi"]
        pb = bridge.playback
        path_t = [p["t"] for p in pb["path"]]

        def follows() -> bool:
            c = bridge.playCursor
            i = c.get("i", -1)
            return (
                0 <= i < len(path_t) and path_t[i] <= c["t"] + 1e-6 and (i == len(path_t) - 1 or path_t[i + 1] > c["t"])
            )

        bridge.seekPlayback(33.0)
        assert _wait(qt, bridge, lambda: abs(bridge.playPos - 33.0) < 0.01 and bridge.playCursor.get("t") == 33.0)
        assert follows() and bridge.playCursor["heading"] == 90.0
        frame = dash.findChild(QObject, "playbackFrame")
        assert frame.property("source").toString().startswith("image://routeframe/")
        you = dash.findChild(QObject, "playbackYou")
        assert you.property("visible") is True and you.property("heading") == pytest.approx(
            (90.0 + psi) % 360.0, abs=2.0
        )  # the solved route bends a little
        bridge.setPlaySpeed(4.0)
        bridge.setPlaying(True)
        t0, p0 = time.monotonic(), bridge.playPos
        assert _wait(qt, bridge, lambda: bridge.playPos > p0 + 3.0)
        elapsed = time.monotonic() - t0
        assert bridge.playSpeed == 4.0 and (bridge.playPos - p0) / elapsed > 2.5  # about 4 trial s per s
        assert follows()
        bridge.setPlaying(False)
        bridge.seekPlayback(42.0)  # carried: no heading on "you", a word instead
        assert _wait(qt, bridge, lambda: bridge.playCursor.get("note") == "Carried")
        assert you.property("heading") == -1.0
        assert dash.findChild(QObject, "mapCaption").property("text").startswith("0:42 · Carried")
        bridge.stepPlayback(1)  # the next moment after 42 s: the exit gates powered at 50 s
        assert _wait(qt, bridge, lambda: bridge.playPos == 50.0)
        assert follows()
        # the placement check uses the timed route (its generator stop, the gate mark) and reaches the page
        check = bridge.checkPlacement(f"{SID}#0", 30.0, 90.0, 0.0)
        assert check["gens"] == 1 and check["line"] != ""
        # a placement is saved with the turn rate of the line that is DRAWN, not the list's (review 10c)
        saved = []
        monkeypatch.setattr(placement, "place_trial", lambda *a, **k: saved.append(k))
        drawn = bridge._pb_data.dpc
        bridge.placeRoute(SID, 0, 30.0, 90.0, 0.0, 0.9)
        assert _wait(qt, bridge, lambda: bool(saved))
        assert drawn > 0 and saved[0] == {"scale": pytest.approx(0.9), "dpc": drawn}
        assert _wait(qt, bridge, lambda: dash.findChild(QObject, "placementSummary").property("text") != "")
        assert warnings == []
    finally:
        bridge.flush()
        del engine
    assert not bridge._trial_player.is_open


@pytest.mark.gui
def test_playback_stops_while_a_trial_runs_and_when_the_page_is_hidden(qt, live, monkeypatch):
    from deadbymapper.config.paths import recordings_dir
    from deadbymapper.learning import placement
    from deadbymapper.ui.bridge import AppBridge

    _write_knowledge(live.knowledge)
    _write_session(recordings_dir())
    monkeypatch.setattr(placement, "trial_routes", lambda _s, _r, *, limit=20: [_route_item()])
    bridge = AppBridge(live)
    try:
        bridge.openPlayback(SID, 0)
        bridge.setPlaybackActive(True)
        assert _wait(qt, bridge, lambda: bridge.playback.get("state") == "ready")
        assert _wait(qt, bridge, lambda: bridge._trial_player.is_open)
        bridge.setPlaybackActive(False)  # the page is hidden
        assert not bridge._trial_player.is_open and bridge.playFrame == 0
        bridge.setPlaybackActive(True)
        assert _wait(qt, bridge, lambda: bridge._trial_player.is_open)
        bridge._poll_playback("match")
        assert not bridge.playAllowed and not bridge._trial_player.is_open
        bridge.seekPlayback(10.0)  # ignored: nothing to seek
        bridge._poll_playback("idle")
        assert bridge.playAllowed and bridge._trial_player.is_open
        # choosing another trial while a trial runs loads nothing (the dashboard stays open in a trial
        # now): the request is kept and answered when the trial is over
        bridge._poll_playback("match")
        calls = []
        monkeypatch.setattr(bridge._pb_loader, "run", lambda *a: calls.append(a))
        bridge.openPlayback("2026-12-02_090000", 1)
        assert calls == [] and bridge._pb_key == f"{SID}#0"  # (no pump: the fixture's own mode is idle)
        bridge._poll_playback("idle")
        assert _wait(qt, bridge, lambda: len(calls) == 1) and calls[0][1:3] == ("2026-12-02_090000", 1)
    finally:
        bridge.flush()


def test_the_footage_budget_is_saved_by_the_app_and_reaches_the_pruner(qt, live):
    from deadbymapper.config.settings import load_settings
    from deadbymapper.ui.bridge import AppBridge

    bridge = AppBridge(live)
    try:
        assert bridge.keepMediaGb == live.settings.learn.keep_media_gb
        bridge.setKeepMediaGb(30.0)
        assert bridge.keepMediaGb == 30.0 and live.settings.learn.keep_media_gb == 30.0
        assert live.digest.keep_media_gb == 30.0  # the running learn service prunes against it
        bridge.setKeepMediaGb(float("nan"))
        bridge.setKeepMediaGb(0.0)
        assert bridge.keepMediaGb == 30.0  # garbage changes nothing
        bridge.flush()
        assert load_settings().learn.keep_media_gb == 30.0
    finally:
        bridge.flush()


@pytest.mark.gui
def test_the_route_can_be_sized_with_visible_buttons_and_the_size_is_saved(qt, live, monkeypatch):
    """The owner, 2026-12-15: "I can turn it, but if there are scale controls they are not visible"."""
    import dataclasses

    from PySide6.QtCore import QMetaObject, QObject, QUrl
    from PySide6.QtQml import QQmlApplicationEngine

    from deadbymapper.config.paths import qml_dir
    from deadbymapper.learning import placement
    from deadbymapper.ui.bridge import AppBridge
    from deadbymapper.ui.theme import theme

    routes = [dataclasses.replace(_route_item(), dpc=0.1324)]
    saved = []

    def place(_store, session, trial, x0, y0, psi, *, scale=1.0, dpc=None):
        saved.append((session, trial, x0, y0, psi, scale, dpc))
        routes[0] = dataclasses.replace(routes[0], placed=(x0, y0, psi), scale=scale)

    monkeypatch.setattr(placement, "trial_routes", lambda _s, _r, *, limit=20: list(routes))
    monkeypatch.setattr(placement, "place_trial", place)
    bridge = AppBridge(live)
    engine = QQmlApplicationEngine()
    warnings: list[str] = []
    engine.warnings.connect(lambda ws: warnings.extend(w.toString() for w in ws))
    engine.rootContext().setContextProperty("bridge", bridge)
    engine.rootContext().setContextProperty("theme", theme())
    bridge.install_frame_provider(engine)
    engine.load(QUrl.fromLocalFile(str(qml_dir() / "Main.qml")))
    try:
        dash = _window(qt, "DeadByMapper")
        dash.setProperty("page", "routes")
        assert _wait(qt, bridge, lambda: len(bridge.routes.get("items", [])) == 1)
        placer = dash.findChild(QObject, "routePlacer")
        assert _wait(qt, bridge, lambda: placer.property("hasMap") and placer.property("x0") == 30.0)
        # the size is the whole route's: pick it, then 1 % steps (typed numbers too)
        QMetaObject.invokeMethod(dash.findChild(QObject, "selectRoute"), "clicked")
        button, field = dash.findChild(QObject, "sizeDown"), dash.findChild(QObject, "sizeField")
        assert _wait(qt, bridge, lambda: button.property("visible") and field.property("visible"))
        assert field.property("value") == pytest.approx(100.0)
        pivot = (
            placer.property("pivot").toVariant()
            if hasattr(placer.property("pivot"), "toVariant")
            else placer.property("pivot")
        )
        QMetaObject.invokeMethod(button, "clicked")
        QMetaObject.invokeMethod(button, "clicked")
        assert _wait(qt, bridge, lambda: placer.property("size") == pytest.approx(0.98))
        assert field.property("value") == pytest.approx(98.0)
        ev = bridge.routeEdit(f"{SID}#0", "view", {})
        assert ev["undoWords"] == "Undo: size the whole route"  # two clicks, one step
        # about the route's middle (no video here): the middle stays where it was
        assert (ev["routePivot"]["x"], ev["routePivot"]["y"]) == pytest.approx((pivot["x"], pivot["y"]), abs=0.05)
        x0, y0, psi = (placer.property(k) for k in ("x0", "y0", "psi"))
        QMetaObject.invokeMethod(dash.findChild(QObject, "placeRoute"), "clicked")
        assert _wait(qt, bridge, lambda: bool(saved) and bridge.routes["items"][0]["state"] == "placed")
        assert saved[0] == (
            SID,
            0,
            pytest.approx(x0, abs=1e-3),
            pytest.approx(y0, abs=1e-3),
            pytest.approx(psi),
            pytest.approx(0.98),
            0.1324,
        )
        _pump(qt, bridge, 5)
        assert placer.property("size") == pytest.approx(0.98)  # shown as saved
        assert warnings == []
    finally:
        bridge.flush()
        del engine
