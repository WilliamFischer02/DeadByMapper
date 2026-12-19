"""Portrait column: confusions found on the owner's recordings, reproduced with DRAWN images.

2026-11-11_174648 (Treatment Theatre): a teammate with white hair and a pale face has almost no
skin-tone pixels, so the colour classifier took the HAIR for a status glyph (hooked / carried) on ~40 %
of reads - 13 "hooks" of one slot live. The tracker now learns each slot's own portrait at the start
of the trial and believes the portrait over the colours; a teammate hook also needs a downed / carried
portrait before it (only the killer hooks, and only a survivor it carries), at most 3 per slot.
"""

from __future__ import annotations

import cv2
import numpy as np

import hud_icons  # tests/hud_icons.py (pytest puts tests/ on the path)
from deadbymapper.core.events import PlayerStatusObserved, TrialCue, TrialCueObserved
from deadbymapper.perception import hud_reader as hr
from deadbymapper.perception.hud_reader import SLOT_X, SLOT_YS, PortraitTracker, classify_slot, slot_crop

W, H = 1280, 720
S = 1_000_000_000
HALF = S // 2  # the pipeline reads the portraits at 2 Hz


def _noise(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.integers(25, 90, (H // 8, W // 8, 3), dtype=np.uint8)
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_NEAREST)


def _centre(slot: int) -> tuple[int, int]:
    return round(SLOT_X * W), round(SLOT_YS[slot] * H)


def _face(img: np.ndarray, slot: int, *, injured: bool = False) -> None:
    """A skin-toned face on the portrait's dark backdrop (the kind the colour test already reads)."""
    cx, cy = _centre(slot)
    cv2.circle(img, (cx, cy), 26, (20, 20, 20), -1)
    cv2.ellipse(img, (cx, cy + 2), (12, 15), 0, 0, 360, (120, 160, 210), -1)
    for dx in (-5, 5):
        cv2.circle(img, (cx + dx, cy - 2), 2, (40, 50, 70), -1)
    cv2.line(img, (cx - 4, cy + 8), (cx + 4, cy + 8), (60, 70, 110), 1)
    if injured:
        _slashes(img, cx, cy)


def _pale_face(img: np.ndarray, slot: int, *, injured: bool = False, warm: bool = False) -> None:
    """A grey-skinned face framed by thin WHITE hair strands: no skin-tone pixels, and the largest light
    component (the hair) is a sparse, tall shape - what the colour test calls the hooked glyph. ``warm``:
    the same face lit warmer (skin-tone pixels: the colour test reads a face) - the recorded portrait
    flipped between the two readings with the lighting and the red pulse of the injured overlay."""
    cx, cy = _centre(slot)
    cv2.circle(img, (cx, cy), 26, (20, 20, 20), -1)
    face = (95, 125, 160) if warm else (100, 104, 108)  # grey face, V < 140
    cv2.ellipse(img, (cx, cy + 3), (10, 13), 0, 0, 360, face, -1)
    for dx in (-4, 4):
        cv2.circle(img, (cx + dx, cy), 2, (30, 30, 30), -1)
    cv2.line(img, (cx - 3, cy + 9), (cx + 3, cy + 9), (45, 45, 50), 1)
    hair = (215, 215, 220)
    cv2.ellipse(img, (cx, cy - 2), (13, 13), 0, 180, 360, hair, 2)  # crown
    for x0, x1 in ((-13, -12), (13, 12), (-9, -10), (9, 10)):
        cv2.line(img, (cx + x0, cy - 2), (cx + x1, cy + 17), hair, 1)  # strands down the sides
    if injured:
        _slashes(img, cx, cy)


def _slashes(img: np.ndarray, cx: int, cy: int) -> None:
    for d in (-6, 0, 6):
        cv2.line(img, (cx - 12 + d, cy + 12), (cx + 8 + d, cy - 12), (0, 0, 230), 2)


def _glyph(img: np.ndarray, slot: int, state: str) -> None:
    """Status glyphs are drawn over the game scene, without the portrait's backdrop."""
    cx, cy = _centre(slot)
    white = (235, 235, 235)
    if state == "downed":
        cv2.rectangle(img, (cx - 14, cy - 3), (cx + 14, cy + 4), white, -1)
    elif state == "carried":
        cv2.circle(img, (cx, cy), 8, white, -1)
    elif state == "hooked":
        cv2.line(img, (cx, cy - 14), (cx, cy + 9), white, 2)
        cv2.ellipse(img, (cx - 5, cy + 9), (5, 4), 0, 0, 180, white, 1)
    elif state == "dead":
        cv2.circle(img, (cx, cy), 9, white, -1)
        cv2.circle(img, (cx - 3, cy - 2), 2, (20, 20, 20), -1)
        cv2.circle(img, (cx + 3, cy - 2), 2, (20, 20, 20), -1)


def _frame(seed: int, slot1) -> np.ndarray:
    img = _noise(seed)
    _face(img, 0)
    for s in (2, 3):
        _face(img, s)
    slot1(img)
    return img


def _run(pt: PortraitTracker, script: list) -> list:
    out = []
    for i, draw in enumerate(script):
        out += pt.update(_frame(100 + i, draw), i * HALF)
    return out


def _hooks(out: list, slot: int = 1) -> list[TrialCueObserved]:
    return [
        e
        for e in out
        if isinstance(e, TrialCueObserved) and e.cue == TrialCue.SURVIVOR_HOOKED and e.detail == f"slot {slot}"
    ]


def test_pale_white_haired_portrait_is_a_glyph_to_the_colour_test():
    """The confusion itself (reproduced): colours alone cannot tell this portrait from a glyph."""
    img = _noise(1)
    _pale_face(img, 1)
    r = classify_slot(slot_crop(img, 1))
    assert r.skin < 0.035
    assert r.state in hr.GLYPH_STATES


def _white_haired_start() -> list:
    """10 s healthy at the start of the trial; the colour test calls about a third of it a glyph (on the
    recording: ~40 % of all reads of that portrait)."""
    return ([lambda im: _pale_face(im, 1, warm=True)] * 4 + [lambda im: _pale_face(im, 1)] * 2) * 3 + [
        lambda im: _pale_face(im, 1, warm=True)
    ] * 2


def _white_haired_script() -> list:
    script = _white_haired_start()  # the reference is learned
    for _ in range(14):  # 84 s injured; the colour test flips between "injured" and "hooked"
        script += [lambda im: _pale_face(im, 1, injured=True, warm=True)] * 4
        script += [lambda im: _pale_face(im, 1, injured=True)] * 8
    return script


def test_the_drawn_white_haired_teammate_flips_between_face_and_glyph_for_colours():
    img = _noise(2)
    _pale_face(img, 1, injured=True, warm=True)
    assert classify_slot(slot_crop(img, 1)).state == "injured"
    img = _noise(3)
    _pale_face(img, 1, injured=True)
    assert classify_slot(slot_crop(img, 1)).state == "hooked"


def test_white_haired_teammate_is_never_hooked_by_its_hair():
    pt = PortraitTracker()
    out = _run(pt, _white_haired_script())
    assert pt.refs[1] is not None
    assert _hooks(out) == []
    assert pt.states[1] in ("healthy", "injured")


def test_a_real_hook_of_the_white_haired_teammate_is_still_seen():
    pt = PortraitTracker()
    script = _white_haired_start()
    script += [lambda im: _glyph(im, 1, "downed")] * 8
    script += [lambda im: _glyph(im, 1, "carried")] * 8
    script += [lambda im: _glyph(im, 1, "hooked")] * 20
    script += [lambda im: _pale_face(im, 1, injured=True)] * 20
    out = _run(pt, script)
    hooks = _hooks(out)
    assert len(hooks) == 1
    assert hooks[0].ts_ns == (20 + 8 + 8 + 2) * HALF  # third agreeing read of the hook glyph


def test_own_carried_glyph_is_not_taken_for_the_own_portrait():
    pt = PortraitTracker()
    script: list = [lambda im: None] * 20
    out = []
    for i in range(20):
        out += pt.update(_frame(i, script[i]), i * HALF)
    assert pt.refs[0] is not None
    for i, st in enumerate(["downed"] * 6 + ["carried"] * 6 + ["hooked"] * 6):
        img = _noise(300 + i)
        _glyph(img, 0, st)
        out += pt.update(img, (20 + i) * HALF)
    own = [e.status.value for e in out if isinstance(e, PlayerStatusObserved)]
    assert own == ["healthy", "downed", "carried", "hooked"]


def test_a_tracker_started_mid_trial_never_learns_a_glyph_as_the_portrait():
    """2026-11-11_180136 replayed from 730 s (the player downed): the downed glyph became the "portrait"
    and every downed read was reported healthy, against the progress label's downed every 1.5 s."""
    for forced in (True, False):
        pt = PortraitTracker()
        if forced:
            pt.force_own("downed")  # the progress label said so (pipeline.py)
        out = []
        for i in range(60):  # 30 s of a steady downed glyph, the scene behind it changing a little
            img = _noise(500 + i % 3)
            _glyph(img, 0, "downed")
            for s in (1, 2, 3):
                _face(img, s)
            out += pt.update(img, i * HALF)
        assert pt.refs[0] is None
        own = [e.status.value for e in out if isinstance(e, PlayerStatusObserved)]
        assert "healthy" not in own and "injured" not in own


def _warm_scene(seed: int) -> np.ndarray:
    """A warm, torch-lit, still wall behind the HUD (fair-play review 7, FIX 1)."""
    rng = np.random.default_rng(seed)
    small = np.clip(np.array([90, 140, 200], np.int32) + rng.integers(0, 30, (H // 8, W // 8, 3)), 0, 255)
    return cv2.resize(small.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)


def _hooked_over_warm_then_rehooked(pt: PortraitTracker) -> list:
    out, t = [], 0
    for _ in range(20):  # the tracker starts while teammate 1 hangs on a hook in front of a warm wall
        img = _warm_scene(7)
        for s in (0, 2, 3):
            _face(img, s)
        _glyph(img, 1, "hooked")
        out += pt.update(img, t)
        t += HALF
    for st, n in (("face", 20), ("downed", 8), ("carried", 8), ("hooked", 20)):
        for k in range(n):
            img = _noise(900 + k)
            for s in (0, 2, 3):
                _face(img, s)
            if st == "face":
                _face(img, 1, injured=True)
            else:
                _glyph(img, 1, st)
            out += pt.update(img, t)
            t += HALF
    return out


def test_an_icon_over_a_warm_scene_passes_the_colour_test_as_a_face():
    """The reviewer's reproduction: why a reference must never be learned mid-trial."""
    img = _warm_scene(7)
    _glyph(img, 1, "hooked")
    assert classify_slot(slot_crop(img, 1)).state == "healthy"
    pt = PortraitTracker(learn_refs=True)  # what a mid-trial start USED to do
    out = _hooked_over_warm_then_rehooked(pt)
    assert pt.refs[1] is not None and _hooks(out) == []  # the icon became "the portrait": hook lost


def test_a_tracker_reset_mid_trial_learns_no_reference_and_keeps_the_hook():
    pt = PortraitTracker()
    pt.reset()  # the pipeline's reset for a trial that did not begin on screen (learn_refs=False)
    out = _hooked_over_warm_then_rehooked(pt)
    assert pt.refs == [None] * 4
    assert len(_hooks(out)) == 1


def test_a_teammate_first_seen_carried_then_hooked_is_a_hook(monkeypatch):
    """The down / carry mark is set BEFORE the first-sighting check (fair-play review 7, NOTE 1)."""
    out = _scripted_run(monkeypatch, ["carried", "hooked"], step_s=11.0)
    assert len(_hooks(out)) == 1
    out = _scripted_run(monkeypatch, ["downed", "hooked"], step_s=11.0)
    assert len(_hooks(out)) == 1
    out = _scripted_run(monkeypatch, ["hooked", "injured", "hooked"], step_s=11.0)
    assert _hooks(out) == []  # first seen hooked: no down / carry seen, the re-hook is not believed


def test_a_skull_needs_a_much_closer_match_before_the_portrait_overrules_it(monkeypatch):
    """The skull is the most detailed glyph: 0.38 against one recorded face (2026-11-10_165507)."""
    pt = PortraitTracker()
    img = np.zeros((H, W, 3), np.uint8)
    monkeypatch.setattr(pt, "_face_score", lambda *_a: 0.5)
    for st, expect in (("dead", "dead"), ("hooked", "healthy"), ("carried", "healthy")):
        monkeypatch.setattr(hr, "classify_slot", lambda _c, st=st, **_kw: hr.SlotReading(st, 0, 0, 0, 0))
        assert pt.read_slot(img, 1, 0).state == expect
    monkeypatch.setattr(pt, "_face_score", lambda *_a: 0.3)
    monkeypatch.setattr(hr, "classify_slot", lambda _c, **_kw: hr.SlotReading("hooked", 0, 0, 0, 0))
    assert pt.read_slot(img, 1, 0).state == "hooked"


def _scripted(states_by_read: list[str]):
    """Patch classify_slot to return slot 1's scripted state (slot 0 / 2 / 3 healthy)."""
    calls = {"n": 0}

    def fake(_crop, **_kw):  # the tracker passes legacy=...
        k = calls["n"]
        calls["n"] += 1
        slot = k % 4
        st = states_by_read[k // 4] if slot == 1 else "healthy"
        return hr.SlotReading(st, 0, 0, 0, 0)

    return fake


def _scripted_run(monkeypatch, seq: list[str], agree: int = 1, step_s: float = 3.0, legacy: bool | None = None) -> list:
    monkeypatch.setattr(hr, "classify_slot", _scripted(seq))
    pt = PortraitTracker(agree=agree, legacy=legacy)  # None: the reader that ships
    out = []
    for i in range(len(seq)):
        out += pt.update(np.zeros((H, W, 3), np.uint8), int(i * step_s * S))
    return out


def test_a_teammate_hook_needs_a_downed_or_carried_portrait_before_it(monkeypatch):
    # injured <-> hooked misreads with no down in between: never a hook
    seq = ["healthy"] + ["injured", "hooked"] * 20
    assert _hooks(_scripted_run(monkeypatch, seq, step_s=11.0)) == []


def test_a_teammate_is_hooked_at_most_three_times_and_never_after_its_skull(monkeypatch):
    cycle = ["injured", "downed", "carried", "hooked"]
    seq = ["healthy"] + cycle * 5 + ["dead"] + cycle
    out = _scripted_run(monkeypatch, seq, step_s=11.0)
    assert len(_hooks(out)) == 3
    dead = [e for e in out if isinstance(e, TrialCueObserved) and e.cue == TrialCue.SURVIVOR_SACRIFICED]
    assert len(dead) == 1
    assert all(h.ts_ns < dead[0].ts_ns for h in _hooks(out))


# --------------------------------------------------------------------------- match result
def test_dead_is_a_match_result_word():
    """Four of the owner's trials (2026-11-11_010429, 172957, 174648, 180136) ended "MATCH RESULT / DEAD"
    (killed, not sacrificed): with only SACRIFICED / ESCAPED known they had no outcome."""
    from deadbymapper.perception.screen_text import find_phrases, load_ui_strings

    strings = load_ui_strings("en")
    vocab = strings.screen_vocab("match_result")
    assert "DEAD" in vocab
    assert strings.screen["DEAD"][2] == "dead"
    assert set(find_phrases(["MATCH RESULT", "DEAD"], vocab)) == {"MATCH RESULT", "DEAD"}
    assert "DEAD" not in find_phrases(["DEADLINE"], vocab)  # a whole word, never part of one


# --------------------------------------------------------------------------- gate appearance status line
def test_gate_status_line_does_not_promise_a_model_it_cannot_build():
    """The owner's knowledge (2026-11-11): 6 gate openings in 2 trials, no model, and the line said
    "needs one more trial". Two trials ARE the documented minimum: the views did not agree."""
    from deadbymapper.learning.learners.gate_appearance import GateAppearanceLearner

    lr = GateAppearanceLearner()
    one = lr.describe({"harvests": 3, "sessions": 1})
    assert one == ["Saw you open 3 exit gates - needs one more trial to recognise them"]
    line = lr.describe({"harvests": 6, "sessions": 2, "model_points": 0})[0]
    assert "one more trial" not in line and "do not agree" in line
    assert "Recognises" in lr.describe({"harvests": 6, "sessions": 2, "model_points": 40})[0]


# --------------------------------------------------------------------------- the m21 reader, chosen explicitly
# The tests above run the reader that SHIPS (``legacy=None``: hud_reader.PORTRAITS_M21_LIVE, today the v6 reader) on
# the drawings they always had. The m21 reader is OFF; its behaviour on the same confusions is pinned here with
# ``legacy=False`` and the realistic icons of tests/hud_icons.py (more: tests/test_hud_portraits_m21.py).
def test_the_older_tests_run_the_reader_that_ships():
    assert PortraitTracker().legacy is hr.portraits_legacy() is (not hr.PORTRAITS_M21_LIVE)


def test_m21_the_pale_portrait_and_its_injured_form_are_no_glyph():
    img = _noise(1)
    _pale_face(img, 1)
    assert classify_slot(slot_crop(img, 1), legacy=False).state == "unknown"
    img = _noise(3)
    _pale_face(img, 1, injured=True)
    assert classify_slot(slot_crop(img, 1), legacy=False).state == "unknown"  # light that fits no icon is no icon


def _m21_hooked_over_warm_then_rehooked(pt: PortraitTracker) -> list:
    out, t = [], 0
    for _ in range(20):
        img = _warm_scene(7)
        for s in (0, 2, 3):
            _face(img, s)
        hud_icons.ICONS["hooked"](img, *_centre(1))
        out += pt.update(img, t)
        t += HALF
    for st, n in (("face", 20), ("downed", 8), ("carried", 8), ("hooked", 20)):
        for k in range(n):
            img = _noise(900 + k)
            for s in (0, 2, 3):
                _face(img, s)
            if st == "face":
                _face(img, 1, injured=True)
            else:
                hud_icons.ICONS[st](img, *_centre(1))
            out += pt.update(img, t)
            t += HALF
    return out


def test_m21_reads_the_icon_over_a_warm_scene_by_its_shape():
    img = _warm_scene(7)
    hud_icons.ICONS["hooked"](img, *_centre(1))
    assert classify_slot(slot_crop(img, 1), legacy=False).state == "hooked"
    pt = PortraitTracker(learn_refs=True, legacy=False)
    out = _m21_hooked_over_warm_then_rehooked(pt)
    assert len(_hooks(out)) == 1  # (its reference comes from the face that follows the icon)


def test_m21_a_teammate_hook_comes_straight_from_the_carry(monkeypatch):
    out = _scripted_run(monkeypatch, ["carried", "hooked"], step_s=11.0, legacy=False)
    assert len(_hooks(out)) == 1
    out = _scripted_run(monkeypatch, ["downed", "hooked"], step_s=11.0, legacy=False)
    assert _hooks(out) == []


def test_m21_a_teammate_skull_needs_dead_agree_reads(monkeypatch):
    cycle = ["injured", "downed", "carried", "hooked"]
    seq = ["healthy"] + cycle * 5 + ["dead"] * hr.DEAD_AGREE + cycle
    out = _scripted_run(monkeypatch, seq, step_s=11.0, legacy=False)
    assert len(_hooks(out)) == 3
    dead = [e for e in out if isinstance(e, TrialCueObserved) and e.cue == TrialCue.SURVIVOR_SACRIFICED]
    assert len(dead) == 1
    # C2 (docs/research/2026-12-18/hud.md, "Before it is switched on"; fixed by lane m22/hud,
    # docs/research/2026-12-19/hud.md): a skull replaced by an empty slot before DEAD_AGREE reads was LOST - the
    # trial ends seconds after a downed / hooked teammate dies, the HUD goes away. DEAD_THEN_EMPTY skulls and then an
    # empty slot are the death now.
    seq = ["healthy"] + cycle + ["dead"] * (hr.DEAD_AGREE - 1) + ["empty"] * 4
    out = _scripted_run(monkeypatch, seq, step_s=11.0, legacy=False)
    dead = [e for e in out if isinstance(e, TrialCueObserved) and e.cue == TrialCue.SURVIVOR_SACRIFICED]
    assert [e.detail for e in dead] == ["slot 1"]
    assert dead[0].ts_ns == int((1 + len(cycle) + hr.DEAD_AGREE - 1) * 11.0 * S)  # at the first empty read
    seq = ["healthy"] + cycle + ["dead"] * hr.DEAD_THEN_EMPTY + ["empty"] * 4
    out = _scripted_run(monkeypatch, seq, step_s=11.0, legacy=False)
    assert len([e for e in out if isinstance(e, TrialCueObserved) and e.cue == TrialCue.SURVIVOR_SACRIFICED]) == 1
    # ONE skull read before the slot goes dark is no death: on development data a single skull read in the last read
    # of the trial (the HUD fading into the scoreboard) came in 10 trials whose slot was never dead
    seq = ["healthy"] + cycle + ["dead"] * (hr.DEAD_THEN_EMPTY - 1) + ["empty"] * 4
    out = _scripted_run(monkeypatch, seq, step_s=11.0, legacy=False)
    assert not [e for e in out if isinstance(e, TrialCueObserved) and e.cue == TrialCue.SURVIVOR_SACRIFICED]
    # (the shipped v6 reader is pinned bit for bit by tests/test_hud_legacy_pin.py)


def _sacrificed(out: list) -> list[TrialCueObserved]:
    return [e for e in out if isinstance(e, TrialCueObserved) and e.cue == TrialCue.SURVIVOR_SACRIFICED]


_TO_HOOK = ["healthy", "injured", "downed", "carried", "hooked"]


def test_m21_a_skull_at_the_end_of_the_trial_is_the_last_word(monkeypatch):
    """The trial ends (scoreboard) while a teammate's skull shows: no empty read comes, the streak is short of
    DEAD_AGREE. ``finish`` - called by the pipeline when the trial ends - settles it."""
    seq = _TO_HOOK + ["dead"] * hr.DEAD_THEN_EMPTY
    monkeypatch.setattr(hr, "classify_slot", _scripted(seq))
    pt = PortraitTracker(agree=1, legacy=False)
    out = []
    for i in range(len(seq)):
        out += pt.update(np.zeros((H, W, 3), np.uint8), int(i * 11.0 * S))
    assert not _sacrificed(out)
    end = pt.finish(int(len(seq) * 11.0 * S))
    assert [(e.detail, e.ts_ns, e.source) for e in _sacrificed(end)] == [
        ("slot 1", int((len(seq) - 1) * 11.0 * S), "hud")
    ]
    assert pt.finish(int((len(seq) + 1) * 11.0 * S)) == []  # once
    # a single skull read at the end is no death; a slot that is dead already gets nothing twice; v6 never adds
    for seq, legacy in (
        ([*_TO_HOOK, "dead"], False),
        (_TO_HOOK + ["dead"] * hr.DEAD_AGREE, False),
        (_TO_HOOK + ["dead"] * hr.DEAD_THEN_EMPTY, True),
    ):
        monkeypatch.setattr(hr, "classify_slot", _scripted(seq))
        pt = PortraitTracker(agree=1, legacy=legacy)
        for i in range(len(seq)):
            pt.update(np.zeros((H, W, 3), np.uint8), int(i * 11.0 * S))
        assert pt.finish(int(len(seq) * 11.0 * S)) == [], seq


def test_m21_the_pipeline_settles_the_portraits_when_the_trial_ends(monkeypatch):
    from deadbymapper.perception import pipeline as pl
    from deadbymapper.world.map_registry import MapRegistry

    reg = MapRegistry.load()
    for legacy in (False, True):
        pipe = pl.PerceptionPipeline(reg, None, flow_enabled=False, heart_enabled=False, portraits_legacy=legacy)
        calls = []
        monkeypatch.setattr(pipe.portraits, "finish", lambda ts, _c=calls: _c.append(ts) or ["settled"])
        out: list = []
        pipe._start_trial(5, real_start=True)
        pipe._end_trial(7, out)
        assert calls == [7] and "settled" in out  # before the tracker forgets the trial
    assert PortraitTracker(legacy=True).finish(0) == []
