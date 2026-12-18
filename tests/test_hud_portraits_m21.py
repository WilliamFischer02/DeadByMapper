"""Portrait column, m21 reader: the causes found on the owner's recordings (docs/research/2026-12-18/hud.md),
reproduced with DRAWN icons (tests/hud_icons.py). Each test also pins what the v6 reader (``legacy=True``, what
trial_timeline v6 digests were made with) does with the same picture.

(a) a carried teammate read as "hooked": the progress pie's white edge at 12 o'clock joins the carried figure;
    the escape door is taken for a carry and a hook; a killer-power icon after a down fits the hook.
(b) the player's own hook missed: the own ring passes the skin test (every icon reads as a face), and a hook
    after a missed carry was never accepted (injured -> hooked was not a plausible step).
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

import hud_icons  # tests/hud_icons.py (pytest puts tests/ on the path)
from deadbymapper.core.events import PlayerStatus, PlayerStatusObserved, TrialCue, TrialCueObserved
from deadbymapper.perception import hud_reader as hr
from deadbymapper.perception.hud_reader import SLOT_X, SLOT_YS, PortraitTracker, classify_slot, slot_crop

W, H = 1280, 720
HALF = 500_000_000  # the pipeline reads the portraits at 2 Hz


def _noise(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.integers(25, 90, (H // 8, W // 8, 3), dtype=np.uint8)
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_NEAREST)


def _centre(slot: int) -> tuple[int, int]:
    return round(SLOT_X * W), round(SLOT_YS[slot] * H)


def _face(img: np.ndarray, slot: int, *, injured: bool = False, variant: int = 0) -> None:
    cx, cy = _centre(slot)
    cv2.circle(img, (cx, cy), 26, (20, 20, 20), -1)
    cv2.ellipse(img, (cx, cy + 2), (12, 15), 0, 0, 360, (120, 160, 210), -1)
    for dx in (-5, 5):
        cv2.circle(img, (cx + dx, cy - 2 + variant), 2, (40, 50, 70), -1)
    cv2.line(img, (cx - 4, cy + 8), (cx + 4, cy + 8), (60, 70, 110), 1)
    cv2.line(img, (cx - 9, cy - 9 + slot), (cx + 9, cy - 11 + slot), (50, 60, 90), 2)  # each slot its own face
    if injured:
        for d in (-6, 0, 6):
            cv2.line(img, (cx - 12 + d, cy + 12), (cx + 8 + d, cy - 12), (0, 0, 230), 2)


def _pale_face(img: np.ndarray, slot: int) -> None:
    """Grey skin and thin white hair: no skin-tone pixels; the hair is light (tests/test_perception_portraits.py)."""
    cx, cy = _centre(slot)
    cv2.circle(img, (cx, cy), 26, (20, 20, 20), -1)
    cv2.ellipse(img, (cx, cy + 3), (10, 13), 0, 0, 360, (100, 104, 108), -1)
    hair = (215, 215, 220)
    cv2.ellipse(img, (cx, cy - 2), (13, 13), 0, 180, 360, hair, 2)
    for x0, x1 in ((-13, -12), (13, 12), (-9, -10), (9, 10)):
        cv2.line(img, (cx + x0, cy - 2), (cx + x1, cy + 17), hair, 1)


def _icon(img: np.ndarray, slot: int, state: str, *, ring: bool = False, pie: bool = False) -> None:
    cx, cy = _centre(slot)
    if ring:
        hud_icons.own_ring(img, cx, cy)
    if state == "carried":
        hud_icons.carried(img, cx, cy, pie_edge=pie)
    else:
        hud_icons.ICONS[state](img, cx, cy)


def _frame(seed: int, slots: dict[int, object]) -> np.ndarray:
    """``slots``: slot -> "healthy" / "injured" (a face) / "pale" / an icon name / a callable(img, slot)."""
    img = _noise(seed)
    for s in range(4):
        what = slots.get(s, "healthy")
        if callable(what):
            what(img, s)
        elif what in ("healthy", "injured"):
            _face(img, s, injured=what == "injured")
        elif what == "pale":
            _pale_face(img, s)
        else:
            _icon(img, s, str(what))
    return img


def _run(pt: PortraitTracker, script: list[dict[int, object]], t0: int = 0) -> list:
    out = []
    for i, slots in enumerate(script):
        out += pt.update(_frame(300 + i, slots), t0 + i * HALF)
    return out


def _hooks(out: list) -> list[str]:
    return [e.detail for e in out if isinstance(e, TrialCueObserved) and e.cue == TrialCue.SURVIVOR_HOOKED]


def _own(out: list) -> list[PlayerStatus]:
    return [e.status for e in out if isinstance(e, PlayerStatusObserved)]


# ------------------------------------------------------------------ the shapes
@pytest.mark.parametrize("state", ["hooked", "carried", "downed", "dead", "escaped"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_each_icon_is_named_by_its_shape(state, seed):
    img = _noise(seed)
    _icon(img, 2, state)
    assert classify_slot(slot_crop(img, 2)).state == state


def test_the_pie_edge_does_not_turn_a_carry_into_a_hook():
    """(a): the white radial edge of the progress pie joins the carried figure; v6 saw a tall, empty shape."""
    img = _noise(3)
    _icon(img, 1, "carried", pie=True)
    crop = slot_crop(img, 1)
    assert classify_slot(crop, legacy=True).state == "hooked"
    assert classify_slot(crop).state == "carried"


@pytest.mark.parametrize("state", ["hooked", "carried", "downed", "dead"])
def test_the_own_ring_does_not_make_an_icon_a_face(state):
    """(b): the ring around the player's own portrait passes the skin test; v6 read every icon as a face."""
    img = _noise(4)
    _icon(img, 0, state, ring=True)
    crop = slot_crop(img, 0)
    assert classify_slot(crop, legacy=True).state in ("healthy", "injured")
    assert classify_slot(crop).state == state


def test_light_that_fits_no_icon_is_unknown_not_a_glyph():
    img = _noise(5)
    _pale_face(img, 3)
    crop = slot_crop(img, 3)
    assert classify_slot(crop, legacy=True).state in hr.GLYPH_STATES
    assert classify_slot(crop).state == "unknown"
    blob = _noise(5)
    cx, cy = _centre(3)
    cv2.circle(blob, (cx, cy), 8, (235, 235, 235), -1)  # a round light blob: v6 called it "carried"
    assert classify_slot(slot_crop(blob, 3)).state == "unknown"


# ------------------------------------------------------------------ teammates
def test_a_white_haired_teammate_without_a_reference_is_never_hooked():
    """A replay started mid-trial (no references): the hair read as carried / hooked made hooks in v6."""
    script = [{2: "pale"}] * 30
    pt = PortraitTracker(learn_refs=False)
    out = _run(pt, script)
    assert _hooks(out) == [] and pt.states[2] is None


def test_the_escape_door_is_no_hook_and_no_death():
    script = [{1: "injured"}] * 4 + [{1: "escaped"}] * 20
    pt = PortraitTracker()
    pt.reset(learn_refs=True)
    out = _run(pt, script)
    assert [e for e in out if isinstance(e, TrialCueObserved)] == []
    assert pt.states[1] in ("healthy", "injured")  # whatever the face said, never a glyph


def test_a_teammate_hook_comes_straight_from_the_carry():
    carry = [{1: "healthy"}] * 4 + [{1: "downed"}] * 4 + [{1: "carried"}] * 4 + [{1: "hooked"}] * 6
    pt = PortraitTracker()
    pt.reset(learn_refs=True)
    assert _hooks(_run(pt, carry)) == ["slot 1"]
    # a hook-shaped icon right after a down (dev half: a killer-power icon, a figure in a starburst) is not a hook
    no_carry = [{1: "healthy"}] * 4 + [{1: "downed"}] * 4 + [{1: "hooked"}] * 8
    pt = PortraitTracker()
    pt.reset(learn_refs=True)
    assert _hooks(_run(pt, no_carry)) == []
    legacy = PortraitTracker(legacy=True)
    legacy.reset(learn_refs=True)
    assert _hooks(_run(legacy, no_carry)) == ["slot 1"]


def test_a_teammate_death_needs_a_steady_skull():
    """The skull is for good: 5 reads in a row; an unknown or an escape-door read breaks the streak (the door
    over a red scene once fitted the skull: 2026-12-16_121600, development half)."""
    start = [{2: "healthy"}] * 4
    flicker = start + [{2: "dead"}, {2: "dead"}, {2: "pale"}, {2: "dead"}, {2: "escaped"}, {2: "dead"}, {2: "dead"}] * 3
    pt = PortraitTracker()
    pt.reset(learn_refs=True)
    out = _run(pt, flicker)
    assert not [e for e in out if isinstance(e, TrialCueObserved) and e.cue == TrialCue.SURVIVOR_SACRIFICED]
    steady = start + [{2: "dead"}] * 5
    pt = PortraitTracker()
    pt.reset(learn_refs=True)
    out = _run(pt, steady)
    assert [e.cue for e in out if isinstance(e, TrialCueObserved)] == [TrialCue.SURVIVOR_SACRIFICED]


# ------------------------------------------------------------------ the player's own slot
def test_the_own_hook_is_accepted_after_a_missed_carry():
    """(b): 2026-11-11_004523 - injured while the hook showed for 48 s; injured -> hooked was not plausible."""
    script = [{0: "healthy"}] * 4 + [{0: "injured"}] * 4 + [{0: "hooked"}] * 7
    pt = PortraitTracker()
    pt.reset(learn_refs=True)
    out = _run(pt, script)
    assert _own(out) == [PlayerStatus.HEALTHY, PlayerStatus.INJURED, PlayerStatus.HOOKED]
    assert pt.hooks == 1
    hooked = next(e for e in out if isinstance(e, PlayerStatusObserved) and e.status == PlayerStatus.HOOKED)
    assert hooked.ts_ns == (8 + hr.OWN_HOOK_AGREE - 1) * HALF  # needs OWN_HOOK_AGREE reads, not 3
    legacy = PortraitTracker(legacy=True)
    legacy.reset(learn_refs=True)
    assert PlayerStatus.HOOKED not in _own(_run(legacy, script))
    short = [{0: "injured"}] * 4 + [{0: "hooked"}] * (hr.OWN_HOOK_AGREE - 1) + [{0: "injured"}] * 3
    pt = PortraitTracker()
    pt.reset(learn_refs=True)
    assert PlayerStatus.HOOKED not in _own(_run(pt, short))


def test_the_own_hook_with_the_ring_after_the_carry():
    """With the start-of-trial references learned: carried (from the progress label) -> the hook under the ring."""

    def ringed_hook(img, s):
        _icon(img, s, "hooked", ring=True)

    pt = PortraitTracker()
    pt.reset(learn_refs=True)
    _run(pt, [{}] * 8)  # everyone's portrait: references
    assert all(r is not None for r in pt.refs)
    pt.force_own("carried")
    out = _run(pt, [{0: ringed_hook}] * 6, t0=10 * HALF)
    assert _own(out) == [PlayerStatus.HOOKED]
    legacy = PortraitTracker(legacy=True)
    legacy.reset(learn_refs=True)
    _run(legacy, [{}] * 8)
    legacy.force_own("carried")
    assert PlayerStatus.HOOKED not in _own(_run(legacy, [{0: ringed_hook}] * 6, t0=10 * HALF))


def test_skin_colour_that_is_not_the_slots_face_is_unknown():
    """With a reference, a colour "face" that does not match it (a ring or a warm scene around an icon) has no
    vote; the slot's own face still reads, injured or not."""

    def warm_blob(img, s):
        cx, cy = _centre(s)
        cv2.circle(img, (cx, cy), 20, (90, 140, 210), -1)

    pt = PortraitTracker()
    pt.reset(learn_refs=True)
    _run(pt, [{}] * 8)
    assert pt.refs[1] is not None
    assert pt.read_slot(_frame(1, {1: warm_blob}), 1, 9 * HALF).state == "unknown"
    assert pt.read_slot(_frame(2, {1: "injured"}), 1, 10 * HALF).state == "injured"
    legacy = PortraitTracker(legacy=True)
    legacy.reset(learn_refs=True)
    _run(legacy, [{}] * 8)
    assert legacy.read_slot(_frame(1, {1: warm_blob}), 1, 9 * HALF).state == "healthy"


# ------------------------------------------------------------------ wiring
def test_the_m21_reader_is_off_by_default_and_one_switch_turns_it_on(monkeypatch):
    from deadbymapper.learning.learners import trial_timeline as tt
    from deadbymapper.perception import pipeline as pl
    from deadbymapper.world.map_registry import MapRegistry

    reg = MapRegistry.load()

    def build(**kw):
        return pl.PerceptionPipeline(reg, None, flow_enabled=False, heart_enabled=False, **kw)

    assert pl.PORTRAITS_M21_LIVE is False  # the held-out stop rule was not met in its strict reading (hud.md)
    assert build().portraits.legacy is True
    assert build(portraits_legacy=False).portraits.legacy is False
    monkeypatch.setattr(pl, "PORTRAITS_M21_LIVE", True)
    assert build().portraits.legacy is False
    assert build(portraits_legacy=True).portraits.legacy is True
    monkeypatch.setattr(tt, "PORTRAITS_M21_FROM", None)
    assert tt.portraits_legacy("2030-01-01_000000")
    monkeypatch.setattr(tt, "PORTRAITS_M21_FROM", "2026-12-19")
    assert tt.portraits_legacy("2026-12-18_235959") and tt.portraits_legacy("2026-11-11_004523")
    assert not tt.portraits_legacy("2026-12-19_000001")


def test_the_shape_test_is_cheap():
    """The budget: 4 slots at 2 Hz. One read of a 49 px crop must stay far below a millisecond or two."""
    import time

    img = _noise(6)
    _icon(img, 1, "hooked")
    crop = slot_crop(img, 1)
    classify_slot(crop)
    t = time.perf_counter()
    for _ in range(200):
        classify_slot(crop)
    assert (time.perf_counter() - t) / 200 < 0.002
