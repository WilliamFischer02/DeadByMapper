"""The v6 portrait reader (``legacy=True``: what the app ships while ``hud_reader.PORTRAITS_M21_LIVE`` is False, and
what every trial_timeline v6 digest was made with) is PINNED bit for bit, so that an edit to a shared helper cannot move
it unnoticed.

The pinned values were taken by running the code of commit 9212a62 (the merge base of lane m21/hud, before the m21
reader existed): a detached worktree of 9212a62, ``PYTHONPATH=<that worktree>/src;<this repo>/tests``, a script that
calls ``classify_slot(crop)`` and ``PortraitTracker()`` (no ``legacy`` argument existed) on the scenes of
tests/hud_icons_v6.py and prints the states, the events and a SHA-256 over every value (states, skin, red, light,
aspect rounded to 6 decimals; events with their read index, type, value, detail, confidence). The same script with
today's code and ``legacy=True`` printed the identical output (2026-12-18, on the laptop). To re-pin after a DELIBERATE
change of the v6 reader: say so in docs/DECISIONS.md - old digests would no longer re-extract the same.

The scenes: the old drawn glyphs (tests at 9212a62) and the m21 icons (tests/hud_icons.py: with the own ring and under
the progress pie's edge) over noise and over a warm wall, faces and empty slots in slots 0, 1 and 3; the tracker script
passes through the paths m21 changed (own hook after a missed carry, carried -> hooked, the escape door, the skull).
"""

from __future__ import annotations

import hashlib
import json

import hud_icons_v6 as fx  # tests/hud_icons_v6.py (pytest puts tests/ on the path)
from deadbymapper.perception import hud_reader as hr

PINNED_SHA = "0d94c7f16ffe9aab9006b1c31d8948016a5016f59b58c2216e377d76bcc2aca3"

PINNED_STATES = {
    "noise/old/downed/slot0": "downed",
    "noise/old/carried/slot0": "carried",
    "noise/old/hooked/slot0": "hooked",
    "noise/old/dead/slot0": "dead",
    "noise/icon/hooked/slot0": "hooked",
    "noise/icon/carried/slot0": "carried",
    "noise/icon/downed/slot0": "downed",
    "noise/icon/dead/slot0": "dead",
    "noise/icon/escaped/slot0": "hooked",
    "noise/ring/hooked/slot0": "healthy",
    "noise/ring/carried/slot0": "healthy",
    "noise/pie/carried/slot0": "hooked",
    "noise/face/healthy/slot0": "healthy",
    "noise/face/injured/slot0": "injured",
    "noise/empty/slot0": "empty",
    "noise/old/downed/slot1": "downed",
    "noise/old/carried/slot1": "carried",
    "noise/old/hooked/slot1": "hooked",
    "noise/old/dead/slot1": "dead",
    "noise/icon/hooked/slot1": "hooked",
    "noise/icon/carried/slot1": "carried",
    "noise/icon/downed/slot1": "downed",
    "noise/icon/dead/slot1": "dead",
    "noise/icon/escaped/slot1": "hooked",
    "noise/ring/hooked/slot1": "healthy",
    "noise/ring/carried/slot1": "healthy",
    "noise/pie/carried/slot1": "hooked",
    "noise/face/healthy/slot1": "healthy",
    "noise/face/injured/slot1": "injured",
    "noise/empty/slot1": "empty",
    "noise/old/downed/slot3": "downed",
    "noise/old/carried/slot3": "carried",
    "noise/old/hooked/slot3": "hooked",
    "noise/old/dead/slot3": "dead",
    "noise/icon/hooked/slot3": "hooked",
    "noise/icon/carried/slot3": "carried",
    "noise/icon/downed/slot3": "downed",
    "noise/icon/dead/slot3": "dead",
    "noise/icon/escaped/slot3": "hooked",
    "noise/ring/hooked/slot3": "healthy",
    "noise/ring/carried/slot3": "healthy",
    "noise/pie/carried/slot3": "hooked",
    "noise/face/healthy/slot3": "healthy",
    "noise/face/injured/slot3": "injured",
    "noise/empty/slot3": "empty",
    "warm/old/downed/slot0": "healthy",
    "warm/old/carried/slot0": "healthy",
    "warm/old/hooked/slot0": "healthy",
    "warm/old/dead/slot0": "healthy",
    "warm/icon/hooked/slot0": "healthy",
    "warm/icon/carried/slot0": "healthy",
    "warm/icon/downed/slot0": "healthy",
    "warm/icon/dead/slot0": "injured",
    "warm/icon/escaped/slot0": "healthy",
    "warm/ring/hooked/slot0": "healthy",
    "warm/ring/carried/slot0": "healthy",
    "warm/pie/carried/slot0": "healthy",
    "warm/face/healthy/slot0": "healthy",
    "warm/face/injured/slot0": "injured",
    "warm/empty/slot0": "healthy",
    "warm/old/downed/slot1": "healthy",
    "warm/old/carried/slot1": "healthy",
    "warm/old/hooked/slot1": "healthy",
    "warm/old/dead/slot1": "healthy",
    "warm/icon/hooked/slot1": "healthy",
    "warm/icon/carried/slot1": "healthy",
    "warm/icon/downed/slot1": "healthy",
    "warm/icon/dead/slot1": "injured",
    "warm/icon/escaped/slot1": "healthy",
    "warm/ring/hooked/slot1": "healthy",
    "warm/ring/carried/slot1": "healthy",
    "warm/pie/carried/slot1": "healthy",
    "warm/face/healthy/slot1": "healthy",
    "warm/face/injured/slot1": "injured",
    "warm/empty/slot1": "healthy",
    "warm/old/downed/slot3": "healthy",
    "warm/old/carried/slot3": "healthy",
    "warm/old/hooked/slot3": "healthy",
    "warm/old/dead/slot3": "healthy",
    "warm/icon/hooked/slot3": "healthy",
    "warm/icon/carried/slot3": "healthy",
    "warm/icon/downed/slot3": "healthy",
    "warm/icon/dead/slot3": "injured",
    "warm/icon/escaped/slot3": "healthy",
    "warm/ring/hooked/slot3": "healthy",
    "warm/ring/carried/slot3": "healthy",
    "warm/pie/carried/slot3": "healthy",
    "warm/face/healthy/slot3": "healthy",
    "warm/face/injured/slot3": "injured",
    "warm/empty/slot3": "healthy",
}

# (read index at 2 Hz, event type, status / cue, detail, confidence)
PINNED_EVENTS = [
    (2, "PlayerStatusObserved", "healthy", "", 0.7),
    (12, "PlayerStatusObserved", "injured", "", 0.7),
    (20, "TrialCueObserved", "survivor_hooked", "slot 1", 0.6),
    (26, "PlayerStatusObserved", "downed", "", 0.7),
    (32, "PlayerStatusObserved", "healthy", "", 0.7),
    (46, "PlayerStatusObserved", "injured", "", 0.7),
    (62, "TrialCueObserved", "survivor_hooked", "slot 1", 0.6),
    (68, "PlayerStatusObserved", "healthy", "", 0.7),
    (118, "PlayerStatusObserved", "downed", "", 0.7),
    (122, "PlayerStatusObserved", "carried", "", 0.7),
    (126, "PlayerStatusObserved", "hooked", "", 0.7),
    (126, "TrialCueObserved", "survivor_hooked", "slot 1", 0.6),
    (134, "PlayerStatusObserved", "injured", "", 0.7),
    (144, "PlayerStatusObserved", "healthy", "", 0.7),
    (154, "TrialCueObserved", "survivor_sacrificed", "slot 1", 0.6),
]


def _rows() -> list[list]:
    rows = []
    for name, img, slot in fx.scenes():
        r = hr.classify_slot(hr.slot_crop(img, slot), legacy=True)
        rows.append([name, r.state, round(r.skin, 6), round(r.red, 6), round(r.light, 6), round(r.aspect, 6)])
    return rows


def _events() -> list[list]:
    pt = hr.PortraitTracker(legacy=True)
    pt.reset(learn_refs=True)
    out = []
    for ts, img in fx.tracker_frames():
        for e in pt.update(img, ts):
            val = getattr(e, "status", None) or getattr(e, "cue", None)
            out.append([ts // fx.HALF, type(e).__name__, val.value, e.detail, round(e.confidence, 6)])
    return out


def test_the_fixture_uses_the_readers_slot_centres():
    assert (fx.SLOT_X, fx.SLOT_YS) == (hr.SLOT_X, hr.SLOT_YS)


def test_v6_classify_slot_states_are_pinned():
    got = {r[0]: r[1] for r in _rows()}
    assert got == PINNED_STATES


def test_v6_tracker_events_are_pinned():
    assert [tuple(e) for e in _events()] == PINNED_EVENTS


def test_v6_reader_is_bit_identical_to_9212a62():
    blob = json.dumps({"rows": _rows(), "events": _events()}, sort_keys=True).encode()
    assert hashlib.sha256(blob).hexdigest() == PINNED_SHA


def test_the_flag_is_effective_on_the_pinned_scenes():
    """The m21 reader reads some of the same scenes differently (else the pin would prove nothing about ``legacy``)."""
    differ = []
    for name, img, slot in fx.scenes():
        crop = hr.slot_crop(img, slot)
        if hr.classify_slot(crop, legacy=True).state != hr.classify_slot(crop, legacy=False).state:
            differ.append(name)
    assert "noise/pie/carried/slot1" in differ and "noise/icon/escaped/slot1" in differ
    assert "noise/ring/hooked/slot0" in differ
