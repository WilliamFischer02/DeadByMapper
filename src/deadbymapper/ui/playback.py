"""Watching a trial back on the Routes page (outside trials only).

What it shows, all on the trial's own clock (seconds since the trial started):
    * the trial's TIMED route - ``trial_tracks`` evidence integrated at the same turn rate the route list
      draws it with (``localization.layout_learning.map_trials`` -> ``TrialData.aligned_dpc``), so the
      cursor walks exactly the drawn line;
    * where the player was at any moment (position + camera heading in the route frame, or no heading
      while downed / carried / hooked - the camera is not the player's then);
    * the moments worth jumping to: the player's hotkey marks (session events), generator / gate / heal
      stops (``trial_tracks``), own status spans, generators done and gates powered (``trial_timeline``),
      and what the player did at places - pallets dropped, vaults, out of the basement (``PlaceObserved`` in
      the session events; ``places_from_acts``: the live pane's rules);
    * the stored learn video of the TRIAL SPAN only.

PRIVACY (hard rule): only the player's own trial picture is ever SHOWN (``safe_video_windows``): not
the lobby, the loading screen, the scoreboard at the end of the span (the span ends on its second
reading), the Esc menu, nor anything after the player's own death or escape (the result screen, then
other players). Those screens print the other players' names where the recorder's mask is not. Inside
the trial the recorder blacked out the name column before the frame was stored, and playback blacks it
out again on every frame it shows (``name_mask_rects``: every candidate layout, at the trial's HUD scale).
A seek may decode a few frames ahead of the one asked for; none of them is shown. Nothing here reads
text from a frame, and frames never leave the process (an image provider hands them to the scene
graph).

Threads: ``PlaybackLoader`` and ``TrialPlayer`` are PLAIN objects. A worker thread must never hold a
QObject (CLAUDE.md: the last reference dropped on a worker destroys the bridge and its timers there).
The bridge polls them from its refresh timer; ``FrameProvider`` (a QObject owned by the QML engine)
only reads ``FrameStore``.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import threading
import time
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..localization.exit_tail import EXIT_TAIL_M, exit_from_ticks, trailing_exit

log = logging.getLogger(__name__)

PATH_STEP_M = 0.75  # drawn polyline: a point every 0.75 m walked (the list's route uses 1 m)
PATH_MAX_POINTS = 1500  # ... at most (a long trial thins evenly); each point carries its trial time
FRAME_CACHE = 8  # decoded frames kept (about 3 MB each at 1280x800): scrubbing back and forth is instant
GRAB_MAX = 15  # a forward jump up to this many frames decodes through; a longer one seeks (GOP ~12)
MIN_FRAME_S = 1.0 / 30.0  # never publish frames faster than the dashboard refreshes
SPEEDS = (1.0, 2.0, 4.0, 8.0)
# Which frames of a trial span may be shown (safe_video_windows):
TRIAL_PICTURE_STATES = ("in_match", "intro")
OWN_TRIAL_OVER = ("dead", "escaped")  # after these the screen is the result screen / other players
# The own state from which a death is several readings away. "injured" is not enough: on 2026-11-11_010429 the
# HUD's last word before the death was "injured" (downed and hooked were never read).
WELL = ("healthy",)
GATE_CUES = ("exit_gates_powered", "exit_gate_opened")
EDGE_BEFORE_S = 3.0  # cut this long before the first reading of a non-trial screen (fade-in, the 2nd reading)
EDGE_AFTER_S = 1.0  # opens this long after the trial picture is back from the Esc menu ...
WALK_WITHIN_S = 60.0  # ... if, this soon after it, the player's forward key was held for at least
WALK_WINDOW_S = 10.0  # WALK_SHARE of WALK_WINDOW_S: their own trial goes on (walked_on)
WALK_SHARE = 0.7
HIDDEN_MIN_S = 2.0  # a stretch without picture longer than this is said in words, never bridged with the last frame
HIDDEN_TAIL_MIN_S = 5.0  # ... at the end of the trial: the last EDGE_BEFORE_S are always cut, nobody misses those
END_SLACK_S = 15.0  # the end screen's first reading may come this long after the span's end (a trial ended
#                     by the Esc-menu rule or a dark fade): still the evidence that the picture stopped
TOO_LARGE = 1.05  # a route longer than the map's longest diagonal by this much cannot lie inside it
MASK_HUD_STEP = 0.05  # margin around a known HUD scale
MASK_HUD_SCALES = tuple(round(0.5 + 0.05 * n, 2) for n in range(21))  # 0.5 .. 1.5: learn_capture.mask_hud_scale
GATE_AT_WALL_M = 4.0  # an exit-gate mark within this of the outer wall "sits at the wall"
OUTSIDE_TOL_M = 1.0  # a route point less than this outside the outline counts as inside (wall hugging)
STEP_PAST_S = 0.6  # "previous event" skips one that is just behind the playhead (else it sticks there)

# Own statuses: what the indicator says, and whose camera it is. The camera is the player's only while
# healthy or injured (CLAUDE.md: carried / hooked turn it without the mouse; downed is excluded as well).
STATUS_WORD = {
    "downed": "Downed",
    "carried": "Carried",
    "hooked": "On the hook",
    "in_locker": "In a locker",
    "dead": "Dead",
    "escaped": "Escaped",
}
SPAN_STATUSES = ("downed", "carried", "hooked")
STOP_WORD = {
    "generator": "Generator",
    "exit_gate": "Exit gate",
    "heal": "Healing",
    "hook": "Unhooking",
    "mend": "Mending",
    "cleanse": "Totem",
    "chest": "Chest",
    "interact?": "Working on something",
}
MARK_WORD = {
    "generator": "Your generator mark",
    "exit_gate": "Your exit gate mark",
    "note": "Your note",
    "floor_change": "You changed floor",
}


# =========================================================================== data
@dataclass
class PlaybackData:
    """One trial, ready to watch back. Times are trial seconds; positions are route-frame metres."""

    key: str
    session: str
    trial: int
    map_id: str
    start_ns: int
    end_ns: int
    t: np.ndarray  # (N,) sample times
    x: np.ndarray
    y: np.ndarray
    cam: np.ndarray  # (N,) camera heading, degrees clockwise from the route frame's up
    statuses: list[tuple[float, str]]  # own status changes (t, value), sorted
    path: list[tuple[float, float, float]]  # drawn polyline (x, y, t)
    stops: list[dict[str, Any]] = field(default_factory=list)
    marks: list[dict[str, Any]] = field(default_factory=list)
    # what the player did at places (places_from_acts): {t, x, y, kind: pallet | vault | basement, visits}
    places: list[dict[str, Any]] = field(default_factory=list)
    ticks: list[dict[str, Any]] = field(default_factory=list)  # every moment worth jumping to, by time
    counter: list[tuple[float, int]] = field(default_factory=list)  # HUD generator counter readings (t, remaining)
    spans: list[dict[str, Any]] = field(default_factory=list)
    suggestions: list[dict[str, Any]] = field(default_factory=list)
    session_dir: Path | None = None
    frames: list[tuple[int, int, int]] = field(default_factory=list)  # showable (segment, index, ts_ns)
    name_mask: tuple[tuple[float, float, float, float], ...] = ()  # blacked out on every frame shown
    dpc: float = 0.0  # the turn rate the drawn route has (saved with a placement made on it)
    video_note: str = ""  # why there is no (or not all) video, in words; "" = all there
    hidden: list[dict[str, Any]] = field(default_factory=list)  # stretches without picture (hidden_spans)
    frame_w: int = 0
    frame_h: int = 0
    length: np.ndarray = field(default_factory=lambda: np.zeros(0))  # (N,) path length walked (m)

    def l_at(self, t: float) -> float:
        """Path length at trial time ``t``: which leg of a bent route a point belongs to."""
        return round(float(np.interp(t, self.t, self.length)), 2) if len(self.length) else 0.0

    @property
    def duration(self) -> float:
        return max(0.0, (self.end_ns - self.start_ns) / 1e9)

    @property
    def path_t(self) -> np.ndarray:
        return np.array([p[2] for p in self.path], dtype=np.float64)


def fmt_time(t: float) -> str:
    s = max(0, int(t))
    return f"{s // 60}:{s % 60:02d}"


def status_at(statuses: list[tuple[float, str]], t: float) -> str:
    """Own status at trial time ``t`` (sample-and-hold; "" before the first reading)."""
    k = bisect_right([s[0] for s in statuses], t) - 1
    return statuses[k][1] if k >= 0 else ""


def in_span_frames(index: list[tuple[int, int, int]], start_ns: int, end_ns: int) -> list[tuple[int, int, int]]:
    """The recorded frames inside a time span."""
    return [f for f in index if start_ns <= f[2] <= end_ns]


def walked_on(samples: Any, t_s: float) -> bool:
    """The player's own trial goes on after ``t_s`` (seconds into the trial): their forward key was held for
    most of some WALK_WINDOW_S within the next WALK_WITHIN_S. ``samples``: localization.track.TrackSamples."""
    from ..localization.track import K_FWD

    t = np.asarray(samples.t_ms, dtype=np.float64) / 1000.0
    sel = (t >= t_s) & (t < t_s + WALK_WITHIN_S)
    held = ((np.asarray(samples.keys)[sel] & K_FWD) != 0).astype(np.float64)
    if len(held) < 2:
        return False
    n = round(WALK_WINDOW_S / max(float(np.median(np.diff(t[sel]))), 1e-3))
    if n < 1 or len(held) < n:
        return False  # the trial ended too soon after the menu to tell
    return float(np.convolve(held, np.ones(n), mode="valid").max()) >= WALK_SHARE * n


def cannot_have_ended(items: list[dict[str, Any]], start_ns: int, t_ns: int) -> bool:
    """The player's trial can hardly have been over at ``t_ns``: the HUD last showed them healthy (a death
    would mean that injured, downed and hooked were all missed) and generators were still to do (an escape
    needs power, or the hatch). Nothing read = not known = False; of readings at one time all must agree."""

    def last(kind: str) -> list[dict[str, Any]]:
        seen = [i for i in items if i.get("kind") == kind and start_ns <= int(i.get("t_ns", -1) or -1) <= t_ns]
        newest = max((int(i["t_ns"]) for i in seen), default=0)
        return [i for i in seen if int(i["t_ns"]) == newest]

    status, counter = last("status"), last("gen_counter")
    if not status or not counter:
        return False
    powered = any(
        i.get("kind") == "cue" and str(i.get("cue")) in GATE_CUES and start_ns <= int(i.get("t_ns", -1) or -1) <= t_ns
        for i in items
    )
    well = all(i.get("status") in WELL for i in status)
    return well and all(int(i.get("remaining", 0) or 0) > 0 for i in counter) and not powered


def escaped_later(items: list[dict[str, Any]], start_ns: int, t_closed: int, t_back: int, end_ns: int) -> bool:
    """The player's own trial still ran when the menu came (``t_closed``) and the picture came back (``t_back``).
    Two ways it could have been over, and what rules each out:

    * they had DIED (a scoreboard misread as the menu, then SPECTATE): then the result at the end of the span is not
      "escaped". It must be the last own status, with no "dead" after the menu;
    * they had ESCAPED (the closing scene misread as the menu, then SPECTATE; review of M19, the BLOCK): nobody leaves
      before the gates have power, so generators must have been left when the menu came - read, not assumed. (The hatch
      lets someone out earlier, but only the last survivor: nobody is left to spectate. Not seen in a recording yet.)"""
    own = sorted(
        (int(i.get("t_ns", -1) or -1), str(i.get("status", "")))
        for i in items
        if i.get("kind") == "status" and t_back <= int(i.get("t_ns", -1) or -1) <= end_ns + int(END_SLACK_S * 1e9)
    )
    if not own or own[-1][1] != "escaped" or any(st == "dead" for _t, st in own):
        return False
    before = [i for i in items if start_ns <= int(i.get("t_ns", -1) or -1) <= t_closed]
    if any(i.get("kind") == "cue" and str(i.get("cue")) in GATE_CUES for i in before):
        return False
    counter = sorted(
        (int(i["t_ns"]), int(i.get("remaining", 0) or 0)) for i in before if i.get("kind") == "gen_counter"
    )
    return bool(counter) and min(n for t, n in counter if t == counter[-1][0]) > 0


def safe_video_windows(
    timeline: list[dict[str, Any]] | None, start_ns: int, end_ns: int, samples: Any = None
) -> list[tuple[int, int]]:
    """The parts of a trial span whose frames may be SHOWN: the player's own trial picture only.

    The stored video blacks out the HUD's name column and nothing else, so playback must never reach a
    screen that prints names elsewhere (reviews 10 and 10b). Every rule fails CLOSED:

    * the span must have BEGUN ON SCREEN: its first trial picture is the intro, or follows a loading
      screen directly. A "trial" that begins right after a scoreboard is the SPECTATE view (other
      players' cameras, their names) or a trial resumed after a misread - neither is shown, and neither
      is a span that began with nothing known before it (the app started mid-trial);
    * the span's END is not the end of the trial picture - the pipeline needs two end readings, so
      ``end_ns`` is the time of a frame already read as the scoreboard. A non-trial ``state`` closes the
      window ``EDGE_BEFORE_S`` before its first reading. After ``post_match`` / ``lobby`` / ``loading``
      nothing is shown any more. After the Esc ``menu`` the trial picture may come back, but a scoreboard
      misread as the menu and then SPECTATE reads exactly the same (review 10c): it opens again only with
      proof that the player WALKED ON (``walked_on``: their own forward key, which spectating does not
      need) AND that their trial could not have been over when the menu came (``cannot_have_ended``, or
      generators were left and they escaped at its end, ``escaped_later``; a key can be held while
      spectating too, review 11). Without stored input, or with a controller, it stays closed;
    * a window that is still open when the span ends has NO evidence of where the trial picture stopped
      (no screen text was read: OCR missing, the app closed mid-trial): it is not shown. The same goes
      for a timeline made without OCR (its ``stats`` item says so) and for no timeline at all;
    * the player's own ``dead`` / ``escaped`` ends everything ``EDGE_BEFORE_S`` before it (it is read
      from the result screen, so in practice the state rule cuts first)."""
    if not timeline:
        return []
    items = [i for i in timeline if isinstance(i, dict)]
    if any(i.get("kind") == "eval" and i.get("ocr") is False for i in items):
        return []  # the timeline's own run report: no screen text was read, so no end screen was either
    states = sorted(
        (int(i["t_ns"]), str(i.get("state", "")))
        for i in items
        if i.get("kind") == "state" and i.get("t_ns") is not None
    )
    edge = int(EDGE_BEFORE_S * 1e9)
    hard_end = end_ns - edge
    for i in items:
        if i.get("kind") == "status" and i.get("status") in OWN_TRIAL_OVER:
            ts = int(i.get("t_ns", -1) or -1)
            if start_ns <= ts <= end_ns:
                hard_end = min(hard_end, ts - edge)
    # How the span began: the states up to shortly after its start (the trial's first in_match reading IS
    # its start). The run of trial-picture states at the end of them is the opening.
    slack = int(2e9)
    before = [(ts, st) for ts, st in states if ts <= start_ns + slack]
    k = len(before)
    while k > 0 and before[k - 1][1] in TRIAL_PICTURE_STATES:
        k -= 1
    opening = before[k:]
    if not opening:
        return []  # the span does not begin with a trial picture anybody read
    began_on_screen = any(st == "intro" for _ts, st in opening) or (k > 0 and before[k - 1][1] == "loading")
    if not began_on_screen:
        return []
    t_open = max(start_ns, opening[0][0])  # never a frame from before the opening state's own first reading
    is_open = True
    t_closed = start_ns  # when the screen that closed the window was first read
    out: list[tuple[int, int]] = []
    for ts, st in states:
        if ts <= start_ns + slack:
            continue
        if ts > end_ns + int(END_SLACK_S * 1e9):
            break
        if st in TRIAL_PICTURE_STATES:
            if (
                not is_open
                and samples is not None
                and (
                    cannot_have_ended(items, start_ns, t_closed) or escaped_later(items, start_ns, t_closed, ts, end_ns)
                )
                and walked_on(samples, (ts - start_ns) / 1e9)
            ):
                is_open, t_open = True, ts + int(EDGE_AFTER_S * 1e9)
            continue
        if is_open:
            out.append((t_open, ts - edge))
            is_open, t_closed = False, ts
        if st != "menu":
            break  # a scoreboard, lobby or loading screen: nothing after it is this trial's
    # (still open here = nothing read after the trial picture: not shown, see above)
    return [(a, min(b, hard_end)) for a, b in out if min(b, hard_end) > a]


def frames_in_windows(index: list[tuple[int, int, int]], windows: list[tuple[int, int]]) -> list[tuple[int, int, int]]:
    """The recorded frames inside the safe windows - the ONLY frames playback may ever show."""
    return [f for f in index if any(a <= f[2] <= b for a, b in windows)]


def recorded_hud_scales(session_dir: Path) -> tuple[float, ...]:
    """The HUD scales a session can have been played at, or () when that is not known for certain.

    The scale is the game's own setting, written into the session's meta when it starts; a change made
    DURING the trial (Esc menu) shows in the next session's meta - or, for the newest session, in the
    game's settings file now. Everything from the smaller to the larger one counts. A change that the
    session itself recorded (``GameSettingsObserved``; also one that was taken back: 100 - 80 - 100)
    makes it "not known": the whole range (review 10c)."""

    def scale_of(settings: Any) -> float:
        from ..gamelink.game_config import hud_scale

        v = hud_scale(settings)
        if v is None:
            raise ValueError("HUD scale unknown")
        return v

    def scale_in(folder: Path) -> float:
        return scale_of(json.loads((folder / "meta.json").read_text(encoding="utf-8"))["game_settings"])

    try:
        own = scale_in(session_dir)
        with (session_dir / "events.jsonl").open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:  # (tens of MB: only lines that name the event are parsed)
                if '"GameSettingsObserved"' in line:
                    rec = json.loads(line)
                    if rec.get("type") == "GameSettingsObserved" and scale_of(rec["values"]) != own:
                        return ()
        later = sorted(p.name for p in session_dir.parent.iterdir() if p.is_dir() and p.name > session_dir.name)
        if later:
            after = scale_in(session_dir.parent / later[0])
        else:
            from ..gamelink.game_config import read_perception_settings

            after = scale_of(read_perception_settings())
    except Exception:  # no meta, no setting, an odd value: not known
        return ()
    lo, hi = min(own, after) - MASK_HUD_STEP, max(own, after) + MASK_HUD_STEP
    between = [s for s in MASK_HUD_SCALES if lo - 1e-6 <= s <= hi + 1e-6]
    return tuple(sorted({own, after, *between}))


def name_mask_rects(
    width: int, height: int, hud_scales: tuple[float, ...] = ()
) -> tuple[tuple[float, float, float, float], ...]:
    """Where other players' names can stand in a trial frame of this size, as client fractions: per name
    region the BOUNDING BOX of its place under every candidate HUD layout at each of ``hud_scales``
    (``recorded_hud_scales``), padded. Without them: every scale the recorder can have used (0.5 - 1.5:
    the column moves with the scale, so two scales do not cover the ones between - review 10b). That box
    covers a quarter of the picture, so it is the fallback, not the rule (the owner, 2026-12-15).
    Blacked out again on every frame shown (the stored file should already be black there - an older
    build's may not be)."""
    try:
        from ..capture.regions import privacy_mask_rects
        from ..perception.screen_text import NAME_REGIONS

        pad = 0.01
        boxes: list[list[float]] = []
        for hud in hud_scales or MASK_HUD_SCALES:
            for n, (x, y, w, h) in enumerate(privacy_mask_rects(NAME_REGIONS, width, height, hud)):
                if n == len(boxes):
                    boxes.append([x, y, x + w, y + h])
                else:
                    b = boxes[n]
                    b[0], b[1], b[2], b[3] = min(b[0], x), min(b[1], y), max(b[2], x + w), max(b[3], y + h)
        out = []
        for bx0, by0, bx1, by1 in boxes:
            x0, y0 = max(0.0, bx0 - pad), max(0.0, by0 - pad)
            out.append((x0, y0, min(1.0, bx1 + pad) - x0, min(1.0, by1 + pad) - y0))
        if not out or any(r[2] <= 0.01 or r[3] <= 0.01 for r in out):
            raise ValueError("empty name mask")
        return tuple(out)
    except Exception:
        log.exception("name regions unreadable - no trial video is shown")
        return ()


def blacken(bgr: np.ndarray, rects: tuple[tuple[float, float, float, float], ...]) -> np.ndarray:
    h, w = bgr.shape[:2]
    for x, y, rw, rh in rects:
        bgr[int(y * h) : int(math.ceil((y + rh) * h)), int(x * w) : int(math.ceil((x + rw) * w))] = 0
    return bgr


def thin_timed(
    x: np.ndarray, y: np.ndarray, t: np.ndarray, step_m: float = PATH_STEP_M
) -> list[tuple[float, float, float]]:
    """Drawn polyline with times: a point every ``step_m`` walked (first and last always kept)."""
    n = len(t)
    if n == 0:
        return []
    keep = [0]
    lx, ly = float(x[0]), float(y[0])
    for i in range(1, n - 1):
        if math.hypot(float(x[i]) - lx, float(y[i]) - ly) >= step_m:
            keep.append(i)
            lx, ly = float(x[i]), float(y[i])
    if n > 1:
        keep.append(n - 1)
    if len(keep) > PATH_MAX_POINTS:
        idx = np.linspace(0, len(keep) - 1, PATH_MAX_POINTS).round().astype(int)
        keep = [keep[i] for i in idx]
    return [(round(float(x[i]), 2), round(float(y[i]), 2), round(float(t[i]), 2)) for i in keep]


def cursor_at(data: PlaybackData, t: float, path_t: np.ndarray | None = None) -> dict[str, Any]:
    """Where the player was at trial time ``t``: route-frame position (interpolated), the camera heading
    (-1 while the camera is not the player's), a word for that state, and ``i`` = the index of the last
    drawn path point at or before ``t`` (the walked part of the line ends there)."""
    n = len(data.t)
    t = min(max(float(t), 0.0), data.duration)
    if n == 0:
        return {"t": round(t, 2), "i": -1, "x": 0.0, "y": 0.0, "heading": -1.0, "note": "", "known": False}
    j = int(np.clip(np.searchsorted(data.t, t, side="right") - 1, 0, n - 1))
    if j < n - 1 and data.t[j + 1] > data.t[j]:
        f = (t - float(data.t[j])) / float(data.t[j + 1] - data.t[j])
        f = min(max(f, 0.0), 1.0)
        x = float(data.x[j]) + f * float(data.x[j + 1] - data.x[j])
        y = float(data.y[j]) + f * float(data.y[j + 1] - data.y[j])
    else:
        x, y = float(data.x[j]), float(data.y[j])
    st = status_at(data.statuses, t)
    foreign = st in STATUS_WORD
    heading = -1.0 if foreign else round(float(data.cam[j]) % 360.0, 1)
    pt = data.path_t if path_t is None else path_t
    i = int(np.searchsorted(pt, t, side="right") - 1) if len(pt) else -1
    return {
        "t": round(t, 2),
        "i": max(i, 0) if len(pt) else -1,
        "l": data.l_at(t),
        "x": round(x, 2),
        "y": round(y, 2),
        "heading": heading,
        "note": STATUS_WORD.get(st, ""),
        "known": True,
    }


def step_target(ticks: list[dict[str, Any]], t: float, direction: int) -> float | None:
    """The time of the previous (direction < 0) or next event from ``t``; None when there is none."""
    times = sorted(float(k["t"]) for k in ticks)
    if direction < 0:
        before = [x for x in times if x < t - STEP_PAST_S]
        return before[-1] if before else (0.0 if t > STEP_PAST_S else None)
    after = [x for x in times if x > t + 0.05]
    return after[0] if after else None


# =========================================================================== loading
def _read_session_events(
    session_dir: Path, start_ns: int, end_ns: int
) -> tuple[list[tuple[int, str]], list[dict[str, Any]]]:
    """The player's hotkey marks ``(ts_ns, kind)`` and what they did at places (``PlaceObserved`` records:
    a pallet dropped, a vault, out of the basement) inside the trial, from the session's events. One cheap
    pass: only lines that name one of the two event types are parsed (a session's events file is tens of
    MB). A session recorded before places were detected simply has none."""
    path = session_dir / "events.jsonl"
    marks: list[tuple[int, str]] = []
    places: list[dict[str, Any]] = []
    if not path.exists():
        return marks, places
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                is_mark, is_place = '"UserMark"' in line, '"PlaceObserved"' in line
                if not (is_mark or is_place):
                    continue
                try:
                    rec = json.loads(line)
                    ts = int(rec.get("ts_ns", -1))
                    if is_mark and rec.get("type") == "UserMark" and start_ns <= ts <= end_ns:
                        marks.append((ts, str(rec.get("kind", "note"))))
                    elif is_place and rec.get("type") == "PlaceObserved":
                        act = int(rec.get("act_ns", 0) or 0) or ts  # 0 = unknown: the publication time
                        if start_ns <= act <= end_ns:
                            places.append(
                                {"act_ns": act, "kind": str(rec.get("kind", "")), "detail": str(rec.get("detail", ""))}
                            )
                except (ValueError, TypeError, AttributeError):
                    continue
    except OSError:
        log.warning("could not read the events of %s", session_dir.name, exc_info=True)
    return marks, places


def _read_marks(session_dir: Path, start_ns: int, end_ns: int) -> list[tuple[int, str]]:
    """(ts_ns, kind) of the player's hotkey marks inside the trial."""
    return _read_session_events(session_dir, start_ns, end_ns)[0]


PLACE_WORD = {
    "pallet": "You dropped a pallet",
    "pallet_stun": "You dropped a pallet · it stunned the killer",
    "vault": "You vaulted · a window or a pallet",
    "vault_pallet": "You vaulted · at the pallet you dropped",
    "basement": "Out of the basement · its stairs are near here",
}


def places_from_acts(
    acts: list[dict[str, Any]], start_ns: int, at: Any
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """What the player did at places, for the watched route: the places to draw (route-frame metres) and one
    timeline moment per act. The same rules as the live pane (``world.match_model._on_place``):

    * every drop is a NEW pallet (a pallet falls once), except one drop reported twice (``PALLET_REPEAT_S``);
    * a vault within ``VAULT_MERGE_M`` of a pallet the player dropped EARLIER is a visit to that pallet;
      anywhere else it is a "vault" spot - a window or a fallen pallet, nobody knows which: never a pallet;
      vaults this close together are one spot;
    * the basement: its stairs are up to ~15 m back along the route, at the route ``BASEMENT_LEAD_S`` before
      the line - ONE area per trial, never a point.

    ``acts``: ``_read_session_events`` places; ``at(t_s)`` -> (x, y) on the route at trial time ``t_s``."""
    from ..world.match_model import BASEMENT_LEAD_S, PALLET_REPEAT_S, VAULT_MERGE_M

    places: list[dict[str, Any]] = []
    ticks: list[dict[str, Any]] = []
    for a in sorted(acts, key=lambda a: int(a["act_ns"])):
        kind = a.get("kind", "")
        t_act = (int(a["act_ns"]) - start_ns) / 1e9
        if kind == "pallet_dropped":
            if any(p["kind"] == "pallet" and abs(t_act - p["t"]) < PALLET_REPEAT_S for p in places):
                continue
            x, y = at(t_act)
            places.append({"t": round(t_act, 2), "x": x, "y": y, "kind": "pallet", "visits": 1})
            word = PLACE_WORD["pallet_stun" if "stun" in str(a.get("detail", "")) else "pallet"]
            ticks.append({"t": round(t_act, 2), "kind": "place_pallet", "label": word, "n": 0})
        elif kind == "vaulted":
            x, y = at(t_act)
            near = [
                (math.hypot(p["x"] - x, p["y"] - y), i)
                for i, p in enumerate(places)
                if p["kind"] == "pallet" and p["t"] < t_act
            ]
            if near and min(near)[0] <= VAULT_MERGE_M:
                places[min(near)[1]]["visits"] += 1
                word = PLACE_WORD["vault_pallet"]
            else:
                same = [
                    (math.hypot(p["x"] - x, p["y"] - y), i)
                    for i, p in enumerate(places)
                    if p["kind"] == "vault" and math.hypot(p["x"] - x, p["y"] - y) < VAULT_MERGE_M
                ]
                if same:
                    places[min(same)[1]]["visits"] += 1
                else:
                    places.append({"t": round(t_act, 2), "x": x, "y": y, "kind": "vault", "visits": 1})
                word = PLACE_WORD["vault"]
            ticks.append({"t": round(t_act, 2), "kind": "place_vault", "label": word, "n": 0})
        elif kind == "basement_exit":
            t_at = max(t_act - BASEMENT_LEAD_S, 0.0)
            ticks.append({"t": round(t_at, 2), "kind": "place_basement", "label": PLACE_WORD["basement"], "n": 0})
            if not any(p["kind"] == "basement" for p in places):  # a map has one basement
                x, y = at(t_at)
                places.append({"t": round(t_at, 2), "x": x, "y": y, "kind": "basement", "visits": 1})
    return places, ticks


def _mmss(t: float) -> str:
    s = max(0, int(t))
    return f"{s // 60}:{s % 60:02d}"


HIDDEN_LINES = {
    "pruned": "Picture deleted to stay within the footage budget, {until}",
    "missing": "No picture was recorded {until}",
    "menu": "Picture hidden {until}: a menu was on screen, which can show other players' names",
    "results": "Picture hidden {until}: the results screen shows other players' names",
    "dead": "Picture hidden {until}: after your death the screen shows other players",
    "escaped": "Picture hidden {until}: after your escape the screen shows other players",
    "unknown": "Picture hidden {until}: where your own trial picture ends is not certain",
}


def _closed_by(items: list[dict[str, Any]], a: int, b: int, start_ns: int, end_ns: int) -> str:
    """Why the safe windows are closed over (a, b): the player's own death / escape, the Esc menu, the results screen
    (``safe_video_windows`` closes on each of them), or nothing that says ("unknown": closed because unproven)."""
    mid, edge = (a + b) // 2, int(EDGE_BEFORE_S * 1e9)
    for i in sorted((i for i in items if i.get("kind") == "status"), key=lambda i: int(i.get("t_ns", 0) or 0)):
        ts = int(i.get("t_ns", -1) or -1)
        if i.get("status") in OWN_TRIAL_OVER and start_ns <= ts <= end_ns and ts - edge <= mid:
            return str(i["status"])
    after = sorted(
        (int(i["t_ns"]), str(i.get("state", "")))
        for i in items
        if i.get("kind") == "state" and i.get("t_ns") is not None and int(i["t_ns"]) > a
    )
    st = next((st for ts, st in after if st not in TRIAL_PICTURE_STATES and ts - edge <= b + edge), "")
    if st == "menu":
        return "menu"
    return "results" if st else "unknown"


def hidden_spans(
    frames: list[tuple[int, int, int]],
    windows: list[tuple[int, int]],
    start_ns: int,
    end_ns: int,
    *,
    recorded: list[tuple[int, int, int]] | None = None,
    timeline: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Stretches of the trial (seconds) with no picture to show, each with a ``line`` that says why, truthfully.
    ``why``: "private" = the safe windows are closed there (``what``: the player's own death / escape, the Esc menu,
    the results screen, or nothing proven - "unknown"); "pruned" = recorded, but the segment was deleted for the footage
    budget (``recorded``: the index frames inside the windows, also those whose file is gone); "missing" = nothing was
    ever stored. Until M19 the player just left the last frame standing: 823 s of one trial looked like a frozen
    recording."""
    if not frames:
        return []
    items = [i for i in (timeline or []) if isinstance(i, dict)]
    rec = sorted(f[2] for f in (recorded or ()))
    ts = [start_ns, *(f[2] for f in frames), end_ns]
    out: list[dict[str, Any]] = []

    def add(a: int, b: int, why: str, what: str, *, first: bool) -> None:
        t0, t1 = (a - start_ns) / 1e9, (b - start_ns) / 1e9
        until = "to the end" if b >= end_ns - int(1e9) else f"until {_mmss(t1)}"
        # (the frame at a gap's start is shown for a moment, like any other)
        out.append(
            {
                "t0": round(t0 + (0.2 if first else 0.0), 2),
                "t1": round(t1, 2),
                "why": why,
                "what": what,
                "line": HIDDEN_LINES[what].format(until=until),
            }
        )

    for k in range(len(ts) - 1):
        a, b = ts[k], ts[k + 1]
        least = HIDDEN_TAIL_MIN_S if k == len(ts) - 2 else HIDDEN_MIN_S
        if b - a <= least * 1e9:
            continue
        mid = (a + b) // 2
        if not any(w0 <= mid <= w1 for w0, w1 in windows):
            add(a, b, "private", _closed_by(items, a, b, start_ns, end_ns), first=True)
            continue
        # inside the windows: recorded frames whose file is gone are "pruned", the stretches between them "missing"
        pts = [a, *(t for t in rec if a < t < b), b]
        pieces: list[list[Any]] = []
        for x, y in itertools.pairwise(pts):
            kind = "missing" if y - x > HIDDEN_MIN_S * 1e9 else "pruned"
            if pieces and pieces[-1][2] == kind:
                pieces[-1][1] = y
            else:
                pieces.append([x, y, kind])
        for n, (x, y, kind) in enumerate(pieces):
            if y - x > (least if y == b else HIDDEN_MIN_S) * 1e9:
                add(x, y, kind, kind, first=n == 0)
    return out


def _video(
    session_dir: Path | None, start_ns: int, end_ns: int, windows: list[tuple[int, int]]
) -> tuple[list[tuple[int, int, int]], str, int, int, list[tuple[int, int, int]]]:
    """Showable frames (inside ``windows``) whose segment file is still on disk, a note in words, the frame size, and
    every recorded frame inside ``windows`` (also those whose segment was deleted: ``hidden_spans`` says "deleted")."""
    if session_dir is None or not session_dir.is_dir():
        return [], "The recording of this trial is gone — only what was learned from it is kept.", 0, 0, []
    from ..recording.media import read_frames_index

    try:
        index = read_frames_index(session_dir)
    except (OSError, ValueError):
        index = []
    if not in_span_frames(index, start_ns, end_ns):
        # pruning deletes the .mp4 files and keeps frames.idx: no index lines = never recorded
        return [], "No video was recorded for this trial.", 0, 0, []
    frames = frames_in_windows(index, windows)
    if not frames:
        return [], "The video of this trial cannot be shown: where the trial's own picture ends is not known.", 0, 0, []
    segs = {f[0] for f in frames}
    present = {s for s in segs if (session_dir / f"frames_{s:03d}.mp4").exists()}
    kept = [f for f in frames if f[0] in present]
    if not kept:
        return [], "The video of this trial was deleted to stay within the footage budget.", 0, 0, frames
    note = "" if len(present) == len(segs) else "Part of this trial's video is missing."
    w = h = 0
    try:
        import cv2

        cap = cv2.VideoCapture(str(session_dir / f"frames_{kept[0][0]:03d}.mp4"))
        try:
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        finally:
            cap.release()
    except Exception:  # no decoder: placement still works from the events
        log.warning("could not open the video of %s", session_dir.name, exc_info=True)
        return [], "The video of this trial cannot be opened on this PC.", 0, 0, frames
    return kept, note, w, h, frames


def load_playback(store: Any, recordings_root: Path, session: str, trial: int) -> PlaybackData:
    """Everything the Routes page needs to watch one trial back. Raises LookupError when the trial has
    no stored route (not digested yet, or its evidence was rebuilt)."""
    from ..localization.layout_learning import map_trials, trial_data_from_track

    doc = store.evidence_doc("trial_tracks", session) or {}
    track = next(
        (
            it
            for it in doc.get("items", [])
            if isinstance(it, dict) and it.get("kind") == "track" and int(it.get("trial", -1)) == int(trial)
        ),
        None,
    )
    if track is None:
        raise LookupError(f"no stored route for {session}#{trial}")
    key = f"{session}#{int(trial)}"
    map_id = str(track.get("map_id") or "")
    td = None
    if map_id:
        td = next((x for x in map_trials(store, map_id, rejected=True) if x.key == key), None)
    if td is None:
        td = trial_data_from_track({**track, "_session": session}, store.section("mouse_yaw"), session=session)
    if td is None:
        raise LookupError(f"the route of {key} is empty")
    dpc = float(td.aligned_dpc)
    r = td.route(dpc)
    start_ns, end_ns = int(track["start_ns"]), int(track["end_ns"])
    t = np.asarray(r.t_s, dtype=np.float64)
    x, y = np.asarray(r.x, dtype=np.float64), np.asarray(r.y, dtype=np.float64)
    cam = np.asarray(td.samples.yaw, dtype=np.float64) * dpc
    statuses = sorted((float(a), str(b)) for a, b in td.statuses)
    duration = (end_ns - start_ns) / 1e9

    def at(ts: float) -> tuple[float, float]:
        j = int(np.clip(np.searchsorted(t, ts, side="right") - 1, 0, max(len(t) - 1, 0)))
        return (round(float(x[j]), 2), round(float(y[j]), 2)) if len(t) else (0.0, 0.0)

    stops: list[dict[str, Any]] = []
    n_gen = 0
    for s in sorted(td.stops, key=lambda s: float(s.get("t0_s", 0.0))):
        what = str(s.get("what", ""))
        if what in ("", "idle"):
            continue
        t0 = float(s.get("t0_s", 0.0))
        secs = max(float(s.get("t1_s", t0)) - t0, 0.0)
        # between the samples, like the bend's knots: "it is right here" must not move the stop (review 12)
        px, py = (round(float(np.interp(t0, t, v)), 2) if len(t) else 0.0 for v in (x, y))
        n = 0
        if what == "generator":
            n_gen += 1
            n = n_gen
        word = STOP_WORD.get(what, what.replace("_", " ").capitalize())
        stops.append(
            {
                "t": round(t0, 2),
                "x": px,
                "y": py,
                "what": what,
                "n": n,
                "secs": round(secs, 1),
                "label": f"{word} · {secs:.0f} s",
            }
        )

    session_dir = recordings_root / session
    mark_events, acts = _read_session_events(session_dir, start_ns, end_ns)
    marks = []
    for ts, kind in mark_events:
        tm = (ts - start_ns) / 1e9
        px, py = at(tm)
        marks.append({"t": round(tm, 2), "x": px, "y": py, "kind": kind, "label": MARK_WORD.get(kind, "Your mark")})
    places, place_ticks = places_from_acts(acts, start_ns, at)

    spans: list[dict[str, Any]] = []
    for k, (t0, st) in enumerate(statuses):
        if st not in SPAN_STATUSES:
            continue
        t1 = statuses[k + 1][0] if k + 1 < len(statuses) else duration
        if t1 > t0:
            spans.append({"t0": round(t0, 2), "t1": round(min(t1, duration), 2), "kind": st, "label": STATUS_WORD[st]})

    cues: list[dict[str, Any]] = []
    counter: list[tuple[float, int]] = []
    tl = store.evidence_doc("trial_timeline", session) or {}
    last_left: int | None = None
    for it in sorted(
        (i for i in tl.get("items", []) if isinstance(i, dict)),
        key=lambda i: int(i.get("t_ns", i.get("t0_ns", 0)) or 0),
    ):
        ts = int(it.get("t_ns", -1) or -1)
        if not start_ns <= ts <= end_ns:
            continue
        tm = round((ts - start_ns) / 1e9, 2)
        if it.get("kind") == "gen_counter":
            left = int(it.get("remaining", -1))
            if left >= 0:
                counter.append((tm, left))
            if last_left is not None and 0 <= left < last_left:
                word = "Generator done" + (f" · {left} left" if left > 0 else " · the last one")
                cues.append({"t": tm, "kind": "gen_done", "label": word})
            last_left = left if left >= 0 else last_left
        elif it.get("kind") == "cue" and it.get("cue") == "exit_gates_powered":
            cues.append({"t": tm, "kind": "gates_powered", "label": "Exit gates powered"})
        elif it.get("kind") == "cue" and it.get("cue") == "exit_gate_opened":
            cues.append({"t": tm, "kind": "gate_opened", "label": "An exit gate opened"})

    ticks: list[dict[str, Any]] = []
    for s in stops:
        ticks.append({"t": s["t"], "kind": "stop_" + s["what"], "label": s["label"], "n": s["n"]})
    for m in marks:
        ticks.append({"t": m["t"], "kind": "mark_" + m["kind"], "label": m["label"], "n": 0})
    for sp in spans:
        ticks.append({"t": sp["t0"], "kind": "status_" + sp["kind"], "label": sp["label"], "n": 0})
    for c in cues:
        ticks.append({"t": c["t"], "kind": c["kind"], "label": c["label"], "n": 0})
    ticks.extend(place_ticks)
    ticks.sort(key=lambda k: k["t"])

    # The offline alignment's other candidate placements, at the SAME shape (turn rate) as drawn here:
    # starting points only - the page never applies one without the player pressing save.
    suggestions: list[dict[str, Any]] = []
    b = td.batch or {}
    if b and abs(float(b.get("dpc", dpc)) / dpc - 1.0) < 1e-3:
        for m in b.get("modes", [])[:4]:
            try:
                mx, my, mpsi, mass = (float(v) for v in m[:4])
            except (TypeError, ValueError):
                continue
            suggestions.append(
                {"x0": round(mx, 2), "y0": round(my, 2), "psi": round(mpsi % 360.0, 1), "mass": round(mass, 3)}
            )

    items = [i for i in tl.get("items", []) if isinstance(i, dict)]
    windows = safe_video_windows(items, start_ns, end_ns, td.samples)
    frames, note, fw, fh, recorded = _video(session_dir, start_ns, end_ns, windows)
    mask = name_mask_rects(fw, fh, recorded_hud_scales(session_dir)) if frames else ()
    if frames and not mask:
        frames, note = [], "The video of this trial cannot be shown on this PC."
    return PlaybackData(
        key=key,
        session=session,
        trial=int(trial),
        map_id=map_id,
        start_ns=start_ns,
        end_ns=end_ns,
        t=t,
        x=x,
        y=y,
        cam=cam,
        statuses=statuses,
        path=thin_timed(x, y, t),
        stops=stops,
        marks=marks,
        places=places,
        counter=counter,
        ticks=ticks,
        spans=spans,
        suggestions=suggestions,
        session_dir=session_dir if frames else None,
        frames=frames,
        name_mask=mask,
        dpc=dpc,
        video_note=note,
        hidden=hidden_spans(frames, windows, start_ns, end_ns, recorded=recorded, timeline=items),
        frame_w=fw,
        frame_h=fh,
        length=np.asarray(r.length, dtype=np.float64),
    )


def suggestion_word(mass: float) -> str:
    return "a guess" if mass >= 0.15 else "a wild guess"  # never "sure" nor "likely" (M16: shares do not say that)


def playback_view(data: PlaybackData) -> dict[str, Any]:
    """The QML side of a loaded trial (plain types only)."""
    return {
        "state": "ready",
        "key": data.key,
        "duration": round(data.duration, 2),
        "hasVideo": bool(data.frames),
        "videoNote": data.video_note,
        "hidden": data.hidden,
        "aspect": round(data.frame_h / data.frame_w, 4) if data.frame_w > 0 and data.frame_h > 0 else 0.625,
        "frameW": int(data.frame_w),  # the stored frame's own pixel width: the page never shows it larger
        # l = path length walked along the route
        "path": [{"x": p[0], "y": p[1], "t": p[2], "l": data.l_at(p[2])} for p in data.path],
        "stops": [{**s, "l": data.l_at(s["t"])} for s in data.stops],
        "marks": [{**m, "l": data.l_at(m["t"])} for m in data.marks],
        # drawing order: the basement area under everything, then vault spots, then pallets
        "places": [
            {**p, "l": data.l_at(p["t"])}
            for p in sorted(data.places, key=lambda p: ("basement", "vault", "pallet").index(p["kind"]))
        ],
        "ticks": data.ticks,
        "spans": data.spans,
        "suggestions": [{**s, "word": suggestion_word(s["mass"])} for s in data.suggestions],
    }


class PlaybackLoader:
    """Loads one trial off the Qt thread (file I/O, integration). Plain object; results are polled."""

    def __init__(self, knowledge: Any) -> None:
        self.knowledge = knowledge
        self._lock = threading.Lock()
        # per key: two loads may overlap (a quick change of selection) and must not overwrite each other
        self._results: dict[str, tuple[PlaybackData | None, str]] = {}

    def run(self, key: str, session: str, trial: int, recordings_root: Path) -> None:
        try:
            data: PlaybackData | None = load_playback(self.knowledge, recordings_root, session, trial)
            detail = ""
        except LookupError:
            data, detail = None, "This trial's route is not stored yet — it appears once the trial is learned."
        except (ImportError, AttributeError, NotImplementedError):
            data, detail = None, "Watching back arrives with the next update."
        except Exception:
            log.exception("could not load %s for watching back", key)
            data, detail = None, "Could not open this trial for watching back."
        with self._lock:
            self._results[key] = (data, detail)

    def take(self, key: str) -> tuple[PlaybackData | None, str] | None:
        """The result for ``key`` once it is there; results for other keys are dropped (stale)."""
        with self._lock:
            got = self._results.pop(key, None)
            if got is not None:
                self._results.clear()
            return got


# =========================================================================== video
class FrameStore:
    """The newest decoded frame, shared by the decoder thread (writes) and the image provider (reads)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._img: Any = None
        self.seq = 0
        self.k = -1  # index (into the player's in-span frames) of the frame held

    def publish(self, img: Any, k: int) -> None:
        with self._lock:
            self._img = img
            self.k = k
            self.seq += 1

    def image(self) -> Any:
        with self._lock:
            return self._img

    def clear(self) -> None:
        with self._lock:
            self._img = None
            self.k = -1
            self.seq += 1


def _qimage(bgr: np.ndarray) -> Any:
    from PySide6.QtGui import QImage

    a = np.ascontiguousarray(bgr)
    h, w = a.shape[:2]
    return QImage(a.data, w, h, 3 * w, QImage.Format.Format_BGR888).copy()  # copy: owns its pixels


class TrialPlayer:
    """The playback clock of one trial and, when it has video, the thread that decodes it.

    The clock runs with or without video (scrubbing along the route works from the events alone).
    Paused = the decoder sleeps on a condition (no CPU). Only showable frames are in ``frames``
    (``PlaybackData.frames``); nothing else can reach the screen. Plain object - holds no QObject."""

    def __init__(self, store: FrameStore) -> None:
        self.store = store
        self._cv = threading.Condition()
        self._thread: threading.Thread | None = None
        self._stop = False
        self._open = False
        self.duration = 0.0
        self._frames: list[tuple[int, int, int]] = []
        self._ts: list[int] = []
        self._dir: Path | None = None
        self._start_ns = 0
        self._pos0 = 0.0
        self._wall0 = time.monotonic()
        self._playing = False
        self._speed = 1.0
        self._want = -1  # frame index the clock asks for (decoder input)
        self._gen = 0  # one per open(): a decoder of an earlier trial that is still inside a slow read
        #                must neither read this trial's frame list nor publish (review 10)
        self._mask: tuple[tuple[float, float, float, float], ...] = ()
        self.failed = False  # a frame could not be decoded (file gone mid-way)

    # ---------------------------------------------------------------- clock (any thread)
    @property
    def is_open(self) -> bool:
        return self._open

    def open(self, data: PlaybackData, at: float = 0.0) -> None:
        self.close()
        with self._cv:
            self._open = True
            self._stop = False
            self._gen += 1
            self._mask = tuple(data.name_mask)
            self.failed = False
            self.duration = data.duration
            self._frames = list(data.frames)
            self._ts = [f[2] for f in self._frames]
            self._dir = data.session_dir
            self._start_ns = data.start_ns
            self._pos0 = min(max(at, 0.0), self.duration)
            self._wall0 = time.monotonic()
            self._playing = False
        if self._frames and self._dir is not None and self._mask:  # no mask = no picture
            args = (self._gen, list(self._frames), self._dir, self._mask)
            self._thread = threading.Thread(target=self._loop, args=args, name="ui.playback", daemon=True)
            self._thread.start()

    def close(self) -> None:
        with self._cv:
            self._stop = True
            self._gen += 1  # whatever is still decoding belongs to nobody now
            self._open = False
            self._playing = False
            self._cv.notify_all()
        th, self._thread = self._thread, None
        if th is not None and th is not threading.current_thread():
            th.join(timeout=2.0)
        self.store.clear()

    def _pos_locked(self) -> float:
        if not self._playing:
            return self._pos0
        p = self._pos0 + (time.monotonic() - self._wall0) * self._speed
        if p >= self.duration:
            self._pos0, self._playing = self.duration, False
            return self.duration
        return p

    def state(self) -> tuple[float, bool, float]:
        with self._cv:
            return self._pos_locked(), self._playing, self._speed

    def position(self) -> float:
        return self.state()[0]

    def set_playing(self, on: bool) -> None:
        with self._cv:
            p = self._pos_locked()
            if on and p >= self.duration - 0.05:
                p = 0.0  # play at the end starts over
            self._pos0, self._wall0 = p, time.monotonic()
            self._playing = bool(on) and self._open and self.duration > 0
            self._cv.notify_all()

    def set_speed(self, speed: float) -> None:
        with self._cv:
            self._pos0, self._wall0 = self._pos_locked(), time.monotonic()
            self._speed = min(SPEEDS, key=lambda s: abs(s - float(speed)))
            self._cv.notify_all()

    def seek(self, t: float) -> None:
        with self._cv:
            self._pos0 = min(max(float(t), 0.0), self.duration)
            self._wall0 = time.monotonic()
            self._cv.notify_all()

    def frame_for(self, t: float) -> int:
        """Index of the frame on screen at trial time ``t`` (the last one recorded at or before it)."""
        if not self._ts:
            return -1
        k = bisect_right(self._ts, self._start_ns + int(t * 1e9)) - 1
        return min(max(k, 0), len(self._ts) - 1)

    # ---------------------------------------------------------------- decoder (its own thread)
    @staticmethod
    def _open_capture(path: Path) -> Any:
        """One decoder thread: at 8x FFmpeg would otherwise use every core next to the game."""
        import cv2

        try:
            cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
            if cap.isOpened():
                return cap
            cap.release()
        except Exception:
            log.debug("capped decoder not available", exc_info=True)
        return cv2.VideoCapture(str(path))

    def _loop(
        self,
        gen: int,
        frames: list[tuple[int, int, int]],
        folder: Path,
        mask: tuple[tuple[float, float, float, float], ...],
    ) -> None:
        import cv2

        cv2.setNumThreads(1)  # the owner may be playing: one core at most, usually far less
        cap: Any = None
        cap_seg = -1
        next_i = -1
        cache: OrderedDict[int, Any] = OrderedDict()
        last_pub = 0.0
        bad_k = -1  # a frame that could not be decoded: not tried again until another one is asked for
        try:
            while True:
                with self._cv:
                    if self._stop or gen != self._gen:
                        return
                    k = self.frame_for(self._pos_locked())
                    if k == bad_k:
                        # paused on a broken frame: no seek-and-fail five times a second
                        self._cv.wait(0.05 if self._playing else 1.0)
                        continue
                    if k == self.store.k or k < 0:
                        if self._playing and k + 1 < len(self._ts):
                            due = (self._ts[k + 1] - self._start_ns) / 1e9 - self._pos_locked()
                            self._cv.wait(min(max(due / self._speed, 0.004), 0.1))
                        else:
                            self._cv.wait()
                        continue
                wait = MIN_FRAME_S - (time.monotonic() - last_pub)
                if wait > 0:
                    with self._cv:
                        self._cv.wait(wait)  # a seek or close wakes it early
                    continue
                img = cache.get(k)
                if img is None:
                    seg, i, _ts = frames[k]
                    if seg != cap_seg:
                        if cap is not None:
                            cap.release()
                        cap = self._open_capture(folder / f"frames_{seg:03d}.mp4")
                        cap_seg, next_i = seg, 0
                    if i < next_i or i - next_i > GRAB_MAX:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                        # a seek may land on another frame than asked for: trust the decoder's own
                        # position, walk forward from it, and show nothing when it is past the frame
                        got = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))
                        next_i = got if 0 <= got <= i else i + 1
                    ok, bgr = False, None
                    if next_i <= i:
                        while next_i < i and cap.grab():
                            next_i += 1
                        if next_i == i:
                            ok, bgr = cap.read()
                    next_i = i + 1 if ok else 10**9  # after a failure the next frame seeks afresh
                    if not ok or bgr is None:
                        bad_k = k
                        with self._cv:  # nothing to show for this frame: wait for the clock to move on
                            if self._stop or gen != self._gen:
                                return  # (a decoder of a trial that was closed reports nothing)
                            self.failed = True
                        continue
                    img = _qimage(blacken(bgr, mask))
                    cache[k] = img
                    while len(cache) > FRAME_CACHE:
                        cache.popitem(last=False)
                else:
                    cache.move_to_end(k)
                with self._cv:  # never a frame of a trial that was closed while it was being decoded
                    if self._stop or gen != self._gen:
                        return
                    self.store.publish(img, k)
                last_pub = time.monotonic()
        except Exception:
            log.exception("trial playback stopped")
            with self._cv:
                if gen == self._gen:
                    self.failed = True
        finally:
            if cap is not None:
                cap.release()  # the file is free again (the media pruner can delete it)


def make_frame_provider(store: FrameStore) -> Any:
    """A QQuickImageProvider serving the newest frame (``image://routeframe/<seq>``). The engine owns it;
    it only reads ``store``."""
    from PySide6.QtCore import QSize
    from PySide6.QtGui import QImage
    from PySide6.QtQuick import QQuickImageProvider

    class FrameProvider(QQuickImageProvider):
        def __init__(self) -> None:
            super().__init__(QQuickImageProvider.ImageType.Image)

        def requestImage(self, _id: str, size: QSize, _requested: QSize) -> QImage:
            img = store.image()
            if img is None:
                img = QImage(2, 2, QImage.Format.Format_RGB888)
                img.fill(0)
            if size is not None:
                size.setWidth(img.width())
                size.setHeight(img.height())
            return img

    return FrameProvider()


# =========================================================================== placement check
def _transform(pts: np.ndarray, x0: float, y0: float, psi: float, scale: float = 1.0) -> np.ndarray:
    if len(pts) == 0:
        return pts.reshape(0, 2)
    c, s = scale * math.cos(math.radians(psi)), scale * math.sin(math.radians(psi))
    return np.stack([c * pts[:, 0] - s * pts[:, 1] + x0, s * pts[:, 0] + c * pts[:, 1] + y0], axis=1)


def _inside(poly: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Even-odd point-in-polygon for many points (vectorised ray casting)."""
    if len(p) == 0:
        return np.zeros(0, dtype=bool)
    x, y = p[:, 0][:, None], p[:, 1][:, None]
    x1, y1 = poly[:, 0][None, :], poly[:, 1][None, :]
    x2, y2 = np.roll(poly[:, 0], -1)[None, :], np.roll(poly[:, 1], -1)[None, :]
    cross = (y1 > y) != (y2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
    return (np.count_nonzero(cross & (x < xi), axis=1) % 2) == 1


def _wall(poly: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance from each point to the outline, and the nearest outline point."""
    if len(p) == 0:
        return np.zeros(0), np.zeros((0, 2))
    a = poly[None, :, :]
    b = np.roll(poly, -1, axis=0)[None, :, :]
    q = p[:, None, :]
    ab = b - a
    denom = np.maximum((ab**2).sum(-1), 1e-12)
    u = np.clip(((q - a) * ab).sum(-1) / denom, 0.0, 1.0)
    c = a + u[..., None] * ab
    d = np.sqrt(((q - c) ** 2).sum(-1))
    j = d.argmin(axis=1)
    rows = np.arange(len(p))
    return d[rows, j], c[rows, j]


def outline_of(mp: Any) -> np.ndarray:
    """The map's outline (metres): its bounds polygon, else its box. Empty without geometry."""
    if mp is None:
        return np.zeros((0, 2))
    pts = list(getattr(mp, "bounds_polygon_m", None) or [])
    if len(pts) >= 3:
        return np.asarray(pts, dtype=np.float64)
    w, h = float(getattr(mp, "width_m", 0) or 0), float(getattr(mp, "height_m", 0) or 0)
    if w <= 0 or h <= 0:
        return np.zeros((0, 2))
    return np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]])


def _runs(mask: np.ndarray) -> list[list[int]]:
    out: list[list[int]] = []
    start = -1
    for i, v in enumerate(mask.tolist()):
        if v and start < 0:
            start = i
        elif not v and start >= 0:
            out.append([max(start - 1, 0), i])  # include the neighbours: the segment that crosses the wall
            start = -1
    if start >= 0:
        out.append([max(start - 1, 0), len(mask) - 1])
    return out


def _plural(n: int, one: str, many: str) -> str:
    return one if n == 1 else many


def exit_from(data: PlaybackData) -> int:
    """Index of the first drawn route point from which the player may leave through an exit gate, by the rule
    the localizer uses (``localization/exit_tail.exit_open_t``): the gates have power. An F10 at a gate before
    that is not a way out. -1 = never in this trial, or they died."""
    t = exit_from_ticks(data.ticks, data.statuses, data.counter)
    return bisect_left([p[2] for p in data.path], t) if t is not None else -1


def _span(p: np.ndarray) -> float:
    """The largest extent of a point set in any direction (5 degree steps), metres."""
    if len(p) < 2:
        return 0.0
    a = np.radians(np.arange(0.0, 180.0, 5.0))
    return float(np.ptp(p @ np.stack([np.cos(a), np.sin(a)]), axis=0).max())


def placement_check(
    outline: np.ndarray,
    gens: np.ndarray,
    gates: np.ndarray,
    path: np.ndarray,
    x0: float,
    y0: float,
    psi: float,
    scale: float = 1.0,
    leave_from: int = -1,
) -> dict[str, Any]:
    """How a placement sits on the map, at a glance: generator stops inside the outline, how far the
    exit-gate mark is from the outer wall (gates are in the outer wall), which parts of the route leave
    the outline - and ONE plain-language line that sums it up. Inputs are route-frame metres (``check_points``
    takes them already on the map: a route with moved stops).

    ``leave_from`` (``exit_from``): an escape walks THROUGH the outer wall. The last stretch outside, from
    that point of the route on and no farther than ``exit_tail.EXIT_TAIL_M`` from the wall, is right, not wrong."""
    g, e, p = (
        _transform(np.asarray(v, dtype=np.float64).reshape(-1, 2), x0, y0, psi, scale) for v in (gens, gates, path)
    )
    return check_points(outline, g, e, p, leave_from=leave_from)


def check_points(
    outline: np.ndarray, g: np.ndarray, e: np.ndarray, p: np.ndarray, *, leave_from: int = -1
) -> dict[str, Any]:
    """``placement_check`` for generator stops, gates and path in MAP metres."""
    if len(outline) < 3:
        return {"line": "", "level": "none", "outside": [], "gate": None, "gensIn": 0, "gens": 0}
    gens_in = int(_inside(outline, g).sum())
    parts: list[str] = []
    level = "ok"
    if _span(p) > TOO_LARGE * _span(np.asarray(outline, dtype=np.float64)):
        parts.append("the route is larger than the map - make it smaller")  # no move or turn can fit it
        level = "warn"
    if len(g):
        parts.append(
            f"{gens_in} of {len(g)} generator {_plural(len(g), 'stop is', 'stops are')} inside the map"
            if len(g) > 1
            else ("the generator stop is inside the map" if gens_in else "the generator stop is outside the map")
        )
        if gens_in < len(g):
            level = "warn"
    gate = None
    if len(e):
        d, near = _wall(outline, e)
        ins = _inside(outline, e)
        w = int(np.argmax(np.where(ins, d, d + 1e6)))  # the worst one: outside first, then the farthest
        dist = float(d[w])
        gate = {
            "x": round(float(e[w, 0]), 2),
            "y": round(float(e[w, 1]), 2),
            "wx": round(float(near[w, 0]), 2),
            "wy": round(float(near[w, 1]), 2),
            "d": round(dist, 1),
            "inside": bool(ins[w]),
            "atWall": dist <= GATE_AT_WALL_M,
        }
        what = "the exit gate mark" if len(e) == 1 else "an exit gate mark"
        if dist <= GATE_AT_WALL_M:
            parts.append(f"{what} is at the outer wall" if len(e) == 1 else "the exit gate marks are at the outer wall")
        elif not ins[w]:
            parts.append(f"{what} is {dist:.0f} m outside the map")
            level = "warn"
        else:
            parts.append(f"{what} is {dist:.0f} m from the outer wall")
            level = "warn"
    outside: list[list[int]] = []
    if len(p):
        ins_p = _inside(outline, p)
        d, _near = _wall(outline, p)
        out_mask = ~ins_p & (d > OUTSIDE_TOL_M)
        tail = trailing_exit(out_mask, d, leave_from)
        if tail >= 0:
            parts.append("the route ends through the outer wall, as an escape does")
        if leave_from >= 0:
            # from RouteInput.exit_t on the route may run on past the outer wall - out through a gate's passage and back
            # in counts too - but not farther than an escape can be walked (exit_tail.EXIT_TAIL_M)
            out_mask[leave_from:] &= d[leave_from:] > EXIT_TAIL_M
        outside = _runs(out_mask)
        frac = float(out_mask.mean())
        if frac > 0.02:
            parts.append(
                "most of the route is outside the outline" if frac > 0.5 else "part of the route leaves the outline"
            )
            level = "warn"
    if not parts:
        return {"line": "", "level": "none", "outside": outside, "gate": gate, "gensIn": gens_in, "gens": len(g)}
    line = "; ".join(parts)
    return {
        "line": line[0].upper() + line[1:] + ".",
        "level": level,
        "outside": outside,
        "gate": gate,
        "gensIn": gens_in,
        "gens": int(len(g)),
    }
