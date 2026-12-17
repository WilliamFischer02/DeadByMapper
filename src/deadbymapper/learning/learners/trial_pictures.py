"""trial_pictures (lead): a small picture record of every trial, kept after the full video is deleted.

The footage budget holds about 100 trials; the maps are learned over hundreds. Routes, placements and generator spots
outlive the video anyway (they are evidence), but until this learner NOTHING that shows what a map looks like did - and
recognising the fixed buildings needs exactly that, across trials that may lie months apart.

Per trial one zip of small WebP pictures (``WIDTH`` px wide, the shape of the frame kept), named by their time
(``<ms since the trial's start>.webp``): one per ``MOVING_S`` while a movement key is held, else one per ``STILL_S``,
each the frame with the slowest camera of its second or so (a blurred picture is worth nothing). The recipe is the one
the cross-trial search was measured with (docs/research/2026-12-16/fixed_places.md section 1: 1 picture/s, 640 px).
Time is enough to place a picture on the route: the trial's route and statuses are evidence of their own.

PRIVACY: only the player's own trial picture (``playback.safe_video_windows``, stricter: ``lasting_windows``), the
column of other players' names blacked out again before a picture is made smaller; no name mask = no pictures. They
stay on this PC like the video.

``needs_media``: the pruner never deletes a video this learner has not seen, and a later version keeps the pictures it
finds when the video is gone.
"""

from __future__ import annotations

import logging
import zipfile
from bisect import bisect_left, bisect_right
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..learner import LearnerContext
from ..session import SessionData

log = logging.getLogger(__name__)

NAME = "trial_pictures"
WIDTH = 640
QUALITY = 70  # WebP
MOVING_S = 1.0
STILL_S = 4.0
TURN_HALF_S = 0.07  # the camera's speed at a frame: mouse counts over +- this
MOVE_KEYS = 0x0F  # K_FWD | K_BACK | K_LEFT | K_RIGHT (localization/track.py)
END_MARGIN_S = 5.0  # cut off the end of EVERY window, beyond playback's own margin
HOOK_LEAD_S = 2.0  # the game cuts to the hook camera 1.0-1.7 s before the HUD says "hooked"
SURE_S = 30.0  # "healthy" / "injured" this close before the end of a trial nobody escaped from proves nothing
HELPLESS = ("downed", "carried", "hooked")
CHECK_EVERY = 10  # pictures between two checkpoints (a decoded second each)


def lasting_windows(
    windows: Sequence[tuple[int, int]],
    timeline: Sequence[dict[str, Any]],
    start_ns: int,
    end_ns: int,
    samples: Any = None,
) -> list[tuple[int, int]]:
    """``safe_video_windows`` made stricter for pictures that stay for good. It fails closed:

    * the last ``END_MARGIN_S`` of every window go (one result screen came through playback's 3 s, 2026-12-14_202803);
    * from ``HOOK_LEAD_S`` before "hooked" nothing, until the HUD says healthy / injured AND the player then walked
      (``playback.walked_on``). The sacrifice is misread as "injured" (4 of about 55 recorded trials);
    * a trial that did not end in "escaped" ends where the player last went helpless (downed, carried or hooked)
      without getting away again: in its last ``SURE_S`` a healthy / injured reading is not believed at all."""
    if not windows:
        return []
    from ...ui.playback import walked_on

    status = sorted(
        (int(i["t_ns"]), str(i.get("status", "")))
        for i in timeline
        if i.get("kind") == "status" and i.get("t_ns") is not None and start_ns <= int(i["t_ns"]) <= end_ns
    )
    escaped = any(st == "escaped" for _t, st in status)
    sure_until = max(b for _a, b in windows) - int(SURE_S * 1e9)
    lead = int(HOOK_LEAD_S * 1e9)
    cuts: list[tuple[int, int]] = []
    helpless: int | None = None  # since when; None = on their own feet
    hooked: int | None = None
    for t, st in status:
        if st in HELPLESS:
            helpless = t if helpless is None else helpless
            if st == "hooked" and hooked is None:
                hooked = t
        elif (
            st in ("healthy", "injured")
            and helpless is not None
            and (escaped or t <= sure_until)
            and samples is not None
            and walked_on(samples, (t - start_ns) / 1e9)
        ):
            if hooked is not None:
                cuts.append((hooked - lead, t))
            helpless = hooked = None
    last = hooked if escaped else helpless
    if last is not None:
        cuts.append((last - lead, end_ns + 1))
    margin = int(END_MARGIN_S * 1e9)
    out = [(int(a), int(b) - margin) for a, b in windows if b - margin > a]
    for ca, cb in cuts:
        out = [p for a, b in out for p in ((a, min(b, ca)), (max(a, cb), b)) if p[1] > p[0]]
    return sorted(out)


def pick_frames(
    ts_ns: Sequence[int],
    windows: Sequence[tuple[int, int]],
    start_ns: int,
    t_ms: np.ndarray,
    yaw: np.ndarray,
    keys: np.ndarray,
) -> list[int]:
    """Indexes (into ``ts_ns``, ascending) of the frames worth keeping: one per slot of ``MOVING_S``, of four such slots
    only one while no movement key is held, and of a slot's frames the one with the slowest camera."""
    if not len(t_ms):
        return []
    out: list[int] = []
    step = int(MOVING_S * 1e9)
    for a, b in windows:
        t0 = a
        last = -(10**18)
        while t0 < b:
            lo, hi = bisect_left(ts_ns, t0), bisect_right(ts_ns, min(t0 + step - 1, b))
            t0 += step
            if hi <= lo:
                continue
            t = (np.asarray(ts_ns[lo:hi], np.float64) - start_ns) / 1e6
            i0 = int(np.clip(np.searchsorted(t_ms, t[0]), 0, len(keys) - 1))
            i1 = int(np.clip(np.searchsorted(t_ms, t[-1]), 0, len(keys) - 1))
            moving = bool((keys[i0 : i1 + 1] & MOVE_KEYS).any())
            turn = np.abs(np.interp(t + TURN_HALF_S * 1e3, t_ms, yaw) - np.interp(t - TURN_HALF_S * 1e3, t_ms, yaw))
            k = lo + int(np.argmin(turn))
            if not moving and ts_ns[k] - last < int((STILL_S - 0.5 * MOVING_S) * 1e9):
                continue
            last = ts_ns[k]
            out.append(k)
    return out


def _read(session: SessionData, frames: Sequence[int]) -> Iterator[tuple[int, np.ndarray]]:
    """(frame index, BGR) of ascending ``frames``, decoding THROUGH the ones between (they are about a second apart;
    a seek decodes from the last keyframe anyway). A segment that is gone is skipped."""
    import cv2

    by_seg: dict[int, list[int]] = {}
    for k in frames:
        by_seg.setdefault(session.frames_index[k][0], []).append(k)
    for seg, ks in by_seg.items():
        path = session.dir / f"frames_{seg:03d}.mp4"
        if not path.exists():
            continue
        cap = cv2.VideoCapture(str(path))
        try:
            at = 0
            for k in ks:
                i = session.frames_index[k][1]
                while at < i and cap.grab():
                    at += 1
                if at < i:
                    break  # the segment is shorter than its index (cut off by a crash)
                ok, img = cap.read()
                at += 1
                if ok:
                    yield k, img
        finally:
            cap.release()


def write_pictures(
    session: SessionData, frames: Sequence[int], start_ns: int, rects: Any, path: Path, ctx: LearnerContext
) -> int:
    """Write the frames into ``path``, names blacked out first; returns how many."""
    import cv2

    from ...ui.playback import blacken

    n = 0
    ctx.checkpoint()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for k, frame in _read(session, frames):
            img = blacken(frame, rects)
            h, w = img.shape[:2]
            if w > WIDTH:
                small = cv2.resize(img, (WIDTH, max(1, round(h * WIDTH / w))), interpolation=cv2.INTER_AREA)
            else:
                small = img
            ok, buf = cv2.imencode(".webp", small, [cv2.IMWRITE_WEBP_QUALITY, QUALITY])
            if not ok:
                continue
            z.writestr(f"{(session.frames_index[k][2] - start_ns) // 1_000_000:08d}.webp", buf.tobytes())
            n += 1
            if n % CHECK_EVERY == 0:
                ctx.checkpoint()
    return n


def iter_pictures(path: Path) -> Iterator[tuple[float, np.ndarray]]:
    """(seconds since the trial's start, BGR picture) of one trial's file, in time order."""
    import cv2

    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            img = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                yield int(name.split(".", 1)[0]) / 1000.0, img


class TrialPicturesLearner:
    name = NAME
    title = "Pictures of the maps"
    version = 1
    requires: tuple[str, ...] = ("trial_timeline", "trial_tracks")
    needs_media = True

    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        if not session.has_video:
            return []
        from ...gamelink.game_config import field_of_view
        from ...localization.track import TrackSamples
        from ...ui.playback import name_mask_rects, recorded_hud_scales, safe_video_windows

        timeline = ctx.evidence_of("trial_timeline")
        out_dir = ctx.sidecar_dir or ctx.store.evidence_dir(self.name, session.id)
        ts_ns = [t for _seg, _i, t in session.frames_index]
        rects: Any = None
        items: list[dict[str, Any]] = []
        for track in ctx.evidence_of("trial_tracks"):
            if track.get("kind") != "track":
                continue
            a, b = int(track["start_ns"]), int(track["end_ns"])
            samples = TrackSamples.from_json(track["samples"])
            item: dict[str, Any] = {
                "kind": "pictures",
                "trial": int(track.get("trial", 0)),
                "map_id": str(track.get("map_id") or ""),
                "start_ns": a,
                "hfov": field_of_view(session.game_settings),
                "n": 0,
                "bytes": 0,
                "file": "",
            }
            items.append(item)
            windows = lasting_windows(safe_video_windows(timeline, a, b, samples), timeline, a, b, samples)
            picked = pick_frames(
                ts_ns,
                windows,
                a,
                np.asarray(samples.t_ms, np.float64),
                np.asarray(samples.yaw, np.float64),
                np.asarray(samples.keys),
            )
            if not picked:
                item["why"] = "no part of this trial may be looked at" if not windows else "no frames"
                continue
            if rects is None:
                first = session.read_frame(picked[0])
                session.close()
                if first is None:
                    item["why"] = "the video cannot be read"
                    continue
                h, w = first.shape[:2]
                rects = name_mask_rects(w, h, recorded_hud_scales(session.dir))
            if not rects:  # nobody knows where the names are: nothing is kept
                rects = None
                item["why"] = "no name mask"
                continue
            path = out_dir / f"trial_{item['trial']:02d}.zip"
            item["n"] = write_pictures(session, picked, a, rects, path, ctx)
            if item["n"]:
                item["file"], item["bytes"] = path.name, path.stat().st_size
            else:
                path.unlink(missing_ok=True)
                item["why"] = "the video cannot be read"
        return items

    def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
        kept = [e for e in evidence if e.get("kind") == "pictures" and e.get("n")]
        by_map: dict[str, int] = {}
        for e in kept:
            if e.get("map_id"):
                by_map[str(e["map_id"])] = by_map.get(str(e["map_id"]), 0) + 1
        return {
            "trials": len(kept),
            "pictures": sum(int(e["n"]) for e in kept),
            "bytes": sum(int(e.get("bytes", 0)) for e in kept),
            "trials_by_map": dict(sorted(by_map.items())),
        }

    def evaluate(self, evidence: list[dict[str, Any]], knowledge: dict[str, Any]) -> dict[str, float]:
        return {
            "trials": float(knowledge.get("trials", 0)),
            "maps": float(len(knowledge.get("trials_by_map", {}))),
            "mb": round(float(knowledge.get("bytes", 0)) / 1e6, 1),
        }

    def describe(self, knowledge: dict[str, Any]) -> list[str]:
        n, m = int(knowledge.get("trials", 0)), len(knowledge.get("trials_by_map", {}))
        if not n:
            return []
        return [f"Small pictures of {n} trial{'s' if n != 1 else ''} on {m} map{'s' if m != 1 else ''} kept for good"]

    def level(self, knowledge: dict[str, Any]) -> float:
        return float(min(1.0, int(knowledge.get("trials", 0)) / 200.0))


LEARNERS = [TrialPicturesLearner()]
