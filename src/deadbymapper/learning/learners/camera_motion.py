"""camera_motion (lead): what the picture says about the player's movement, for every stored frame pair - kept for good.

The route is keys x speed and mouse counts x turn rate. The picture is the second witness for both: how far the camera
really turned, whether the scenery moves as it does when the body walks. Judging that needs the full-rate video (about
15 pairs a second); the small pictures that stay (``trial_pictures``, one a second) are too far apart. So the
measurements are taken once, while the video exists, and stored as numbers.

Per trial one ``.npz`` of equally long columns (``COLUMNS``), one row per frame pair of the player's own trial picture:
``t_ms`` (time of the later frame since the trial's start), ``dt_ms``, and the ``FlowFeatures`` of
``perception/body_motion.py`` - RAW features, not its verdicts, so that a better model can judge them again later.
Nothing is concluded here and nothing reads it live. No picture and no text is stored.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from ..learner import LearnerContext
from ..session import SessionData

NAME = "camera_motion"
FEATURES = (
    "yaw_deg", "yaw_resp", "resid", "resid_v", "resid_h", "expansion", "vdiv",
    "ground_down", "ground_mag", "side_mag", "texture",
)  # fmt: skip
COLUMNS = ("t_ms", "dt_ms", *FEATURES)
CHECK_EVERY = 60  # frames between two checkpoints


def load_motion(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in COLUMNS}


class CameraMotionLearner:
    name = NAME
    title = "Movement seen by the camera"
    version = 1
    requires: tuple[str, ...] = ("trial_timeline", "trial_tracks")
    needs_media = True

    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        if not session.has_video:
            return []
        import cv2

        from ...gamelink.game_config import field_of_view
        from ...localization.track import TrackSamples
        from ...perception.body_motion import HFOV_DEG, MAX_DT_S, FlowGeometry, flow_features, prepare_gray
        from ...ui.playback import safe_video_windows

        cv2.setNumThreads(1)
        timeline = ctx.evidence_of("trial_timeline")
        out_dir = ctx.sidecar_dir or ctx.store.evidence_dir(self.name, session.id)
        hfov = field_of_view(session.game_settings)
        geo: FlowGeometry | None = None
        items: list[dict[str, Any]] = []
        for track in ctx.evidence_of("trial_tracks"):
            if track.get("kind") != "track":
                continue
            a, b = int(track["start_ns"]), int(track["end_ns"])
            rows: list[tuple[float, ...]] = []
            for lo, hi in safe_video_windows(timeline, a, b, TrackSamples.from_json(track["samples"])):
                prev: np.ndarray | None = None
                prev_ts = 0
                for n, (ts, img) in enumerate(session.iter_frames(lo, hi)):
                    if n % CHECK_EVERY == 0:
                        ctx.checkpoint()
                    gray = prepare_gray(img)
                    if geo is None or geo.shape != gray.shape:
                        geo, prev = FlowGeometry(gray.shape[0], gray.shape[1], hfov or HFOV_DEG), None
                    cyl = geo.to_cylinder(gray)
                    dt = (ts - prev_ts) / 1e9
                    if prev is not None and 0.0 < dt <= MAX_DT_S:
                        f = flow_features(geo, prev, cyl, dt)
                        rows.append(((ts - a) / 1e6, dt * 1e3, *(float(getattr(f, k)) for k in FEATURES)))
                    prev, prev_ts = cyl, ts
            session.close()
            item: dict[str, Any] = {
                "kind": "motion",
                "trial": int(track.get("trial", 0)),
                "map_id": str(track.get("map_id") or ""),
                "start_ns": a,
                "hfov": hfov,
                "n": len(rows),
                "bytes": 0,
                "file": "",
            }
            if rows:
                table = np.asarray(rows, np.float64)
                path = out_dir / f"trial_{item['trial']:02d}.npz"
                cols = {
                    k: table[:, i].astype(np.float32 if k in ("t_ms", "yaw_deg") else np.float16)
                    for i, k in enumerate(COLUMNS)
                }
                np.savez_compressed(path, **cols)
                clear = np.isfinite(table[:, COLUMNS.index("yaw_deg")])
                item.update(
                    file=path.name,
                    bytes=path.stat().st_size,
                    minutes=round(float(table[:, 1].sum()) / 60_000.0, 2),
                    turn_seen=round(float(clear.mean()), 3),  # share of pairs whose turn the picture gives
                )
            items.append(item)
        return items

    def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
        kept = [e for e in evidence if e.get("kind") == "motion" and e.get("n")]
        seen = [float(e.get("turn_seen", 0.0)) for e in kept]
        return {
            "trials": len(kept),
            "minutes": round(sum(float(e.get("minutes", 0.0)) for e in kept), 1),
            "bytes": sum(int(e.get("bytes", 0)) for e in kept),
            "turn_seen": round(math.fsum(seen) / len(seen), 3) if seen else 0.0,
        }

    def evaluate(self, evidence: list[dict[str, Any]], knowledge: dict[str, Any]) -> dict[str, float]:
        return {k: float(knowledge.get(k, 0)) for k in ("trials", "minutes", "turn_seen")}

    def describe(self, knowledge: dict[str, Any]) -> list[str]:
        n = int(knowledge.get("trials", 0))
        if not n:
            return []
        return [f"{knowledge.get('minutes', 0):.0f} minutes of camera movement from {n} trial{'s' if n != 1 else ''}"]

    def level(self, knowledge: dict[str, Any]) -> float:
        return float(min(1.0, int(knowledge.get("trials", 0)) / 200.0))


LEARNERS = [CameraMotionLearner()]
