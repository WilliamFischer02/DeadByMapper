"""gate_appearance (vision lane): what an exit gate looks like on THIS player's screen.

Positives come for free: while the player opens an exit gate (an ``interaction`` item with
``what == "exit_gate"`` in the trial_timeline evidence - a manual label, or the language-free
inference in perception/exit_gate.py) the camera is held on the switch box and the gate. ``extract``
samples frames inside that span and keeps the ORB keypoints that stay put (the static scene in front
of the camera) as a binary sidecar: descriptors + positions, never pixels. The player looks around
while holding the switch, so the harvest is taken per still-camera window (the session's gated mouse
counts say when the camera did not move): 2026-11-10_155752 537-556 s gave 9 stable keypoints over
the whole opening, 374-499 in each of its four still windows; 2026-11-10_165507 1166-1172 s gave 63.

``aggregate`` intersects harvests from DIFFERENT sessions (exit_gate.intersect_harvests): what
survives is the gate's own appearance, not the scenery around one gate spot. One harvest is not
enough - the sighter stays silent until two sessions agree.

Live use: ``load_gate_models(store)`` -> ``PerceptionPipeline(..., gate_models=...)``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

from ..learner import LearnerContext
from ..session import SessionData
from ..store import replace_file

log = logging.getLogger(__name__)

SECTION = "gate_appearance"
MODEL_FILE = "gate_model.npz"
VIEW_EVERY_S = 0.5
MAX_VIEWS = 16
EDGE_S = (2.0, 1.0)  # skip the first / last seconds of the opening (walking up, letting go)
MIN_HARVEST_POINTS = 10


STILL_STEP_S = 0.25  # camera stillness is judged per step of this length ...
STILL_COUNTS = 4.0  # ... allowing this many gated mouse counts per step (~0.4 deg at 0.1 deg/count)
STILL_MIN_S = 1.5  # a still window must last this long (>= 5 views at STILL_VIEW_S)
STILL_VIEW_S = 0.25


def still_windows(
    ts: np.ndarray, yaw: np.ndarray, pitch: np.ndarray, start_ns: int, end_ns: int
) -> list[tuple[int, int]]:
    """Windows inside [start, end] in which the player did not move the camera (gated mouse counts,
    ``InputTrace`` arrays). The player looks around while holding a gate switch (2026-11-10_155752:
    five still windows of 1.5-3.6 s in a 20 s opening); keypoints only stay put within one of them."""
    if end_ns <= start_ns:
        return []

    def at(t: int) -> tuple[float, float]:
        i = int(np.searchsorted(ts, t, side="right")) - 1
        return (float(yaw[i]), float(pitch[i])) if i >= 0 else (0.0, 0.0)

    step = int(STILL_STEP_S * 1e9)
    out: list[tuple[int, int]] = []
    run: int | None = None
    t = start_ns
    while t + step <= end_ns:
        y0, p0 = at(t)
        y1, p1 = at(t + step)
        still = abs(y1 - y0) + abs(p1 - p0) <= STILL_COUNTS
        if still and run is None:
            run = t
        elif not still and run is not None:
            if t - run >= STILL_MIN_S * 1e9:
                out.append((run, t))
            run = None
        t += step
    if run is not None and t - run >= STILL_MIN_S * 1e9:
        out.append((run, t))
    return out


def _trial_map(timeline: list[dict[str, Any]], t_ns: int) -> str:
    for t in timeline:
        if t.get("kind") == "trial" and int(t.get("start_ns", 0)) <= t_ns <= int(t.get("end_ns", 0)):
            return str(t.get("map_id") or "")
    return ""


class GateAppearanceLearner:
    name = SECTION
    title = "Recognising exit gates"
    version = 2  # 2: one harvest per still-camera window (mouse counts), not over the whole opening
    requires: tuple[str, ...] = ("trial_timeline",)
    never_defer = True  # the live app loads the gate models for the next trial
    needs_media = True

    # ------------------------------------------------------------------ extract
    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        timeline = ctx.evidence_of("trial_timeline")
        spans = [
            i
            for i in timeline
            if i.get("kind") == "interaction"
            and i.get("what") == "exit_gate"
            and int(i["t1_ns"]) - int(i["t0_ns"]) >= int((EDGE_S[0] + EDGE_S[1] + 2.0) * 1e9)
        ]
        if not spans or not session.has_video:
            return []
        import cv2

        from ...perception.exit_gate import HARVEST_ROI, orb_keypoints, stable_keypoints

        cv2.setNumThreads(1)
        out_dir = ctx.sidecar_dir or ctx.store.evidence_dir(self.name, session.id)
        items: list[dict[str, Any]] = []
        from ...localization.input_trace import InputTrace

        trace = InputTrace.from_events(session.events)
        for k, it in enumerate(spans):
            a = int(it["t0_ns"]) + int(EDGE_S[0] * 1e9)
            b = int(it["t1_ns"]) - int(EDGE_S[1] * 1e9)
            # One harvest per still-camera window (the player looks around while holding the switch;
            # over the whole opening only a handful of keypoints stay put). Without mouse data (a
            # gamepad, an old recording) the whole opening is one window, as before.
            windows = still_windows(trace.ts, trace.yaw, trace.pitch, a, b) if len(trace) else []
            every = STILL_VIEW_S if windows else VIEW_EVERY_S
            for w, (wa, wb) in enumerate(windows or [(a, b)]):
                views = []
                for _ts, img in session.iter_frames(wa, wb, every_s=every):
                    ctx.checkpoint()
                    views.append(orb_keypoints(img, HARVEST_ROI))
                    if len(views) >= MAX_VIEWS:
                        break
                kp = stable_keypoints(views, min_views=max(3, len(views) // 2))
                item: dict[str, Any] = {"kind": "gate_harvest", "t0_ns": wa, "t1_ns": wb, "points": len(kp)}
                item["still"] = bool(windows)
                if len(kp) < MIN_HARVEST_POINTS:
                    items.append({**item, "file": ""})
                    continue
                fname = f"gate_{k:02d}_{w:02d}.npz"
                np.savez_compressed(out_dir / fname, pts=kp.pts, size=kp.size, desc=kp.desc)
                item.update(
                    {
                        "map_id": _trial_map(timeline, wa),
                        "views": len(views),
                        "file": fname,
                        "source": it.get("source") or it.get("detail") or "timeline",
                    }
                )
                items.append(item)
        return items

    # ------------------------------------------------------------------ aggregate
    def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
        from ...perception.exit_gate import GateModel, Keypoints, intersect_harvests

        harvests: list[tuple[str, str, Keypoints]] = []
        for e in evidence:
            if e.get("kind") != "gate_harvest" or not e.get("file"):
                continue
            sess = str(e.get("_session", ""))
            path = Path(ctx.store.evidence_dir(self.name, sess)) / str(e["file"])
            try:
                with np.load(path) as z:
                    m = GateModel.from_arrays({k: z[k] for k in ("pts", "size", "desc")})
            except (OSError, ValueError, KeyError):
                log.warning("gate_appearance: missing sidecar %s", path)
                continue
            harvests.append((sess, str(e.get("map_id", "")), m.kp))
        model = intersect_harvests(harvests)
        directory = ctx.store.section_dir(SECTION)
        if model is not None:
            # as a whole: the app loads this file while the digest worker rebuilds it
            tmp = directory / f"{MODEL_FILE}.{os.getpid()}.tmp.npz"
            np.savez_compressed(tmp, **model.to_arrays())
            replace_file(tmp, directory / MODEL_FILE)
        else:
            (directory / MODEL_FILE).unlink(missing_ok=True)
        return {
            "harvests": len(harvests),
            "sessions": len({s for s, _m, _k in harvests}),
            "model_points": len(model.kp) if model else 0,
            "model_sessions": model.sessions if model else [],
            "model_file": MODEL_FILE if model else "",
            "maps": sorted({m for _s, m, _k in harvests if m}),
        }

    # ------------------------------------------------------------------ evaluate / describe
    def evaluate(self, evidence: list[dict[str, Any]], knowledge: dict[str, Any]) -> dict[str, float]:
        return {
            "gate_harvests": float(knowledge.get("harvests", 0)),
            "gate_model_points": float(knowledge.get("model_points", 0)),
        }

    def describe(self, knowledge: dict[str, Any]) -> list[str]:
        n = int(knowledge.get("harvests", 0))
        if not n:
            return []
        if knowledge.get("model_points"):
            return [f"Recognises exit gates on screen (learned from {n} gate openings)"]
        seen = f"Saw you open {n} exit gate{'s' if n != 1 else ''}"
        trials = int(knowledge.get("sessions", 0))
        if trials < 2:
            return [f"{seen} - needs one more trial to recognise them"]
        # Two or more trials and still no model: what was kept of the openings does not agree across
        # trials (2026-11-11: Chapel and Thompson House shared 4-15 consistent points, 20 needed) -
        # another trial is not guaranteed to fix that, so do not promise it.
        return [f"{seen} in {trials} trials - their views do not agree yet; more openings needed"]

    def level(self, knowledge: dict[str, Any]) -> float:
        return 1.0 if knowledge.get("model_points") else min(0.4, 0.2 * int(knowledge.get("harvests", 0)))


def load_gate_models(store) -> list:
    """The learned gate appearance for the live pipeline ([] until two sessions agree)."""
    from ...perception.exit_gate import GateModel

    k = store.section(SECTION)
    if not k.get("model_file"):
        return []
    path = store.root / SECTION / str(k["model_file"])
    try:
        with np.load(path) as z:
            return [
                GateModel.from_arrays(
                    {key: z[key] for key in ("pts", "size", "desc")}, sessions=list(k.get("model_sessions", []))
                )
            ]
    except (OSError, ValueError, KeyError):
        log.warning("gate_appearance: model file unreadable: %s", path)
        return []


LEARNERS = [GateAppearanceLearner()]
