"""Audio lane learner: "can the player hear the terror radius right now?" from their own trials.

Ground truth is the in-game Visual Terror Radius heart (accessibility option the player enabled): the
vision lane's ``trial_timeline`` emits ``{"kind": "terror", "t_ns", "present": bool, ...}`` on change,
and manual labels use the same shape (``present: null`` = not visible, e.g. while carried).

    extract   per labelled second of in-trial audio: the 48 presence features (audio/tr_presence.py)
              -> one small .npz sidecar per session
    aggregate shrinkage LDA over ALL sessions + hysteresis thresholds from held-out scores
              + terciles of in-TR scores as an UNCALIBRATED intensity ordering (not distance)
    evaluate  held-out AUC, balanced accuracy and the 2x2 confusion (by session, or by time blocks
              with a guard band when there is one session)

The live analyser loads this section (``audio/learned.py``) and then decides tier 0 vs > 0 from the
model instead of from tempo periodicity (which footsteps and music fool - measured).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from ...audio.features import log_bands
from ...audio.tr_presence import fit_presence, windows
from ...audio.training import audio16k, terror_intervals, timeline_of, trial_spans
from ..learner import LearnerContext
from ..session import SessionData

log = logging.getLogger(__name__)

WINDOW_S = 0.5  # 1.0 s: CV balanced acc 93.2 %, 0.5 s: 92.4 % with half the delay (first recording)
EVERY_S = 0.5
GUARD_S = 1.0  # windows this close to a label change are not used (the heart and the sound may lag)
TARGET_S = 1800.0  # 30 min of labelled in-trial audio = well established


class HeartbeatLearner:
    name = "heartbeat"
    version = 2  # 2: overlapping trial spans no longer label a second twice
    game_audio_only = True  # the digest purges this learner's evidence for sessions that are not game-only
    requires: tuple[str, ...] = ("trial_timeline",)  # its visual-heart intervals label the audio
    needs_media = True
    title = "Terror radius sound"

    def __init__(self) -> None:
        self._cache: tuple[tuple, tuple] | None = None

    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        if not session.has_audio or not getattr(session, "audio_game_only", True):
            return []  # never learn from sound that may contain other apps
        timeline = timeline_of(session, ctx)
        spans = trial_spans(session, timeline)
        intervals = terror_intervals(timeline, spans)
        if not intervals:
            return []
        xs, ys, ts = [], [], []
        for a, b in spans:
            got = audio16k(session, a, b)
            if got is None:
                continue
            y16, first_ns = got
            feats, ends = windows(log_bands(y16), WINDOW_S, EVERY_S)
            for f, e in zip(feats, ends, strict=True):
                t_end = first_ns + int(e * 1e9)
                t_start = t_end - int(WINDOW_S * 1e9)
                lab = _label(t_start, t_end, intervals)
                if lab is None:
                    continue
                xs.append(f)
                ys.append(lab)
                ts.append((t_end - spans[0][0]) / 1e9)
        if not xs:
            return []
        out_dir = ctx.sidecar_dir or ctx.store.evidence_dir(self.name, session.id)
        np.savez_compressed(
            out_dir / "windows.npz",
            x=np.asarray(xs, dtype=np.float32),
            y=np.asarray(ys, dtype=np.int8),
            t=np.asarray(ts, dtype=np.float32),
        )
        y_arr = np.asarray(ys)
        return [
            {
                "kind": "windows",
                "file": "windows.npz",
                "n": len(ys),
                "present_s": float((y_arr == 1).sum() * EVERY_S),
                "absent_s": float((y_arr == 0).sum() * EVERY_S),
                "window_s": WINDOW_S,
                "every_s": EVERY_S,
                "game_volume": session.game_settings.get("MainVolume"),
            }
        ]

    def _load(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> tuple:
        key = tuple((e.get("_session"), e.get("file")) for e in evidence)
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        xs, ys, gs, ts = [], [], [], []
        offset = 0.0
        for e in evidence:
            if e.get("kind") != "windows":
                continue
            sess = str(e.get("_session", ""))
            path = Path(ctx.store.evidence_dir(self.name, sess)) / str(e.get("file", ""))
            try:
                with np.load(path) as z:
                    x, y, t = z["x"], z["y"], z["t"]
            except (OSError, ValueError, KeyError):
                log.warning("heartbeat: missing sidecar %s", path)
                continue
            xs.append(x.astype(np.float64))
            ys.append(y.astype(int))
            gs.append(np.full(len(y), sess, dtype=object))
            ts.append(t.astype(np.float64) + offset)
            offset += float(t.max()) + 1000.0 if len(t) else 0.0
        data = (np.vstack(xs), np.concatenate(ys), np.concatenate(gs), np.concatenate(ts)) if xs else None
        self._cache = (key, data)
        return data

    def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
        data = self._load(evidence, ctx)
        if data is None:
            return {"presence": None}
        x, y, g, t = data
        try:
            fit = fit_presence(x, y, g, t, window_s=WINDOW_S, every_s=EVERY_S)
        except ValueError as exc:
            log.info("heartbeat: not learned: %s", exc)
            return {"presence": None, "present_s": float((y == 1).sum() * EVERY_S)}
        self._fit = fit
        return {
            "presence": fit.model.to_json(),
            "present_s": fit.model.present_s,
            "absent_s": fit.model.absent_s,
            "sessions": fit.model.sessions,
            "held_out": {
                "auc": round(fit.cv_auc, 4),
                "balanced_accuracy": round(fit.balanced_acc, 4),
                "confusion": fit.confusion,
                "folds": fit.folds,
                "by": "session" if fit.model.sessions >= 2 else "time blocks (one session)",
            },
            "tiers": {
                "kind": "terciles of in-TR presence score",
                "calibrated": False,
                "note": "an intensity ordering fitted on recorded trials; NOT distance-calibrated",
            },
        }

    def evaluate(self, evidence: list[dict[str, Any]], knowledge: dict[str, Any]) -> dict[str, float]:
        h = knowledge.get("held_out") or {}
        if not h:
            return {}
        out = {
            "auc": float(h.get("auc", float("nan"))),
            "balanced_accuracy": float(h.get("balanced_accuracy", float("nan"))),
            "present_s": float(knowledge.get("present_s", 0.0)),
            "absent_s": float(knowledge.get("absent_s", 0.0)),
        }
        out.update({f"confusion.{k}": float(v) for k, v in (h.get("confusion") or {}).items()})
        return out

    def describe(self, knowledge: dict[str, Any]) -> list[str]:
        if not knowledge.get("presence"):
            return []
        minutes = (float(knowledge.get("present_s", 0)) + float(knowledge.get("absent_s", 0))) / 60.0
        acc = (knowledge.get("held_out") or {}).get("balanced_accuracy")
        line = f"Terror radius sound: {minutes:.0f} min of labelled trial audio"
        if isinstance(acc, (int, float)) and not np.isnan(acc):
            line += f", heard correctly {acc * 100:.0f}% of the time"
        return [line]

    def level(self, knowledge: dict[str, Any]) -> float:
        if not knowledge.get("presence"):
            return 0.0
        total = float(knowledge.get("present_s", 0)) + float(knowledge.get("absent_s", 0))
        return min(1.0, total / TARGET_S)


def _label(t0: int, t1: int, intervals: list[tuple[int, int, bool]]) -> int | None:
    """1/0 when the whole window lies inside one labelled interval (with a guard), else None."""
    g = int(GUARD_S * 1e9)
    for a, b, p in intervals:
        if a + g <= t0 and t1 <= b - g:
            return 1 if p else 0
    return None


LEARNERS = [HeartbeatLearner()]
