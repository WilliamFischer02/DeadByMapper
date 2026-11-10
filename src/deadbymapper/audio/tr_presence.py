"""Is the terror radius audible right now? A learned spectral model (heartbeat + TR music layers).

Measured on the first learn recording (docs/AUDIO_HEARTBEAT.md, "Heartbeat on real audio"): the
M1 tempo detector does not separate in-TR from out-of-TR audio (survivor footsteps and the TR music
are just as periodic in 30-140 Hz), but the SPECTRUM does: with the in-game Visual Terror Radius heart
as ground truth, in-TR seconds are 4-7 dB louder from ~60 Hz to ~1.4 kHz, and a linear model on the
mean + spread of 24 log bands over 1 s separates them with a blocked cross-validated AUC of ~0.9.

    features(last W s of log bands) = [mean dB per band, std dB per band]   (48 numbers)
    score = (w.f - offset) / scale        (absent ~ 0, present ~ 1; shrinkage LDA)
    present  <=> score crosses ``on`` (enter) / stays above ``off`` (leave)    (hysteresis)

Tier (distance third) is NOT measured by this model. ``tier_edges`` are the terciles of the scores
of present windows - an ordering of "how strongly the TR is heard", fitted on whatever trials were
recorded. They are NOT distance-calibrated (that needs the S3 walk-in session) and are published with
``TierModel.calibrated = False`` and confidence <= 0.5.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .features import HOP, N_BANDS, SR

FRAMES_PER_S = SR // HOP  # 100


def window_features(frames_db: np.ndarray) -> np.ndarray:
    """(n_frames, N_BANDS) dB -> (2*N_BANDS,) [mean, std]."""
    f = np.asarray(frames_db, dtype=np.float64)
    return np.concatenate([f.mean(axis=0), f.std(axis=0)])


def windows(frames_db: np.ndarray, window_s: float, every_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Sliding windows over a feature-frame array: (features (n, 2*N_BANDS), end times (n,) in s)."""
    w = max(1, int(round(window_s * FRAMES_PER_S)))
    e = max(1, int(round(every_s * FRAMES_PER_S)))
    rows, ends = [], []
    for end in range(w, frames_db.shape[0] + 1, e):
        rows.append(window_features(frames_db[end - w : end]))
        ends.append(end / FRAMES_PER_S)
    if not rows:
        return np.zeros((0, 2 * N_BANDS)), np.zeros(0)
    return np.asarray(rows), np.asarray(ends)


@dataclass
class TrPresenceModel:
    w: np.ndarray
    offset: float
    scale: float
    on: float = 0.6
    off: float = 0.4
    tier_edges: tuple[float, float] | None = None  # score terciles among present windows (uncalibrated)
    window_s: float = 1.0
    present_s: float = 0.0  # labelled seconds it was fitted on
    absent_s: float = 0.0
    sessions: int = 0
    calibrated: bool = False  # distance tiers are never calibrated by this model

    @property
    def window_frames(self) -> int:
        return max(1, int(round(self.window_s * FRAMES_PER_S)))

    def score(self, feats: np.ndarray) -> np.ndarray | float:
        s = (np.asarray(feats) @ self.w - self.offset) / self.scale
        return float(s) if np.ndim(s) == 0 else s

    def score_frames(self, frames_db: np.ndarray) -> float:
        return float(self.score(window_features(frames_db[-self.window_frames :])))

    def tier(self, score: float) -> int:
        if self.tier_edges is None:
            return 1
        lo, hi = self.tier_edges
        return 1 if score < lo else (2 if score < hi else 3)

    # ------------------------------------------------------------------ persistence (plain JSON)
    def to_json(self) -> dict[str, Any]:
        return {
            "w": [round(float(v), 6) for v in self.w],
            "offset": self.offset,
            "scale": self.scale,
            "on": self.on,
            "off": self.off,
            "tier_edges": list(self.tier_edges) if self.tier_edges is not None else None,
            "window_s": self.window_s,
            "present_s": self.present_s,
            "absent_s": self.absent_s,
            "sessions": self.sessions,
            "calibrated": self.calibrated,
            "features": {"bands": N_BANDS, "kind": "mean+std log bands 60-7000 Hz"},
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> TrPresenceModel | None:
        try:
            w = np.asarray(d["w"], dtype=np.float64)
            if w.size != 2 * N_BANDS:
                return None
            edges = d.get("tier_edges")
            return cls(
                w=w,
                offset=float(d["offset"]),
                scale=float(d["scale"]),
                on=float(d.get("on", 0.6)),
                off=float(d.get("off", 0.4)),
                tier_edges=(float(edges[0]), float(edges[1])) if edges else None,
                window_s=float(d.get("window_s", 1.0)),
                present_s=float(d.get("present_s", 0.0)),
                absent_s=float(d.get("absent_s", 0.0)),
                sessions=int(d.get("sessions", 0)),
                calibrated=bool(d.get("calibrated", False)),
            )
        except (KeyError, TypeError, ValueError, IndexError):
            return None


@dataclass
class PresenceGate:
    """Hysteresis on the presence score: enter at ``on``, leave below ``off``."""

    present: bool = False

    def update(self, score: float, model: TrPresenceModel) -> bool:
        self.present = score >= model.off if self.present else score >= model.on
        return self.present


# --------------------------------------------------------------------------- fitting
def _lda(xp: np.ndarray, xn: np.ndarray, shrink: float) -> tuple[np.ndarray, float, float]:
    mp, mn = xp.mean(axis=0), xn.mean(axis=0)
    z = np.vstack([xp - mp, xn - mn])
    d = z.shape[1]
    cov = z.T @ z / max(z.shape[0] - 1, 1)
    cov = (1.0 - shrink) * cov + shrink * max(float(np.trace(cov)) / d, 1e-6) * np.eye(d)
    w = np.linalg.solve(cov, mp - mn)
    lo, hi = float(w @ mn), float(w @ mp)
    return w, lo, max(hi - lo, 1e-9)


def auc(scores: np.ndarray, y: np.ndarray) -> float:
    p, n = scores[y == 1], scores[y == 0]
    if len(p) == 0 or len(n) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([p, n]))
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[: len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


@dataclass
class PresenceFit:
    model: TrPresenceModel
    cv_scores: np.ndarray  # held-out score of every window
    cv_auc: float
    balanced_acc: float  # held-out, at the chosen threshold
    confusion: dict[str, int] = field(default_factory=dict)  # tp, fn, fp, tn (held-out)
    folds: int = 0


def cv_folds(
    groups: np.ndarray, t: np.ndarray, n_blocks: int = 6, guard_s: float = 5.0
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Held-out folds: one per session when there are >= 2 sessions, else ``n_blocks`` contiguous time
    blocks with a guard band (training windows within ``guard_s`` of the test block are dropped)."""
    idx = np.arange(len(groups))
    uniq = list(dict.fromkeys(groups.tolist()))
    folds = []
    if len(uniq) >= 2:
        for g in uniq:
            te = idx[groups == g]
            folds.append((idx[groups != g], te))
        return folds
    order = idx[np.argsort(t)]
    for te in np.array_split(order, n_blocks):
        if len(te) == 0:
            continue
        lo, hi = t[te].min() - guard_s, t[te].max() + guard_s
        tr = idx[(t < lo) | (t > hi)]
        folds.append((tr, te))
    return folds


def fit_presence(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    t: np.ndarray,
    *,
    window_s: float = 1.0,
    every_s: float = 0.5,
    shrink: float = 0.3,
    hysteresis: float = 0.1,
) -> PresenceFit:
    """x: window features, y: 1 present / 0 absent, groups: session id per window, t: window time (s)."""
    if (y == 1).sum() < 5 or (y == 0).sum() < 5:
        raise ValueError("need at least 5 present and 5 absent windows")
    cv = np.full(len(y), np.nan)
    folds = cv_folds(groups, t)
    for tr, te in folds:
        if (y[tr] == 1).sum() < 3 or (y[tr] == 0).sum() < 3:
            continue
        w, lo, sc = _lda(x[tr][y[tr] == 1], x[tr][y[tr] == 0], shrink)
        cv[te] = (x[te] @ w - lo) / sc
    ok = ~np.isnan(cv)
    w, lo, sc = _lda(x[y == 1], x[y == 0], shrink)
    # threshold: best held-out balanced accuracy (fall back to the midpoint without held-out scores)
    thr, best = 0.5, -1.0
    if ok.sum() > 10:
        for c in np.linspace(-0.5, 1.5, 81):
            pred = cv[ok] >= c
            yy = y[ok] == 1
            bacc = 0.5 * (pred[yy].mean() + (~pred[~yy]).mean())
            if bacc > best:
                best, thr = bacc, float(c)
    pres = (x[y == 1] @ w - lo) / sc
    edges = (float(np.quantile(pres, 1 / 3)), float(np.quantile(pres, 2 / 3)))
    sessions = len(set(groups.tolist()))
    model = TrPresenceModel(
        w=w,
        offset=lo,
        scale=sc,
        on=thr + hysteresis / 2,
        off=thr - hysteresis / 2,
        tier_edges=edges,
        window_s=window_s,
        present_s=float((y == 1).sum() * every_s),
        absent_s=float((y == 0).sum() * every_s),
        sessions=sessions,
        calibrated=False,
    )
    conf: dict[str, int] = {}
    if ok.any():
        pred = cv[ok] >= thr
        yy = y[ok] == 1
        conf = {
            "tp": int((pred & yy).sum()),
            "fn": int((~pred & yy).sum()),
            "fp": int((pred & ~yy).sum()),
            "tn": int((~pred & ~yy).sum()),
        }
    return PresenceFit(
        model=model,
        cv_scores=cv,
        cv_auc=auc(cv[ok], y[ok]) if ok.any() else float("nan"),
        balanced_acc=float(best) if best >= 0 else float("nan"),
        confusion=conf,
        folds=len(folds),
    )
