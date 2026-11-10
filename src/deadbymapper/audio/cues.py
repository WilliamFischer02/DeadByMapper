"""Trial-wide sound cues (generator done, gates powered, hook, sacrifice...): learned models + a
streaming detector on the 16 kHz analysis stream.

What the cues sound like is NOT hard-coded: every model is learned from the player's own learn-mode
recordings (``learning/learners/audio_cues.py``) and stored in the knowledge base (section
``audio_cues`` + ``models.npz`` in ``store.section_dir("audio_cues")``). With nothing learned the
detector idles. Measured on the first recording (docs/AUDIO_HEARTBEAT.md, "Trial cues"):

  * hook: the hooked survivor's scream, a harmonic tone stack (f0 ~0.9-1.1 kHz for one voice, a denser
    stack for others) starting 0.1-0.4 s BEFORE the HUD portrait changes, 2-3 s long;
  * sacrifice: a broadband swell (60 Hz - 5 kHz) starting ~11 s before the portrait shows the skull
    and ending with it;
  * generator / exit gates: not in that recording yet.

Pipeline per cue (all features from ``audio/features.py``):

    log bands (24 x 10 ms) -> pooled to 100 ms steps -> patch = last P steps minus the per-band median
    of the B steps before them (so it encodes "what just appeared", independent of volume)
    -> linear score w.patch (shrinkage LDA, scaled so background ~ 0 and the cue ~ 1)
    -> score >= threshold (chosen from held-out cue scores vs background scores) -> TrialCueObserved
       with a per-cue refractory period.

A cue fires when its onset pattern (P steps) is complete: ~0.1-0.2 s after the pattern plus the
block latency. Cost: one 1024-pt FFT per 10 ms plus a few dot products per 100 ms.

Fair play: the input is the game's own audio output (what the player hears); cues are trial-wide
announcements and carry no direction or killer information.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..core.events import TrialCue, TrialCueObserved
from .features import HOP, N_BANDS, SR, BandFrontEnd, log_bands, pool_db

log = logging.getLogger(__name__)

STEP_FRAMES = 10  # feature frames per decision step
STEP_S = STEP_FRAMES * HOP / SR  # 0.1 s
PATCH_CLIP = (-15.0, 45.0)  # dB relative to the background
MODELS_FILE = "models.npz"
SECTION = "audio_cues"


@dataclass(frozen=True, slots=True)
class CueSpec:
    """Per-cue shape of the learning problem. ``search`` is where the sound's onset may lie relative
    to the label time (the HUD change), from tonight's measurements or a wide prior when unmeasured."""

    cue: TrialCue
    pattern_s: float  # length of the onset pattern the model looks at (detection latency ~ this)
    bg_s: float  # background window before the pattern
    search: tuple[float, float]  # onset search window relative to the label (s)
    refractory_s: float
    min_examples: int = 3  # a model with fewer examples is kept but does not publish
    measured: bool = False  # the search window comes from a measurement (else a wide prior)

    @property
    def pattern_steps(self) -> int:
        return round(self.pattern_s / STEP_S)

    @property
    def bg_steps(self) -> int:
        return round(self.bg_s / STEP_S)

    def snippet_window(self, margin_s: float = 0.6) -> tuple[float, float]:
        """Audio needed around a label (relative seconds) to align and train on it."""
        return (self.search[0] - self.bg_s - margin_s, self.search[1] + self.pattern_s + margin_s)


CUE_SPECS: dict[TrialCue, CueSpec] = {
    TrialCue.GENERATOR_COMPLETED: CueSpec(TrialCue.GENERATOR_COMPLETED, 1.0, 2.0, (-4.0, 3.0), 3.0),
    TrialCue.EXIT_GATES_POWERED: CueSpec(TrialCue.EXIT_GATES_POWERED, 1.5, 2.0, (-4.0, 3.0), 20.0),
    TrialCue.EXIT_GATE_OPENED: CueSpec(TrialCue.EXIT_GATE_OPENED, 1.0, 2.0, (-4.0, 3.0), 10.0),
    TrialCue.SURVIVOR_HOOKED: CueSpec(TrialCue.SURVIVOR_HOOKED, 2.0, 2.0, (-0.8, 0.2), 8.0, measured=True),
    TrialCue.SURVIVOR_SACRIFICED: CueSpec(TrialCue.SURVIVOR_SACRIFICED, 2.0, 3.0, (-14.0, -7.0), 20.0, measured=True),
}


# --------------------------------------------------------------------------- features -> patches
def steps_of(y16k: np.ndarray) -> np.ndarray:
    """16 kHz mono -> (n_steps, N_BANDS) dB at 100 ms steps (batch; identical to the detector)."""
    return pool_db(log_bands(y16k), STEP_FRAMES)


def patch(steps: np.ndarray, s: int, p: int, b: int) -> np.ndarray | None:
    """Flattened patch whose pattern starts at step ``s`` (None when the window does not fit)."""
    if s - b < 0 or s + p > steps.shape[0]:
        return None
    bg = np.median(steps[s - b : s], axis=0)
    return np.clip(steps[s : s + p] - bg, *PATCH_CLIP).reshape(-1)


def patches(steps: np.ndarray, p: int, b: int, starts: Iterable[int]) -> tuple[np.ndarray, np.ndarray]:
    out, idx = [], []
    for s in starts:
        x = patch(steps, s, p, b)
        if x is not None:
            out.append(x)
            idx.append(s)
    if not out:
        return np.zeros((0, p * N_BANDS)), np.zeros(0, dtype=int)
    return np.asarray(out), np.asarray(idx)


# --------------------------------------------------------------------------- model
@dataclass
class CueModel:
    cue: TrialCue
    pattern_steps: int
    bg_steps: int
    w: np.ndarray  # (pattern_steps * N_BANDS,)
    offset: float  # score = (w.x - offset) / scale: background ~ 0, cue ~ 1
    scale: float
    threshold: float
    refractory_s: float
    examples: int = 0
    sessions: int = 0
    onset_offset_s: float = 0.0  # median (sound onset - label time); e.g. sacrifice ~ -11 s
    publish: bool = False  # enough examples to send events (else it only scores, for diagnostics)
    calibrated: bool = False  # >= 8 examples from >= 2 sessions with a held-out score

    def score_patch(self, x: np.ndarray) -> float:
        return float((x @ self.w - self.offset) / self.scale)

    def score_steps(self, steps: np.ndarray) -> np.ndarray:
        """Score for every pattern start (NaN where the window does not fit)."""
        out = np.full(steps.shape[0], np.nan)
        X, idx = patches(steps, self.pattern_steps, self.bg_steps, range(steps.shape[0]))
        if len(idx):
            out[idx] = (X @ self.w - self.offset) / self.scale
        return out


@dataclass
class FitReport:
    cue: TrialCue
    examples: int
    onsets_s: list[float]  # aligned onset per example, relative to its label
    pos_scores: list[float]  # held-out (leave-one-example-out) score of each example; in-sample if n == 1
    neg_q999: float  # of background scores (held out when ``neg_held_out``)
    threshold: float
    held_out: bool
    shrink: float = 0.5
    neg_held_out: bool = False


RISE_STEPS = 3


def _rise(steps: np.ndarray, s: int, b: int, band_w: np.ndarray | None = None) -> float:
    """How strongly sound appears AT step ``s``: the band-weighted positive jump of the next steps over
    BOTH the background median and the step just before (so a sustained sound peaks at its start, not
    anywhere along its body)."""
    x = patch(steps, s, RISE_STEPS, b)
    if x is None or s < 1:
        return -np.inf
    body = steps[s : s + RISE_STEPS].mean(axis=0)
    jump = np.clip(body - steps[s - 1], 0, None)
    over_bg = np.clip(x.reshape(RISE_STEPS, -1), 0, None).mean(axis=0)
    r = np.minimum(jump, over_bg)
    return float((r * band_w).sum() if band_w is not None else r.sum())


def align(
    examples: list[tuple[np.ndarray, int, int]], p: int, b: int, iters: int = 3, fine_steps: int = 0
) -> list[int]:
    """Onset step per example (searched in [lo, hi]).

    1. the strongest rise inside the search range, with the bands weighted by the examples' own mean
       onset spectrum (iterated, so a cue's bands win over unrelated broadband thuds);
    2. optionally (``fine_steps`` > 0) a correction of at most that many steps by correlation with the
       mean patch of the OTHER examples. Off by default: a free correlation search drifted into the
       sustained middle of the first recording's hook screams, and even a +-2 step nudge spread
       synthetic onsets by +-0.3 s, while the weighted rise alone was within one step.
    """
    band_w: np.ndarray | None = None
    onsets: list[int] = []
    for _ in range(iters if len(examples) > 1 else 1):
        onsets = []
        for steps, lo, hi in examples:
            cand = list(range(lo, hi + 1))
            onsets.append(max(cand, key=lambda s, st=steps: _rise(st, s, b, band_w)) if cand else lo)
        prof = [
            np.clip(st[o : o + RISE_STEPS].mean(axis=0) - st[o - 1], 0, None)
            for (st, _lo, _hi), o in zip(examples, onsets, strict=True)
            if o >= 1 and o + RISE_STEPS <= st.shape[0]
        ]
        if not prof:
            break
        m = np.mean(prof, axis=0)
        band_w = m / max(float(m.sum()), 1e-9) * m.size
    if len(examples) < 2 or fine_steps <= 0:
        return onsets
    pats = [patch(st, o, p, b) for (st, _lo, _hi), o in zip(examples, onsets, strict=True)]
    out = []
    for i, (steps, lo, hi) in enumerate(examples):
        others = [x for j, x in enumerate(pats) if j != i and x is not None]
        if not others:
            out.append(onsets[i])
            continue
        tpl = np.mean(others, axis=0)
        tpl = tpl - tpl.mean()
        best, best_s = -np.inf, onsets[i]
        for s in range(max(lo, onsets[i] - fine_steps), min(hi, onsets[i] + fine_steps) + 1):
            x = patch(steps, s, p, b)
            if x is None:
                continue
            x = x - x.mean()
            c = float(x @ tpl) / (np.linalg.norm(x) * np.linalg.norm(tpl) + 1e-9)
            if c > best:
                best, best_s = c, s
        out.append(best_s)
    return out


@dataclass
class PositiveExample:
    steps: np.ndarray  # (n_steps, N_BANDS) of the snippet
    label_step: float  # where the label time falls, in steps from the snippet start
    session: str = ""


SHRINK_GRID = (0.3, 0.5, 0.8)
NEG_QUANTILE = 0.999
NEG_FOLDS = 5


def _combine(stats: list[tuple[np.ndarray, np.ndarray, int]]) -> tuple[np.ndarray, np.ndarray, int]:
    """Pool (mean, scatter, n) of disjoint row sets."""
    n = sum(st[2] for st in stats)
    m = sum(st[0] * st[2] for st in stats) / max(n, 1)
    sc = sum(st[1] + st[2] * np.outer(st[0] - m, st[0] - m) for st in stats)
    return m, sc, n


def _stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    m = x.mean(axis=0)
    z = x - m
    return m, z.T @ z, x.shape[0]


def _lda_from_stats(
    xp: np.ndarray, neg: tuple[np.ndarray, np.ndarray, int], shrink: float
) -> tuple[np.ndarray, float, float]:
    """Shrinkage LDA with precomputed background statistics (mean, scatter, n): cheap to refit while
    holding out examples. Scores are scaled so the background mean is 0 and the cue mean is 1."""
    mn, sn, nn = neg
    mp = xp.mean(axis=0)
    zp = xp - mp
    d = xp.shape[1]
    cov = (zp.T @ zp + sn) / max(xp.shape[0] + nn - 2, 1)
    cov = (1.0 - shrink) * cov + shrink * max(float(np.trace(cov)) / d, 1e-6) * np.eye(d)
    w = np.linalg.solve(cov, mp - mn)
    lo, hi = float(w @ mn), float(w @ mp)
    return w, lo, max(hi - lo, 1e-9)


def fit_cue_model(
    spec: CueSpec,
    positives: list[PositiveExample],
    negatives: list[np.ndarray],
    *,
    shrink: float | None = None,
    neg_stride: int = 1,
    loo: bool = True,
) -> tuple[CueModel, FitReport]:
    """Learn one cue model from labelled snippets (positives) and background snippets (negatives).

    Everything that decides how the model behaves is chosen on HELD-OUT data, so it gets better (and
    more honest) as evidence accumulates:
      * the threshold sits between the held-out example scores (leave-one-example-out) and the 99.9th
        percentile of held-out background scores (background in 5 folds, each scored by a model fitted
        on the other 4);
      * the covariance shrinkage (``SHRINK_GRID``) maximises that held-out separation, unless given.
    """
    if not positives:
        raise ValueError("no positive examples")
    p, b = spec.pattern_steps, spec.bg_steps
    ex = []
    for pe in positives:
        lo = int(np.floor(pe.label_step + spec.search[0] / STEP_S))
        hi = int(np.ceil(pe.label_step + spec.search[1] / STEP_S))
        lo, hi = max(lo, b), min(hi, pe.steps.shape[0] - p)
        ex.append((pe.steps, lo, max(hi, lo)))
    onsets = align(ex, p, b)

    pos = [patches(pe.steps, p, b, (o - 1, o, o + 1))[0] for pe, o in zip(positives, onsets, strict=True)]
    # background rows in NEG_FOLDS folds (by snippet), including the far parts of the positive snippets
    folds: list[list[np.ndarray]] = [[] for _ in range(NEG_FOLDS)]
    for k, st in enumerate(negatives):
        x, _ = patches(st, p, b, range(0, st.shape[0], neg_stride))
        if len(x):
            folds[k % NEG_FOLDS].append(x)
    for i, pe in enumerate(positives):
        far = [s for s in range(0, pe.steps.shape[0], neg_stride) if abs(s - onsets[i]) > p + 2]
        x, _ = patches(pe.steps, p, b, far)
        if len(x):
            folds[(len(negatives) + i) % NEG_FOLDS].append(x)
    fold_x = [np.vstack(f) for f in folds if f]
    xn_all = np.vstack(fold_x) if fold_x else np.zeros((0, p * N_BANDS))
    if len(xn_all) < 10:
        raise ValueError("not enough background audio to learn against")
    xp_all = np.vstack([x for x in pos if len(x)])
    fold_st = [_stats(x) for x in fold_x]
    st_all = _combine(fold_st)
    cross = len(fold_x) >= 2 and all(len(x) >= 5 for x in fold_x)
    held_out = loo and len(positives) >= 2

    def evaluate(sh: float) -> tuple[float, list[float]]:
        if cross:  # every background row scored by a model that never saw its fold
            parts = []
            for k, x in enumerate(fold_x):
                wk, lk, ck = _lda_from_stats(xp_all, _combine([st for j, st in enumerate(fold_st) if j != k]), sh)
                parts.append((x @ wk - lk) / ck)
            neg_scores = np.concatenate(parts)
        else:
            w0, l0, c0 = _lda_from_stats(xp_all, st_all, sh)
            neg_scores = (xn_all @ w0 - l0) / c0
        nq = float(np.quantile(neg_scores, NEG_QUANTILE))
        scores = []
        for i, pe in enumerate(positives):
            others = [x for j, x in enumerate(pos) if j != i and len(x)] if held_out else []
            xp = np.vstack(others) if others else xp_all
            wi, li, ci = _lda_from_stats(xp, st_all, sh)
            x, _ = patches(pe.steps, p, b, range(max(onsets[i] - 2, 0), onsets[i] + 3))
            scores.append(float(np.max((x @ wi - li) / ci)) if len(x) else 0.0)
        return nq, scores

    grid = (shrink,) if shrink is not None else SHRINK_GRID
    best: tuple[float, float, float, list[float]] | None = None
    for sh in grid:
        nq, scores = evaluate(sh)
        sep = float(np.median(scores)) - nq
        if best is None or sep > best[0]:
            best = (sep, sh, nq, scores)
    assert best is not None
    _sep, sh, neg_q, pos_scores = best
    w, lo, sc = _lda_from_stats(xp_all, st_all, sh)
    med_pos = float(np.median(pos_scores))
    thr = neg_q + 0.5 * (med_pos - neg_q) if med_pos > neg_q else neg_q + 0.05
    thr = max(thr, 0.3)
    sessions = len({pe.session for pe in positives})
    offsets = [(o - pe.label_step) * STEP_S for o, pe in zip(onsets, positives, strict=True)]
    model = CueModel(
        cue=spec.cue,
        pattern_steps=p,
        bg_steps=b,
        w=w,
        offset=lo,
        scale=sc,
        threshold=float(thr),
        refractory_s=spec.refractory_s,
        examples=len(positives),
        sessions=sessions,
        onset_offset_s=float(np.median(offsets)),
        publish=len(positives) >= spec.min_examples,
        calibrated=len(positives) >= 8 and sessions >= 2 and held_out,
    )
    rep = FitReport(spec.cue, len(positives), offsets, pos_scores, neg_q, float(thr), held_out, sh, cross)
    return model, rep


# --------------------------------------------------------------------------- persistence
def save_models(models: list[CueModel], directory: Path) -> str:
    """Write the weight vectors to ``directory/models.npz`` atomically; returns the content id that the
    section JSON must carry (a detector only loads a matching pair)."""
    arrays = {f"{m.cue.value}": m.w.astype(np.float64) for m in models}
    h = hashlib.sha1()
    for k in sorted(arrays):
        h.update(k.encode())
        h.update(arrays[k].tobytes())
    mid = h.hexdigest()[:16]
    directory.mkdir(parents=True, exist_ok=True)
    tmp = directory / (MODELS_FILE + ".tmp.npz")
    np.savez(tmp, models_id=np.array(mid), **arrays)
    tmp.replace(directory / MODELS_FILE)
    return mid


def model_meta(m: CueModel) -> dict[str, Any]:
    return {
        "pattern_steps": m.pattern_steps,
        "bg_steps": m.bg_steps,
        "offset": m.offset,
        "scale": m.scale,
        "threshold": m.threshold,
        "refractory_s": m.refractory_s,
        "examples": m.examples,
        "sessions": m.sessions,
        "onset_offset_s": round(m.onset_offset_s, 2),
        "publish": m.publish,
        "calibrated": m.calibrated,
    }


def models_from_knowledge(section: dict[str, Any], directory: Path) -> list[CueModel]:
    """Rebuild models from the section JSON + the npz sidecar. Mismatched or missing files -> []."""
    cues = section.get("cues")
    if not isinstance(cues, dict) or not cues:
        return []
    path = directory / str(section.get("models_file", MODELS_FILE))
    if not path.exists():
        return []
    try:
        with np.load(path) as z:
            if str(z["models_id"]) != section.get("models_id"):
                log.warning("audio cue models: %s does not match the knowledge section; ignored", path)
                return []
            arrays = {k: z[k] for k in z.files if k != "models_id"}
    except (OSError, ValueError, KeyError):
        log.exception("audio cue models: cannot read %s", path)
        return []
    out = []
    for name, meta in cues.items():
        try:
            cue = TrialCue(name)
            w = arrays[name]
            m = CueModel(
                cue=cue,
                pattern_steps=int(meta["pattern_steps"]),
                bg_steps=int(meta["bg_steps"]),
                w=np.asarray(w, dtype=np.float64),
                offset=float(meta["offset"]),
                scale=float(meta["scale"]),
                threshold=float(meta["threshold"]),
                refractory_s=float(meta["refractory_s"]),
                examples=int(meta.get("examples", 0)),
                sessions=int(meta.get("sessions", 0)),
                onset_offset_s=float(meta.get("onset_offset_s", 0.0)),
                publish=bool(meta.get("publish", False)),
                calibrated=bool(meta.get("calibrated", False)),
            )
        except (KeyError, ValueError, TypeError):
            continue
        if m.w.size == m.pattern_steps * N_BANDS:
            out.append(m)
    return out


def section_digest(section: dict[str, Any]) -> str:
    return hashlib.sha1(json.dumps(section.get("cues", {}), sort_keys=True).encode()).hexdigest()[:12]


# --------------------------------------------------------------------------- streaming detector
@dataclass
class CueHit:
    cue: TrialCue
    ts_ns: int
    score: float


@dataclass
class CueDetector:
    """Streaming detector. ``feed`` takes 16 kHz blocks (``HeartbeatPipeline.taps`` signature) and
    returns the events it published. Thread: runs on the audio analysis thread; keep it cheap."""

    models: list[CueModel] = field(default_factory=list)
    publish: Callable[[TrialCueObserved], None] | None = None
    active: bool = True  # False: keep features warm but never fire (e.g. outside a trial)

    def __post_init__(self) -> None:
        self._fe = BandFrontEnd()
        self._frames: list[np.ndarray] = []  # pending feature frames of the current step
        self._steps: deque[np.ndarray] = deque(maxlen=self._max_steps())
        self._last_fire: dict[TrialCue, int] = {}
        self.last_scores: dict[TrialCue, float] = {}
        self.peak_scores: dict[TrialCue, float] = {}
        self.steps_seen = 0
        self.hits: list[CueHit] = []  # every threshold crossing (published or not), newest last

    def _max_steps(self) -> int:
        return max([m.pattern_steps + m.bg_steps for m in self.models], default=1) + 1

    def set_models(self, models: list[CueModel]) -> None:
        self.models = list(models)
        old = list(self._steps)
        self._steps = deque(old, maxlen=self._max_steps())
        self.last_scores.clear()

    def reset(self) -> None:
        self._fe.reset()
        self._frames.clear()
        self._steps.clear()
        self._last_fire.clear()

    def feed(self, y: np.ndarray, ts_ns: int) -> list[TrialCueObserved]:
        out: list[TrialCueObserved] = []
        frames = self._fe.push(y)
        for fr in frames:
            self._frames.append(fr)
            if len(self._frames) < STEP_FRAMES:
                continue
            step = pool_db(np.asarray(self._frames), STEP_FRAMES)[0]
            self._frames.clear()
            self._steps.append(step)
            self.steps_seen += 1
            if self.models:
                out.extend(self._evaluate(ts_ns))
        return out

    def _evaluate(self, ts_ns: int) -> list[TrialCueObserved]:
        out = []
        n = len(self._steps)
        arr: np.ndarray | None = None
        for m in self.models:
            need = m.pattern_steps + m.bg_steps
            if n < need:
                continue
            if arr is None:
                arr = np.asarray(self._steps)
            x = patch(arr, n - m.pattern_steps, m.pattern_steps, m.bg_steps)
            if x is None:
                continue
            s = m.score_patch(x)
            self.last_scores[m.cue] = s
            self.peak_scores[m.cue] = max(s, self.peak_scores.get(m.cue, -np.inf))
            if s < m.threshold:
                continue
            last = self._last_fire.get(m.cue)
            if last is not None and ts_ns - last < m.refractory_s * 1e9:
                continue
            self._last_fire[m.cue] = ts_ns
            self.hits.append(CueHit(m.cue, ts_ns, s))
            del self.hits[:-200]
            if not (self.active and m.publish):
                continue
            margin = (s - m.threshold) / max(1.0 - m.threshold, 0.1)
            conf = min(0.95, 0.55 + 0.4 * max(0.0, min(margin, 1.0)))
            if not m.calibrated:
                conf = min(conf, 0.6)
            ev = TrialCueObserved(
                ts_ns=ts_ns,
                cue=m.cue,
                confidence=round(conf, 3),
                source="audio",
                detail=f"score {s:.2f}/{m.threshold:.2f}, onset ~{m.pattern_steps * STEP_S:.1f} s ago",
            )
            out.append(ev)
            if self.publish is not None:
                self.publish(ev)
        return out


def detect_offline(models: list[CueModel], y16k: np.ndarray, t0_s: float = 0.0, block: int = 160) -> list[CueHit]:
    """Run the streaming detector over a recording (used by tools and the learner's evaluation).
    Hit times are seconds (as ns ints of ``t0_s`` + position) at the END of the block that fired."""
    det = CueDetector(models)
    for i in range(0, len(y16k), block):
        blk = y16k[i : i + block]
        det.feed(blk, int((t0_s + (i + len(blk)) / SR) * 1e9))
    return det.hits
