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
from numpy.lib.stride_tricks import sliding_window_view

from ..core.events import TrialCue, TrialCueObserved
from .features import HOP, N_BANDS, SR, BandFrontEnd, log_bands, pool_db

log = logging.getLogger(__name__)

STEP_FRAMES = 10  # feature frames per decision step
STEP_S = STEP_FRAMES * HOP / SR  # 0.1 s
PATCH_CLIP = (-15.0, 45.0)  # dB relative to the background
MODELS_FILE = "models.npz"
SECTION = "audio_cues"
# A cue is sound APPEARING over the ongoing game sound. Sound that resumes after digital silence (the
# loading screen is silent in process loopback: every trial begins with the game's sound switching on)
# or after a dropout (the intro's camera cut fades the sound out for ~2 s) is not a cue - measured on the
# five clean trials of 2026-11-11, where it made generator / gate / sacrifice fire 1-2 s after IN_MATCH.
# A patch whose background window holds such a step is not scored at all (NaN).
SILENCE_DB = -100.0  # mean step level (dB over the bands) at or below which a step counts as silence
DROPOUT_DB = 20.0  # a background step this far below the recent ambient level is a dropout
AMBIENT_STEPS = 150  # "recent ambient" = median step level of the last 15 s that were not silent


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
    # GAME RULE, not a learned number: the cue cannot happen this soon after the trial starts (IN_MATCH,
    # i.e. the intro fly-by begins). No generator is done, no gate powered or opened, nobody hooked or
    # sacrificed while the intro plays and the survivors spread out; the detector never fires before it.
    earliest_s: float = 30.0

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
    TrialCue.GENERATOR_COMPLETED: CueSpec(TrialCue.GENERATOR_COMPLETED, 1.0, 2.0, (-4.0, 3.0), 3.0, earliest_s=30.0),
    TrialCue.EXIT_GATES_POWERED: CueSpec(TrialCue.EXIT_GATES_POWERED, 1.5, 2.0, (-4.0, 3.0), 20.0, earliest_s=120.0),
    TrialCue.EXIT_GATE_OPENED: CueSpec(TrialCue.EXIT_GATE_OPENED, 1.0, 2.0, (-4.0, 3.0), 10.0, earliest_s=120.0),
    # Hook: -1.4 .. +0.8 s (was -0.8 .. +0.2): 23 % of the aligned onsets sat on an edge of the old window (the hook is
    # a hard cut ~1.3 s before the HUD says hooked); on 78 whole held-out trials detection 65 -> 74 %, false alarms
    # 4.1 -> 3.5 per trial-hour, on both machines and across them (docs/research/2026-12-17/audio.md, (e)).
    # Snippets extracted for the old window hold the new one (the fit clamps to the snippet).
    TrialCue.SURVIVOR_HOOKED: CueSpec(
        TrialCue.SURVIVOR_HOOKED, 2.0, 2.0, (-1.4, 0.8), 8.0, measured=True, earliest_s=20.0
    ),
    TrialCue.SURVIVOR_SACRIFICED: CueSpec(
        TrialCue.SURVIVOR_SACRIFICED, 2.0, 3.0, (-14.0, -7.0), 20.0, measured=True, earliest_s=60.0
    ),
}


# --------------------------------------------------------------------------- features -> patches
def steps_of(y16k: np.ndarray) -> np.ndarray:
    """16 kHz mono -> (n_steps, N_BANDS) dB at 100 ms steps (batch; identical to the detector)."""
    return pool_db(log_bands(y16k), STEP_FRAMES)


def step_levels(steps: np.ndarray) -> np.ndarray:
    """Mean level (dB over the bands) of every step."""
    return steps.mean(axis=1) if steps.size else np.zeros(steps.shape[0])


def background_ok(levels: np.ndarray, s: int, b: int) -> bool:
    """May a pattern starting at step ``s`` be judged against the ``b`` steps before it? Not when that
    background holds silence or a dropout (see ``SILENCE_DB``): the sound resuming is not a cue."""
    bg = levels[s - b : s]
    if bg.size < b or bool((bg <= SILENCE_DB).any()):
        return False
    hist = levels[max(0, s - AMBIENT_STEPS) : s]
    lo = float(bg.min())
    if lo >= float(hist.max()) - DROPOUT_DB:  # fast path: the median cannot be higher than the max
        return True
    hist = hist[hist > SILENCE_DB]
    return not lo < float(np.median(hist)) - DROPOUT_DB


def patch(steps: np.ndarray, s: int, p: int, b: int, levels: np.ndarray | None = None) -> np.ndarray | None:
    """Flattened patch whose pattern starts at step ``s`` (None when the window does not fit or its
    background is silence / a dropout)."""
    if s - b < 0 or s + p > steps.shape[0]:
        return None
    if levels is None:
        levels = step_levels(steps)
    if not background_ok(levels, s, b):
        return None
    bg = np.median(steps[s - b : s], axis=0)
    return np.clip(steps[s : s + p] - bg, *PATCH_CLIP).reshape(-1)


def _background_ok_many(levels: np.ndarray, starts: np.ndarray, b: int) -> np.ndarray:
    """``background_ok`` for many starts at once (each start already has ``s - b >= 0``): the same
    comparisons on the same numbers, so the same answers (tested against the scalar version)."""
    n = levels.shape[0]
    if starts.size == 0:
        return np.zeros(0, dtype=bool)
    silent = np.concatenate([[0], np.cumsum(levels <= SILENCE_DB)])
    ok = (silent[starts] - silent[starts - b]) == 0
    lo = sliding_window_view(levels, b)[starts - b].min(axis=1)
    pad = np.concatenate([np.full(AMBIENT_STEPS, -np.inf), levels])  # pad[s : s + A] = levels[s - A : s]
    hmax = sliding_window_view(pad, AMBIENT_STEPS)[np.minimum(starts, n)].max(axis=1)
    fast = lo >= hmax - DROPOUT_DB
    slow = np.flatnonzero(ok & ~fast)  # the background dips well below the loudest recent step
    if slow.size:
        med = _ambient_medians(pad, starts[slow])
        with np.errstate(invalid="ignore"):  # (no sound in the history: NaN, and the check passes as before)
            ok[slow] = ~(lo[slow] < med - DROPOUT_DB)
    return ok


_MEDIAN_ROWS = 20000  # histories sorted at a time (20000 x 150 float64 = 24 MB)


def _ambient_medians(pad: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """``np.median(hist[hist > SILENCE_DB])`` of the history ``levels[max(0, s - AMBIENT_STEPS) : s]`` of every start,
    at once (it was a Python loop: 430 000 medians, a quarter of an aggregate over whole trials). ``pad`` is the levels
    with AMBIENT_STEPS of -inf in front. Silent steps and the padding are made -inf, so they sort first; the median of
    the c steps left is then the mean of the two middle ranks after them - the same two numbers ``np.median`` takes
    and the same arithmetic, so the same result (tested). Rows with the same number of excluded steps share a
    partition."""
    out = np.full(starts.size, np.nan)
    for a in range(0, starts.size, _MEDIAN_ROWS):
        sel = starts[a : a + _MEDIAN_ROWS]
        rows = sliding_window_view(pad, AMBIENT_STEPS)[sel].copy()
        rows[~(rows > SILENCE_DB)] = -np.inf
        gone = (rows == -np.inf).sum(axis=1)
        for g in np.unique(gone):
            c = AMBIENT_STEPS - int(g)
            if c <= 0:
                continue
            k0, k1 = int(g) + (c - 1) // 2, int(g) + c // 2
            idx = np.flatnonzero(gone == g)
            part = np.partition(rows[idx], (k0, k1), axis=1)
            out[a + idx] = (part[:, k0] + part[:, k1]) / 2.0
    return out


def patches(steps: np.ndarray, p: int, b: int, starts: Iterable[int]) -> tuple[np.ndarray, np.ndarray]:
    """Patches for many starts at once - bit-identical to calling ``patch`` per start (tested), without a
    Python loop per step (the per-step medians were a quarter of the aggregate)."""
    n = steps.shape[0]
    s_arr = np.fromiter((int(s) for s in starts), dtype=np.int64)
    s_arr = s_arr[(s_arr - b >= 0) & (s_arr + p <= n)]
    if s_arr.size:
        s_arr = s_arr[_background_ok_many(step_levels(steps), s_arr, b)]
    if s_arr.size == 0:
        return np.zeros((0, p * N_BANDS)), np.zeros(0, dtype=int)
    # median over the window axis: np.median of (b, bands) along axis 0 == of the (bands, b) view along -1
    bg = np.median(sliding_window_view(steps, b, axis=0)[s_arr - b], axis=-1)
    body = sliding_window_view(steps, p, axis=0)[s_arr].transpose(0, 2, 1)  # (m, p, bands)
    out = np.clip(body - bg[:, None, :], *PATCH_CLIP).reshape(s_arr.size, -1)
    return out, s_arr.astype(int)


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
    withheld: str = ""  # why a model with enough examples does not publish (held-out quality below the bar)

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
    rejected: dict[int, str] = field(default_factory=dict)  # example index -> why the sound did not confirm it
    accepted: list[int] = field(default_factory=list)


RISE_STEPS = 3


def _rise_bands(steps: np.ndarray, s: int, b: int, levels: np.ndarray | None = None) -> np.ndarray | None:
    """Per band: the positive jump of the next steps over BOTH the background median and the step just
    before (None where no rise can be measured)."""
    x = patch(steps, s, RISE_STEPS, b, levels)
    if x is None or s < 1:
        return None
    body = steps[s : s + RISE_STEPS].mean(axis=0)
    jump = np.clip(body - steps[s - 1], 0, None)
    over_bg = np.clip(x.reshape(RISE_STEPS, -1), 0, None).mean(axis=0)
    return np.minimum(jump, over_bg)


def _weigh(r: np.ndarray | None, band_w: np.ndarray | None) -> float:
    if r is None:
        return -np.inf
    return float((r * band_w).sum() if band_w is not None else r.sum())


def _rise(steps: np.ndarray, s: int, b: int, band_w: np.ndarray | None = None) -> float:
    """How strongly sound appears AT step ``s``: the band-weighted positive jump of the next steps over
    BOTH the background median and the step just before (so a sustained sound peaks at its start, not
    anywhere along its body)."""
    return _weigh(_rise_bands(steps, s, b), band_w)


_RISES: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _rise_table(steps: np.ndarray, b: int) -> tuple[np.ndarray, np.ndarray]:
    """(rise per band at every step, may a rise be measured there) of one snippet - ``_rise_bands`` for all
    steps at once, with the same arithmetic in the same order (tested equal), memoised: the rise at a step
    depends only on the snippet, and ``align`` asks for the same steps in every iteration and in every
    refit of a held-out evaluation (it was a third of the aggregate)."""
    key = (id(steps), b)
    hit = _RISES.get(key)
    if hit is not None and hit[0] is steps:
        return hit[1], hit[2]
    if len(_RISES) >= _ROWS_MAX:
        _RISES.clear()
    n = steps.shape[0]
    table = np.zeros((n, steps.shape[1]))
    valid = np.zeros(n, dtype=bool)
    x, idx = patches(steps, RISE_STEPS, b, range(1, n))
    if len(idx):
        r0, r1, r2 = (steps[idx + k] for k in range(RISE_STEPS))
        body = (r0 + r1 + r2) / RISE_STEPS  # == steps[s : s + 3].mean(axis=0): rows added in order
        jump = np.clip(body - steps[idx - 1], 0, None)
        c = np.clip(x.reshape(len(idx), RISE_STEPS, -1), 0, None)
        over_bg = (c[:, 0] + c[:, 1] + c[:, 2]) / RISE_STEPS
        table[idx] = np.minimum(jump, over_bg)
        valid[idx] = True
    _RISES[key] = (steps, table, valid)  # keeps ``steps`` alive, so its id cannot be reused while cached
    return table, valid


def _rises_weighed(steps: np.ndarray, lo: int, hi: int, b: int, band_w: np.ndarray | None) -> np.ndarray:
    """``_rise`` of the steps lo..hi (-inf where none can be measured)."""
    table, valid = _rise_table(steps, b)
    out = np.full(hi - lo + 1, -np.inf)
    s = np.arange(lo, hi + 1)
    ok = (s >= 0) & (s < steps.shape[0])
    ok[ok] = valid[s[ok]]
    if ok.any():
        r = table[s[ok]]
        out[ok] = (r * band_w).sum(axis=1) if band_w is not None else r.sum(axis=1)
    return out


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
            # the first of the strongest (as ``max`` over the candidates picked it)
            onsets.append(lo + int(np.argmax(_rises_weighed(steps, lo, hi, b, band_w))) if hi >= lo else lo)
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
    # A label from a reliable reader (the HUD generator counter, a manual mark) is never rejected by the
    # sound check: on the real data the check rejected 13 of 34 generator-counter labels (the cue's
    # sound varies more than the 0.3 bar allows), while the counter itself is right.
    trusted: bool = False


CONFIRM_CORR = 0.3  # an example must look like the robust centre of the others (correlation of patches)
CONFIRM_MIN = 4  # below this many examples there is no centre to confirm against: all are kept


def confirm_examples(
    positives: list[PositiveExample], onsets: list[int], p: int, b: int, passes: int = 2
) -> tuple[list[int], dict[int, str]]:
    """Which examples does the SOUND confirm? A label (a HUD change, a manual mark) only says when to
    look; an example trains a pattern only if the patch at its aligned onset correlates with the
    element-wise MEDIAN of the other confirmed examples' patches (a robust centre: a run of false labels
    cannot drag it the way it drags a mean). Returns (accepted indices, {rejected index: reason})."""
    pats = [patch(pe.steps, o, p, b) for pe, o in zip(positives, onsets, strict=True)]
    rejected: dict[int, str] = {
        i: "no sound to align (snippet too short or silent)" for i, x in enumerate(pats) if x is None
    }
    ok = [i for i in range(len(pats)) if i not in rejected]
    if len(ok) < CONFIRM_MIN:
        return ok, rejected
    accepted = list(ok)
    for _ in range(passes):
        nxt = []
        for i in ok:
            others = [pats[j] for j in accepted if j != i]
            if len(others) < CONFIRM_MIN - 1:
                nxt.append(i)
                continue
            centre = np.median(np.asarray(others), axis=0)
            x = pats[i] - pats[i].mean()
            c = centre - centre.mean()
            corr = float(x @ c) / (float(np.linalg.norm(x) * np.linalg.norm(c)) + 1e-9)
            if corr >= CONFIRM_CORR or positives[i].trusted:
                nxt.append(i)
            else:
                rejected[i] = f"does not sound like the others (correlation {corr:.2f} < {CONFIRM_CORR})"
        for i in nxt:
            rejected.pop(i, None)
        if len(nxt) < CONFIRM_MIN - 1 or nxt == accepted:
            accepted = nxt if len(nxt) >= CONFIRM_MIN - 1 else accepted
            break
        accepted = nxt
    return accepted, {i: r for i, r in rejected.items() if i not in accepted}


_ROWS: dict[tuple[int, int, int, int], tuple[np.ndarray, np.ndarray]] = {}
_ROWS_MAX = 20000


def _background_rows(st: np.ndarray, p: int, b: int, stride: int) -> np.ndarray:
    """Patches of one background snippet, memoised: held-out evaluation refits a model per example and
    per session on the SAME background snippets, and building their patches dominated the cost."""
    key = (id(st), p, b, stride)
    hit = _ROWS.get(key)
    if hit is not None and hit[0] is st:
        return hit[1]
    x, _ = patches(st, p, b, range(0, st.shape[0], stride))
    if len(_ROWS) >= _ROWS_MAX:
        _ROWS.clear()
    _ROWS[key] = (st, x)  # keeps ``st`` alive, so its id cannot be reused while cached
    return x


_TABLES: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _example_patches(steps: np.ndarray, p: int, b: int, starts: Iterable[int]) -> np.ndarray:
    """``patches(steps, p, b, starts)[0]`` of an example snippet, from a memoised table of all its patches: every
    held-out refit asks for the same example's patches at the same few onsets (a third of the aggregate's calls)."""
    key = (id(steps), p, b)
    hit = _TABLES.get(key)
    if hit is None or hit[0] is not steps:
        if len(_TABLES) >= _ROWS_MAX:
            _TABLES.clear()
        table, idx = patches(steps, p, b, range(steps.shape[0]))
        valid = np.full(steps.shape[0], -1, dtype=np.int64)
        valid[idx] = np.arange(len(idx))
        hit = _TABLES[key] = (steps, table, valid)  # keeps ``steps`` alive, so its id cannot be reused while cached
    _st, table, valid = hit
    s = np.fromiter((int(x) for x in starts), dtype=np.int64)
    s = s[(s >= 0) & (s < steps.shape[0])]
    rows = valid[s]
    rows = rows[rows >= 0]
    return table[rows] if rows.size else np.zeros((0, p * N_BANDS))


def clear_row_cache() -> None:
    _ROWS.clear()
    _RISES.clear()
    _TABLES.clear()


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
    return _lda_finish(_lda_base(xp, neg), neg, shrink)


def _lda_base(xp: np.ndarray, neg: tuple[np.ndarray, np.ndarray, int]) -> tuple[np.ndarray, np.ndarray]:
    """The part of ``_lda_from_stats`` that does not depend on the shrinkage: (cue mean, pooled covariance)."""
    _mn, sn, nn = neg
    mp = xp.mean(axis=0)
    zp = xp - mp
    return mp, (zp.T @ zp + sn) / max(xp.shape[0] + nn - 2, 1)


_EYE: dict[int, np.ndarray] = {}


def _lda_finish(
    base: tuple[np.ndarray, np.ndarray], neg: tuple[np.ndarray, np.ndarray, int], shrink: float
) -> tuple[np.ndarray, float, float]:
    mp, cov = base
    mn = neg[0]
    d = cov.shape[0]
    eye = _EYE.get(d)
    if eye is None:
        eye = _EYE[d] = np.eye(d)
        eye.setflags(write=False)
    cov = (1.0 - shrink) * cov + shrink * max(float(np.trace(cov)) / d, 1e-6) * eye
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
    confirm: bool = True,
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
    accepted, rejected = confirm_examples(positives, onsets, p, b) if confirm else (list(range(len(positives))), {})
    if not accepted:
        raise ValueError("no example is confirmed by its sound")

    positives = [positives[i] for i in accepted]
    onsets = [onsets[i] for i in accepted]

    pos = [_example_patches(pe.steps, p, b, (o - 1, o, o + 1)) for pe, o in zip(positives, onsets, strict=True)]
    # background rows in NEG_FOLDS folds (by snippet), including the far parts of the positive snippets
    folds: list[list[np.ndarray]] = [[] for _ in range(NEG_FOLDS)]
    for k, st in enumerate(negatives):
        x = _background_rows(st, p, b, neg_stride)
        if len(x):
            folds[k % NEG_FOLDS].append(x)
    for i, pe in enumerate(positives):
        far = [s for s in range(0, pe.steps.shape[0], neg_stride) if abs(s - onsets[i]) > p + 2]
        x = _example_patches(pe.steps, p, b, far)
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

    # Inputs that do not depend on the shrinkage are built once, and a model fitted on the same rows is
    # fitted once: without held-out examples every example is scored by the all-rows model, which was
    # refitted per example and per shrinkage (most of the held-out evaluation's time; same numbers).
    fold_rest = [_combine([st for j, st in enumerate(fold_st) if j != k]) for k in range(len(fold_x))] if cross else []
    near = [
        _example_patches(pe.steps, p, b, range(max(onsets[i] - 2, 0), onsets[i] + 3)) for i, pe in enumerate(positives)
    ]

    grid = (shrink,) if shrink is not None else SHRINK_GRID

    def evaluate() -> dict[float, tuple[float, list[float]]]:
        """(background quantile, held-out example scores) per shrinkage. The covariance that does not depend
        on the shrinkage is built once per model and finished per shrinkage (the same numbers as fitting
        each shrinkage from scratch: 3x fewer scatter products)."""
        parts: dict[float, list[np.ndarray]] = {sh: [] for sh in grid}
        if cross:  # every background row scored by a model that never saw its fold
            for k, x in enumerate(fold_x):
                base = _lda_base(xp_all, fold_rest[k])
                for sh in grid:
                    wk, lk, ck = _lda_finish(base, fold_rest[k], sh)
                    parts[sh].append((x @ wk - lk) / ck)
        else:
            base = _lda_base(xp_all, st_all)
            for sh in grid:
                w0, l0, c0 = _lda_finish(base, st_all, sh)
                parts[sh].append((xn_all @ w0 - l0) / c0)
        scores: dict[float, list[float]] = {sh: [] for sh in grid}
        shared: dict[float, tuple[np.ndarray, float, float]] = {}
        for i in range(len(positives)):
            others = [x for j, x in enumerate(pos) if j != i and len(x)] if held_out else []
            if others:
                base = _lda_base(np.vstack(others), st_all)
                models = [_lda_finish(base, st_all, sh) for sh in grid]
            else:
                if not shared:
                    base = _lda_base(xp_all, st_all)
                    shared.update({sh: _lda_finish(base, st_all, sh) for sh in grid})
                models = [shared[sh] for sh in grid]
            x = near[i]
            for sh, (wi, li, ci) in zip(grid, models, strict=True):
                scores[sh].append(float(np.max((x @ wi - li) / ci)) if len(x) else 0.0)
        out = {}
        for sh in grid:
            neg_scores = np.concatenate(parts[sh]) if cross else parts[sh][0]
            out[sh] = (float(np.quantile(neg_scores, NEG_QUANTILE)), scores[sh])
        return out

    best: tuple[float, float, float, list[float]] | None = None
    per_shrink = evaluate()
    for sh in grid:
        nq, scores = per_shrink[sh]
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
    rep = FitReport(
        spec.cue, len(positives), offsets, pos_scores, neg_q, float(thr), held_out, sh, cross, rejected, accepted
    )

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
        "withheld": m.withheld,
    }


# --------------------------------------------------------------------------- setups
# What a session's meta really records about how its sound was made: the game's own volume and headphone mix, and the
# game's resolution (the only trace of WHICH machine played: the desktop 1920x1080, the laptop 2560x1600). No audio
# device is recorded (process loopback is opened at a fixed 48 kHz by us), so none is invented. A cue is judged and
# published PER SETUP (lead's decision, 2026-12-17): the same detector measured on another machine is another claim.
SETUP_FIELDS = ("MainVolume", "UseHeadphones", "ResolutionSizeX", "ResolutionSizeY")
WAITING_FOR_SETUP = "this PC's game settings are not known yet"
NOT_MEASURED_HERE = "not measured on this setup"


def setup_of(game_settings: dict[str, Any] | None) -> dict[str, str]:
    """The setup fields a recording (or the live game's config) states; a field it does not state is left out."""
    gs = game_settings or {}
    return {k: str(gs[k]) for k in SETUP_FIELDS if gs.get(k) not in (None, "")}


def setup_key(fields: dict[str, str]) -> str:
    """A stable name for a setup ("" = nothing recorded: no setup)."""
    return ";".join(f"{k}={fields[k]}" for k in sorted(fields))


def setup_fields(key: str) -> dict[str, str]:
    return dict(part.split("=", 1) for part in key.split(";") if "=" in part)


def pools_into(poor: dict[str, str], full: dict[str, str]) -> bool:
    """May what was recorded under ``poor`` count for ``full``? Only ONE way (CLAUDE.md, ``mouse_yaw._pools_into``): a
    key that records less feeds a fuller key that agrees on everything it does record, never the reverse - a fuller
    key's sessions are a regime the poorer key cannot tell apart from others. Nothing recorded feeds nothing."""
    return bool(poor) and all(full.get(k) == v for k, v in poor.items())


def setup_label(fields: dict[str, str]) -> str:
    """For people: "2560x1600, volume 60, headphones"."""
    parts = []
    if "ResolutionSizeX" in fields and "ResolutionSizeY" in fields:
        parts.append(f"{fields['ResolutionSizeX']}x{fields['ResolutionSizeY']}")
    if "MainVolume" in fields:
        parts.append(f"volume {fields['MainVolume']}")
    if "UseHeadphones" in fields:
        parts.append("headphones" if fields["UseHeadphones"].lower() == "true" else "speakers")
    return ", ".join(parts) or "unknown setup"


# A judged key applies to a machine only if it recorded WHICH machine (review of m20, N4): a key with the volume alone
# agrees with every machine at that volume, and a cue is published per setup it was measured on.
MACHINE_FIELDS = ("ResolutionSizeX", "ResolutionSizeY")


def setup_entry(cue_meta: dict[str, Any], live: dict[str, str]) -> tuple[str, dict[str, Any]] | None:
    """The judgement of one cue that holds for the live setup: its own key, else the fullest judged key that pools
    INTO it (recorded less, agrees on all it recorded) - only keys that recorded the machine (``MACHINE_FIELDS``).
    None: this setup was never judged - nothing is published."""
    setups = cue_meta.get("setups")
    if not isinstance(setups, dict) or not live:
        return None
    usable = {
        k: v for k, v in setups.items() if isinstance(v, dict) and all(f in setup_fields(k) for f in MACHINE_FIELDS)
    }
    key = setup_key(live)
    if key in usable:
        return key, usable[key]
    poorer = [k for k in usable if pools_into(setup_fields(k), live)]
    if not poorer:
        return None
    best = max(poorer, key=lambda k: (len(setup_fields(k)), k))
    return best, setups[best]


def models_from_knowledge(
    section: dict[str, Any], directory: Path, setup: dict[str, str] | None = None
) -> list[CueModel]:
    """Rebuild models from the section JSON + the npz sidecar. Mismatched or missing files -> [].

    ``setup``: the setup the models will listen in (``setup_of`` the game's settings). A section that judges per setup
    (v4) publishes a cue only for a setup whose OWN held-out whole-trial score passed, with that setup's threshold;
    without a setup, for an unknown one, or when the section does not trust itself, nothing is published."""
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
                withheld=str(meta.get("withheld", "")),
            )
        except (KeyError, ValueError, TypeError):
            continue
        if isinstance(meta.get("setups"), dict):  # judged per setup (v4): the flat ``publish`` is never used
            m.publish = False
            got = setup_entry(meta, setup or {})
            if got is None:
                m.withheld = NOT_MEASURED_HERE if setup else WAITING_FOR_SETUP
            elif section.get("trusted") is False:
                m.withheld = str(section.get("trust_note") or "the learner does not trust its own test")
            else:
                _key, entry = got
                thr = entry.get("threshold")
                if entry.get("published") and isinstance(thr, (int, float)):
                    m.publish = True
                    m.threshold = float(thr)
                    m.withheld = ""
                else:
                    m.withheld = str(entry.get("withheld") or "not good enough on held-out trials")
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
        self._last_guarded: dict[TrialCue, int] = {}
        self.last_scores: dict[TrialCue, float] = {}
        self.peak_scores: dict[TrialCue, float] = {}
        self.steps_seen = 0
        self.hits: list[CueHit] = []  # every threshold crossing (published or not), newest last
        self._trial_start_ns: int | None = None

    def _max_steps(self, also: Iterable[CueModel] = ()) -> int:
        # the background check looks back AMBIENT_STEPS steps for the ambient level
        return max([m.pattern_steps + AMBIENT_STEPS for m in (*self.models, *also)], default=1) + 1

    def trial_started(self, ts_ns: int | None) -> None:
        """The trial's OPENING began at ``ts_ns`` (IN_MATCH right after a loading screen): no cue fires
        before its ``earliest_s`` game rule. None: a trial joined late / re-entered - no guard."""
        self._trial_start_ns = ts_ns

    def set_models(self, models: list[CueModel], *, history_for: Iterable[CueModel] = ()) -> None:
        """Score ``models``. ``history_for``: models loaded but not scored (withheld) whose history is kept as
        well, so one that starts publishing after a reload is scored from its first step (review 18)."""
        self.models = list(models)
        old = list(self._steps)
        self._steps = deque(old, maxlen=self._max_steps(history_for))
        self.last_scores.clear()

    def drop_history(self) -> None:
        """Forget the sound heard so far (the background), keep the refractory clocks and the trial's opening: the
        sound stopped being the game's own, and a background must hold nothing else (review of m20, S1)."""
        self._fe.reset()
        self._frames.clear()
        self._steps.clear()
        self.last_scores.clear()

    def reset(self) -> None:
        self._fe.reset()
        self._frames.clear()
        self._steps.clear()
        self._last_fire.clear()
        self._last_guarded.clear()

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
            spec = CUE_SPECS.get(m.cue)
            too_soon = (  # too soon after the trial began for this cue to be real (game rule)
                spec is not None
                and self._trial_start_ns is not None
                and ts_ns - self._trial_start_ns < spec.earliest_s * 1e9
            )
            # A crossing silenced by the game rule is kept for diagnostics under its OWN refractory clock:
            # it must not hold back a real cue just after the guard ends (review 7).
            clock = self._last_guarded if too_soon else self._last_fire
            last = clock.get(m.cue)
            if last is not None and ts_ns - last < m.refractory_s * 1e9:
                continue
            clock[m.cue] = ts_ns
            self.hits.append(CueHit(m.cue, ts_ns, s))
            del self.hits[:-200]
            if too_soon or not (self.active and m.publish):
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
