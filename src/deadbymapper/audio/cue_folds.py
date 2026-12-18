"""Whole-trial held-out judgement of the learned trial-sound cues, per setup (``audio_cues`` v4).

The snippet test of v3 (6 s background snippets, leave one session out) had 0.6-1.8 h of background per cue: the
rule-of-three bound, not the detector, withheld every cue. Measured on whole trials the same detector passes on the
laptop (docs/research/2026-12-17/audio.md). So the learner now judges a cue the way the app would use it:

  * folds by SESSION (``OUTER_FOLDS``); every model of a fold is fitted without anything from its held-out sessions;
  * the threshold - and the covariance shrinkage - of a fold are chosen by an inner whole-trial cross-validation on
    that fold's TRAINING sessions only (``INNER_FOLDS``, ``choose``: the lowest threshold whose inner precision
    estimate reaches ``TARGET`` with at least half the moments found - (d) of the research note);
  * the held-out score is counted on WHOLE held-out trials with the live detector's firing rules (``published``:
    refractory per cue, the game-rule earliest time after a trial's opening, nothing while the detector is muted
    before IN_MATCH) and matched to the HUD-derived moments as ``tools/audio_cue_bench.py`` does;
  * per SETUP (``cues.setup_of``): a setup is judged on its own trials (and those whose poorer key pools into it);
    it passes when detection >= 50 %, the bar's precision ``H / (H + F + 3)`` >= 80 % (the upper false-alarm bound
    of the rule of three), with at least ``MIN_TRIAL_H`` trial-hours and ``MIN_LABELS`` moments;
  * a control: the same held-out detections against labels moved by 20-60 s must fall to chance
    (``control_ok``) - otherwise the whole section says it does not trust itself and publishes nothing.

Everything a fit needs that does not depend on which sessions are held out is computed once per aggregate: the patch
table of every labelled snippet, the background statistics per CELL of sessions (``_Cells``), the onset search tables
(``_AlignTables``). A fit is then an alignment (vectorised), a sound check (exact leave-one-out medians), one scatter
of the positive rows and a solve per shrinkage. Pure numpy; no game data in here.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..core.events import TrialCue
from . import cues as cuelib
from .features import N_BANDS

GRID = tuple(
    round(0.5 + 0.1 * k, 1) for k in range(26)
)  # candidate thresholds 0.5 .. 3.0 (scores: background 0, cue 1)
TARGET = 0.85  # inner precision estimate a threshold must reach ((d): chosen before it was run, not tuned since)
MIN_FOUND = math.ceil(3.0 * TARGET / (1.0 - TARGET) - 1e-9)  # H / (H + 3) >= TARGET with no false alarm: 17
OUTER_FOLDS = 10
INNER_FOLDS = 5
# Chosen before this procedure's first run on real evidence (2026-12-17) - but with round 1's whole-trial bench numbers
# known, so not blind; they can only WITHHOLD: the rule of three's bound with no false alarm in 3 h is 1 per hour - the
# order of the false-alarm rates measured (0-4 per trial-hour) - so below 3 h the bound and not the detector decides;
# and 12 moments measure a detection rate to about +-14 % (one standard error at 50 %).
MIN_TRIAL_H = 3.0
MIN_LABELS = 12
# The judgement is BOUNDED (review of m20, S2): per setup only the newest ``MAX_TRIAL_H_PER_SETUP`` trial-hours of whole
# trials are judged, and only their sessions' snippets train (``newest_window``). Fixed 2026-12-18 before measuring it:
# 5 x MIN_TRIAL_H, so a rare cue (gates: ~3 per trial-hour) still has ~45 moments and the rule-of-three bound is 0.2
# false alarms per trial-hour; at the owner's pace (~11 trial-hours in four days) it holds about the last week. The
# trials are also streamed (one trial's steps in memory at a time), so memory does not grow with their number.
MAX_TRIAL_H_PER_SETUP = 15.0
PUBLISH_MIN_DETECTION = 0.5
PUBLISH_MIN_PRECISION = 0.8
CONTROL_SHIFT_S = (20.0, 60.0)
CONTROL_MARGIN = 0.10  # shifted labels may be "found" at most this much above the chance of a random window
MAX_NEG_ROWS = 20000  # background patches per cue (subsampled evenly), as v3
NO_TRIALS = -1  # the cell of sessions that have no whole trial (v3 evidence, or sound too broken): training only


# --------------------------------------------------------------------------- inputs
Example = cuelib.PositiveExample  # a labelled snippet: band steps, label step, session, trusted


@dataclass
class WholeTrial:
    session: str
    trial: int
    steps: np.ndarray | None  # (n, N_BANDS) band steps from ``first_ns`` (20 s before IN_MATCH); None: read ``path``
    first_ns: int
    s0_ns: int  # IN_MATCH: the detector listens from here
    end_ns: int
    opening: bool  # IN_MATCH right after a loading screen: the earliest-time game rule applies
    moments: list[tuple[TrialCue, int]]  # HUD-derived (and manual) cue moments inside the trial
    setup: dict[str, str]
    path: str = ""  # the evidence sidecar the steps are read from when needed (the aggregate streams them)

    @property
    def hours(self) -> float:
        return max(self.end_ns - self.s0_ns, 0) / 3.6e12

    def load_steps(self) -> np.ndarray:
        """The steps (float32), read from ``path`` when not held - the caller drops them after use."""
        if self.steps is not None:
            return self.steps
        return np.asarray(np.load(self.path), dtype=np.float32)


def newest_window(
    trials: list[WholeTrial], max_h: float | None = None
) -> tuple[list[WholeTrial], dict[str, dict[str, Any]]]:
    """The newest trials of each setup up to ``max_h`` trial-hours (never more: a trial that does not fit ends the
    window), in their original order, and per setup key what was left out: {"trials", "trial_h", "cutoff"} with
    ``cutoff`` the oldest session kept (sessions older than it are out of the window for snippets too)."""
    max_h = MAX_TRIAL_H_PER_SETUP if max_h is None else max_h
    by_key: dict[str, list[int]] = {}
    for i, t in enumerate(trials):
        by_key.setdefault(cuelib.setup_key(t.setup), []).append(i)
    keep: set[int] = set()
    out: dict[str, dict[str, Any]] = {}
    for key, members in by_key.items():
        idx = sorted(members, key=lambda i: (trials[i].session, trials[i].trial, trials[i].s0_ns), reverse=True)
        total = 0.0
        kept: list[int] = []
        for i in idx:
            if total + trials[i].hours > max_h:
                break
            total += trials[i].hours
            kept.append(i)
        keep.update(kept)
        left = [i for i in idx if i not in set(kept)]
        if left:
            out[key] = {
                "trials": len(left),
                "trial_h": round(sum(trials[i].hours for i in left), 3),
                "cutoff": min((trials[i].session for i in kept), default="~"),  # "~" sorts after every session id
            }
    return [t for i, t in enumerate(trials) if i in keep], out


def step_ts(first_ns: int, d: int) -> int:
    """When the live detector decides at step ``d`` (fed 10 ms blocks): step d is complete with frame 10 d + 9, whose
    last sample arrives in the block that ends at sample 160 (10 d + 16) (checked against the streaming detector)."""
    return first_ns + (10 * d + 16) * 10_000_000


def first_step_at(first_ns: int, t_ns: int) -> int:
    """The first decision step whose time is >= ``t_ns``."""
    return max(0, math.ceil((t_ns - first_ns - 160_000_000) / 100_000_000))


# --------------------------------------------------------------------------- firing and matching (the detector's rules)
def published(decisions: np.ndarray, refr_steps: int, active_from: int, guard_until: int) -> list[int]:
    """Decision steps at which ``CueDetector`` publishes, given every step whose score crosses the threshold (sorted).

    Before ``active_from`` the detector is muted (before IN_MATCH): a crossing runs its refractory clock but is not
    published. From ``active_from`` to ``guard_until`` (the game-rule earliest time; empty if not an opening) a
    crossing runs a clock of its own and is not published. Then crossings publish, one per refractory period."""
    out: list[int] = []
    if decisions.size == 0:
        return out
    brk = np.flatnonzero(np.diff(decisions) != 1) + 1
    lo_i = np.concatenate(([0], brk))
    hi_i = np.concatenate((brk, [decisions.size]))
    last: list[int | None] = [None, None]  # main clock, guard clock
    for i0, i1 in zip(lo_i.tolist(), hi_i.tolist(), strict=True):
        r, e = int(decisions[i0]), int(decisions[i1 - 1]) + 1  # a run of consecutive crossings [r, e)
        for lo, hi, clock, pub in (
            (r, min(e, active_from), 0, False),
            (max(r, active_from), min(e, guard_until), 1, False),
            (max(r, guard_until, active_from), e, 0, True),
        ):
            if lo >= hi:
                continue
            prev = last[clock]
            k = lo if prev is None or lo - prev >= refr_steps else prev + refr_steps
            while k < hi:
                last[clock] = k
                if pub:
                    out.append(k)
                k += refr_steps
    return out


def match(fire_ts: list[int], moment_ts: list[int], spec: cuelib.CueSpec) -> tuple[int, list[float], set[int]]:
    """Greedy, as the bench: each moment (time order) takes the first unused published cue inside its window."""
    used: set[int] = set()
    lags: list[float] = []
    for t in sorted(moment_ts):
        lo = t + int((spec.search[0] - 0.5) * 1e9)
        hi = t + int((spec.search[1] + spec.pattern_s + 1.5) * 1e9)
        for i, f in enumerate(fire_ts):
            if f > hi:
                break
            if f >= lo and i not in used:
                used.add(i)
                lags.append((f - t) / 1e9)
                break
    return len(lags), lags, used


def match_window_s(spec: cuelib.CueSpec) -> float:
    return (spec.search[1] + spec.pattern_s + 1.5) - (spec.search[0] - 0.5)


def shifted(session: str, t_ns: int) -> int:
    """The control's label: moved by U(20, 60) s with a random sign, the same on every run (hash of the moment)."""
    h = zlib.crc32(f"{session}:{t_ns}".encode())
    lo, hi = CONTROL_SHIFT_S
    s = lo + (hi - lo) * ((h >> 1) % 10007) / 10006.0
    return t_ns + int((1 if h & 1 else -1) * s * 1e9)


def choose(hits: np.ndarray, false: np.ndarray, labels: int) -> int | None:
    """Index into ``GRID`` of the lowest threshold that finds at least half the moments with a precision estimate
    ``H / (H + F + 3)`` >= ``TARGET`` (None: no threshold does)."""
    if labels <= 0:
        return None
    for k in range(len(GRID)):
        h, f = float(hits[k]), float(false[k])
        if h / labels >= PUBLISH_MIN_DETECTION and h / (h + f + 3.0) >= TARGET:
            return k
    return None


def verdict(labels: int, hits: int, false: int, hours: float) -> tuple[bool, str, float, float]:
    """(passes, why not / what is missing, detection, precision estimate) of a held-out whole-trial score."""
    det = hits / labels if labels else 0.0
    prec = hits / (hits + false + 3.0)
    if labels == 0:
        return False, "no labelled moment in its held-out trials", det, prec
    rate, fa = (hits / hours, false / hours) if hours > 0 else (0.0, 0.0)
    if det < PUBLISH_MIN_DETECTION:
        return (
            False,
            f"held-out detection {det:.0%} < {PUBLISH_MIN_DETECTION:.0%} (more trials alone will not fix it)",
            det,
            prec,
        )
    ok = prec >= PUBLISH_MIN_PRECISION and hours >= MIN_TRIAL_H and labels >= MIN_LABELS
    if ok:
        return True, "", det, prec
    # hours at which the bar would hold at today's rates: rate h >= 4 (fa h + 3)  ->  h >= 12 / (rate - 4 fa)
    if rate <= 4.0 * fa:
        return (
            False,
            f"precision {prec:.0%} < {PUBLISH_MIN_PRECISION:.0%}: {fa:.1f} false alarms per trial-hour are too many",
            det,
            prec,
        )
    need_h = max(12.0 / (rate - 4.0 * fa), MIN_TRIAL_H, MIN_LABELS / (labels / hours))
    return False, f"needs about {max(need_h - hours, 0.0):.1f} more trial-hours", det, prec


# --------------------------------------------------------------------------- folds
def _assign(names: list[str], k: int, salt: str) -> dict[str, int]:
    """Fold per session: by a hash (a session keeps its fold as others arrive) once there are enough sessions for
    every fold, else round-robin in hash order (no empty folds with a handful of sessions)."""
    if not names:
        return {}
    order = sorted(names, key=lambda s: (zlib.crc32(f"{salt}:{s}".encode()), s))
    if len(names) >= 2 * k:
        return {s: zlib.crc32(f"{salt}:{s}".encode()) % k for s in order}
    return {s: i % k for i, s in enumerate(order)}


@dataclass
class Plan:
    """Which sessions each model leaves out. Outer fold f leaves out the sessions of F == f; inner model (f, g) also
    leaves out those of G == g (g taken among f's training sessions); the final model leaves out nothing."""

    outer: dict[str, int]  # session (with whole trials) -> outer fold
    inner: dict[str, int]  # session (with whole trials) -> inner fold
    k: int
    k_in: int

    @classmethod
    def of(cls, trial_sessions: list[str]) -> Plan:
        k = min(OUTER_FOLDS, len(trial_sessions))
        k_in = min(INNER_FOLDS, max(len(trial_sessions) - 1, 1))
        return cls(_assign(trial_sessions, k, "outer"), _assign(trial_sessions, k_in, "inner"), k, k_in)

    def cell(self, session: str) -> tuple[int, int]:
        f = self.outer.get(session)
        return (NO_TRIALS, NO_TRIALS) if f is None else (f, self.inner[session])

    def models(self) -> list[tuple[int, int]]:
        """(f, g): g == NO_TRIALS is outer model f; f == NO_TRIALS is the final model."""
        out = [(NO_TRIALS, NO_TRIALS)]
        for f in range(self.k):
            out.append((f, NO_TRIALS))
            out += [(f, g) for g in range(self.k_in)]
        return out

    @staticmethod
    def leaves_out(model: tuple[int, int], cell: tuple[int, int]) -> bool:
        f, g = model
        return cell[0] != NO_TRIALS and (cell[0] == f or (g != NO_TRIALS and cell[1] == g))


# --------------------------------------------------------------------------- patches of many snippets at once
def _concat(arrays: list[np.ndarray], gap: int) -> tuple[np.ndarray, list[int]]:
    """Snippets end to end with ``gap`` steps of -inf between them: a patch never straddles two (its windows are
    filtered), the background check sees -inf history only (ignored by its max, dropped from its median as silence),
    so every patch equals the one computed on its snippet alone (tested)."""
    parts: list[np.ndarray] = []
    offsets: list[int] = []
    pos = 0
    for a in arrays:
        if parts:
            parts.append(np.full((gap, N_BANDS), -np.inf))
            pos += gap
        offsets.append(pos)
        parts.append(np.asarray(a, dtype=np.float64))
        pos += a.shape[0]
    if not parts:
        return np.zeros((0, N_BANDS)), []
    return np.vstack(parts), offsets


def snippet_patches(
    arrays: list[np.ndarray], p: int, b: int, starts: list[np.ndarray]
) -> tuple[np.ndarray, list[np.ndarray]]:
    """``cuelib.patches`` of every snippet at its own starts, in one call: (rows, per snippet the row of each of its
    starts or -1 where no patch exists)."""
    big, offs = _concat(arrays, cuelib.AMBIENT_STEPS + p + b)
    want = [np.asarray(s, dtype=np.int64) for s in starts]
    glob = [o + s[(s - b >= 0) & (s + p <= a.shape[0])] for o, s, a in zip(offs, want, arrays, strict=True)]
    allg = np.concatenate(glob) if glob else np.zeros(0, np.int64)
    with np.errstate(invalid="ignore"):  # (-inf - -inf in the gaps' levels: never a patch)
        x, idx = cuelib.patches(big, p, b, allg)
    row_of = {int(g): r for r, g in enumerate(idx.tolist())}
    rows = [
        np.array([row_of.get(int(o + v), -1) for v in s.tolist()], dtype=np.int64)
        for o, s in zip(offs, want, strict=True)
    ]
    return x, rows


# --------------------------------------------------------------------------- one cue: everything fits need
@dataclass
class FitResult:
    w: dict[float, tuple[np.ndarray, float, float]]  # shrink -> (w, offset, scale)
    accepted: list[int]  # indices into the cue's examples (of the training sessions)
    rejected: dict[int, str]
    onsets: dict[int, int]  # example index -> aligned onset step
    sessions: int


class CueFolds:
    """All fold models of one cue (see the module doc). Indices are into ``examples``."""

    def __init__(
        self,
        spec: cuelib.CueSpec,
        examples: list[Example],
        negatives_by_session: dict[str, list[np.ndarray]],
        plan: Plan,
        breathe: Callable[[], None] = lambda: None,
    ) -> None:
        self.spec = spec
        self.examples = examples
        self.plan = plan
        self.breathe = breathe
        p, b = spec.pattern_steps, spec.bg_steps
        self.p, self.b = p, b
        rows = sum(max(0, st.shape[0] - p - b) for v in negatives_by_session.values() for st in v)
        rows += sum(max(0, e.steps.shape[0] - p - b) for e in examples)
        self.stride = max(1, int(np.ceil(rows / MAX_NEG_ROWS)))
        # search windows (as fit_cue_model) and the full patch table of every example
        self.win: list[tuple[int, int]] = []
        for e in examples:
            lo = int(np.floor(e.label_step + spec.search[0] / cuelib.STEP_S))
            hi = int(np.ceil(e.label_step + spec.search[1] / cuelib.STEP_S))
            lo, hi = max(lo, b), min(hi, e.steps.shape[0] - p)
            self.win.append((lo, max(hi, lo)))
        self.table, self.row = snippet_patches(
            [e.steps for e in examples], p, b, [np.arange(e.steps.shape[0]) for e in examples]
        )
        self._align = _AlignTables(examples, self.win, b)
        self._cells = self._background_cells(negatives_by_session)
        self._within: np.ndarray | None = None
        self.why_not = ""

    # ------------------------------------------------------------------ background per cell of sessions
    def _background_cells(self, negatives_by_session: dict[str, list[np.ndarray]]) -> dict[tuple[int, int], tuple]:
        """(n, mean, centred scatter) of the background rows of each cell: the session's background snippets and the
        parts of the cue's own snippets away from where the sound may be (label window +- a pattern)."""
        p, b, stride = self.p, self.b, self.stride
        by_cell: dict[tuple[int, int], list[np.ndarray]] = {}
        sessions = sorted(set(negatives_by_session) | {e.session for e in self.examples})
        for s in sessions:
            self.breathe()
            negs = negatives_by_session.get(s, [])
            parts = []
            if negs:
                x, _ = snippet_patches(negs, p, b, [np.arange(0, st.shape[0], stride) for st in negs])
                parts.append(x)
            for i, e in enumerate(self.examples):
                if e.session != s:
                    continue
                lo, hi = self.win[i]
                far = np.arange(0, e.steps.shape[0], stride)
                far = far[(far < lo - p - 2) | (far > hi + p + 2)]
                r = self.row[i][far]
                if (r >= 0).any():
                    parts.append(self.table[r[r >= 0]])
            if parts:
                by_cell.setdefault(self.plan.cell(s), []).append(np.vstack(parts))
        out = {}
        for c, xs in by_cell.items():
            x = np.vstack(xs)
            m = x.mean(axis=0)
            z = x - m
            out[c] = (x.shape[0], m, z.T @ z)
        return out

    def _background(self, model: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, int] | None:
        """Pooled (mean, scatter, n) of the cells the model may see: the within-cell scatters of all cells minus those
        of the cells left out (fewer to add), plus the between-cell part."""
        kept = [v for c, v in self._cells.items() if not Plan.leaves_out(model, c)]
        gone = [v for c, v in self._cells.items() if Plan.leaves_out(model, c)]
        n = sum(v[0] for v in kept)
        if n < 10:
            return None
        m = sum(v[0] * v[1] for v in kept) / n
        d = np.stack([np.sqrt(v[0]) * (v[1] - m) for v in kept])
        if self._within is None:
            self._within = sum(v[2] for v in self._cells.values())
        within = self._within - sum(v[2] for v in gone) if gone else self._within
        return m, within + d.T @ d, n

    # ------------------------------------------------------------------ one fit
    def fit(self, model: tuple[int, int], shrinks: tuple[float, ...] = cuelib.SHRINK_GRID) -> FitResult | None:
        """The model that leaves out what ``model`` says (None, with ``why_not``, when nothing can be fitted)."""
        idx = [i for i, e in enumerate(self.examples) if not Plan.leaves_out(model, self.plan.cell(e.session))]
        if not idx:
            self.why_not = "no positive examples"
            return None
        onsets = self._align.align(idx)
        accepted, rejected = self._confirm(idx, onsets)
        if not accepted:
            self.why_not = "no example is confirmed by its sound"
            return None
        pos = []
        for i in accepted:
            r = self.row[i][[o for o in (onsets[i] - 1, onsets[i], onsets[i] + 1) if 0 <= o < self.row[i].size]]
            pos.append(self.table[r[r >= 0]])
        xp = np.vstack(pos)
        neg = self._background(model)
        if neg is None or xp.shape[0] == 0:
            self.why_not = "not enough background audio to learn against"
            return None
        base = cuelib._lda_base(xp, neg)
        w = {sh: cuelib._lda_finish(base, neg, sh) for sh in shrinks}
        return FitResult(w, accepted, rejected, onsets, len({self.examples[i].session for i in accepted}))

    def _confirm(self, idx: list[int], onsets: dict[int, int]) -> tuple[list[int], dict[int, str]]:
        """``cuelib.confirm_examples`` with the leave-one-out medians computed from one sort per pass (exact)."""
        pats: dict[int, np.ndarray] = {}
        rejected: dict[int, str] = {}
        for i in idx:
            o = onsets[i]
            r = self.row[i][o] if 0 <= o < self.row[i].size else -1
            if r < 0:
                rejected[i] = "no sound to align (snippet too short or silent)"
            else:
                pats[i] = self.table[r]
        ok = [i for i in idx if i in pats]
        if len(ok) < cuelib.CONFIRM_MIN:
            return ok, rejected
        accepted = list(ok)
        for _ in range(2):
            centre = _loo_medians(np.stack([pats[i] for i in accepted]), accepted, ok)
            nxt = []
            for i in ok:
                c = centre.get(i)
                if c is None:  # too few others to judge against
                    nxt.append(i)
                    continue
                x = pats[i] - pats[i].mean()
                cc = c - c.mean()
                corr = float(x @ cc) / (float(np.linalg.norm(x) * np.linalg.norm(cc)) + 1e-9)
                if corr >= cuelib.CONFIRM_CORR or self.examples[i].trusted:
                    nxt.append(i)
                else:
                    rejected[i] = f"does not sound like the others (correlation {corr:.2f} < {cuelib.CONFIRM_CORR})"
            for i in nxt:
                rejected.pop(i, None)
            if len(nxt) < cuelib.CONFIRM_MIN - 1 or nxt == accepted:
                accepted = nxt if len(nxt) >= cuelib.CONFIRM_MIN - 1 else accepted
                break
            accepted = nxt
        return accepted, {i: r for i, r in rejected.items() if i not in accepted}


def _loo_medians(a: np.ndarray, accepted: list[int], ok: list[int]) -> dict[int, np.ndarray]:
    """Element-wise median of the rows of ``a`` (one per accepted example) without the example's own row, for every
    example in ``ok`` (those not accepted: the median of all rows). Leaves out examples with fewer than
    ``CONFIRM_MIN - 1`` others. Exact: from one sort, by rank - taking a row out shifts the ranks above it down by one,
    so the middle of the others is read at q or q + 1 (all rows at once)."""
    n, d = a.shape
    out: dict[int, np.ndarray] = {}
    full = np.median(a, axis=0) if n >= cuelib.CONFIRM_MIN - 1 else None
    if full is not None:
        out.update({i: full for i in ok if i not in set(accepted)})
    m = n - 1  # others when the example's own row is taken out
    if m < cuelib.CONFIRM_MIN - 1:
        return out
    order = np.argsort(a, axis=0, kind="stable")
    srt = np.take_along_axis(a, order, axis=0)
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(n)[:, None], (n, d)), axis=0)
    cols = np.broadcast_to(np.arange(d), (n, d))

    def at(q: int) -> np.ndarray:  # the q-th smallest of the others, for every row taken out
        return srt[np.where(q < rank, q, q + 1), cols]

    med = at((m - 1) // 2) if m % 2 else (at(m // 2 - 1) + at(m // 2)) / 2.0
    wanted = set(ok)
    out.update({e: med[j] for j, e in enumerate(accepted) if e in wanted})
    return out


class _AlignTables:
    """``cuelib.align`` for any subset of the examples, vectorised: the rise of every candidate onset and the onset
    profile at it are taken from each snippet once."""

    def __init__(self, examples: list[Example], win: list[tuple[int, int]], b: int) -> None:
        n = len(examples)
        wmax = max((hi - lo + 1 for lo, hi in win), default=1)
        self.lo = np.array([lo for lo, _hi in win], dtype=np.int64)
        self.rise = np.zeros((n, wmax, N_BANDS))
        self.valid = np.zeros((n, wmax), dtype=bool)
        self.prof = np.zeros((n, wmax, N_BANDS))
        self.pvalid = np.zeros((n, wmax), dtype=bool)
        for i, (e, (lo, hi)) in enumerate(zip(examples, win, strict=True)):
            table, ok = cuelib._rise_table(e.steps, b)
            st = e.steps
            pos = np.arange(lo, hi + 1)
            w = pos.size
            okr = (pos >= 0) & (pos < st.shape[0])
            okr[okr] = ok[pos[okr]]
            self.rise[i, :w][okr] = table[pos[okr]]
            self.valid[i, :w] = okr
            okp = (pos >= 1) & (pos + cuelib.RISE_STEPS <= st.shape[0])
            q = pos[okp]
            # == st[s : s + 3].mean(axis=0) per position: rows added in order, then divided
            body = (st[q] + st[q + 1] + st[q + 2]) / cuelib.RISE_STEPS
            self.prof[i, :w][okp] = np.clip(body - st[q - 1], 0, None)
            self.pvalid[i, :w] = okp
        self.width = np.array([hi - lo + 1 for lo, hi in win], dtype=np.int64)
        cuelib.clear_row_cache()  # the rise tables were memoised per snippet; they are copied here

    def align(self, idx: list[int], iters: int = 3) -> dict[int, int]:
        sel = np.asarray(idx, dtype=np.int64)
        rise, valid = self.rise[sel], self.valid[sel]
        band_w: np.ndarray | None = None
        rel = np.zeros(sel.size, dtype=np.int64)
        for _ in range(iters if sel.size > 1 else 1):
            score = rise.sum(axis=2) if band_w is None else (rise * band_w).sum(axis=2)
            score = np.where(valid, score, -np.inf)
            rel = np.argmax(score, axis=1)
            ok = self.pvalid[sel, rel]
            if not ok.any():
                break
            m = self.prof[sel[ok], rel[ok]].mean(axis=0)
            band_w = m / max(float(m.sum()), 1e-9) * m.size
        return {int(i): int(self.lo[i] + r) for i, r in zip(sel.tolist(), rel.tolist(), strict=True)}


# --------------------------------------------------------------------------- scoring whole trials
class TrialPatches:
    """The patches of one whole trial for every (pattern, background) a cue uses. The background medians and the silence
    / dropout check depend on the background length only: they are computed once per length and shared by every cue
    that uses it (``keep`` drops the others - the medians of all trials at one length are about 90 MB). The steps stay
    float32 (as stored); float32 -> float64 is exact, so every number is the one a float64 copy would give."""

    def __init__(self, trial: WholeTrial) -> None:
        self.steps = trial.load_steps()
        self.levels = cuelib.step_levels(np.asarray(self.steps, dtype=np.float64))
        self._bg: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def keep(self, b: int) -> None:
        self._bg = {k: v for k, v in self._bg.items() if k == b}

    def _background(self, b: int) -> tuple[np.ndarray, np.ndarray]:
        hit = self._bg.get(b)
        if hit is None:
            n = self.steps.shape[0]
            s = np.arange(b, n + 1)
            s = s[cuelib._background_ok_many(self.levels, s, b)] if s.size else s
            if s.size:
                st = np.asarray(self.steps, dtype=np.float64)
                med = np.median(sliding_window_view(st, b, axis=0)[s - b], axis=-1)
            else:
                med = np.zeros((0, N_BANDS))
            hit = self._bg[b] = (s, med)
        return hit

    def patches(self, p: int, b: int) -> tuple[np.ndarray, np.ndarray]:
        """(pattern starts, patches) - ``cuelib.patches`` of every start (tested equal)."""
        s, med = self._background(b)
        keep = s + p <= self.steps.shape[0]
        s, med = s[keep], med[keep]
        if s.size == 0:
            return s, np.zeros((0, p * N_BANDS))
        body = sliding_window_view(self.steps, p, axis=0)[s].transpose(0, 2, 1)
        return s, np.clip(body - med[:, None, :], *cuelib.PATCH_CLIP).reshape(s.size, -1)


@dataclass
class Tally:
    """Per trial and model column: hits and false alarms at every threshold of ``GRID``; for the HELD-OUT columns also
    the lags and the control's hits at every threshold (all the held-out score needs - no raw scores are kept)."""

    labels: int
    hours: float
    hits: dict[tuple[int, int, float], np.ndarray] = field(default_factory=dict)  # (f, g, shrink) -> per threshold
    false: dict[tuple[int, int, float], np.ndarray] = field(default_factory=dict)
    lags: dict[tuple[int, int, float], list[list[float]]] = field(default_factory=dict)  # held-out columns only
    ctrl: dict[tuple[int, int, float], np.ndarray] = field(default_factory=dict)  # held-out columns: control hits
    ctrl_labels: int = 0


def trial_fires(
    spec: cuelib.CueSpec, trial: WholeTrial, starts: np.ndarray, scores: np.ndarray, thr: float
) -> list[int]:
    """Session times at which the detector would publish this cue in this trial at threshold ``thr``."""
    p = spec.pattern_steps
    d = starts[scores >= thr] + p - 1  # the step at which the pattern is complete: the detector decides there
    refr = max(1, math.ceil(spec.refractory_s * 10 - 1e-9))
    a0 = first_step_at(trial.first_ns, trial.s0_ns)
    g1 = first_step_at(trial.first_ns, trial.s0_ns + int(spec.earliest_s * 1e9)) if trial.opening else a0
    return [step_ts(trial.first_ns, k) for k in published(d, refr, a0, g1)]


def score_trial(
    spec: cuelib.CueSpec,
    trial: WholeTrial,
    feats: TrialPatches,
    columns: dict[tuple[int, int, float], tuple],
    held: frozenset[tuple[int, int, float]] = frozenset(),
) -> Tally:
    """Scores of every column on the trial and its tally over ``GRID``; for the ``held`` (held-out) columns also the
    lags and the control's hits at every threshold."""
    starts, x = feats.patches(spec.pattern_steps, spec.bg_steps)
    moments = [t for c, t in trial.moments if c == spec.cue]
    ctrl = [m for m in (shifted(trial.session, t) for t in moments) if trial.s0_ns <= m <= trial.end_ns]
    tally = Tally(len(moments), trial.hours, ctrl_labels=len(ctrl))
    if not columns or starts.size == 0:
        return tally
    keys = list(columns)
    w = np.stack([columns[k][0] for k in keys], axis=1)
    off = np.array([columns[k][1] for k in keys])
    scale = np.array([columns[k][2] for k in keys])
    sc = (x @ w - off) / scale
    lo = GRID[0]
    for j, key in enumerate(keys):
        col = sc[:, j]
        above = col >= lo
        s_up, v_up = starts[above], col[above]
        hits = np.zeros(len(GRID))
        false = np.zeros(len(GRID))
        keep = key in held
        lags: list[list[float]] = [[] for _ in GRID]
        chits = np.zeros(len(GRID))
        for k, thr in enumerate(GRID):
            fires = trial_fires(spec, trial, s_up, v_up, thr)
            h, lag, _used = match(fires, moments, spec)
            hits[k] = h
            false[k] = len(fires) - h
            if keep:
                lags[k] = lag
                chits[k] = match(fires, ctrl, spec)[0]
            if not fires:  # higher thresholds fire even less
                break
        tally.hits[key] = hits
        tally.false[key] = false
        if keep:
            tally.lags[key] = lags
            tally.ctrl[key] = chits
    return tally


# --------------------------------------------------------------------------- the whole procedure for one cue
@dataclass
class SetupJudgement:
    key: str
    threshold: float | None  # for the FINAL model (CV over all of the setup's sessions); None: none reaches TARGET
    published: bool
    withheld: str
    held_out: dict[str, Any]
    control: dict[str, Any]


@dataclass
class CueJudgement:
    cue: TrialCue
    final: FitResult | None
    shrink: float
    default_threshold: float
    setups: dict[str, SetupJudgement]
    examples: list[Example]
    control_ok: bool = True
    why_not: str = ""  # why there is no final model


def unthresholded_reason(ok: bool, why: str, trials: int, unthresholded: int, labels: int) -> tuple[bool, str]:
    """What the verdict says when folds could not choose a threshold: a held-out trial whose fold found no threshold
    that reaches the target on its training trials publishes nothing there, so its moments count as missed - the
    detection then reads low for a reason that is not a threshold too high, and the reason says so."""
    if trials and unthresholded == trials:
        if labels < MIN_FOUND:
            return False, (
                f"too few of this setup's moments ({labels} in {trials} trials) to choose a threshold inside the folds"
                f" (needs {MIN_FOUND} found with no false alarm)"
            )
        return False, (
            f"no threshold reached {PUBLISH_MIN_DETECTION:.0%} detection at {TARGET:.0%} estimated precision on this"
            f" setup's training trials in any fold ({labels} moments in {trials} trials)"
        )
    if not ok and unthresholded:
        why = why.replace(" (more trials alone will not fix it)", "")  # here they might: more folds could find one
        return False, (
            f"{why}; in {unthresholded} of {trials} trials no threshold reached {PUBLISH_MIN_DETECTION:.0%} detection"
            f" at {TARGET:.0%} estimated precision on the fold's training trials, so their moments count as missed"
        )
    return ok, why


class CueJudge:
    """The whole procedure for one cue, in three steps so that the trials can be STREAMED (review of m20, S2): every
    fold model is fitted when the judge is made (the fitting tables are dropped then); ``add`` scores one trial with
    every model that may score it and keeps only its small tally; ``finish`` chooses the thresholds inside the folds
    and judges each setup. ``trials`` are the trials (meta only: their steps are read by the caller) in a fixed order;
    ``add`` takes the trial's index in it."""

    def __init__(
        self,
        spec: cuelib.CueSpec,
        examples: list[Example],
        negatives_by_session: dict[str, list[np.ndarray]],
        trials: list[WholeTrial],
        setups: dict[str, dict[str, str]],
        breathe: Callable[[], None] = lambda: None,
    ) -> None:
        self.spec, self.examples, self.trials, self.setups, self.breathe = spec, examples, trials, setups, breathe
        self.plan = Plan.of(sorted({t.session for t in trials}))
        folds = CueFolds(spec, examples, negatives_by_session, self.plan, breathe)
        self.fits: dict[tuple[int, int], FitResult | None] = {}
        self.final = folds.fit((NO_TRIALS, NO_TRIALS))
        self.why_not = folds.why_not
        if self.final is not None:
            for model in self.plan.models()[1:]:
                breathe()
                self.fits[model] = folds.fit(model)
            self.fits[(NO_TRIALS, NO_TRIALS)] = self.final
        del folds  # the fitting tables grow with the examples: not kept while trials are scored
        self.tallies: dict[int, Tally] = {}

    def columns_for(self, t: WholeTrial) -> tuple[dict[tuple[int, int, float], tuple], frozenset]:
        f, g = self.plan.cell(t.session)
        out: dict[tuple[int, int, float], tuple] = {}
        for model in [(f, NO_TRIALS)] + [(ff, g) for ff in range(self.plan.k) if ff != f]:
            fit = self.fits.get(model)
            if fit is not None:
                out.update({(model[0], model[1], sh): fit.w[sh] for sh in cuelib.SHRINK_GRID})
        held = frozenset(k for k in out if k[1] == NO_TRIALS)
        return out, held

    def add(self, i: int, feats: TrialPatches) -> None:
        if self.final is None:
            return
        t = self.trials[i]
        feats.keep(self.spec.bg_steps)
        cols, held = self.columns_for(t)
        self.tallies[i] = score_trial(self.spec, t, feats, cols, held)

    def finish(self) -> CueJudgement:
        spec, trials, setups, plan, final = self.spec, self.trials, self.setups, self.plan, self.final
        if final is None:  # nothing to judge
            return CueJudgement(spec.cue, None, 0.5, GRID[-1], {}, self.examples, True, self.why_not)
        tallies = self.tallies
        shrinks = cuelib.SHRINK_GRID
        every = sorted(tallies)  # the trials that were scored (an unreadable one is left out by the caller)
        pools = {
            key: [i for i in every if cuelib.pools_into(trials[i].setup, fields)] for key, fields in setups.items()
        }

        def summed(
            members: list[int], col: Callable[[int], tuple[int, int, float] | None]
        ) -> tuple[np.ndarray, np.ndarray, int]:
            h = np.zeros(len(GRID))
            fa = np.zeros(len(GRID))
            n = 0
            for i in members:
                key = col(i)
                n += tallies[i].labels
                if key is None or key not in tallies[i].hits:
                    continue
                h += tallies[i].hits[key]
                fa += tallies[i].false[key]
            return h, fa, n

        def pick_shrink(members: list[int], col: Callable[[int, float], tuple | None]) -> float:
            best: tuple[float, float, float] | None = None
            for sh in shrinks:
                h, fa, n = summed(members, lambda i, sh=sh: col(i, sh))
                k = choose(h, fa, n)
                score = (float(h[k]), -float(fa[k])) if k is not None else (-1.0, 0.0)
                if best is None or score > best[:2]:
                    best = (*score, sh)
            return best[2] if best is not None else 0.5

        # each outer fold: shrink (pooled) and per-setup thresholds from its INNER tallies, applied to its held-out
        # trials (their own scores never enter the choice: tested)
        zero = {"labels": 0, "hits": 0, "false": 0, "hours": 0.0, "fires": 0, "control_labels": 0, "control_hits": 0}
        held: dict[str, dict[str, Any]] = {
            k: {**zero, "trials": 0, "lags": [], "unthresholded": 0, "fold_thr": []} for k in setups
        }
        self.fold_thresholds: dict[str, dict[int, float | None]] = {k: {} for k in setups}
        for f in range(plan.k):
            train = [i for i in every if plan.outer[trials[i].session] != f]
            test = [i for i in every if plan.outer[trials[i].session] == f]

            def inner_col(i: int, sh: float, f: int = f) -> tuple[int, int, float]:
                return (f, plan.inner[trials[i].session], sh)

            sh = pick_shrink(train, inner_col)
            for key, members in pools.items():
                mset = set(members)
                h, fa, n = summed([i for i in train if i in mset], lambda i, sh=sh: inner_col(i, sh))
                k = choose(h, fa, n)
                mine = [i for i in test if i in mset]
                if mine:
                    self.fold_thresholds[key][f] = GRID[k] if k is not None else None
                    if k is not None:
                        held[key]["fold_thr"].append(GRID[k])
                for i in mine:
                    tl = tallies[i]
                    acc = held[key]
                    acc["labels"] += tl.labels
                    acc["hours"] += tl.hours
                    acc["trials"] += 1
                    acc["control_labels"] += tl.ctrl_labels
                    col = (f, NO_TRIALS, sh)
                    if k is None or col not in tl.hits:
                        acc["unthresholded"] += 1  # its fold chose no threshold: it would have published nothing
                        continue
                    hits, false = int(tl.hits[col][k]), int(tl.false[col][k])
                    acc["hits"] += hits
                    acc["false"] += false
                    acc["lags"] += tl.lags[col][k]
                    acc["fires"] += hits + false
                    acc["control_hits"] += int(tl.ctrl[col][k])

        # the final model: shrink and thresholds from the OUTER tallies (cross-validation over all sessions)
        def outer_col(i: int, sh: float) -> tuple[int, int, float]:
            return (plan.outer[trials[i].session], NO_TRIALS, sh)

        shrink = pick_shrink(every, outer_col)
        hh, ff, nn = summed(every, lambda i: outer_col(i, shrink))
        k_all = choose(hh, ff, nn)
        default_thr = GRID[k_all] if k_all is not None else GRID[-1]
        window = match_window_s(spec)
        out: dict[str, SetupJudgement] = {}
        control_ok = True
        for key, members in pools.items():
            h, fa, n = summed(members, lambda i: outer_col(i, shrink))
            k = choose(h, fa, n)
            thr = GRID[k] if k is not None else None
            acc = held[key]
            if thr is not None and acc["fold_thr"]:
                # (N3) the published threshold is never below the lowest threshold a fold chose and was scored with
                thr = max(thr, min(acc["fold_thr"]))
            ok, why, det, prec = verdict(acc["labels"], acc["hits"], acc["false"], acc["hours"])
            chance = 1.0 - math.exp(-(acc["fires"] / acc["hours"]) * window / 3600.0) if acc["hours"] > 0 else 0.0
            c_det = acc["control_hits"] / acc["control_labels"] if acc["control_labels"] else 0.0
            c_ok = acc["control_labels"] < MIN_LABELS or c_det <= chance + CONTROL_MARGIN
            control_ok = control_ok and c_ok
            ok, why = unthresholded_reason(ok, why, acc["trials"], acc["unthresholded"], acc["labels"])
            if ok and (thr is None or final is None):
                ok, why = False, "no threshold reaches the target on all of this setup's trials"
            out[key] = SetupJudgement(
                key,
                thr,
                ok,
                why,
                {
                    "trials": acc["trials"],
                    "trial_h": round(acc["hours"], 3),
                    "labels": acc["labels"],
                    "hits": acc["hits"],
                    "false": acc["false"],
                    "detection": round(det, 3),
                    "fa_per_trial_h": round(acc["false"] / acc["hours"], 2) if acc["hours"] else None,
                    "precision_est": round(prec, 3),
                    "lag_vs_hud_s_median": round(float(np.median(acc["lags"])), 2) if acc["lags"] else None,
                    "trials_without_threshold": acc["unthresholded"],
                    "fold_thresholds": sorted(acc["fold_thr"]),
                },
                {
                    "labels": acc["control_labels"],
                    "hits": acc["control_hits"],
                    "detection": round(c_det, 3),
                    "chance": round(chance, 3),
                    "ok": c_ok,
                },
            )
        return CueJudgement(spec.cue, final, shrink, default_thr, out, self.examples, control_ok)


def judge_cue(
    spec: cuelib.CueSpec,
    examples: list[Example],
    negatives_by_session: dict[str, list[np.ndarray]],
    trials: list[WholeTrial],
    setups: dict[str, dict[str, str]],
    breathe: Callable[[], None] = lambda: None,
) -> CueJudgement:
    """One cue, all steps (tests and tools; the learner streams the trials through ``CueJudge`` for all cues)."""
    judge = CueJudge(spec, examples, negatives_by_session, trials, setups, breathe)
    for i, t in enumerate(trials):
        breathe()
        judge.add(i, TrialPatches(t))
    return judge.finish()
