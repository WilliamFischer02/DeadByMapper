"""Where did the counted direction leave the picture? The footage check of a stretch that came out wrong.

The leg review (``leg_review.py``) says THAT a stretch between two moved generators is off and names a cause
when the recording's own evidence (carry, hook, starved capture, ...) singles one out. This module looks at the
stored PICTURE of such a stretch - before, during and after each moved generator, then along the stretch - and
measures WHEN the counted heading parted from it, by how much, and how sure that is.

Method (the heading audit's, docs/LOCALIZATION.md "Heading audit"; ``tools/heading_audit.py``): keyframes with
ORB keypoints (``perception.place``; HUD, own character and the name column masked), pairs of keyframes whose
views overlap with a small screen shift give a GAIN-FREE heading loss (``perception.view_shift.heading_loss``:
counted turn - picture turn), and a robust drift curve d(t) = counted - picture heading is solved over the
window (``heading_drift.solve_drift``). A step in d is a moment where the counted heading left the picture.

The picture's shifts do not depend on the mouse counts: they are measured once (``PairShift``, the I/O part in
``learning/learners/leg_footage.py``) and the losses follow from any counted heading - which is what lets the
bench corrupt the recorded counts of REAL trials and score the check against a known answer.

This file is pure: keyframes and pair shifts in, numbers out. The live optical-flow yaw is not used (gain
0.04-0.28 of the counted turn: it cannot tell a carry from a flick - round 8).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .heading_drift import LossPair, find_jumps, solve_drift, wrap180

TAU_S = 0.025  # the recorded picture is ~25 ms behind the input timestamps (heading audit, 222643)
KF_MIN_S = 0.25  # keyframes at most 4 per second ...
KF_MAX_S = 1.0  # ... at least one per second even while turning
KF_TURN_DPS = 30.0  # while the counted camera turns faster, wait (motion blur) up to KF_MAX_S
KF_MIN_POINTS = 30
KF_N = 800  # keypoints kept per keyframe (balanced over the screen; 400 left 41 % of moments unobserved, 800 31 %)
PAIR_WIN_S = 15.0  # a keyframe is paired with keyframes of the last PAIR_WIN_S ...
PAIR_MAX = 16  # ... at most this many (the 6 nearest, the rest spread over the window)
PAIR_NEAR = 6
PATH_M = 20.0  # and within this much path (views from far apart do not overlap)
GAIN_COMP = 1.1  # 1 / typical far-scenery gain (view_shift.GAIN_COMP)
MAX_SHIFT_DEG = 30.0
STRONG_LOSS_DEG = 20.0
STRONG_CLUSTER = 60
END_S = 10.0  # the window around a moved generator: before / during / after
JUMP_WINDOW_S = 3.0
JUMP_MIN_DEG = 15.0  # chosen on 5 tuning trials (bench round 8b), scored once on 5 others
JUMP_MIN_COVER = 10  # pairs that span the step (3-7 pair "jumps" were most of the findings on clean footage)
JUMP_MIN_VIEWS = 3  # distinct keyframes on the poorer side of the step (pairs share keyframes)
SIGMA_FLOOR_DEG = 2.5  # added in quadrature: the gain (0.85-0.95) and the pivot leave about this much
JUMP_MIN_SIGMAS = 3.0
STILL_PARALLAX_DEG = 0.15  # median residual motion of matched keypoints below this: the picture stood still
STILL_MIN_S = 2.0


@dataclass(frozen=True, slots=True)
class Keyframe:
    t_s: float  # trial seconds of the frame
    path_m: float  # counted path length at the frame
    carry: int  # carries / hooks begun before it (no pair spans one)
    keys: bool  # movement keys held at the frame


@dataclass(frozen=True, slots=True)
class PairShift:
    """What the picture says about two keyframes (independent of the mouse counts)."""

    i: int
    j: int
    shift_deg: float  # screen shift of the cluster that stands for the camera turn
    n: int  # keypoints in that cluster
    parallax_deg: float  # median motion of all matches after removing the shift (translation of the player)
    matches: int


@dataclass
class Finding:
    t0_s: float
    t1_s: float
    size_deg: float  # how much the counted heading gained on the picture over [t0, t1]
    sigma_deg: float
    cover: int  # pairs spanning the step
    frames: int  # keyframes inside [t0 - PAIR_WIN_S, t1 + PAIR_WIN_S] that stand behind it
    counted_turn_deg: float = 0.0  # counted turn over the same moment (a jump with no counted turn = no mouse)

    def to_json(self) -> dict[str, Any]:
        return {"t0": round(self.t0_s, 2), "t1": round(self.t1_s, 2), "size_deg": round(self.size_deg, 1),
                "sigma_deg": round(self.sigma_deg, 1), "pairs": self.cover, "frames": self.frames,
                "counted_turn_deg": round(self.counted_turn_deg, 1)}  # fmt: skip


@dataclass
class PictureCheck:
    """The footage verdict of one window (seconds of the trial)."""

    t0_s: float
    t1_s: float
    keyframes: int
    pairs: int
    observed_frac: float  # share of the window some pair spans
    drift_deg: float  # d(t1) - d(t0): the counted heading's total gain on the picture over the window
    jumps: list[Finding] = field(default_factory=list)
    still_keys_s: float = 0.0  # seconds with movement keys held while the picture stood still
    still_spans: list[tuple[float, float]] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "t0": round(self.t0_s, 2), "t1": round(self.t1_s, 2), "keyframes": self.keyframes, "pairs": self.pairs,
            "observed": round(self.observed_frac, 2), "drift_deg": round(self.drift_deg, 1),
            "jumps": [j.to_json() for j in self.jumps], "still_keys_s": round(self.still_keys_s, 1),
            "still_spans": [[round(a, 1), round(b, 1)] for a, b in self.still_spans],
        }  # fmt: skip


def counted_heading_at(t_ms: np.ndarray, yaw: np.ndarray, dpc: float, t_s: Sequence[float] | np.ndarray) -> np.ndarray:
    """Counted heading (deg, unwrapped) at trial times, TAU_S earlier (the picture lags the input)."""
    t = np.asarray(t_s, np.float64) - TAU_S
    return np.interp(t * 1000.0, np.asarray(t_ms, np.float64), np.asarray(yaw, np.float64)) * dpc


def want_keyframe(t_s: float, last_s: float, turn_dps: float) -> bool:
    gap = t_s - last_s
    return gap >= KF_MIN_S and (turn_dps <= KF_TURN_DPS or gap >= KF_MAX_S)


def pair_plan(kfs: Sequence[Keyframe]) -> list[tuple[int, int]]:
    """Which keyframe pairs to match: per keyframe the PAIR_NEAR nearest earlier ones and up to PAIR_MAX in all,
    spread over PAIR_WIN_S, within PATH_M of path and with no carry / hook between them."""
    out: list[tuple[int, int]] = []
    t = np.array([k.t_s for k in kfs])
    for j, kj in enumerate(kfs):
        lo = int(np.searchsorted(t, kj.t_s - PAIR_WIN_S))
        cand = [i for i in range(lo, j) if kfs[i].carry == kj.carry and abs(kfs[i].path_m - kj.path_m) <= PATH_M]
        if len(cand) > PAIR_MAX:
            near, far = cand[-PAIR_NEAR:], cand[:-PAIR_NEAR]
            pick = np.linspace(0, len(far) - 1, PAIR_MAX - PAIR_NEAR).round().astype(int)
            cand = sorted({far[k] for k in pick} | set(near))
        out += [(i, j) for i in cand]
    return out


def pair_loss(counted_turn_deg: float, ps: PairShift, min_n: int) -> tuple[float, float] | None:
    """(loss, sigma) of one pair, or None when it cannot say (view_shift.heading_loss's rules)."""
    if ps.n < min_n or abs(ps.shift_deg) > MAX_SHIFT_DEG:
        return None
    loss = float(wrap180(counted_turn_deg - GAIN_COMP * ps.shift_deg))
    if abs(loss) > STRONG_LOSS_DEG and ps.n < STRONG_CLUSTER:
        return None
    return loss, 1.0 + 0.1 * abs(ps.shift_deg) + 6.0 / math.sqrt(ps.n)


def check_window(
    kfs: Sequence[Keyframe],
    shifts: Sequence[PairShift],
    heading: np.ndarray,
    t0_s: float,
    t1_s: float,
    *,
    min_n: int = 40,
    jump_min_deg: float | None = None,
    free: Sequence[tuple[float, float]] = (),
) -> PictureCheck:
    """The drift curve of [t0, t1] from the pairs inside it and what it says. ``heading``: counted heading at
    each keyframe (deg, unwrapped). ``free``: spans whose heading is known to be lost (carried)."""
    jmin = JUMP_MIN_DEG if jump_min_deg is None else jump_min_deg
    t = np.array([k.t_s for k in kfs])
    inside = (t >= t0_s) & (t <= t1_s)
    pairs: list[LossPair] = []
    for ps in shifts:
        if not (inside[ps.i] and inside[ps.j]):
            continue
        r = pair_loss(float(heading[ps.j] - heading[ps.i]), ps, min_n)
        if r is not None:
            pairs.append(LossPair(float(t[ps.i]), float(t[ps.j]), r[0], r[1]))
    chk = PictureCheck(t0_s, t1_s, int(inside.sum()), len(pairs), 0.0, 0.0)
    if len(pairs) < JUMP_MIN_COVER:
        return chk
    curve = solve_drift(pairs, t0_s, t1_s, free_intervals=list(free))
    cov = curve.coverage
    chk.observed_frac = float((cov > 0).mean()) if len(cov) else 0.0
    obs = np.flatnonzero(np.r_[cov > 0, False] | np.r_[False, cov > 0])
    if len(obs):
        chk.drift_deg = float(curve.drift_deg[obs[-1]] - curve.drift_deg[obs[0]])
    for jp in _merged(find_jumps(curve, window_s=JUMP_WINDOW_S, min_deg=0.5 * jmin)):
        f = _finding(curve, pairs, t, heading, inside, jp)
        if f is not None and abs(f.size_deg) >= jmin and abs(f.size_deg) >= JUMP_MIN_SIGMAS * f.sigma_deg:
            chk.jumps.append(f)
    chk.still_spans = still_with_keys(kfs, shifts, t0_s, t1_s)
    chk.still_keys_s = sum(b - a for a, b in chk.still_spans)
    return chk


def _merged(jumps: list[Any]) -> list[tuple[float, float, float]]:
    """(t0, t1, step time) of drift changes, neighbouring windows of the same sign joined (one step split in two
    by the forward scan of ``find_jumps``)."""
    out: list[list[float]] = []
    for j in jumps:
        step = 0.5 * (j.step_t0_s + j.step_t1_s)
        if out and j.t0_s <= out[-1][1] + 1e-6 and math.copysign(1.0, j.size_deg) == out[-1][3]:
            out[-1][1] = j.t1_s
            if abs(j.step_deg) > out[-1][4]:
                out[-1][2], out[-1][4] = step, abs(j.step_deg)
        else:
            out.append([j.t0_s, j.t1_s, step, math.copysign(1.0, j.size_deg), abs(j.step_deg)])
    return [(a, b, c) for a, b, c, _s, _m in out]


def _finding(curve: Any, pairs: list[LossPair], t: np.ndarray, heading: np.ndarray, inside: np.ndarray,
             jp: tuple[float, float, float]) -> Finding | None:  # fmt: skip
    """A drift change measured from the PAIRS that span it: the robust mean of their loss minus what the curve
    gives the rest of their span, its sigma from their scatter over the number of independent views (pairs
    share keyframes: the count of distinct frames on the poorer side, not the count of pairs)."""
    _t0, _t1, step = jp
    pre, post = step - JUMP_WINDOW_S, step + JUMP_WINDOW_S
    span = [
        (p, ww) for p, ww in zip(pairs, curve.pair_weight, strict=True)
        if p.t_a_s <= step <= p.t_b_s and p.t_a_s >= pre - PAIR_WIN_S and p.t_b_s <= post + PAIR_WIN_S
    ]  # fmt: skip
    span = [(p, ww) for p, ww in span if ww >= 0.5]
    if len(span) < JUMP_MIN_COVER:
        return None
    # each spanning pair measures (drift at its end - drift at its start); the curve without the step there is
    # d(t_b) - d(t_a) - (d(step+) - d(step-)), so the step itself = loss - (that remainder)
    d = curve.at
    dj = float(d(post) - d(pre))
    est = np.array([p.loss_deg - (float(d(p.t_b_s) - d(p.t_a_s)) - dj) for p, _w in span])
    med = float(np.median(est))
    mad = float(np.median(np.abs(est - med))) * 1.4826
    n_a = len({round(p.t_a_s, 3) for p, _w in span})
    n_b = len({round(p.t_b_s, 3) for p, _w in span})
    n_eff = max(1, min(n_a, n_b))
    sig_floor = float(np.median([p.sigma_deg for p, _w in span]))
    if n_eff < JUMP_MIN_VIEWS:
        return None
    sigma = math.hypot(max(mad, sig_floor) / math.sqrt(n_eff), SIGMA_FLOOR_DEG)
    frames = int(((t >= pre - PAIR_WIN_S) & (t <= post + PAIR_WIN_S) & inside).sum())
    a, b = int(np.searchsorted(t, pre)), int(np.searchsorted(t, post))
    ct = float(heading[min(b, len(t) - 1)] - heading[min(a, len(t) - 1)])
    return Finding(pre, post, med, sigma, len(span), frames, ct)


def still_with_keys(
    kfs: Sequence[Keyframe], shifts: Sequence[PairShift], t0_s: float, t1_s: float
) -> list[tuple[float, float]]:
    """Spans (>= STILL_MIN_S) in which movement keys were held but consecutive keyframes show no translation
    (median residual motion of the matches below STILL_PARALLAX_DEG): pushing against something, or the
    player was not where the keys say (a stuck character, a menu over the picture)."""
    nxt = {ps.i: ps for ps in shifts if ps.j == ps.i + 1}
    spans: list[tuple[float, float]] = []
    cur: list[float] | None = None
    for i in range(len(kfs) - 1):
        a, b = kfs[i], kfs[i + 1]
        if a.t_s < t0_s or b.t_s > t1_s:
            continue
        ps = nxt.get(i)
        still = ps is not None and ps.matches >= 60 and ps.parallax_deg < STILL_PARALLAX_DEG and a.keys and b.keys
        if still:
            cur = [a.t_s, b.t_s] if cur is None else [cur[0], b.t_s]
        elif cur is not None:
            spans.append((cur[0], cur[1]))
            cur = None
    if cur is not None:
        spans.append((cur[0], cur[1]))
    return [(a, b) for a, b in spans if b - a >= STILL_MIN_S]


def leg_windows(t_a: float, t_b: float, end_s: float = END_S) -> list[tuple[str, float, float]]:
    """The order of looking: around the first moved generator, around the second, then the stretch."""
    return [("start", t_a - end_s, t_a + end_s), ("end", t_b - end_s, t_b + end_s), ("stretch", t_a, t_b)]


def picture_sentence(check: dict[str, Any], t_offset_s: float = 0.0) -> str:
    """One sentence for the page, from a ``PictureCheck.to_json`` (times shown as m:ss of the trial). It never says
    that the picture AGREES: the check finds 30-42 % of known losses (round 8b), silence proves nothing."""

    def clock(t: float) -> str:
        t = max(0.0, t + t_offset_s)
        return f"{int(t // 60)}:{int(t % 60):02d}"

    if not check.get("video", True):
        return "Footage: the video of this trial is gone."
    jumps = check.get("jumps") or []
    if jumps:
        j = max(jumps, key=lambda x: abs(x["size_deg"]))
        no_mouse = abs(j.get("counted_turn_deg", 0.0)) < 5.0
        what = (
            f"the picture seems to turn about {abs(j['size_deg']):.0f} degrees without the mouse"
            if no_mouse
            else f"the picture and the mouse seem to part by about {abs(j['size_deg']):.0f} degrees"
        )
        return f"Footage: at {clock((j['t0'] + j['t1']) / 2)} {what}."
    if check.get("still_keys_s", 0.0) >= STILL_MIN_S:
        a, _b = check["still_spans"][0]
        held = f"{check['still_keys_s']:.0f} s"
        return f"Footage: the keys were held for {held} in all while the picture stood still, first at {clock(a)}."
    if "keyframes" not in check:  # closed for privacy, or no route: nothing was compared
        return "Footage: not looked at, because it is not certain to be your own view."
    if check.get("complete") is False and not check["keyframes"]:
        return "Footage: there was no time to look at this stretch."
    if check.get("complete") is False:
        return "Footage: only part of this stretch was looked at, and nothing stood out."
    if check.get("observed", 0.0) < 0.5:
        return "Footage: too little of this stretch can be compared."
    return "Footage: no moment stood out where the picture and the mouse parted."
