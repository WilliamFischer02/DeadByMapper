"""Why did the counted path put a generator in the wrong place? Each stretch between two MOVED generators.

On the Routes page the player moves single generators of a placed route to where they really were
(``route_bend.Pin``). Between two consecutive moved stops both ends are the player's word, so the stretch
of path between them can be checked against what the dead reckoning counted:

    turn      how far the true chord (pin -> pin) is turned against the counted chord on the map, clockwise
              degrees, relative to the player's placement of the whole route (the start heading is free,
              so the CHANGE from the previous checked stretch - ``turn_prev`` - is what locates an error);
    stretch   true chord length / counted chord length (the counted one at scale 1, not the placement's)

and how sure each number is: a pin is a few metres off (``PIN_SIGMA_M`` per axis, the player's hand plus the
standoff from the generator), so a short stretch or one that loops back says little about its direction.

Causes are looked for in the stretch itself and around both of its ends (``PRE_S`` before the first stop,
the repair there, the walk, up to the second stop) - only from evidence that is known to produce such an
error, and "unknown" when nothing singles one out (``CAUSES``):

    carried / hooked  the camera was the killer's / clamped (``mouse_yaw.foreign_camera_intervals``; the heading
                      audit's +139 / +165 deg across Azarov's carries; research 2026-12-15 A1)
    downed            crawling: the crawl speed is a guess (distance only - the camera stays the player's)
    starved           the recording ran under 20 fps there, mouse counts arrived late (heading audit H5)
    input_stall       the input listener reported stalls (counts paired with the wrong moments)
    floor             the player pressed F6 (stairs / a drop) in the stretch - the map is flat
    turn_rate         the trial's own turn-rate error explains the change of direction (fitted over every
                      clean stretch of the trial: ``fit_turn_rate``)
    inherited         this stretch is turned exactly as much as the one before: it went wrong earlier
    ok                the counted stretch agrees with the player within its uncertainty
    too_short         too short (or too loopy) to say anything
    unknown           the error is real and nothing in the recording explains it

What is NOT used as evidence, and why (measured on the owner's 26 recorded trials, 2026-12-15): the live
optical-flow yaw (``MotionObserved.yaw_rate_dps``) runs at 0.1-0.3 of the counted turn and its apparent
"picture turned without the mouse" reaches 600+ deg per 30 s at p95 in the player's OWN camera - it cannot
tell a camera cut from noise. The picture-based heading audit (tools/heading_audit.py) would, at 214-430 s
per trial: not in this first version.

Pure functions, no I/O. Units: metres, trial seconds, clockwise degrees with +y down.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import camera_owner
from .camera_owner import camera_counts
from .route_bend import KNOT_KINDS, Bend, Knot, Pin
from .track import Route, TrackSamples, hooked_series

F64 = NDArray[np.float64]

PIN_SIGMA_M = 3.0  # ASSUMPTION: a moved marker is this far off per axis (hand ~2 m + generator standoff ~1.5 m)
MIN_CHORD_M = 8.0  # a stretch shorter than this (counted or true) has no direction worth checking
LOOP_RATIO = 3.0  # path / counted chord above this: the stretch loops back, its chord is a poor summary
SURE_TURN_DEG = 10.0  # "sure": the turn is known this well (1 sigma) ...
SURE_LOG_STRETCH = 0.15  # ... and the stretch within ~15 %
SIG_K = 2.0  # an error counts when it is this many sigmas out ...
TURN_OK_DEG = 10.0  # ... and larger than this (the heading audit: 3-20 deg per minute without any cause)
STRETCH_OK = 0.15  # ... or the length is off by more than 15 %
PRE_S = 15.0  # causes are looked for this long before the first stop of a stretch too
STARVED_FRAC = 0.3  # a stretch starved for this share of its time: the counts were late there
STALL_S = 3.0  # seconds of reported input stall in a stretch that count as a cause
STATUS_MARGIN_S = 5.0  # = mouse_yaw.STATUS_MARGIN_S (pickup / drop / hook animations, HUD lag)
FOREIGN_TURN = ("carried", "hooked")  # statuses whose camera is not the player's (turn AND distance)
FOREIGN_DIST = ("carried", "hooked", "downed")  # statuses whose distance the route does not know
OWN_STATUSES = frozenset({"healthy", "injured", "unknown"})  # = mouse_yaw.CAMERA_OWN_STATUSES
FLICK_DPS = 300.0  # counted turn faster than this is a flick (evidence only: H3 was not supported)
# Trial-level turn-rate fit (``fit_turn_rate``): enough clean stretches, turned through enough, and an error
# that is clearly not zero.
FIT_MIN_LEGS = 3
FIT_MIN_DOF = 1
FIT_SIG_K = 2.5
FIT_MIN_REL = 0.02
FIT_CAUCHY_C = 2.5

CAUSES = (
    "ok", "too_short", "carried", "hooked", "downed", "starved", "input_stall", "floor", "turn_rate",
    "inherited", "unknown",
)  # fmt: skip


@dataclass(frozen=True)
class LegContext:
    """Evidence of one trial, in trial seconds."""

    statuses: Sequence[tuple[float, str]] = ()  # the player's own HUD status changes
    starved: Sequence[tuple[float, float]] = ()  # capture under 20 fps
    stalls: Sequence[tuple[float, float]] = ()  # input listener stalls
    acts: Sequence[tuple[float, str]] = ()  # PlaceObserved: (t, "vaulted" | "pallet_dropped" | ...)
    floor_marks: Sequence[float] = ()  # F6 presses
    multi_floor: bool = False


@dataclass
class LegReview:
    t0: float
    t1: float
    from_label: str
    to_label: str
    path_m: float
    chord_counted_m: float
    chord_map_m: float
    turn_deg: float | None  # vs the placement; None = too short to have a direction
    sigma_turn_deg: float
    turn_prev_deg: float | None  # change from the previous checked stretch (contiguous), None = there is none
    sigma_turn_prev_deg: float
    stretch: float | None
    sigma_log_stretch: float
    heading_mean_deg: float  # counted heading, displacement-weighted (turn-rate fit)
    sure: bool
    cause: str = "unknown"
    turn_cause: str | None = None
    stretch_cause: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    text: str = ""
    segment: int = 0  # stretches in one segment share the counted heading frame (no carry / hook between)
    heading_change_deg: float | None = None  # counted heading_mean minus the previous stretch's

    def to_json(self) -> dict[str, Any]:
        def r(v: float | None, n: int = 2) -> float | None:
            return None if v is None else round(float(v), n)

        return {
            "t0": r(self.t0), "t1": r(self.t1), "from": self.from_label, "to": self.to_label,
            "cause": self.cause, "turn_cause": self.turn_cause, "stretch_cause": self.stretch_cause,
            "text": self.text, "turn_deg": r(self.turn_deg, 1), "sigma_turn_deg": r(self.sigma_turn_deg, 1),
            "turn_prev_deg": r(self.turn_prev_deg, 1), "sigma_turn_prev_deg": r(self.sigma_turn_prev_deg, 1),
            "stretch": r(self.stretch, 3), "sigma_log_stretch": r(self.sigma_log_stretch, 3),
            "path_m": r(self.path_m, 1), "chord_counted_m": r(self.chord_counted_m, 1),
            "chord_map_m": r(self.chord_map_m, 1), "heading_mean_deg": r(self.heading_mean_deg, 1),
            "sure": self.sure, "segment": self.segment, "evidence": self.evidence,
            "heading_change_deg": r(self.heading_change_deg, 1),
        }  # fmt: skip


@dataclass
class TurnRateFit:
    """turn_k = a_segment + eps * heading_k over the clean stretches: dpc_true = dpc_used * (1 + eps)."""

    eps: float
    sigma: float
    n_legs: int
    dof: int
    significant: bool
    spread_deg: float  # counted heading spread the fit stands on (within segments, rms)
    intercepts: dict[int, float] = field(default_factory=dict)  # segment -> a (deg)

    def to_json(self) -> dict[str, Any]:
        return {
            "eps": round(self.eps, 5), "sigma": round(self.sigma, 5), "n_legs": self.n_legs, "dof": self.dof,
            "significant": self.significant, "spread_deg": round(self.spread_deg, 1),
        }  # fmt: skip


@dataclass
class TrialReview:
    legs: list[LegReview]
    turn_rate: TurnRateFit | None
    speed_scale: tuple[float, float, int] | None  # (scale, sigma of log, stretches) over clean sure stretches
    gap_turns: list[dict[str, Any]]  # direction change across a carry / hook between two checked stretches


# =========================================================================== helpers
def wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def labelled_foreign(statuses: Sequence[tuple[float, str]], end_s: float) -> list[tuple[float, float, str]]:
    """(t0, t1, status) of every stretch with a status whose camera / distance is not the player's own, widened
    by STATUS_MARGIN_S (like ``mouse_yaw.foreign_camera_intervals``; "unknown" keeps the last status)."""
    out: list[tuple[float, float, str]] = []
    cur, cur_t = "unknown", 0.0
    for t, s in sorted((float(t), str(s)) for t, s in statuses if s and s != "unknown"):
        if s == cur:
            continue
        if cur not in OWN_STATUSES:
            out.append((cur_t - STATUS_MARGIN_S, t + STATUS_MARGIN_S, cur))
        cur, cur_t = s, t
    if cur not in OWN_STATUSES:
        out.append((cur_t - STATUS_MARGIN_S, max(end_s, cur_t) + STATUS_MARGIN_S, cur))
    return out


def overlap_s(a: float, b: float, intervals: Sequence[tuple[float, float]]) -> float:
    return float(sum(max(0.0, min(b, y) - max(a, x)) for x, y in intervals))


def _label(n_gen: int, what: str) -> str:
    return "the exit gate" if what == "exit_gate" else f"generator {n_gen}"


def _knot_labels(bend: Bend, stops: Sequence[tuple[float, str]]) -> dict[float, str]:
    kinds = {round(float(t), 3): w for t, w in stops if w in KNOT_KINDS}
    out: dict[float, str] = {}
    n = 0
    for k in bend.knots:
        what = kinds.get(round(k.t, 3), "generator")
        n += what == "generator"
        out[k.t] = _label(n, what)
    return out


# =========================================================================== one stretch
def _measure(
    a: Knot, b: Knot, placement: tuple[float, float, float, float], route: Route, heading: F64
) -> dict[str, float | None]:
    """Turn / stretch of the stretch a -> b and their sigmas (pin noise only)."""
    _x0, _y0, psi, _scale = placement
    vx, vy = b.rx - a.rx, b.ry - a.ry  # counted chord, route frame
    r = math.radians(psi)
    px, py = math.cos(r) * vx - math.sin(r) * vy, math.sin(r) * vx + math.cos(r) * vy  # on the map, scale 1
    wx, wy = b.qx - a.qx, b.qy - a.qy  # the player's chord
    dv, dw = math.hypot(vx, vy), math.hypot(wx, wy)
    sig_w = math.sqrt(2.0) * PIN_SIGMA_M  # per axis, both pins
    i0 = int(np.clip(np.searchsorted(route.t_s, a.t), 0, len(route.t_s) - 1))
    i1 = int(np.clip(np.searchsorted(route.t_s, b.t), 0, len(route.t_s) - 1))
    d = np.diff(route.length[i0 : i1 + 1]) if i1 > i0 else np.zeros(0)
    hm = float(np.sum(d * heading[i0:i1]) / np.sum(d)) if len(d) and float(np.sum(d)) > 1e-6 else float(heading[i0])
    out: dict[str, float | None] = {
        "path": float(b.l - a.l), "dv": dv, "dw": dw, "heading": hm, "turn": None, "sig_turn": 180.0,
        "stretch": None, "sig_log": 9.9,
    }  # fmt: skip
    if dv >= 1e-6 and dw >= 1e-6:
        out["stretch"] = dw / dv
        out["sig_log"] = sig_w / dw
    if min(dv, dw) >= MIN_CHORD_M:
        out["turn"] = math.degrees(math.atan2(px * wy - py * wx, px * wx + py * wy))
        out["sig_turn"] = min(180.0, math.degrees(sig_w / dw))
    return out


def _evidence(
    t0: float,
    t1: float,
    ctx: LegContext,
    foreign: list[tuple[float, float, str]],
    route: Route,
    samples: TrackSamples,
    dpc: float,
    own0: float | None = None,
) -> dict[str, Any]:
    """Numbers in the window [t0, t1] (s): what may explain an error there. Capture / input health is judged
    on the stretch itself (from ``own0``): late counts move only what was walked while they were late."""
    o0 = t0 if own0 is None else own0
    span = max(t1 - o0, 1e-6)
    ev: dict[str, Any] = {"window": [round(t0, 2), round(t1, 2)]}
    for kind in ("carried", "hooked", "downed", "in_locker", "dead"):
        s = overlap_s(t0, t1, [(a, b) for a, b, k in foreign if k == kind])
        if s > 0:
            ev[f"{kind}_s"] = round(s, 1)
    other = {k for a, b, k in foreign if min(t1, b) > max(t0, a) and k not in ("carried", "hooked", "downed")}
    if other:
        ev["other_status"] = sorted(other)
    st = overlap_s(o0, t1, ctx.starved)
    if st > 0:
        ev["starved_frac"] = round(st / span, 2)
    sl = overlap_s(o0, t1, ctx.stalls)
    if sl > 0:
        ev["stall_s"] = round(sl, 1)
    i0 = int(np.clip(np.searchsorted(route.t_s, t0), 0, len(route.t_s) - 1))
    i1 = int(np.clip(np.searchsorted(route.t_s, t1), 0, len(route.t_s) - 1))
    if i1 > i0:
        dt = np.diff(route.t_s[i0 : i1 + 1])
        gait = np.asarray(route.gait[i0:i1])
        moving_t = float(np.sum(dt[gait != "idle"]))
        if moving_t > 0:
            ev["gait"] = {
                g: round(float(np.sum(dt[gait == g])) / moving_t, 2)
                for g in ("run", "walk", "crouch", "crawl")
                if float(np.sum(dt[gait == g])) > 0
            }
        keys = samples.keys[i0:i1]
        mv = (keys & 0b1111) != 0
        ctl = (keys & (1 << 7)) != 0
        no_ctl = float(np.sum(dt[~ctl]))
        if no_ctl > 0.5:
            ev["no_camera_control_s"] = round(no_ctl, 1)  # menu / cursor: the keys and the mouse do not count
        if samples.tp is not None and len(samples.tp) == len(samples.t_ms):
            still = mv & ctl & (samples.tp[i0:i1] < 35)
            if float(np.sum(dt[still])) > 0.5:
                ev["pushing_still_s"] = round(float(np.sum(dt[still])), 1)  # keys held, picture still (not counted)
        rate = np.abs(np.diff(samples.yaw[i0 : i1 + 1]).astype(np.float64)) * dpc / np.maximum(dt, 1e-3)
        ev["peak_turn_dps"] = round(float(rate.max()), 0) if len(rate) else 0.0
        fl = float(np.sum(dt[rate > FLICK_DPS]))
        if fl > 0:
            ev["flick_s"] = round(fl, 1)
        ev["counted_turn_deg"] = round(float(np.sum(np.abs(np.diff(samples.yaw[i0 : i1 + 1])))) * dpc, 0)
    acts: dict[str, int] = {}
    for t, k in ctx.acts:
        if t0 <= t <= t1:
            acts[k] = acts.get(k, 0) + 1
    if acts:
        ev["acts"] = acts
    nf = sum(1 for t in ctx.floor_marks if t0 <= t <= t1)
    if nf:
        ev["floor_marks"] = nf
    if ctx.multi_floor:
        ev["multi_floor_map"] = True
    return ev


# =========================================================================== the trial
def counted_heading(route: Route, samples: TrackSamples, dpc: float, statuses: Sequence[tuple[float, str]]) -> F64:
    """Per sample: the counted camera heading (deg, unwrapped), the way ``track.integrate`` counts it."""
    yaw = samples.yaw
    if camera_owner.DROP_CLAMPED_OFFLINE:
        hooked = hooked_series(route.t_s, list(statuses))
        if hooked.any():
            yaw = camera_counts(yaw, hooked)
    return np.asarray(yaw, dtype=np.float64) * dpc


def review_trial(
    route: Route,
    samples: TrackSamples,
    dpc: float,
    stops: Sequence[tuple[float, str]],
    pins: Sequence[Pin],
    placement: tuple[float, float, float, float],
    ctx: LegContext | None = None,
) -> TrialReview:
    """Every stretch between two consecutive moved stops of one placed trial (route at turn rate ``dpc``,
    ``placement`` = (x0, y0, psi, scale) as the player placed it)."""
    ctx = ctx or LegContext()
    stops = [(float(t), str(w)) for t, w in stops]
    bend = Bend(route.t_s, route.x, route.y, route.length, stops, placement, pins)
    labels = _knot_labels(bend, stops)
    pinned = [k for k in bend.knots if k.pinned]
    if len(pinned) < 2 or len(route.t_s) < 2:
        return TrialReview([], None, None, [])
    heading = counted_heading(route, samples, dpc, ctx.statuses)
    end_s = float(route.t_s[-1])
    foreign = labelled_foreign(ctx.statuses, end_s)
    breaks = [(a, b) for a, b, k in foreign if k in FOREIGN_TURN]
    legs: list[LegReview] = []
    seg = 0
    for a, b in pairwise(pinned):
        m = _measure(a, b, placement, route, heading)
        if legs and overlap_s(legs[-1].t1 - 1e-3, a.t + 1e-3, breaks) > 0:
            seg += 1  # a carry / hook between the last stretch and this one: a new counted frame
        win0 = 0.0 if not legs else max(0.0, a.t - PRE_S)
        ev = _evidence(win0, b.t, ctx, foreign, route, samples, dpc, a.t)
        dv, dw = float(m["dv"] or 0.0), float(m["dw"] or 0.0)
        loop = float(m["path"] or 0.0) / max(dv, 1e-6)
        turn, sig_t = m["turn"], float(m["sig_turn"] or 180.0)
        stretch, sig_l = m["stretch"], float(m["sig_log"] or 9.9)
        sure = turn is not None and sig_t <= SURE_TURN_DEG and sig_l <= SURE_LOG_STRETCH and loop <= LOOP_RATIO
        leg = LegReview(
            a.t, b.t, labels.get(a.t, "a stop"), labels.get(b.t, "a stop"), float(m["path"] or 0.0), dv, dw,
            turn, sig_t, None, 180.0, stretch, sig_l, float(m["heading"] or 0.0), sure, evidence=ev, segment=seg,
        )  # fmt: skip
        prev = legs[-1] if legs else None
        if prev is not None and prev.turn_deg is not None and turn is not None and abs(prev.t1 - a.t) < 1e-6:
            leg.turn_prev_deg = wrap180(turn - prev.turn_deg)
            leg.sigma_turn_prev_deg = math.hypot(sig_t, prev.sigma_turn_deg)
            leg.heading_change_deg = leg.heading_mean_deg - prev.heading_mean_deg
        if loop > LOOP_RATIO:
            ev["loop_ratio"] = round(loop, 1)
        legs.append(leg)
    fit = fit_turn_rate(legs)
    for leg in legs:
        _decide(leg, fit)
        leg.text = leg_text(leg)
    return TrialReview(legs, fit, _speed_scale(legs), _gap_turns(legs, fit))


def _clean(leg: LegReview) -> bool:
    ev = leg.evidence
    return (
        leg.sure
        and not any(f"{k}_s" in ev for k in FOREIGN_DIST)
        and float(ev.get("starved_frac", 0.0)) < STARVED_FRAC
        and float(ev.get("stall_s", 0.0)) < STALL_S
        and "floor_marks" not in ev
    )


def fit_turn_rate(legs: Sequence[LegReview]) -> TurnRateFit | None:
    """eps of turn_k = a_segment + eps * heading_k over the clean, sure stretches (Cauchy-reweighted least
    squares, per-segment intercepts: across a carry / hook the counted frame starts again). None when fewer
    than FIT_MIN_LEGS clean stretches or no degree of freedom is left to check the fit."""
    use = [lg for lg in legs if _clean(lg) and lg.turn_deg is not None]
    segs: dict[int, list[LegReview]] = {}
    for lg in use:
        segs.setdefault(lg.segment, []).append(lg)
    segs = {k: v for k, v in segs.items() if len(v) >= 2}
    n = sum(len(v) for v in segs.values())
    dof = n - len(segs) - 1
    if n < FIT_MIN_LEGS or dof < FIT_MIN_DOF:
        return None
    H, T, S, G = [], [], [], []
    seg_ids = list(segs)
    for gi, v in enumerate(segs.values()):
        ref = v[0].turn_deg or 0.0
        for lg in v:
            H.append(lg.heading_mean_deg)
            T.append(ref + wrap180((lg.turn_deg or 0.0) - ref))  # unwrapped within the segment
            S.append(lg.sigma_turn_deg)
            G.append(gi)
    h, t, s, g = np.array(H), np.array(T), np.array(S), np.array(G)
    w0 = 1.0 / s**2
    rob = np.ones_like(w0)
    eps, sxx, res = 0.0, 0.0, np.zeros_like(t)
    for _ in range(8):
        w = w0 * rob
        hc, tc = h.copy(), t.copy()
        for gi in set(G):
            mk = g == gi
            hc[mk] -= np.sum(w[mk] * h[mk]) / np.sum(w[mk])
            tc[mk] -= np.sum(w[mk] * t[mk]) / np.sum(w[mk])
        sxx = float(np.sum(w * hc**2))
        if sxx <= 1e-9:
            return None
        eps = float(np.sum(w * hc * tc) / sxx)
        res = tc - eps * hc
        rob = 1.0 / (1.0 + (res / (FIT_CAUCHY_C * s)) ** 2)
    w = w0 * rob
    icp = {
        seg_ids[gi]: wrap180(float(np.sum(w[g == gi] * (t[g == gi] - eps * h[g == gi])) / np.sum(w[g == gi])))
        for gi in set(G)
    }
    chi2 = float(np.sum(w0 * rob * res**2)) / dof
    sigma = math.sqrt(max(1.0, chi2) / sxx)
    spread = math.sqrt(sxx / float(np.sum(w0 * rob)))
    sig = abs(eps) > FIT_SIG_K * sigma and abs(eps) > FIT_MIN_REL
    return TurnRateFit(eps, sigma, n, dof, sig, spread, icp)


def _speed_scale(legs: Sequence[LegReview]) -> tuple[float, float, int] | None:
    use = [lg for lg in legs if _clean(lg) and lg.stretch]
    if len(use) < 2:
        return None
    ls = np.log([lg.stretch for lg in use])  # type: ignore[misc]
    w = 1.0 / np.array([lg.sigma_log_stretch for lg in use]) ** 2
    mu = float(np.sum(w * ls) / np.sum(w))
    chi2 = float(np.sum(w * (ls - mu) ** 2)) / max(len(use) - 1, 1)
    return math.exp(mu), math.sqrt(max(1.0, chi2) / float(np.sum(w))), len(use)


def _gap_turns(legs: Sequence[LegReview], fit: TurnRateFit | None) -> list[dict[str, Any]]:
    """The direction change between two checked stretches with a carry / hook between them: the size of one
    heading loss (minus what the turn-rate error explains when it is known)."""
    out = []
    for p, q in pairwise(legs):
        if q.segment == p.segment or q.turn_prev_deg is None or not (p.sure and q.sure):
            continue
        d = q.turn_prev_deg
        if fit is not None and fit.significant:
            d = wrap180(d - fit.eps * (q.heading_mean_deg - p.heading_mean_deg))
        kinds = sorted({k[:-2] for k in q.evidence if k.endswith("_s") and k[:-2] in FOREIGN_DIST})
        out.append({"t0": round(p.t1, 2), "kinds": kinds, "turn_deg": round(d, 1),
                    "sigma_deg": round(q.sigma_turn_prev_deg, 1)})  # fmt: skip
    return out


# =========================================================================== the verdict
def _turn_cause(leg: LegReview, fit: TurnRateFit | None) -> str:
    ev = leg.evidence
    if "carried_s" in ev:
        return "carried"
    if "hooked_s" in ev:
        return "hooked"
    if float(ev.get("starved_frac", 0.0)) >= STARVED_FRAC:
        return "starved"
    if float(ev.get("stall_s", 0.0)) >= STALL_S:
        return "input_stall"
    if fit is not None and fit.significant and leg.turn_prev_deg is not None and leg.heading_change_deg is not None:
        expect = fit.eps * leg.heading_change_deg
        if abs(expect) >= 0.5 * TURN_OK_DEG and abs(leg.turn_prev_deg - expect) <= SIG_K * leg.sigma_turn_prev_deg:
            return "turn_rate"
    return "unknown"


def _rate_explains(leg: LegReview, fit: TurnRateFit | None) -> bool:
    """The stretch's whole turn (vs the placement) is what the trial's turn-rate error predicts for it."""
    if fit is None or not fit.significant or leg.turn_deg is None or leg.segment not in fit.intercepts:
        return False
    rate = fit.eps * leg.heading_mean_deg
    resid = wrap180(leg.turn_deg - fit.intercepts[leg.segment] - rate)
    return abs(rate) >= 0.5 * abs(leg.turn_deg) and abs(resid) <= SIG_K * leg.sigma_turn_deg + 0.5 * TURN_OK_DEG


def _stretch_cause(leg: LegReview) -> str:
    ev = leg.evidence
    for k in ("carried", "hooked", "downed"):
        if f"{k}_s" in ev:
            return k
    if float(ev.get("starved_frac", 0.0)) >= STARVED_FRAC:
        return "starved"
    if float(ev.get("stall_s", 0.0)) >= STALL_S:
        return "input_stall"
    if "floor_marks" in ev:
        return "floor"
    return "unknown"


def _decide(leg: LegReview, fit: TurnRateFit | None) -> None:
    if leg.turn_deg is None:
        leg.cause = "too_short"
        return
    # the turn that is THIS stretch's own: the change from the stretch before, else the turn vs the placement
    if leg.turn_prev_deg is not None:
        own, sig = leg.turn_prev_deg, leg.sigma_turn_prev_deg
    else:
        own, sig = leg.turn_deg, leg.sigma_turn_deg
    turn_bad = abs(own) > max(SIG_K * sig, TURN_OK_DEG)
    inherited = (
        not turn_bad
        and leg.turn_prev_deg is not None
        and abs(leg.turn_deg) > max(SIG_K * leg.sigma_turn_deg, TURN_OK_DEG)
    )
    ls = math.log(leg.stretch) if leg.stretch else 0.0
    stretch_bad = abs(ls) > max(SIG_K * leg.sigma_log_stretch, math.log1p(STRETCH_OK))
    leg.turn_cause = _turn_cause(leg, fit) if turn_bad else ("inherited" if inherited else None)
    if leg.turn_cause == "inherited" and _rate_explains(leg, fit):
        leg.turn_cause = "turn_rate"  # small changes that add up: the error grew with every turn
    leg.stretch_cause = _stretch_cause(leg) if stretch_bad else None
    if leg.turn_cause is not None and leg.turn_cause != "inherited":
        leg.cause = leg.turn_cause
    elif leg.stretch_cause is not None:
        leg.cause = leg.stretch_cause
    elif leg.turn_cause == "inherited":
        leg.cause = "inherited"
    else:
        leg.cause = "ok"


_WHY = {
    "carried": "the killer carried you there",
    "hooked": "you were on a hook in between, and the hooked camera does not follow the mouse",
    "downed": "you were crawling there, and the crawl speed is only a guess",
    "starved": "the recording ran too slowly there, so the mouse counts arrived late",
    "input_stall": "the mouse input stalled there",
    "floor": "you changed floor there, and the map is flat",
    "turn_rate": "the mouse turn rate is off, and that adds up over the turns",
}


def leg_text(leg: LegReview) -> str:
    """One short plain sentence for the player."""
    head = f"Between {leg.from_label} and {leg.to_label}"
    if leg.cause == "too_short":
        return f"{head} the walk was too short to tell what went wrong."
    if leg.cause == "ok":
        return f"{head} the counted path was right."
    if leg.cause == "inherited":
        return f"{head} the direction was off by the same amount as before {leg.from_label}: it went wrong earlier."
    parts = []
    if leg.turn_cause not in (None, "inherited"):
        own = leg.turn_prev_deg if leg.turn_prev_deg is not None else leg.turn_deg
        parts.append(f"the direction was off by {abs(own or 0.0):.0f} degrees")
    if leg.stretch_cause is not None and leg.stretch:
        pct = (leg.stretch - 1.0) * 100.0
        parts.append(f"the distance was {abs(pct):.0f} % {'longer' if pct > 0 else 'shorter'} than counted")
    what = " and ".join(parts) or "the path was off"
    if leg.cause == "unknown":
        return f"{head} {what}, and nothing in the recording explains it."
    return f"{head} {what}: {_WHY.get(leg.cause, leg.cause)}."
