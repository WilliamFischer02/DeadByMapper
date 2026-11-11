"""Learner: degrees of in-game camera yaw per raw mouse count, from normal play (no calibration ritual).

extract   one ``yaw_estimate`` item per survivor trial with picture (method + quality, see
          localization/yaw_calibration.py for the measurement), keyed by the game settings that
          change the answer (mouse sensitivity, FOV). Only the trial windows of ``trial_timeline``
          are decoded (a 70-minute session with 15 minutes of trials costs 15 minutes of analysis),
          and the frame loops call ``ctx.checkpoint()`` so a starting trial interrupts the work
aggregate robust combination over ALL sessions with the same settings key; 360-degree closures beat
          flow estimates; the flow/closure ratio (orbit-camera parallax) is learned too, so sessions
          without a full turn still contribute once one closure exists
evaluate  agreement between sessions (relative spread) and the claimed uncertainty

The live app reads the result with ``learned_deg_per_count(store, game_settings)``.
"""

from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Callable
from typing import Any

import numpy as np

from ...core.events import MatchState, MatchStateChanged, MotionObserved, Role
from ...localization import yaw_calibration as yc
from ...localization.input_trace import InputTrace
from ..learner import LearnerContext
from ..session import SessionData
from ..store import KnowledgeStore

log = logging.getLogger(__name__)

NAME = "mouse_yaw"
SETTINGS_KEYS = ("SurvivorMouseSensitivity", "FieldOfView")
STATIONARY_GUARD_NS = 150_000_000  # a movement key within 150 ms of a frame interval taints it
MIN_WINDOW_COUNTS = 400.0  # |counts| turned inside a stationary window before it gives an estimate
MAX_FOCAL_PAIRS = 240
MIN_SIM = 0.88  # NCC of thumbnails for a 360-degree closure candidate
MIN_CLOSURE_RESPONSE = 0.25
MAX_REL_SIGMA_FOR_USE = 0.08  # "settled": the particle filter's default yaw-scale prior covers the rest
MAX_REL_SIGMA_USABLE = 0.25  # "usable": still far better than the uncalibrated placeholder
CHECKPOINT_FRAMES = 30  # ~0.2-0.5 s of decoding + flow between ctx.checkpoint() calls
ROUTE_MIN_CONF = 0.75  # map_layout batch alignment confidence before its turn scale counts
ROUTE_MAX_K_SIGMA = 0.03
ROUTE_SIGMA_INFLATE = 1.5  # the k grid posterior is optimistic (correlated route points)
ROUTE_MIN_REL = 0.03
# Sanity of a turn-rate measurement. On 2026-11-10 a 7.5 s trial fragment (the Esc menu had split a
# trial) gave -0.0086 deg/count with a formal sigma of 0.0009; the weighted median followed it, the
# result (-0.012, "settled") was applied live, and a whole trial's route came out as a 400 m drift on a
# 112 m map. Three independent guards, any one of which would have stopped it:
MIN_TRIAL_S = 45.0  # a shorter stretch of play gives no estimate at all
DPC_PLAUSIBLE = (0.002, 1.0)  # deg per mouse count a real mouse / sensitivity can produce; never <= 0
MIN_REL_SIGMA_ONE = 0.03  # no single trial pins the rate better than this: formal fit errors are optimistic
OUTLIER_FACTOR = 2.0  # with three or more measurements, one this far from their median is a failure
MAX_WEIGHT_SHARE = 0.45  # ... and none may carry more of the total weight than this (no lone decider)


def plausible_dpc(value: Any) -> bool:
    """A deg-per-count value a real setup can have (positive, finite, inside DPC_PLAUSIBLE)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and DPC_PLAUSIBLE[0] <= v <= DPC_PLAUSIBLE[1]


def robust_measurements(vals: list[float], sigs: list[float]) -> tuple[list[float], list[float], int]:
    """Measurements fit to be combined: outliers against the plain median dropped (three or more),
    every sigma floored at MIN_REL_SIGMA_ONE of its value, and no single weight (1 / sigma^2) above
    MAX_WEIGHT_SHARE of the total. Returns (values, sigmas, number dropped). The weighted median that
    follows can then never be decided by one measurement alone."""
    dropped = 0
    if len(vals) >= 3:
        med = float(np.median(vals))
        keep = [med / OUTLIER_FACTOR <= v <= med * OUTLIER_FACTOR for v in vals]
        dropped = keep.count(False)
        vals = [v for v, k in zip(vals, keep, strict=True) if k]
        sigs = [s for s, k in zip(sigs, keep, strict=True) if k]
    sigs = [
        max(s, MIN_REL_SIGMA_ONE * v) if math.isfinite(s) and s > 0 else 0.1 * v
        for v, s in zip(vals, sigs, strict=True)
    ]
    if len(vals) >= 2:
        w = [1.0 / (s * s) for s in sigs]
        for _ in range(len(w)):
            i = max(range(len(w)), key=w.__getitem__)
            rest = sum(w) - w[i]
            cap = MAX_WEIGHT_SHARE / (1.0 - MAX_WEIGHT_SHARE) * rest
            if w[i] <= cap * (1.0 + 1e-9):
                break
            w[i] = cap
        sigs = [1.0 / math.sqrt(x) for x in w]
    return vals, sigs, dropped


def settings_key(game_settings: dict[str, str]) -> str:
    return "|".join(f"{k}={game_settings.get(k, '?')}" for k in SETTINGS_KEYS)


def trial_windows(session: SessionData, ctx: LearnerContext | None) -> list[tuple[int, int, int]]:
    """(index, start_ns, end_ns) of survivor trials: the vision lane's timeline when it exists,
    else the recorded match states."""
    out: list[tuple[int, int, int]] = []
    timeline = ctx.evidence_of("trial_timeline") if ctx is not None else []
    for it in timeline:
        if it.get("kind") == "trial" and it.get("role", "survivor") == "survivor":
            out.append((int(it.get("index", len(out))), int(it["start_ns"]), int(it["end_ns"])))
    if out:
        return out
    roles = [(e.ts_ns, e.role) for e in session.events_of(MatchStateChanged) if e.state == MatchState.IN_MATCH]
    for t in session.trials:
        role = next((r for ts, r in roles if abs(ts - t.start_ns) < 1_000_000), Role.UNKNOWN)
        if role != Role.KILLER:
            out.append((t.index, t.start_ns, t.end_ns))
    return out


def _frames_in(session: SessionData, start_ns: int, end_ns: int) -> list[tuple[int, int]]:
    return [(k, ts) for k, (_s, _i, ts) in enumerate(session.frames_index) if start_ns <= ts <= end_ns]


def analyze_trial_yaw(
    session: SessionData,
    start_ns: int,
    end_ns: int,
    trace: InputTrace,
    *,
    fov_setting: float | None = None,
    progress: Callable[[str], None] | None = None,
    checkpoint: Callable[[], None] | None = None,
) -> tuple[yc.YawCalibration, dict[str, np.ndarray]]:
    """Measure deg/count over one trial. Returns the estimate and per-frame series (for plots).
    ``checkpoint`` is called every CHECKPOINT_FRAMES decoded frames (it may raise DigestInterrupted)."""
    import cv2

    cv2.setNumThreads(1)
    say = progress or (lambda _m: None)
    tick = checkpoint or (lambda: None)
    frames = _frames_in(session, start_ns, end_ns)
    empty = yc.YawCalibration(None, None, "none")
    if len(frames) < 50 or len(trace) == 0:
        empty.notes.append("too few frames or no input in this trial")
        return empty, {}
    ks = np.array([k for k, _ in frames])
    fts = np.array([ts for _, ts in frames], dtype=np.int64)
    consecutive = np.diff(ks, prepend=ks[0] - 1) == 1
    prev_ts = np.concatenate([[fts[0]], fts[:-1]])
    control = trace.control[np.clip(trace.index_at(fts), 0, None)] & consecutive
    stationary = ~trace.moving_between(prev_ts - STATIONARY_GUARD_NS, fts) & control
    # running straight ahead: forward translation is a radial expansion that cancels in the strip median
    fwd_only = ~stationary & ~trace.any_between(trace.strafing, prev_ts - STATIONARY_GUARD_NS, fts) & control
    calib = stationary | fwd_only
    dc0 = np.diff(trace.yaw_at(fts), prepend=trace.yaw_at(fts[:1]))

    # ---- pass 1: focal length from moderate turns (no prior needed for these)
    cand = np.flatnonzero(calib & (np.abs(dc0) > 0))
    if cand.size:
        mags = np.abs(dc0[cand])
        lo, hi = np.percentile(mags, [30, 80])
        cand = cand[(mags >= lo) & (mags <= hi)]
        if cand.size > MAX_FOCAL_PAIRS:
            cand = cand[np.linspace(0, cand.size - 1, MAX_FOCAL_PAIRS).astype(int)]
    want = set(cand.tolist())
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    pair_dc: list[float] = []
    if want:
        need = sorted(want | {i - 1 for i in want})
        grays: dict[int, np.ndarray] = {}
        for n_read, i in enumerate(need):
            if n_read % CHECKPOINT_FRAMES == 0:
                tick()
            img = session.read_frame(int(ks[i]))
            if img is not None:
                grays[i] = yc.prepare_gray(img).astype(np.uint8)
        for i in sorted(want):
            if i in grays and i - 1 in grays:
                pairs.append((grays[i - 1].astype(np.float32), grays[i].astype(np.float32)))
                pair_dc.append(float(dc0[i]))
        del grays
    say(f"focal pairs: {len(pairs)}")
    f_data, _trace_f = yc.solve_focal(pairs)
    notes: list[str] = []
    try:
        aspect = float(session.game_settings["ResolutionSizeY"]) / float(session.game_settings["ResolutionSizeX"])
    except (KeyError, ValueError, ZeroDivisionError):
        aspect = 9 / 16
    h_px = round(yc.WORK_WIDTH * aspect)
    axis = yc.fov_axis(f_data, yc.WORK_WIDTH, h_px, fov_setting) if (f_data and fov_setting) else ""
    if f_data is not None and axis and fov_setting:
        # The data decides WHICH axis the setting describes; the setting then gives the exact focal
        # length (flow deg/count scales with 1/f, and the data-only focal estimate is parallax-noisy).
        f = (
            yc.focal_from_hfov(fov_setting, yc.WORK_WIDTH)
            if axis == "horizontal"
            else h_px / 2.0 / math.tan(math.radians(fov_setting) / 2.0)
        )
        hf_data = yc.hfov_deg(f_data, yc.WORK_WIDTH)
        notes.append(
            f"measured focal {f_data:.0f} px (hfov {hf_data:.1f} deg) -> FOV setting is {axis}; using the setting"
        )
    elif f_data is not None:
        f = f_data
        notes.append("measured focal length matches neither reading of the FOV setting; using the measurement")
    elif fov_setting is not None:
        f = yc.focal_from_hfov(fov_setting, yc.WORK_WIDTH)
        notes.append("focal length not identifiable from this trial; ASSUMED the FOV setting is horizontal")
    else:
        empty.notes.append("focal length not identifiable (no textured turns)")
        return empty, {}
    # initial deg/count from small, well-measured turns: only used to centre pass 2's search windows
    dpc0 = float("nan")
    if pairs:
        h, w = pairs[0][0].shape
        maps0 = yc.cylindrical_maps(float(f), w, h)
        xs, ys = [], []
        for (a, b), dcp in zip(pairs, pair_dc, strict=True):
            cs = yc.cyl_shift(yc.to_cylinder(a, maps0), yc.to_cylinder(b, maps0), maps0.phi)
            if np.isfinite(cs.shift) and cs.response > 0.3 and 3.0 < abs(cs.shift) < 40.0:
                xs.append(dcp)
                ys.append(-math.degrees(cs.shift / f))
        if len(xs) >= 10:
            dpc0 = yc.ratio_slope(np.array(xs), np.array(ys), min_abs_x=3.0)
    del pairs
    say(f"focal {f:.1f} px -> hfov {yc.hfov_deg(f, yc.WORK_WIDTH):.1f} deg; initial {dpc0:.4f} deg/count")

    # ---- pass 2: yaw shift of every frame pair (search centred on the count prior) + closure thumbnails
    n = len(frames)
    shift = np.full(n, np.nan)
    resp = np.zeros(n)
    expand = np.full(n, np.nan)
    thumbs: list[np.ndarray | None] = [None] * n
    bands: dict[int, np.ndarray] = {}
    maps = None
    prev_c = None
    for i, (k, _ts) in enumerate(frames):
        if i % CHECKPOINT_FRAMES == 0:
            tick()
        img = session.read_frame(int(k))
        if img is None:
            prev_c = None
            continue
        g = yc.prepare_gray(img)
        if maps is None:
            maps = yc.cylindrical_maps(float(f), g.shape[1], g.shape[0])
        c = yc.to_cylinder(g, maps)
        if prev_c is not None and consecutive[i]:
            prior = -math.radians(dc0[i] * dpc0) * f if math.isfinite(dpc0) else None
            cs = yc.cyl_shift(prev_c, c, maps.phi, prior_px=prior)
            shift[i], resp[i] = cs.shift, cs.response
            expand[i] = yc.expansion(cs.strip_phi, cs.strip_shift)
        if stationary[i]:
            thumbs[i] = yc.closure_descriptor(c)
            bands[i] = c.astype(np.float16)
        prev_c = c
        if i % 1500 == 0:
            say(f"frames {i}/{n}")
    d_deg = -np.degrees(shift / f)
    band_w = maps.mapx.shape[1] if maps is not None else yc.WORK_WIDTH
    measurable = np.abs(shift) < 0.6 * band_w

    # ---- latency + robust slope
    valid = calib & np.isfinite(d_deg) & (resp >= 0.15) & measurable
    lat, corr = yc.best_latency(fts, d_deg, valid, trace.ts, trace.yaw)
    cnt = trace.yaw_at(fts - int(lat * 1e6))
    dc = np.diff(cnt, prepend=cnt[0])
    use = valid & (np.abs(dc) >= 2)
    if use.sum() < 30:
        empty.notes.append("too few turning frames")
        return empty, {}
    slope = yc.ratio_slope(dc[use], d_deg[use])
    _hub, scale = yc.robust_slope(dc[use], d_deg[use])
    s_stat = yc.ratio_slope(dc[use & stationary], d_deg[use & stationary])
    s_fwd = yc.ratio_slope(dc[use & fwd_only], d_deg[use & fwd_only])

    # 20-s blocks of the trial = independent-ish estimates -> honest uncertainty
    win_est: list[float] = []
    block = ((fts - fts[0]) // int(20e9)).astype(np.int64)
    for bk in np.unique(block):
        m = use & (block == bk)
        if np.abs(dc[m]).sum() >= MIN_WINDOW_COUNTS and m.sum() >= 10:
            s = yc.ratio_slope(dc[m], d_deg[m])
            if np.isfinite(s) and s > 0:
                win_est.append(float(s))
    comb = yc.combine_estimates(win_est) if len(win_est) >= 3 else None
    flow_dpc, flow_sig = comb if comb else (slope, abs(slope) * 0.1)

    # linearity: slope by turn rate (mouse acceleration would make it rise with rate)
    dt = np.diff(fts, prepend=fts[0]) / 1e9
    rate = np.where(dt > 0, np.abs(dc) / np.maximum(dt, 1e-3), 0.0)
    bins: list[tuple[float, float, int]] = []
    r_use = rate[use]
    if r_use.size >= 60:
        edges = np.percentile(r_use, [0, 20, 40, 60, 80, 100])
        for lo_e, hi_e in itertools.pairwise(edges):
            m = use & (rate >= lo_e) & (rate <= hi_e)
            if m.sum() >= 15:
                s = yc.ratio_slope(dc[m], d_deg[m], min_abs_x=2.0)
                bins.append((float(np.median(rate[m])), float(s), int(m.sum())))
    n_stat, n_fwd = int((use & stationary).sum()), int((use & fwd_only).sum())
    notes.append(f"stationary-only {s_stat:.5f} (n={n_stat}), forward-only {s_fwd:.5f} (n={n_fwd})")
    if len(bins) >= 3:
        # The per-frame gain falls with turn speed on real data (camera smoothing or a turn-rate cap -
        # unresolved). Until resolved, the spread is a systematic uncertainty, not noise to average away.
        spread = max(b[1] for b in bins) - min(b[1] for b in bins)
        flow_sig = math.hypot(flow_sig, 0.25 * spread)
        if spread > 0.2 * flow_dpc:
            lo_b, hi_b = min(b[1] for b in bins), max(b[1] for b in bins)
            notes.append(
                f"gain depends on turn speed ({lo_b:.4f}..{hi_b:.4f} deg/count): smoothing or rate cap, unresolved"
            )

    runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if stationary[i]:
            j = i
            while j + 1 < n and stationary[j + 1]:
                j += 1
            runs.append((i, j + 1))
            i = j + 1
        else:
            i += 1

    # ---- 360-degree closure inside stationary windows
    c360_flow = 360.0 / flow_dpc if flow_dpc and flow_dpc > 0 else None
    closures: list[float] = []
    if c360_flow is not None:
        for a, b in runs:
            tick()
            idx = [t for t in range(a, b) if thumbs[t] is not None]
            if len(idx) < 20:
                continue
            cw = cnt[idx]
            if cw.max() - cw.min() < 0.6 * c360_flow:
                continue
            desc = np.stack([thumbs[t] for t in idx])  # type: ignore[misc]
            sims = desc @ desc.T
            dcm = cw[None, :] - cw[:, None]
            band_ok = (np.abs(dcm) >= 0.6 * c360_flow) & (np.abs(dcm) <= 1.3 * c360_flow)
            est_w: list[float] = []
            for p in range(len(idx)):
                cand_j = np.flatnonzero(band_ok[p] & (np.arange(len(idx)) > p))
                if cand_j.size == 0:
                    continue
                q = int(cand_j[np.argmax(sims[p, cand_j])])
                if sims[p, q] < MIN_SIM:
                    continue
                # the view must have LEFT the start (no trivially static scene)
                between = sims[p, p + 1 : q]
                if between.size == 0 or float(np.min(between)) > 0.5:
                    continue
                cs = yc.cyl_shift(bands[idx[p]].astype(np.float32), bands[idx[q]].astype(np.float32), maps.phi)  # type: ignore[union-attr]
                if not np.isfinite(cs.shift) or cs.response < MIN_CLOSURE_RESPONSE:
                    continue
                resid_deg = -math.degrees(cs.shift / f)
                c360 = abs(dcm[p, q]) - math.copysign(1.0, dcm[p, q]) * resid_deg / flow_dpc
                est_w.append(c360)
            if est_w:
                closures.append(float(np.median(est_w)))
    closure_dpc = closure_sig = None
    if closures:
        vals = [360.0 / c for c in closures]
        cc = yc.combine_estimates(vals)
        if cc is not None:
            closure_dpc, closure_sig = cc
            if len(vals) == 1:  # one loop: uncertainty = residual alignment error of ~1 deg per turn
                closure_sig = closure_dpc * (1.0 / 360.0 + 0.003)

    method = "closure" if closure_dpc is not None else "flow"
    best = closure_dpc if closure_dpc is not None else flow_dpc
    best_sig = closure_sig if closure_dpc is not None else flow_sig
    if method == "flow":
        notes.append("flow only: may under-read yaw on near scenery (orbit-camera parallax)")
    hf = yc.hfov_deg(f_data, yc.WORK_WIDTH) if f_data else None
    cal = yc.YawCalibration(
        deg_per_count=best,
        sigma=best_sig,
        method=method,
        flow_deg_per_count=flow_dpc,
        flow_sigma=flow_sig,
        closure_deg_per_count=closure_dpc,
        closure_sigma=closure_sig,
        closure_n=len(closures),
        focal_px=f_data,
        hfov_deg=hf,
        fov_axis=axis,
        latency_ms=lat,
        corr=corr,
        frames_used=int(use.sum()),
        windows_used=len(win_est),
        window_estimates=win_est,
        rate_bins=bins,
        notes=[*notes, f"global slope {slope:.5f} deg/count, residual scale {scale:.3f} deg/frame"],
    )
    series = {
        "ts": fts, "d_deg": d_deg, "dc": dc, "use": use, "resp": resp, "stationary": stationary,
        "fwd_only": fwd_only, "expand": expand, "shift_px": shift, "consecutive": consecutive,
    }  # fmt: skip
    return cal, series


class MouseYawLearner:
    name = NAME
    version = 3  # 3: no estimate from fragments under MIN_TRIAL_S; implausible values are dropped
    requires: tuple[str, ...] = ("trial_timeline",)
    needs_media = True
    title = "Mouse turn rate"

    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        if not session.has_video:
            return []
        trace = InputTrace.from_events(session.events)
        gs = session.game_settings
        try:
            fov = float(gs.get("FieldOfView", "nan"))
        except ValueError:
            fov = float("nan")
        items: list[dict[str, Any]] = []
        for index, start, end in trial_windows(session, ctx):
            ctx.checkpoint()
            if end - start < int(MIN_TRIAL_S * 1e9):
                continue  # a fragment: too little turning to measure anything
            cal, _series = analyze_trial_yaw(
                session,
                start,
                end,
                trace,
                fov_setting=fov if math.isfinite(fov) else None,
                checkpoint=ctx.checkpoint,
            )
            if cal.deg_per_count is None or not plausible_dpc(cal.deg_per_count):
                continue
            item = cal.to_item()
            item.update(
                {"trial": index, "settings": settings_key(gs), "fov_setting": fov if math.isfinite(fov) else None}
            )
            item.update(motion_flow_slope(session, trace, start, end))
            items.append(item)
        return items

    def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
        return aggregate_yaw(evidence, route_estimates=route_turn_estimates(ctx.store))

    def evaluate(self, evidence: list[dict[str, Any]], knowledge: dict[str, Any]) -> dict[str, float]:
        out: dict[str, float] = {}
        for key, k in knowledge.get("by_settings", {}).items():
            vals = [float(e["deg_per_count"]) for e in evidence if e.get("settings") == key and e.get("deg_per_count")]
            if len(vals) >= 2 and k.get("deg_per_count"):
                out[f"{key}:rel_spread"] = float(np.std(vals) / k["deg_per_count"])
            if k.get("deg_per_count") and k.get("sigma"):
                out[f"{key}:rel_sigma"] = float(k["sigma"] / k["deg_per_count"])
            out[f"{key}:trials"] = float(k.get("trials", 0))
        return out

    def describe(self, knowledge: dict[str, Any]) -> list[str]:
        lines = []
        for k in knowledge.get("by_settings", {}).values():
            if not k.get("deg_per_count"):
                continue
            n = int(k.get("trials", 0))
            sure = "settled" if k.get("settled") else "still uncertain"
            lines.append(f"Mouse turn rate: learned from {n} trial{'s' if n != 1 else ''} ({sure})")
        return lines

    def level(self, knowledge: dict[str, Any]) -> float:
        best = 0.0
        for k in knowledge.get("by_settings", {}).values():
            rel = (k.get("sigma") or 1.0) / max(k.get("deg_per_count") or 1e-9, 1e-9)
            best = max(best, float(min(1.0, max(0.0, 1.0 - rel / 0.3))))  # 30 % rel. sigma = empty meter
        return best


def motion_flow_slope(session: SessionData, trace: InputTrace, start_ns: int, end_ns: int) -> dict[str, Any]:
    """How the LIVE optical flow (``MotionObserved.yaw_rate_dps``, vision lane) reads camera yaw per
    mouse count in this trial: a robust slope of its yaw rate vs. the count rate. Divided by the
    settled deg/count it is the flow's gain, which the localizer needs before it may use flow yaw
    (``learned_flow_gain``). Empty when the session has no flow yaw."""
    ev = [e for e in session.events_of(MotionObserved, start_ns, end_ns) if e.yaw_rate_dps is not None]
    if len(ev) < 50 or len(trace) == 0:
        return {}
    ts = np.array([e.ts_ns for e in ev], dtype=np.int64)
    m = np.array([float(e.yaw_rate_dps) for e in ev])  # type: ignore[arg-type]
    q = np.array([e.quality for e in ev])
    counts = trace.yaw_at(ts)
    dt = np.diff(ts) / 1e9
    c = np.diff(counts) / np.where(dt > 0, dt, np.inf)  # counts per second over each frame interval
    mm, qq = m[1:], q[1:]
    use = (dt > 0) & (dt < 0.5) & (qq >= 0.5) & (np.abs(c) > 0) & (np.abs(mm) >= 25.0) & (np.abs(mm) <= 300.0)
    if use.sum() < 30:
        return {}
    slope = yc.ratio_slope(c[use], mm[use])
    if not np.isfinite(slope) or slope <= 0:
        return {}
    return {"motion_flow_dpc": float(slope), "motion_flow_n": int(use.sum())}


def learned_flow_gain(store: KnowledgeStore, game_settings: dict[str, str]) -> float | None:
    """The live optical flow's yaw gain (flow yaw / true yaw) for these settings, once both the flow
    slope and a SETTLED deg/count are known; None otherwise (then the localizer ignores flow yaw)."""
    entry = store.section(NAME).get("by_settings", {}).get(settings_key(game_settings))
    if not entry or not entry.get("settled"):
        return None
    g = entry.get("motion_flow_gain")
    return float(g) if isinstance(g, int | float) and 0.2 <= float(g) <= 2.0 else None


def route_turn_estimates(store: KnowledgeStore) -> list[dict[str, Any]]:
    """Turn rates the MAP taught: trials whose whole route was confidently batch-aligned to a map
    outline with a sharp turn-scale posterior (map_layout evidence) - an independent measurement of
    deg/count (shape of the route vs. the map), FOV- and parallax-free."""
    settings = {
        f"{t.get('_session')}#{t.get('trial')}": t.get("settings", "")
        for t in store.evidence("trial_tracks")
        if t.get("kind") == "track"
    }
    out = []
    for b in store.evidence("map_layout"):
        if b.get("kind") != "batch" or float(b.get("conf", 0.0)) < ROUTE_MIN_CONF:
            continue
        ks = float(b.get("k_sigma", 1.0))
        if ks > ROUTE_MAX_K_SIGMA or not b.get("dpc"):
            continue
        key = settings.get(f"{b.get('_session')}#{b.get('trial')}")
        if key:
            dpc = float(b["dpc"])
            out.append({"settings": key, "dpc": dpc, "sigma": max(ROUTE_SIGMA_INFLATE * ks, ROUTE_MIN_REL) * dpc})
    return out


def aggregate_yaw(
    evidence: list[dict[str, Any]], route_estimates: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Per settings key: closure estimates win; flow estimates are corrected by the learned
    parallax factor (median flow/closure ratio over trials that had both); confident route-vs-map
    turn scales (``route_turn_estimates``) count as independent measurements."""
    ratios = [
        float(e["flow_deg_per_count"]) / float(e["closure_deg_per_count"])
        for e in evidence
        if e.get("flow_deg_per_count") and e.get("closure_deg_per_count")
    ]
    parallax = float(np.median(ratios)) if ratios else None
    by: dict[str, dict[str, Any]] = {}
    keys = sorted({str(e.get("settings", "")) for e in evidence if e.get("kind") == "yaw_estimate"})
    for key in keys:
        items = [e for e in evidence if e.get("kind") == "yaw_estimate" and e.get("settings") == key]
        vals: list[float] = []
        sigs: list[float] = []
        n_closure = 0
        rejected = 0
        for e in items:
            if plausible_dpc(e.get("closure_deg_per_count")):
                vals.append(float(e["closure_deg_per_count"]))
                sigs.append(float(e.get("closure_sigma") or 0.01 * float(e["closure_deg_per_count"])))
                n_closure += 1
            elif e.get("closure_deg_per_count") or (
                e.get("flow_deg_per_count") and not plausible_dpc(e.get("flow_deg_per_count"))
            ):
                rejected += 1  # negative, absurdly small or large: a failed measurement, not a turn rate
            elif e.get("flow_deg_per_count"):
                v = float(e["flow_deg_per_count"])
                s = float(e.get("flow_sigma") or 0.1 * v)
                if parallax:
                    v /= parallax
                    s = math.hypot(s / parallax, 0.02 * v)  # parallax factor varies with the scenery
                else:
                    s = math.hypot(s, 0.08 * v)  # unknown parallax bias: be honest about it
                vals.append(v)
                sigs.append(s)
        routes = [r for r in route_estimates or [] if r.get("settings") == key and plausible_dpc(r.get("dpc"))]
        for r in routes:
            vals.append(float(r["dpc"]))
            sigs.append(float(r["sigma"]))
        vals, sigs, outliers = robust_measurements(vals, sigs)
        rejected += outliers
        comb = yc.combine_estimates(vals, sigs) if vals else None
        if comb is not None and not plausible_dpc(comb[0]):
            comb = None
        hf = [float(e["hfov_deg"]) for e in items if e.get("hfov_deg")]
        axes = [e.get("fov_axis") for e in items if e.get("fov_axis")]
        lat = [float(e["latency_ms"]) for e in items if e.get("latency_ms") is not None]
        entry: dict[str, Any] = {
            "deg_per_count": comb[0] if comb else None,
            "sigma": comb[1] if comb else None,
            "trials": len(items),
            "closure_trials": n_closure,
            "route_trials": len(routes),
            "rejected": rejected,
            "hfov_deg": float(np.median(hf)) if hf else None,
            "fov_axis": max(set(axes), key=axes.count) if axes else "",
            "latency_ms": float(np.median(lat)) if lat else None,
        }
        rel = abs(comb[1] / comb[0]) if comb else float("inf")
        entry["rel_sigma"] = rel if math.isfinite(rel) else None
        entry["settled"] = bool(
            rel <= MAX_REL_SIGMA_FOR_USE and (n_closure > 0 or parallax is not None or len(vals) >= 3)
        )
        entry["usable"] = bool(rel <= MAX_REL_SIGMA_USABLE)
        flows = [float(e["motion_flow_dpc"]) for e in items if plausible_dpc(e.get("motion_flow_dpc"))]
        entry["motion_flow_gain"] = (
            float(np.median(flows)) / float(entry["deg_per_count"]) if flows and entry["deg_per_count"] else None
        )
        entry["motion_flow_trials"] = len(flows)
        by[key] = entry
    return {"by_settings": by, "parallax_factor": parallax, "parallax_trials": len(ratios)}


def learned_yaw(store: KnowledgeStore, game_settings: dict[str, str]) -> tuple[float, float, bool] | None:
    """(deg/count, relative 1-sigma, settled) for the current game settings, or None when nothing
    usable has been learned for them."""
    entry = store.section(NAME).get("by_settings", {}).get(settings_key(game_settings))
    if not entry or not entry.get("usable") or not plausible_dpc(entry.get("deg_per_count")):
        return None  # also knowledge written by an older build: never hand out an impossible rate
    rel = entry.get("rel_sigma")
    if not isinstance(rel, int | float) or not 0.0 < float(rel) <= MAX_REL_SIGMA_USABLE:
        return None
    return (
        float(entry["deg_per_count"]),
        float(rel),
        bool(entry.get("settled")),
    )


def learned_deg_per_count(store: KnowledgeStore, game_settings: dict[str, str]) -> float | None:
    """Learned deg/count for the player's current game settings, or None while nothing usable exists.

    Pass ``learned_yaw(...)[1]`` as the Localizer's ``deg_per_count_rel_sigma`` so the per-particle
    yaw scale ``k`` spans the remaining uncertainty."""
    got = learned_yaw(store, game_settings)
    return got[0] if got else None


LEARNERS = [MouseYawLearner()]
