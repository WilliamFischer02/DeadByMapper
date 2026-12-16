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
import re
from collections.abc import Callable
from typing import Any

import numpy as np

from ...core.events import MatchState, MatchStateChanged, MotionObserved, PlayerStatusObserved, Role, ServiceHealth
from ...gamelink import game_config
from ...input import turn_prior as tp
from ...localization import yaw_calibration as yc
from ...localization.input_trace import InputTrace
from ..learner import LearnerContext
from ..session import SessionData
from ..store import KnowledgeStore

log = logging.getLogger(__name__)

NAME = "mouse_yaw"
# The settings key (``settings_key``): these two fields since v1, then - round 4 (m10) - the regime
# fields ``turn_prior.REGIME_KEYS`` (mouse smoothing from Input.ini, frame cap). Evidence and knowledge
# written with the old two-field key stay valid: they parse with "?" for the new fields and are found
# by ``turn_prior.find_learned_entry`` / ``select_prior`` as "smoothing / frame cap unknown".
SETTINGS_KEYS = tp.PRIMARY_KEYS
STATIONARY_GUARD_NS = 150_000_000  # a movement key within 150 ms of a frame interval taints it
MIN_WINDOW_COUNTS = 400.0  # |counts| turned inside a stationary window before it gives an estimate
MAX_FOCAL_PAIRS = 240
MIN_SIM = 0.88  # NCC of thumbnails for a 360-degree closure candidate
MIN_CLOSURE_RESPONSE = 0.25
MAX_REL_SIGMA_FOR_USE = 0.08  # "settled": the particle filter's default yaw-scale prior covers the rest
MAX_REL_SIGMA_USABLE = 0.25  # "usable": still far better than the uncalibrated placeholder
# Absolute measurements that disagree are handed out at MAX_REL_SIGMA_USABLE - up to here. Beyond it they
# agree on nothing (the two ends of the plausible range "combine" to 0.044 at 300 %): no value.
MAX_REL_SIGMA_CAPPABLE = 1.0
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
# Whose camera is it? (2026-11-11, round m9). The killer carrying the survivor turns the camera with
# zero mouse counts (heading audit: +139 / +165 deg on Azarov); picking up, dropping, hooking, unhooking
# and lockers move it too. A 360-degree closure or a flow slope is only measured where the camera is the
# player's: HUD status healthy / injured (unknown = no read, kept), at least STATUS_MARGIN_S away from
# any change into or out of another status, and not in the intro fly-by (the game's camera).
CAMERA_OWN_STATUSES = frozenset({"healthy", "injured", "unknown"})
STATUS_MARGIN_S = 5.0  # pickup / drop / hook animations take ~2-3 s, the HUD read lags by up to ~2 s
INTRO_GUARD_S = 10.0  # the intro fly-by "loses" 30-40 deg in its first 8-9 s (heading audit)
# Starved recordings (capture far below 30 fps: the old in-process digest held the interpreter lock):
# mouse counts arrive in bursts up to ~0.9 s late, frames are 1-7 fps apart. Not fit for a turn rate.
STARVED_FPS = 20.0  # a capture.wgc report below this marks the time until the next report as starved
STARVED_SKIP_FRAC = 0.5  # a trial starved for more than half its length is not analysed at all
ROUTE_MAX_STARVED_FRAC = 0.1  # a route-vs-map turn scale needs a clean trial: whole-route fits
# Combination of trials (``combine_trials``): hierarchical model in log(deg/count). Each trial is a
# Student-t measurement with scale hypot(own sigma, tau); tau (the real scatter BETWEEN trials, which
# the formal fit errors do not see: three closures claiming < 1 % disagreed by 11 % on 2026-11-11) is
# marginalised with a half-normal prior. The value is the POSTERIOR MEAN: continuous in every input
# (a weighted median flipped between two modes on one measurement), and the sigma is the posterior sd.
TAU_PRIOR_REL = 0.05  # half-normal scale: the spread seen between the owner's closures (log sd ~0.07)
MIN_ABSOLUTE_FOR_SETTLED = 2  # "settled" needs two absolute measurements (closures / clean route fits)
T_NU = 4.0  # Student-t degrees of freedom: a far-off trial loses its pull (redescending influence)
MU_STEP = 0.0025  # grid step in log(deg/count): 0.25 %, far below any trial's uncertainty
TAU_MAX = 0.4  # largest between-trial scatter considered (40 %)
TAU_STEPS = 81
# A trial with NO status read (HUD not readable) cannot exclude carries / hooks: it is still measured
# (or the learner would starve on such a HUD), its items say ``camera_owner_known: false``, and its
# closures enter the combination with at least this relative sigma and never count toward "settled".
# 10 %: an unnoticed carry / hook biased a closure by -11 % (Ormond 3216-3250 s) and a 40-deg killer
# turn by +12.5 % (bench) - about one sigma, with the Student-t tails for the rest.
UNKNOWN_OWNER_MIN_REL_SIGMA = 0.10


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


def foreign_camera_intervals(
    statuses: list[tuple[int, str]], start_ns: int, end_ns: int, *, margin_s: float = STATUS_MARGIN_S
) -> list[tuple[int, int]]:
    """Time intervals (ns) of one trial in which the camera may NOT be the player's: the intro, every
    stretch with a status outside CAMERA_OWN_STATUSES, and STATUS_MARGIN_S around every change into or
    out of such a status. ``statuses`` are (ts_ns, status) reads in any order. An ``unknown`` read (HUD
    not readable) keeps the last known status. A false read of a few frames only excludes ~2 x margin
    more - the safe side."""
    margin = int(margin_s * 1e9)
    out: list[tuple[int, int]] = [(start_ns, start_ns + int(INTRO_GUARD_S * 1e9))]
    cur, cur_t = "unknown", start_ns
    for t, s in sorted((int(t), str(s)) for t, s in statuses if s and s != "unknown"):
        if s == cur:
            continue
        own_cur, own_new = cur in CAMERA_OWN_STATUSES, s in CAMERA_OWN_STATUSES
        if not own_cur:
            out.append((cur_t - margin, t + margin))  # the whole foreign stretch
        if not (own_cur and own_new):
            out.append((t - margin, t + margin))  # pickup, drop, hook, unhook, locker, ...
        cur, cur_t = s, t
    if cur not in CAMERA_OWN_STATUSES:
        out.append((cur_t - margin, end_ns))
    return merge_intervals(out)


def merge_intervals(iv: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def inside_any(ts: np.ndarray, intervals: list[tuple[int, int]]) -> np.ndarray:
    """Boolean mask: ts (ns) inside any of the (sorted, merged) intervals."""
    ts = np.asarray(ts, dtype=np.int64)
    if not intervals:
        return np.zeros(ts.shape, dtype=bool)
    a = np.array([x for x, _ in intervals], dtype=np.int64)
    b = np.array([y for _, y in intervals], dtype=np.int64)
    k = np.searchsorted(a, ts, side="right") - 1
    return (k >= 0) & (ts <= b[np.clip(k, 0, None)])


def trial_statuses(
    session: SessionData, ctx: LearnerContext | None, start_ns: int, end_ns: int
) -> list[tuple[int, str]]:
    """The player's HUD statuses in a trial: the vision lane's timeline when it has any, else the
    recorded ``PlayerStatusObserved`` events."""
    timeline = ctx.evidence_of("trial_timeline") if ctx is not None else []
    got = [
        (int(it["t_ns"]), str(it["status"]))
        for it in timeline
        if it.get("kind") == "status" and it.get("status") and start_ns <= int(it.get("t_ns", -1)) <= end_ns
    ]
    if got:
        return got
    return [(e.ts_ns, str(e.status)) for e in session.events_of(PlayerStatusObserved, start_ns, end_ns)]


_FPS_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?) fps")


def starved_intervals(session: SessionData, start_ns: int, end_ns: int) -> tuple[list[tuple[int, int]], float]:
    """Stretches of a trial whose capture ran below STARVED_FPS (from the session's own recorded
    ``ServiceHealth capture.wgc`` reports; each report covers the time until the next one), and the
    starved fraction of the trial. A session without reports is not judged (empty, 0.0). A report that
    carries no fps number (attached / waiting for frames, black frames, a callback error) counts as
    starved until the next report: otherwise the previous rate would silently extend over a stall
    (costs ~2 s - one report interval - at a clean attach)."""
    reps: list[tuple[int, float]] = []
    for e in session.events_of(ServiceHealth):
        if e.service != "capture.wgc":
            continue
        m = _FPS_RE.search(e.detail)
        reps.append((e.ts_ns, float(m.group(1)) if m else 0.0))
    reps.sort()
    if not reps or end_ns <= start_ns:
        return [], 0.0
    out: list[tuple[int, int]] = []
    for (t, fps), nxt in zip(reps, [*reps[1:], (None, None)], strict=True):
        t_end = nxt[0] if nxt[0] is not None else t + int(5e9)
        if fps < STARVED_FPS:
            out.append((max(t, start_ns), min(t_end, end_ns)))
    out = merge_intervals([(a, b) for a, b in out if b > a])
    return out, sum(b - a for a, b in out) / (end_ns - start_ns)


def _pools_into(src_key: str, dst_key: str) -> bool:
    """True when a measurement filed under ``src_key`` counts for ``dst_key`` as it is: the same key, or
    a key that says LESS - equal in every field it records, "?" in the others. One way only: an old
    two-field key must not collect the trials of two known, different regimes (frame cap 60 and 120)
    and then be handed out as the tightest entry for either (review 8b)."""
    if src_key == dst_key:
        return True
    src, dst = tp.parse_key(src_key), tp.parse_key(dst_key)
    if src is None or dst is None:
        return False
    if any(src.get(k, tp.UNKNOWN) != dst.get(k, tp.UNKNOWN) for k in tp.PRIMARY_KEYS):
        return False
    return all(src.get(k, tp.UNKNOWN) in (dst.get(k, tp.UNKNOWN), tp.UNKNOWN) for k in tp.REGIME_KEYS)


def settings_key(game_settings: dict[str, str]) -> str:
    """``SurvivorMouseSensitivity=50|FieldOfView=87|MouseSmoothing=default|FrameRateCap=60`` (see
    ``turn_prior.settings_key``)."""
    return tp.settings_key(game_settings)


_STALL_RE = re.compile(r"input stall ([0-9]+) ms")
STALL_REPORT_S = 2.0  # an input.raw report covers the health interval before it (1 s) - generously


def input_stall_intervals(session: SessionData, start_ns: int, end_ns: int) -> list[tuple[int, int]]:
    """Stretches in which mouse counts arrived late (the listener's ``input.raw`` health detail says
    "input stall N ms", input/poll_stats.py): each report excludes the STALL_REPORT_S before it plus the
    stall itself. Counts that arrive late are not lost, but they are paired with the wrong frames.
    Sessions recorded before round 4 have no such reports: nothing is excluded (their evidence is
    unchanged, so the learner version stays)."""
    out: list[tuple[int, int]] = []
    for e in session.events_of(ServiceHealth):
        if e.service != "input.raw":
            continue
        m = _STALL_RE.search(e.detail)
        if not m:
            continue
        a = e.ts_ns - int((STALL_REPORT_S + int(m.group(1)) / 1000.0) * 1e9)
        if e.ts_ns >= start_ns and a <= end_ns:
            out.append((max(a, start_ns), min(e.ts_ns, end_ns)))
    return merge_intervals(out)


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
    exclude: list[tuple[int, int]] | None = None,
) -> tuple[yc.YawCalibration, dict[str, np.ndarray]]:
    """Measure deg/count over one trial. Returns the estimate and per-frame series (for plots).
    ``checkpoint`` is called every CHECKPOINT_FRAMES decoded frames (it may raise DigestInterrupted).
    ``exclude``: sorted, merged ns intervals in which the camera may not be the player's or the
    recording was starved (``foreign_camera_intervals``, ``starved_intervals``); no frame inside them
    is used for the slope, and no closure window spans one."""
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
    if exclude:
        # a frame pair counts only when BOTH frames are outside every excluded interval
        control &= ~inside_any(fts, exclude) & ~inside_any(prev_ts, exclude)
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

    runs = true_runs(stationary)

    # ---- 360-degree closure inside stationary windows (own camera only: see ``exclude``)
    c360_flow = 360.0 / flow_dpc if flow_dpc and flow_dpc > 0 else None
    found: list[dict[str, Any]] = []
    if c360_flow is not None and maps is not None:
        found = find_closures(runs, thumbs, bands, cnt, fts, c360_flow, float(f), maps.phi, tick)
    closures = [float(c["c360"]) for c in found if c.get("accepted")]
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
        closures=found,
    )
    series = {
        "ts": fts, "d_deg": d_deg, "dc": dc, "use": use, "resp": resp, "stationary": stationary,
        "fwd_only": fwd_only, "expand": expand, "shift_px": shift, "consecutive": consecutive,
    }  # fmt: skip
    return cal, series


def true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[a, b) index ranges in which ``mask`` is True."""
    m = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]]).astype(np.int8)
    d = np.flatnonzero(np.diff(m))
    return [(int(a), int(b)) for a, b in zip(d[::2], d[1::2], strict=True)]


def find_closures(
    runs: list[tuple[int, int]],
    thumbs: list[np.ndarray | None],
    bands: dict[int, np.ndarray],
    cnt: np.ndarray,
    fts: np.ndarray,
    c360_guess: float,
    f: float,
    phi: np.ndarray,
    tick: Callable[[], None] | None = None,
) -> list[dict[str, Any]]:
    """360-degree closures inside stationary own-camera windows (``runs``: [a, b) frame index ranges).

    In every window that turned at least 0.6 of ``c360_guess`` counts, each frame p is paired with the
    most similar later frame q whose count difference is 0.6-1.3 x ``c360_guess``; a pair counts when
    the views match (NCC >= MIN_SIM), the view LEFT the start in between, and the cylinder shift between
    the two bands (the residual turn) is measurable. counts per 360 = |dc| x 360 / (360 + residual):
    no flow gain and no parallax factor in it (the residual is converted with the closure itself).

    Returns one record per window that turned enough - accepted or not, so the evidence says what was
    tried: frame times (``a_ns``/``b_ns`` of the window, ``p_ns``/``q_ns`` of the median pair), the
    counts turned, the pair count, the median value and its spread, residual and similarity."""
    tick = tick or (lambda: None)
    out: list[dict[str, Any]] = []
    for a, b in runs:
        tick()
        idx = [t for t in range(a, b) if thumbs[t] is not None]
        if len(idx) < 20:
            continue
        cw = cnt[idx]
        span = float(cw.max() - cw.min())
        if span < 0.6 * c360_guess:
            continue
        desc = np.stack([thumbs[t] for t in idx])  # type: ignore[misc]
        sims = desc @ desc.T
        dcm = cw[None, :] - cw[:, None]
        band_ok = (np.abs(dcm) >= 0.6 * c360_guess) & (np.abs(dcm) <= 1.3 * c360_guess)
        rows: list[tuple[float, int, int, float, float]] = []  # (c360, p, q, residual deg, sim)
        best_sim = -1.0
        why = {"sim": 0, "static": 0, "shift": 0}
        for p in range(len(idx)):
            cand_j = np.flatnonzero(band_ok[p] & (np.arange(len(idx)) > p))
            if cand_j.size == 0:
                continue
            q = int(cand_j[np.argmax(sims[p, cand_j])])
            best_sim = max(best_sim, float(sims[p, q]))
            if sims[p, q] < MIN_SIM:
                why["sim"] += 1
                continue
            # the view must have LEFT the start (no trivially static scene)
            between = sims[p, p + 1 : q]
            if between.size == 0 or float(np.min(between)) > 0.5:
                why["static"] += 1
                continue
            cs = yc.cyl_shift(bands[idx[p]].astype(np.float32), bands[idx[q]].astype(np.float32), phi)
            if not np.isfinite(cs.shift) or cs.response < MIN_CLOSURE_RESPONSE:
                why["shift"] += 1
                continue
            resid_deg = -math.degrees(cs.shift / f)
            sgn = math.copysign(1.0, dcm[p, q])
            if 360.0 + sgn * resid_deg <= 0:
                why["shift"] += 1
                continue
            rows.append((abs(float(dcm[p, q])) * 360.0 / (360.0 + sgn * resid_deg), p, q, resid_deg, float(sims[p, q])))
        rec: dict[str, Any] = {
            "a_ns": int(fts[idx[0]]),
            "b_ns": int(fts[idx[-1]]),
            "turned_counts": round(span, 1),
            "best_sim": round(best_sim, 4),
            "accepted": bool(rows),
            "rejected_pairs": why,
        }
        if rows:
            vals = np.array([r[0] for r in rows])
            med = float(np.median(vals))
            k = int(np.argmin(np.abs(vals - med)))
            _c, p, q, _res, _sim = rows[k]
            q25, q75 = np.percentile(vals, [25, 75])
            rec.update(
                {
                    "c360": round(med, 2),
                    "dpc": round(360.0 / med, 6),
                    "pairs": len(rows),
                    "rel_iqr": round(float(q75 - q25) / med, 5),
                    "p_ns": int(fts[idx[p]]),
                    "q_ns": int(fts[idx[q]]),
                    "first_p_ns": int(fts[idx[min(r[1] for r in rows)]]),
                    "last_q_ns": int(fts[idx[max(r[2] for r in rows)]]),
                    "residual_deg": round(float(np.median([r[3] for r in rows])), 2),
                    "sim": round(float(np.median([r[4] for r in rows])), 4),
                }
            )
        out.append(rec)
    return out


class MouseYawLearner:
    name = NAME
    # 3: no estimate from fragments under MIN_TRIAL_S; implausible values are dropped
    # 4: own camera only (no frame while carried / hooked / downed / in a locker, near a change of those,
    #    or in the intro; no starved stretch), closures stored with times + status context, closure
    #    residual converted without the flow gain, starved trials recorded with ``starved_frac``
    # 5: items say whether the camera's owner was known (``camera_owner_known``); a capture report
    #    without an fps number counts as starved. (Review 7c: both changed what extract stores after 4
    #    had been merged - a digest in between would have kept owner-unknown closures as "current".)
    version = 5
    requires: tuple[str, ...] = ("trial_timeline",)
    never_defer = True  # trial_tracks, leg_review, leg_footage, map_layout and the live app read the SECTION
    needs_media = True
    title = "Mouse turn rate"

    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        if not session.has_video:
            return []
        trace = InputTrace.from_events(session.events)
        gs = session.game_settings
        fov = game_config.field_of_view(gs)  # the one parser (None: unknown or implausible)
        items: list[dict[str, Any]] = []
        t0 = session.events[0].ts_ns if session.events else session.start_ns
        for index, start, end in trial_windows(session, ctx):
            ctx.checkpoint()
            if end - start < int(MIN_TRIAL_S * 1e9):
                continue  # a fragment: too little turning to measure anything
            statuses = trial_statuses(session, ctx, start, end)
            foreign = foreign_camera_intervals(statuses, start, end)
            starved, starved_frac = starved_intervals(session, start, end)
            stalls = input_stall_intervals(session, start, end)
            base = {
                "kind": "yaw_estimate",
                "trial": index,
                "settings": settings_key(gs),
                "fov_setting": fov,
                "trial_s": [round((start - t0) / 1e9, 1), round((end - t0) / 1e9, 1)],
                "starved_frac": round(starved_frac, 3),
                "foreign_s": [[round((a - t0) / 1e9, 1), round((b - t0) / 1e9, 1)] for a, b in foreign],
                # no status read at all: carries / hooks cannot be excluded (only the intro is)
                "camera_owner_known": any(s != "unknown" for _t, s in statuses),
            }
            if starved_frac > STARVED_SKIP_FRAC:
                # kept as a record (route_turn_estimates must know the trial was starved), no value
                items.append({**base, "deg_per_count": None, "method": "none", "notes": ["starved recording"]})
                continue
            cal, _series = analyze_trial_yaw(
                session,
                start,
                end,
                trace,
                fov_setting=fov,
                checkpoint=ctx.checkpoint,
                exclude=merge_intervals([*foreign, *starved, *stalls]),
            )
            if cal.deg_per_count is None or not plausible_dpc(cal.deg_per_count):
                if cal.closures:
                    cl = [_closure_context(c, statuses, t0) for c in cal.closures]
                    items.append({**base, "deg_per_count": None, "method": "none", "closures": cl})
                continue
            item = cal.to_item()
            item.update(base)
            item["closures"] = [_closure_context(c, statuses, t0) for c in cal.closures]
            item.update(motion_flow_slope(session, trace, start, end))
            items.append(item)
        return items

    def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
        return aggregate_yaw(evidence, route_estimates=route_turn_estimates(ctx.store))

    def evaluate(self, evidence: list[dict[str, Any]], knowledge: dict[str, Any]) -> dict[str, float]:
        out: dict[str, float] = {}
        for key, k in knowledge.get("by_settings", {}).items():
            vals = [
                float(e["deg_per_count"])
                for e in evidence
                if e.get("deg_per_count") and _pools_into(str(e.get("settings", "")), key)
            ]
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


CONTEXT_S = 30.0  # status reads stored with a closure: this far either side of its window


def _closure_context(c: dict[str, Any], statuses: list[tuple[int, str]], t0_ns: int) -> dict[str, Any]:
    """A closure record with session-clock times (seconds since the session's first event) and the
    player's status around it: the last read before the window and every read within CONTEXT_S."""
    out = dict(c)
    for k in ("a_ns", "b_ns", "p_ns", "q_ns", "first_p_ns", "last_q_ns"):
        if k in c:
            out[k[:-3] + "_s"] = round((int(c[k]) - t0_ns) / 1e9, 2)
    a, b = int(c["a_ns"]), int(c["b_ns"])
    reads = sorted(statuses)
    before = [s for t, s in reads if t <= a and s != "unknown"]
    out["status"] = before[-1] if before else "unknown"
    pad = int(CONTEXT_S * 1e9)
    out["status_reads"] = [[round((t - t0_ns) / 1e9, 1), s] for t, s in reads if a - pad <= t <= b + pad]
    return out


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
    found = tp.find_learned_entry(store.section(NAME).get("by_settings", {}), game_settings)
    entry = found[1] if found else None
    if not entry or not entry.get("settled"):
        return None
    g = entry.get("motion_flow_gain")
    return float(g) if isinstance(g, int | float) and 0.2 <= float(g) <= 2.0 else None


def route_turn_estimates(store: KnowledgeStore) -> list[dict[str, Any]]:
    """Turn rates the MAP taught: trials whose whole route was confidently batch-aligned to a map
    outline with a sharp turn-scale posterior (map_layout evidence) - an independent measurement of
    deg/count (shape of the route vs. the map), FOV- and parallax-free. ``session`` / ``trial`` say
    which trial it came from (``aggregate_yaw`` drops those of starved recordings)."""
    from ...localization.localizer import UNCALIBRATED_DEG_PER_COUNT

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
        if abs(float(b.get("dpc_base") or 0.0) - UNCALIBRATED_DEG_PER_COUNT) < 1e-6:
            continue  # searched around the uncalibrated placeholder: the real rate was never in its range
        key = settings.get(f"{b.get('_session')}#{b.get('trial')}")
        if key:
            dpc = float(b["dpc"])
            out.append(
                {
                    "settings": key,
                    "dpc": dpc,
                    "sigma": max(ROUTE_SIGMA_INFLATE * ks, ROUTE_MIN_REL) * dpc,
                    "session": b.get("_session"),
                    "trial": b.get("trial"),
                }
            )
    return out


def combine_trials(vals: list[float], sigs: list[float]) -> dict[str, float] | None:
    """Combine absolute per-trial measurements of deg/count (closures, route fits) so that no single
    one can flip the result and the uncertainty includes the disagreement BETWEEN trials.

    Model, in x = log(deg/count): x_i ~ StudentT(nu=T_NU, mu, hypot(s_i, tau)), s_i = relative sigma
    floored at MIN_REL_SIGMA_ONE, tau ~ HalfNormal(TAU_PRIOR_REL), mu flat over DPC_PLAUSIBLE. On a
    FIXED grid (no data-dependent centring): the posterior mean of mu is a smooth function of every
    input, a far-off trial's pull redescends (Student-t), and two tight trials 11 % apart give a
    posterior sd of about half their gap, not their formal 1 %.
    ``rel_sigma`` / ``sigma`` are PREDICTIVE (sd of the mean and the between-trial scatter tau
    together): what the live app needs for a new trial. ``mean_rel_sigma`` is the mean's alone.
    Returns {value, sigma (absolute), rel_sigma, mean_rel_sigma, tau (posterior mean), n} or None."""
    x, s = [], []
    for v, sg in zip(vals, sigs, strict=True):
        if not plausible_dpc(v):
            continue
        rel = sg / v if math.isfinite(sg) and sg > 0 else 0.1
        x.append(math.log(v))
        s.append(max(rel, MIN_REL_SIGMA_ONE))
    if not x:
        return None
    mu = np.arange(math.log(DPC_PLAUSIBLE[0]), math.log(DPC_PLAUSIBLE[1]), MU_STEP)
    tau = np.linspace(0.0, TAU_MAX, TAU_STEPS)
    # one measurement at a time into a (T, M) array (~1.6 MB): memory does not grow with the number
    # of trials ever recorded (the worker aggregates after every session)
    logl = np.zeros((tau.size, mu.size))
    for xi, si in zip(x, s, strict=True):
        sg = np.sqrt(si * si + tau * tau)  # (T,)
        r = (xi - mu[None, :]) / sg[:, None]
        logl += -np.log(sg)[:, None] - 0.5 * (T_NU + 1.0) * np.log1p(r * r / T_NU)
    logl += (-0.5 * (tau / TAU_PRIOR_REL) ** 2)[:, None]
    post = np.exp(logl - logl.max())
    p_mu = post.sum(axis=0)
    p_mu /= p_mu.sum()
    m = float(np.sum(p_mu * mu))
    sd = float(math.sqrt(max(float(np.sum(p_mu * (mu - m) ** 2)), 0.0)))
    p_tau = post.sum(axis=1)
    p_tau /= p_tau.sum()
    tau2 = float(np.sum(p_tau * tau * tau))
    # The number steers the NEXT trial, whose own rate deviates from the mean by tau (the owner's
    # closures scatter between trials, each self-consistent): predictive sd, not the mean's sd.
    # (tau is a Student-t SCALE: the variance of a new trial's deviation is tau^2 nu / (nu - 2))
    pred = math.sqrt(sd * sd + tau2 * T_NU / (T_NU - 2.0))
    value = math.exp(m)
    return {
        "value": value,
        "sigma": value * pred,
        "rel_sigma": pred,
        "mean_rel_sigma": sd,
        "tau": float(np.sum(p_tau * tau)),
        "n": float(len(x)),
    }


def aggregate_yaw(
    evidence: list[dict[str, Any]], route_estimates: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Per settings key.

    ABSOLUTE measurements decide the value: 360-degree closures (camera geometry) and confident
    route-vs-map turn scales (``route_turn_estimates``; not from starved recordings), combined by
    ``combine_trials``. Flow estimates are RELATIVE (the orbit camera's parallax depends on the scenery,
    and the only scale for it is the closures themselves - dividing flow by a parallax factor learned
    from the closures would count the closures again), so they decide only while no absolute
    measurement exists, corrected by the parallax factor if one is known and with an inflated sigma."""
    ratios = [
        float(e["flow_deg_per_count"]) / float(e["closure_deg_per_count"])
        for e in evidence
        if e.get("flow_deg_per_count") and plausible_dpc(e.get("closure_deg_per_count"))
    ]
    parallax = float(np.median(ratios)) if ratios else None
    starved = {
        f"{e.get('_session')}#{e.get('trial')}"
        for e in evidence
        if float(e.get("starved_frac") or 0.0) > ROUTE_MAX_STARVED_FRAC
    }
    by: dict[str, dict[str, Any]] = {}
    keys = sorted({str(e.get("settings", "")) for e in evidence if e.get("kind") == "yaw_estimate"})
    for key in keys:
        # A key pools every measurement made under the same settings as far as anybody knows: its own,
        # and those filed under a key that records less ("?": smoothing / frame cap of the sessions
        # before round 4) - never the other way round (``_pools_into``). Otherwise old and new trials
        # would never be combined and the rate would stop improving across them (review 8). The
        # between-trial scatter of
        # ``combine_trials`` carries what an unrecorded regime may have changed.
        items = [
            e for e in evidence if e.get("kind") == "yaw_estimate" and _pools_into(str(e.get("settings", "")), key)
        ]
        abs_v: list[float] = []
        abs_s: list[float] = []
        settle_trials: set[str] = set()  # distinct session#trial with a camera-owner-known absolute value
        flow_v: list[float] = []
        flow_s: list[float] = []
        n_closure = n_unknown_owner = 0
        rejected = 0
        for e in items:
            if plausible_dpc(e.get("closure_deg_per_count")):
                v = float(e["closure_deg_per_count"])
                sg = float(e.get("closure_sigma") or 0.01 * v)
                # v3 evidence has no field: it was measured without any status gating
                if e.get("camera_owner_known") is True:
                    settle_trials.add(f"{e.get('_session')}#{e.get('trial')}")
                else:
                    sg = max(sg, UNKNOWN_OWNER_MIN_REL_SIGMA * v)
                    n_unknown_owner += 1
                abs_v.append(v)
                abs_s.append(sg)
                n_closure += 1
            elif e.get("closure_deg_per_count") or (
                e.get("flow_deg_per_count") and not plausible_dpc(e.get("flow_deg_per_count"))
            ):
                rejected += 1  # negative, absurdly small or large: a failed measurement, not a turn rate
            elif e.get("flow_deg_per_count"):
                v = float(e["flow_deg_per_count"])
                sg = float(e.get("flow_sigma") or 0.1 * v)
                if parallax:
                    v /= parallax
                    sg = math.hypot(sg / parallax, 0.02 * v)  # parallax factor varies with the scenery
                else:
                    sg = math.hypot(sg, 0.08 * v)  # unknown parallax bias: be honest about it
                flow_v.append(v)
                flow_s.append(sg)
        routes = [
            r
            for r in route_estimates or []
            if _pools_into(str(r.get("settings", "")), key)
            and plausible_dpc(r.get("dpc"))
            and f"{r.get('session')}#{r.get('trial')}" not in starved
        ]
        for r in routes:
            abs_v.append(float(r["dpc"]))
            abs_s.append(float(r["sigma"]))
            settle_trials.add(f"{r.get('session')}#{r.get('trial')}")
        tau = mean_rel = None
        _fv, _fs, flow_outliers = robust_measurements(flow_v, flow_s)
        rejected += flow_outliers
        if abs_v:
            got = combine_trials(abs_v, abs_s)
            comb = (got["value"], got["sigma"]) if got else None
            tau = got["tau"] if got else None
            mean_rel = got["mean_rel_sigma"] if got else None
            n_used = len(abs_v)
        else:
            vals, sigs = _fv, _fs
            comb = yc.combine_estimates(vals, sigs) if vals else None
            n_used = len(vals)
        if comb is not None and not plausible_dpc(comb[0]):
            comb = None
        hf = [float(e["hfov_deg"]) for e in items if e.get("hfov_deg")]
        axes = [e.get("fov_axis") for e in items if e.get("fov_axis")]
        lat = [float(e["latency_ms"]) for e in items if e.get("latency_ms") is not None]
        entry: dict[str, Any] = {
            "deg_per_count": comb[0] if comb else None,
            "sigma": comb[1] if comb else None,
            "trials": sum(1 for e in items if e.get("deg_per_count")),
            "closure_trials": n_closure,
            "route_trials": len(routes),
            "flow_only_trials": len(flow_v),
            "basis": "absolute" if abs_v else ("flow" if flow_v else "none"),
            "tau_rel": tau,
            "mean_rel_sigma": mean_rel,
            "rejected": rejected,
            "hfov_deg": float(np.median(hf)) if hf else None,
            "fov_axis": max(set(axes), key=axes.count) if axes else "",
            "latency_ms": float(np.median(lat)) if lat else None,
        }
        rel = abs(comb[1] / comb[0]) if comb else float("inf")
        entry["rel_sigma_raw"] = rel if math.isfinite(rel) else None
        entry["unknown_owner_closures"] = n_unknown_owner
        entry["settle_trials"] = len(settle_trials)
        # settled = no single TRIAL decides: absolute values from two distinct session#trial whose camera
        # owner was known (a closure and a route fit of one trial are one trial), or - flow only - the
        # old rule
        enough = len(settle_trials) >= MIN_ABSOLUTE_FOR_SETTLED if abs_v else (parallax is not None or n_used >= 3)
        entry["settled"] = bool(rel <= MAX_REL_SIGMA_FOR_USE and enough)
        if comb is not None and abs_v and MAX_REL_SIGMA_USABLE < rel <= MAX_REL_SIGMA_CAPPABLE:
            # Absolute measurements that disagree widely: a value with a wide sigma beats none - without
            # it the app falls back to the uncalibrated placeholder (~2.6x off, out of the localizer's k
            # span). Hand it out at the widest sigma the app accepts; the raw one stays in rel_sigma_raw.
            rel = MAX_REL_SIGMA_USABLE
            entry["sigma"] = comb[0] * rel
            entry["sigma_capped"] = True
        entry["rel_sigma"] = rel if math.isfinite(rel) else None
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
    usable has been learned for them. An entry under an older key that did not record smoothing /
    frame cap counts as learned for these settings (``turn_prior.find_learned_entry``)."""
    found = tp.find_learned_entry(store.section(NAME).get("by_settings", {}), game_settings)
    entry = found[1] if found else None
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
