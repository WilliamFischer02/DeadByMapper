"""Cross-trial links: "this stretch of trial A and that stretch of trial B are the same physical place" (M15, lane
links). Offline research code: NOT wired, no learner, nothing written to disk. Lane ``atlas`` joins trials of one map
with these links; docs/research/2026-12-16/cross_trial_links.md holds the measured numbers.

Why groups and not single matches (landmarks lane, docs/research/2026-12-16/landmarks.md on branch m14/landmarks):
lockers, bark and wall textures verify between ANY two trials, and indoor maps repeat their own walls. A single
verified picture pair says "this looks the same", not "this is the same place". A GROUP of two or more matches
between the same two stretches is believable when the walking between them agrees: the dead-reckoned displacement in
trial A and in trial B has the same length, and the turn that maps B's route frame onto A's is the same whether it
is read from the displacement directions or from each match's own heading (counted heading + the picture's yaw
between the two views). Repeated textures give matches whose geometry is random and fail that test; a real place
passes it.

Conventions (core/geometry.py): metres, x right, y DOWN, heading 0 = up, clockwise. Each trial has its own route
frame (dead reckoning). A link carries the rigid transform that maps a point of B's route frame (its segment) into
A's: ``p_A = R(turn) p_B + shift``, R = [[cos, -sin], [sin, cos]] - a positive turn is clockwise, like a heading
(a heading h in B is h + turn in A). Positions are the CHARACTER's (the route); the third-person camera sits about
``camera_back_m`` behind it (GUESS 2.5 m, the odometry lane's value), which matters when the two views of a place
look in different directions.

Privacy: only keypoints and descriptors of the player's own trial picture (HUD, name column and own character
masked by the caller) enter :func:`two_view`; nothing is kept here.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

RATIO = 0.85
RANSAC_PX = 1.5  # at 640 px width


def wrap_deg(d: float) -> float:
    return (d + 180.0) % 360.0 - 180.0


def heading_of(dx: float, dy: float) -> float:
    """Direction of a vector (x right, y down) as a heading: 0 = up, clockwise."""
    return math.degrees(math.atan2(dx, -dy))


def rot(xy: tuple[float, float], deg: float) -> tuple[float, float]:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return (c * xy[0] - s * xy[1], s * xy[0] + c * xy[1])


def circ_mean_deg(vals: Sequence[float], weights: Sequence[float] | None = None) -> float:
    w = weights or [1.0] * len(vals)
    sx = sum(wi * math.sin(math.radians(v)) for v, wi in zip(vals, w, strict=True))
    cx = sum(wi * math.cos(math.radians(v)) for v, wi in zip(vals, w, strict=True))
    return math.degrees(math.atan2(sx, cx))


# ----------------------------------------------------------------------------------------------- two views
def k_matrix(hfov_deg: float, width: int = 640) -> Any:
    """Pinhole K of the 16:9 trial picture at ``width`` px (the game's FOV setting is horizontal at 16:9)."""
    import numpy as np

    h = round(width * 9 / 16)
    f = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, h / 2], [0, 0, 1]], np.float64)


def rootsift(desc: Any) -> Any:
    import numpy as np

    f = desc.astype(np.float32)
    f /= f.sum(axis=1, keepdims=True) + 1e-7
    return np.sqrt(f)


@dataclass(frozen=True, slots=True)
class TwoView:
    """Result of a geometric check between a view of trial A and a view of trial B.

    ``yaw_deg``: camera a's forward direction relative to camera b's (clockwise positive, like a heading).
    ``t_dir``: unit direction of camera a's centre seen from camera b, in b's camera axes (x right, y down, z
    forward); its length is unknown. None when the check failed or the pose is degenerate.
    ``spread``: inlier x-spread as a fraction of the width (one small patch of texture has a small spread)."""

    inliers: int
    yaw_deg: float | None = None
    t_dir: tuple[float, float, float] | None = None
    spread: float = 0.0


def _essential(
    pts_a: Any, rs_a: Any, hfov_a: float, pts_b: Any, rs_b: Any, hfov_b: float, width: int, min_matches: int
):
    """-> (query idx of a, train idx of b, inlier mask, R, t) with x_b = R x_a + t (camera axes), or None."""
    import cv2
    import numpy as np

    if len(rs_a) < min_matches or len(rs_b) < min_matches:
        return None
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(rs_a, rs_b, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < RATIO * x[1].distance]
    claimed: dict[int, int] = {}
    for g in good:
        claimed[g.trainIdx] = claimed.get(g.trainIdx, 0) + 1
    good = [g for g in good if claimed[g.trainIdx] == 1]
    if len(good) < min_matches:
        return None
    ia = np.array([g.queryIdx for g in good])
    ib = np.array([g.trainIdx for g in good])
    ka, kb = k_matrix(hfov_a, width), k_matrix(hfov_b, width)
    an = (np.float64(pts_a)[ia] - ka[:2, 2]) / ka[0, 0]
    bn = (np.float64(pts_b)[ib] - kb[:2, 2]) / kb[0, 0]
    thr = RANSAC_PX * (width / 640.0) / (0.5 * (ka[0, 0] + kb[0, 0]))
    eye = np.eye(3)
    try:
        E, inl = cv2.findEssentialMat(an, bn, eye, cv2.USAC_MAGSAC, 0.999, thr)
        if E is None or inl is None or E.shape != (3, 3):
            return None
        _n, R, t, mask = cv2.recoverPose(E, an, bn, eye, mask=inl.copy())
    except cv2.error:
        return None
    ok = inl.ravel().astype(bool)
    if not ok.any():
        return None
    return ia, ib, ok, an, bn, R, t.ravel(), mask.ravel().astype(bool)


def two_view(
    pts_a: Any,
    rs_a: Any,
    hfov_a: float,
    pts_b: Any,
    rs_b: Any,
    hfov_b: float,
    width: int = 640,
    min_matches: int = 12,
) -> TwoView:
    """RootSIFT descriptors (float, L2-comparable) of two pictures from possibly different machines (own field of
    view each) -> ratio test, one-to-one, essential matrix on normalised points (MAGSAC), recoverPose."""
    import numpy as np

    r = _essential(pts_a, rs_a, hfov_a, pts_b, rs_b, hfov_b, width, min_matches)
    if r is None:
        return TwoView(0)
    ia, _ib, ok, _an, _bn, R, t, _m = r
    # x_b = R x_a + t: a's forward axis in b's frame is R @ z, a's centre in b's frame is t
    z = R @ np.array([0.0, 0.0, 1.0])
    nc = float(np.linalg.norm(t))
    xs = np.float64(pts_a)[ia[ok], 0]
    return TwoView(
        int(ok.sum()),
        math.degrees(math.atan2(z[0], z[2])),
        (float(t[0] / nc), float(t[1] / nc), float(t[2] / nc)) if nc > 1e-9 else None,
        float((np.percentile(xs, 90) - np.percentile(xs, 10)) / width),
    )


@dataclass(frozen=True, slots=True)
class MetricOffset:
    """Camera b's centre in camera a's axes (x right, z forward; metres), scaled by a walked baseline in a's trial."""

    x_m: float
    z_m: float
    y_m: float  # vertical (down positive): a floor change shows here, if anywhere
    common: int  # points seen in all three views
    scale_iqr: float  # relative spread of the per-point scale (IQR / median)


def metric_offset(
    a: tuple[Any, Any],
    a2: tuple[Any, Any],
    baseline_m: float,
    b: tuple[Any, Any],
    hfov_a: float,
    hfov_b: float,
    width: int = 640,
    min_common: int = 8,
) -> MetricOffset | None:
    """Scale from the walked baseline: views ``a`` and ``a2`` of ONE trial whose cameras are ``baseline_m`` apart (dead
    reckoning) fix the metric depth of the points they share; the same points seen from ``b`` (the other trial) fix
    the length of the a -> b translation. ``a``/``a2``/``b`` are (points px, RootSIFT descriptors). None when fewer
    than ``min_common`` points are seen in all three or the geometry is degenerate."""
    import cv2
    import numpy as np

    r1 = _essential(a[0], a[1], hfov_a, a2[0], a2[1], hfov_a, width, 12)
    r2 = _essential(a[0], a[1], hfov_a, b[0], b[1], hfov_b, width, 12)
    if r1 is None or r2 is None or baseline_m <= 0:
        return None

    def depths(r: Any, scale: float) -> dict[int, float]:
        ia, _ib, ok, an, bn, R, t, mask = r
        sel = ok & mask
        if sel.sum() < 2:
            return {}
        P0 = np.hstack([np.eye(3), np.zeros((3, 1))])
        P1 = np.hstack([R, (t * scale).reshape(3, 1)])
        X = cv2.triangulatePoints(P0, P1, an[sel].T, bn[sel].T)
        Z = X[2] / X[3]
        Z1 = (R @ (X[:3] / X[3]) + (t * scale).reshape(3, 1))[2]
        return {int(i): float(z) for i, z, z1 in zip(ia[sel], Z, Z1, strict=True) if z > 0 and z1 > 0}

    dm = depths(r1, baseline_m / max(float(np.linalg.norm(r1[6])), 1e-9))
    du = depths(r2, 1.0 / max(float(np.linalg.norm(r2[6])), 1e-9))
    common = [k for k in dm if k in du and du[k] > 1e-6]
    if len(common) < min_common:
        return None
    ratios = np.array([dm[k] / du[k] for k in common])
    s = float(np.median(ratios))
    q1, q3 = np.percentile(ratios, [25, 75])
    R, t = r2[5], r2[6] / max(float(np.linalg.norm(r2[6])), 1e-9)
    c = -(R.T @ t) * s  # b's centre in a's axes
    return MetricOffset(float(c[0]), float(c[2]), float(c[1]), len(common), float((q3 - q1) / max(s, 1e-9)))


# ----------------------------------------------------------------------------------------------- matches
@dataclass(frozen=True, slots=True)
class View:
    """One stored frame of a trial: its time and the dead-reckoned state of the player at that time."""

    trial: str
    t_s: float  # seconds since the trial's route start
    x: float
    y: float
    heading_deg: float  # counted camera heading in the trial's route frame
    walked_m: float  # metres walked since the route start
    segment: int  # 0, 1, ...: a new segment after each carry / hook (the heading is lost there)
    turn_rate_dps: float = 0.0  # counted turn rate around the frame time: a fast-turning frame has no exact heading

    def camera_xy(self, back_m: float) -> tuple[float, float]:
        h = math.radians(self.heading_deg)
        return (self.x - back_m * math.sin(h), self.y + back_m * math.cos(h))


@dataclass(frozen=True, slots=True)
class CrossMatch:
    """A verified picture pair between view ``a`` (trial A) and view ``b`` (trial B)."""

    a: View
    b: View
    inliers: int
    yaw_deg: float  # TwoView.yaw_deg: camera a relative to camera b
    t_dir: tuple[float, float, float] | None = None
    spread: float = 1.0  # TwoView.spread

    def turn(self, yaw_scale: float = 1.0) -> float:
        """The turn that maps B's route frame onto A's, read from this match alone: h_A = h_B + turn + yaw."""
        return wrap_deg(self.a.heading_deg - self.b.heading_deg - self.yaw_deg / yaw_scale)


@dataclass
class LinkParams:
    """Thresholds of the group test. Defaults are the values chosen on the tuning maps (research note, section 4);
    they were scored ONCE on the other maps."""

    min_inliers: int = 25
    # counted heading vs the picture between consecutive frames (MEASURED, 503 pairs): |error| median 1.5 deg / p90 5.5
    # below 30 deg/s, 7 / 24 at 150-600 deg/s, 12 / 44 above - the frame's time and the counts are not exactly aligned
    max_turn_rate_dps: float = 150.0
    min_spread: float = 0.15  # inlier x-spread (fraction of width): one patch of texture is not a place
    camera_back_m: float = 2.5  # GUESS: third-person camera behind the character
    max_walk_m: float = 60.0  # longest stretch (walked metres, each trial) inside one group: dead reckoning holds
    cam_m: float = 3.0  # how far apart two cameras of one verified place may be (both ends of a pair)
    dr_frac: float = 0.10  # dead-reckoning error per metre walked between two members
    head_deg: float = 12.0  # heading agreement between two matches' turns, plus ...
    turn_frac: float = 0.05  # ... this fraction of the counted net turn between members (turn-rate scale error)
    max_net_turn_deg: float = 360.0  # members further apart in counted turn (each trial) are not compared at all
    yaw_scale: float = 1.0  # picture yaw / counted yaw (landmarks lane: 0.79-0.88 on consecutive frames)
    min_sep_m: float = 6.0  # two members count as different PLACES when this far apart in both trials ...
    min_sep_deg: float = 999.0  # ... or when the views differ by this much in both trials (off: one spot seen in
    #                             two directions let shuffled controls through - the turn test alone is 1 in ~12)
    place_m: float = 4.0  # members within this distance in both trials are one place
    min_places: int = 2
    min_area_m: float = 0.0  # >= 3 places: smallest triangle height (m) so the places are not on one line


@dataclass(frozen=True, slots=True)
class PairCheck:
    ok: bool
    distinct: bool
    len_err_m: float
    turn_gap_deg: float  # between the two matches' own turns
    dir_gap_deg: float | None  # displacement-direction turn vs the matches' mean turn (None if too short)
    reason: str = ""


def pair_check(m1: CrossMatch, m2: CrossMatch, p: LinkParams) -> PairCheck:
    """Do two matches between the same two trials describe ONE rigid placement of B's stretch in A's frame?"""
    if m1.a.segment != m2.a.segment or m1.b.segment != m2.b.segment:
        return PairCheck(False, False, math.inf, 180.0, None, "segments")
    wa, wb = abs(m2.a.walked_m - m1.a.walked_m), abs(m2.b.walked_m - m1.b.walked_m)
    if wa > p.max_walk_m or wb > p.max_walk_m:
        return PairCheck(False, False, math.inf, 180.0, None, "too far apart")
    ca1, ca2 = m1.a.camera_xy(p.camera_back_m), m2.a.camera_xy(p.camera_back_m)
    cb1, cb2 = m1.b.camera_xy(p.camera_back_m), m2.b.camera_xy(p.camera_back_m)
    da = (ca2[0] - ca1[0], ca2[1] - ca1[1])
    db = (cb2[0] - cb1[0], cb2[1] - cb1[1])
    la, lb = math.hypot(*da), math.hypot(*db)
    tol_m = 2 * p.cam_m + p.dr_frac * (wa + wb)
    # counted headings are NOT wrapped: a turn-rate scale error grows with the counted net turn, laps included
    net = abs(m2.a.heading_deg - m1.a.heading_deg) + abs(m2.b.heading_deg - m1.b.heading_deg)
    if max(abs(m2.a.heading_deg - m1.a.heading_deg), abs(m2.b.heading_deg - m1.b.heading_deg)) > p.max_net_turn_deg:
        return PairCheck(False, False, math.inf, 180.0, None, "turned too much")
    tol_deg = p.head_deg + p.turn_frac * net
    t1, t2 = m1.turn(p.yaw_scale), m2.turn(p.yaw_scale)
    turn_gap = abs(wrap_deg(t1 - t2))
    sep_deg = min(
        abs(wrap_deg(m2.a.heading_deg - m1.a.heading_deg)), abs(wrap_deg(m2.b.heading_deg - m1.b.heading_deg))
    )
    distinct = (la >= p.min_sep_m and lb >= p.min_sep_m) or sep_deg >= p.min_sep_deg
    len_err = abs(la - lb)
    dir_gap: float | None = None
    if min(la, lb) > tol_m:  # long enough for a direction
        dir_turn = wrap_deg(heading_of(*da) - heading_of(*db))
        mean_turn = circ_mean_deg([t1, t2])
        dir_gap = abs(wrap_deg(dir_turn - mean_turn))
        dir_tol = tol_deg + math.degrees(math.atan2(tol_m, min(la, lb)))
    if len_err > tol_m:
        return PairCheck(False, distinct, len_err, turn_gap, dir_gap, "length")
    if turn_gap > tol_deg:
        return PairCheck(False, distinct, len_err, turn_gap, dir_gap, "turn")
    if dir_gap is not None and dir_gap > dir_tol:
        return PairCheck(False, distinct, len_err, turn_gap, dir_gap, "direction")
    return PairCheck(True, distinct, len_err, turn_gap, dir_gap)


# ----------------------------------------------------------------------------------------------- links
@dataclass(frozen=True, slots=True)
class CrossTrialLink:
    """PROPOSED record for lane atlas: B's stretch placed in A's route frame. ``p_A = R(turn) p_B + shift``."""

    trial_a: str
    trial_b: str
    segment_a: int
    segment_b: int
    a_window_s: tuple[float, float]
    b_window_s: tuple[float, float]
    turn_deg: float
    shift_m: tuple[float, float]
    turn_sigma_deg: float
    shift_cov_m2: tuple[float, float, float]  # (xx, xy, yy)
    turn_from_headings_deg: float  # the two independent reads of the turn (their difference is a check)
    turn_from_layout_deg: float | None
    places: int
    matches: int
    inliers: int
    residual_m: float  # RMS camera-position residual of the members after the fit
    confidence: float
    members: tuple[tuple[float, float, int, float], ...] = field(default=())  # (t_a, t_b, inliers, yaw)

    def apply(self, xy_b: tuple[float, float]) -> tuple[float, float]:
        r = rot(xy_b, self.turn_deg)
        return (r[0] + self.shift_m[0], r[1] + self.shift_m[1])

    def to_record(self) -> dict[str, Any]:
        return {
            "trial_a": self.trial_a,
            "trial_b": self.trial_b,
            "segment_a": self.segment_a,
            "segment_b": self.segment_b,
            "a_window_s": [round(v, 2) for v in self.a_window_s],
            "b_window_s": [round(v, 2) for v in self.b_window_s],
            "turn_deg": round(self.turn_deg, 2),
            "shift_m": [round(v, 2) for v in self.shift_m],
            "turn_sigma_deg": round(self.turn_sigma_deg, 2),
            "shift_cov_m2": [round(v, 2) for v in self.shift_cov_m2],
            "turn_from_headings_deg": round(self.turn_from_headings_deg, 2),
            "turn_from_layout_deg": None if self.turn_from_layout_deg is None else round(self.turn_from_layout_deg, 2),
            "places": self.places,
            "matches": self.matches,
            "inliers": self.inliers,
            "residual_m": round(self.residual_m, 2),
            "confidence": round(self.confidence, 3),
            "members": [[round(a, 2), round(b, 2), n, round(y, 1)] for a, b, n, y in self.members],
        }


def count_places(ms: Sequence[CrossMatch], p: LinkParams) -> list[list[int]]:
    """Members within ``place_m`` of each other in BOTH trials (camera positions) are one place, however many frames
    confirm it and in whatever direction they look (nine frames of one standing view are one witness)."""
    places: list[list[int]] = []
    for i, m in enumerate(ms):
        ca, cb = m.a.camera_xy(p.camera_back_m), m.b.camera_xy(p.camera_back_m)
        for pl in places:
            r = ms[pl[0]]
            ra, rb = r.a.camera_xy(p.camera_back_m), r.b.camera_xy(p.camera_back_m)
            if math.dist(ca, ra) < p.place_m and math.dist(cb, rb) < p.place_m:
                pl.append(i)
                break
        else:
            places.append([i])
    return places


def _min_height(pts: Sequence[tuple[float, float]]) -> float:
    """Largest triangle among the points: its smallest height (0 for points on one line)."""
    best = 0.0
    n = len(pts)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                (x1, y1), (x2, y2), (x3, y3) = pts[i], pts[j], pts[k]
                area2 = abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))
                longest = max(math.dist(pts[i], pts[j]), math.dist(pts[j], pts[k]), math.dist(pts[i], pts[k]))
                if longest > 0:
                    best = max(best, area2 / longest)
    return best


def fit_group(ms: Sequence[CrossMatch], p: LinkParams) -> tuple[float, tuple[float, float], float, float | None, float]:
    """-> (turn, shift, turn from headings, turn from layout or None, RMS residual m). The turn is the members' own
    turns (circular mean) unless the camera positions span enough to read it from the layout too; then both are
    averaged, weighted by their expected errors."""
    import numpy as np

    th_head = circ_mean_deg([m.turn(p.yaw_scale) for m in ms], [float(m.inliers) for m in ms])
    A = np.array([m.a.camera_xy(p.camera_back_m) for m in ms], np.float64)
    B = np.array([m.b.camera_xy(p.camera_back_m) for m in ms], np.float64)
    span = float(min(np.ptp(A, axis=0).max(), np.ptp(B, axis=0).max())) if len(ms) > 1 else 0.0
    th_lay: float | None = None
    th = th_head
    if span > 2 * p.cam_m:
        ac, bc = A - A.mean(0), B - B.mean(0)
        th_lay = math.degrees(
            math.atan2(float(np.sum(bc[:, 0] * ac[:, 1] - bc[:, 1] * ac[:, 0])), float(np.sum(bc * ac)))
        )
        s_lay = math.degrees(math.atan2(2 * p.cam_m, span))
        s_head = p.head_deg / math.sqrt(len(ms))
        w_lay, w_head = 1.0 / s_lay**2, 1.0 / s_head**2
        th = circ_mean_deg([th_head, th_lay], [w_head, w_lay])
    R = np.array(
        [
            [math.cos(math.radians(th)), -math.sin(math.radians(th))],
            [math.sin(math.radians(th)), math.cos(math.radians(th))],
        ]
    )
    shift = A.mean(0) - (R @ B.mean(0))
    res = np.linalg.norm(B @ R.T + shift - A, axis=1)
    return th, (float(shift[0]), float(shift[1])), th_head, th_lay, float(np.sqrt(np.mean(res**2)))


def _link_from(ms: Sequence[CrossMatch], p: LinkParams) -> CrossTrialLink | None:
    import numpy as np

    places = count_places(ms, p)
    if len(places) < p.min_places:
        return None
    reps = [max(pl, key=lambda i: ms[i].inliers) for pl in places]
    if len(places) >= 3 and p.min_area_m > 0:
        pa = [ms[i].a.camera_xy(p.camera_back_m) for i in reps]
        pb = [ms[i].b.camera_xy(p.camera_back_m) for i in reps]
        if min(_min_height(pa), _min_height(pb)) < p.min_area_m:
            return None
    th, shift, th_head, th_lay, rms = fit_group(ms, p)
    # leave one PLACE out: the spread of the turn and the shift (the landmarks lane's condition for a link)
    turns, shifts = [], []
    if len(places) >= 3:
        for pl in places:
            rest = [m for i, m in enumerate(ms) if i not in pl]
            t2, s2, *_ = fit_group(rest, p)
            turns.append(abs(wrap_deg(t2 - th)))
            shifts.append(s2)
    floor_turn = max(
        p.head_deg / math.sqrt(len(places)), abs(wrap_deg(th_head - th_lay)) if th_lay is not None else 0.0
    )
    t_sig = max(floor_turn, max(turns) if turns else 0.0)
    cam2 = p.cam_m**2
    if shifts:
        S = np.array(shifts) - np.array(shift)
        cov = (S.T @ S) / len(S) + np.eye(2) * (cam2 + rms**2)
    else:
        cov = np.eye(2) * (cam2 + rms**2)
    m0 = ms[0]
    conf = 1.0 - 0.5 ** (len(places) - 1)  # placeholder: replaced by the measured precision per class (note, 4)
    return CrossTrialLink(
        trial_a=m0.a.trial,
        trial_b=m0.b.trial,
        segment_a=m0.a.segment,
        segment_b=m0.b.segment,
        a_window_s=(min(m.a.t_s for m in ms), max(m.a.t_s for m in ms)),
        b_window_s=(min(m.b.t_s for m in ms), max(m.b.t_s for m in ms)),
        turn_deg=th,
        shift_m=shift,
        turn_sigma_deg=t_sig,
        shift_cov_m2=(float(cov[0, 0]), float(cov[0, 1]), float(cov[1, 1])),
        turn_from_headings_deg=th_head,
        turn_from_layout_deg=th_lay,
        places=len(places),
        matches=len(ms),
        inliers=sum(m.inliers for m in ms),
        residual_m=rms,
        confidence=conf,
        members=tuple(sorted((m.a.t_s, m.b.t_s, m.inliers, m.yaw_deg) for m in ms)),
    )


def usable(m: CrossMatch, p: LinkParams) -> bool:
    return (
        m.inliers >= p.min_inliers
        and m.spread >= p.min_spread
        and m.a.turn_rate_dps <= p.max_turn_rate_dps
        and m.b.turn_rate_dps <= p.max_turn_rate_dps
    )


def find_links(matches: Sequence[CrossMatch], p: LinkParams | None = None) -> list[CrossTrialLink]:
    """Matches between ONE pair of trials -> links (consistent groups with >= ``min_places`` distinct places).

    Seeds are pairs of matches at distinct places that pass :func:`pair_check`. A seed grows by every match that
    passes the pair check with ALL current members (greedy, strongest first), so a group is pairwise consistent.
    Groups are then de-duplicated (a match belongs to at most one link: the one with more places wins)."""
    p = p or LinkParams()
    ms = sorted((m for m in matches if usable(m, p)), key=lambda m: -m.inliers)
    n = len(ms)
    ok: dict[tuple[int, int], bool] = {}

    def good(i: int, j: int) -> PairCheck:
        return pair_check(ms[i], ms[j], p)

    distinct_seeds: list[tuple[int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            c = good(i, j)
            ok[(i, j)] = c.ok
            if c.ok and c.distinct:
                distinct_seeds.append((i, j))
    groups: list[list[int]] = []
    seen: set[frozenset[int]] = set()
    for i, j in distinct_seeds:
        g = [i, j]
        for k in range(n):
            if k in g:
                continue
            if all(ok[(min(k, q), max(k, q))] for q in g):
                g.append(k)
        key = frozenset(g)
        if key not in seen:
            seen.add(key)
            groups.append(g)
    cands: list[tuple[int, CrossTrialLink, list[int]]] = []
    for g in groups:
        link = _link_from([ms[i] for i in g], p)
        if link is not None:
            cands.append((link.places, link, g))
    cands.sort(key=lambda c: (-c[0], -c[1].inliers))
    used: set[int] = set()
    out: list[CrossTrialLink] = []
    for _pl, link, g in cands:
        if used & set(g):
            continue
        used |= set(g)
        out.append(link)
    return out


def repeated_views(self_matches: Sequence[CrossMatch], p: LinkParams, slack_m: float = 6.0) -> set[tuple[str, float]]:
    """Uniqueness within the own map: verified matches of a trial WITH ITSELF (a = earlier view, b = later view, same
    segment) whose dead-reckoned places lie further apart than a revisit could (``cam_m`` x 2 + ``dr_frac`` of the
    metres walked between + ``slack_m``) show a view that repeats elsewhere in the map. -> {(trial, t_s)} of both
    views; matches using them are not evidence of a place."""
    out: set[tuple[str, float]] = set()
    for m in self_matches:
        if m.inliers < p.min_inliers or m.a.segment != m.b.segment:
            continue
        gap = math.dist(m.a.camera_xy(p.camera_back_m), m.b.camera_xy(p.camera_back_m))
        if gap > 2 * p.cam_m + p.dr_frac * abs(m.b.walked_m - m.a.walked_m) + slack_m:
            out.add((m.a.trial, m.a.t_s))
            out.add((m.b.trial, m.b.t_s))
    return out


# ----------------------------------------------------------------------------------------------- guided growth
def seed_transform(seed: CrossMatch, p: LinkParams) -> tuple[float, tuple[float, float]]:
    """The placement one match implies on its own: its turn, and the shift that puts both cameras on one spot."""
    th = seed.turn(p.yaw_scale)
    ca, cb = seed.a.camera_xy(p.camera_back_m), seed.b.camera_xy(p.camera_back_m)
    r = rot(cb, th)
    return th, (ca[0] - r[0], ca[1] - r[1])


def grow_candidates(
    seed: CrossMatch,
    views_a: Sequence[View],
    views_b: Sequence[View],
    p: LinkParams,
    *,
    window_m: float = 40.0,
    seed_turn_sigma_deg: float = 15.0,
    view_overlap_deg: float = 60.0,
    per_view: int = 3,
    min_from_seed_m: float | None = None,
) -> list[tuple[View, View]]:
    """Where to look for the SECOND place of a link (sequence search along the walk): every view of A within
    ``window_m`` walked of the seed (same segment, camera at least ``min_from_seed_m`` from the seed's - another place)
    is mapped into B through the seed's own placement; B views of the seed's segment near that predicted spot (radius
    grows with the distance from the seed by the seed's turn uncertainty and the dead-reckoning error) and looking
    within ``view_overlap_deg`` of the predicted heading are candidates, nearest first, ``per_view`` per A view.
    The check itself (``two_view``) is the caller's; the result goes through :func:`find_links` like any match, so a
    candidate the seed predicted gets no credit for being predicted."""
    th, sh = seed_transform(seed, p)
    ca0 = seed.a.camera_xy(p.camera_back_m)
    tan_s = math.tan(math.radians(seed_turn_sigma_deg))
    bs = [
        v
        for v in views_b
        if v.segment == seed.b.segment
        and abs(v.walked_m - seed.b.walked_m) <= window_m * 1.5 + 2 * p.cam_m
        and v.turn_rate_dps <= p.max_turn_rate_dps
    ]
    out: list[tuple[View, View]] = []
    for va in views_a:
        if va.segment != seed.a.segment or abs(va.walked_m - seed.a.walked_m) > window_m:
            continue
        if va.turn_rate_dps > p.max_turn_rate_dps:
            continue
        ca = va.camera_xy(p.camera_back_m)
        d = math.dist(ca, ca0)
        if d < (p.min_sep_m if min_from_seed_m is None else min_from_seed_m):
            continue
        q = rot((ca[0] - sh[0], ca[1] - sh[1]), -th)  # predicted camera spot in B's frame
        h_pred = va.heading_deg - th
        radius = 2 * p.cam_m + d * tan_s + p.dr_frac * (abs(va.walked_m - seed.a.walked_m) * 2)
        near = []
        for vb in bs:
            if abs(wrap_deg(vb.heading_deg - h_pred)) > view_overlap_deg:
                continue
            e = math.dist(vb.camera_xy(p.camera_back_m), q)
            if e <= radius:
                near.append((e, vb))
        near.sort(key=lambda x: x[0])
        out += [(va, vb) for _e, vb in near[:per_view]]
    return out
