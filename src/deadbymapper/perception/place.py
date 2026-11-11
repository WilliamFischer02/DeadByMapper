"""Place recognition: "I have stood here before" from the picture, plus the heading drift since then.

While the player works on a generator (or heals, cleanses a totem, unhooks, opens a gate) they stand
still for seconds to minutes and turn the camera. ``SignatureBuilder`` turns that into a PLACE
SIGNATURE: up to ``MAX_VIEWS`` VIEWS, each the ORB keypoints of a frame taken while the camera was still,
at a new heading / pitch or a few seconds later, stored as binary descriptors + screen angles + the
dead-reckoned camera heading (gated mouse counts x degrees per count) at which they were seen. Never
pixels. (Keeping only keypoints confirmed by a second frame - ``require_stable`` - cost too much recall
on the recordings: 0 of 45 same-place pairs accepted at the zero-false-accept point vs 10.)

``match_places`` compares two signatures view against view. In a pair of views of the same scene the
keypoints move together: one screen translation (d_theta, d_phi) explains them (DBD's camera orbits
the character, so this holds for views taken from about the same camera pose - which is what a revisit
to the same spot at the same camera heading gives). The translation turns into the HEADING DRIFT
between the two visits:

    drift_deg = (heading_B - heading_A) + (theta_B - theta_A)        (wrapped to [-180, 180))

i.e. how many degrees the dead-reckoned heading of visit B is ahead of visit A for the same true view
direction. 0 = the turn rate and the gating lost nothing in between.

Identical game assets are the trap: every generator / hook is the same model, and at work the camera
sits in the same pose relative to it, so the OBJECT matches between two different places (seen on the
recordings: 105 inliers between two different generators). The score is therefore the SPREAD of the
inliers - inliers counted per cell of an 8 x 4 screen grid, at most 3 per cell.

STATUS: research-grade, not wired into the live app. On 6 recorded trials (45 same-place pairs and 412
different-place pairs, labelled by looking - docs/MAP_DETECTION.md "Place recognition") the operating
point ``SAME_SPREAD`` = 14 accepts no different-place pair (max 12) and 8 of 45 same-place pairs: returns
within about a minute to the same side of a generator, NOT returns after several minutes (0 of 9) and
NOT the other side of an object. ``AssetFilter`` (repeated assets learned from places on different
maps) did not improve the separation on the recordings and is not used by default.

Fair play: the player's own screen only; HUD, own character, portrait / name column and the recorder's
redaction boxes are masked before any keypoint is taken; nothing but descriptors and angles is kept.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

PLACE_W = 640  # analysis width (the gate sighter uses the same)
# x0, y0, x1, y1 fractions of the frame that never contribute keypoints
PLACE_MASK_OUT: tuple[tuple[float, float, float, float], ...] = (
    (0.00, 0.00, 1.00, 0.06),  # top bar
    (0.00, 0.25, 0.22, 1.00),  # portraits, name column, redaction boxes, items, generator counter
    (0.80, 0.62, 1.00, 1.00),  # perks
    (0.84, 0.00, 1.00, 0.32),  # score pop-ups
    (0.38, 0.30, 0.62, 1.00),  # own character
    (0.30, 0.74, 0.70, 0.92),  # action label + progress bar
    (0.00, 0.94, 1.00, 1.00),  # bottom edge
)
N_ORB = 800
RATIO = 0.8
HAMMING_MAX = 64
TOL_DEG = 1.5  # screen-translation consensus tolerance
GRID = (8, 4)  # spread cells
PER_CELL = 3
STABLE_TURN_DEG = 3.0  # two frames count as "the same heading" for the stability check within this
VIEW_SPACING_DEG = 10.0  # a new view needs this much heading change from every kept view
REVIEW_S = 6.0  # a view at a known heading and pitch is taken again after this long
MAX_VIEWS = 24
PER_VIEW = 300  # keypoints kept per view (round-robin over the screen cells)
MIN_VIEW_POINTS = 12
# decision (docs/MAP_DETECTION.md "Place recognition"): spread of the best view pair and agreeing pairs
SAME_SPREAD = 14
SAME_DIVERSITY = 1
DIVERSITY_BIN_DEG = 3.0
SUPPORT_SPREAD = 6
SUPPORT_TOL_DEG = 6.0


def wrap180(a: float | np.ndarray) -> float | np.ndarray:
    return (np.asarray(a) + 180.0) % 360.0 - 180.0 if isinstance(a, np.ndarray) else (a + 180.0) % 360.0 - 180.0


def focal(hfov_deg: float) -> float:
    """Pinhole focal length in frame widths for a horizontal field of view (DBD's FieldOfView)."""
    return 0.5 / math.tan(math.radians(hfov_deg) / 2.0)


# ------------------------------------------------------------------ data
@dataclass
class PlaceView:
    """Keypoints that stayed put at one camera heading (screen angles, binary descriptors)."""

    heading_deg: float  # dead-reckoned camera heading when the view was taken
    theta: np.ndarray  # (N,) float32 degrees right of the screen centre
    phi: np.ndarray  # (N,) float32 degrees above the screen centre
    desc: np.ndarray  # (N, 32) uint8 ORB
    cell: np.ndarray  # (N,) uint8 spread cell (GRID over the frame)

    def __len__(self) -> int:
        return len(self.desc)


@dataclass
class PlaceSignature:
    views: list[PlaceView] = field(default_factory=list)

    def __len__(self) -> int:
        return sum(len(v) for v in self.views)

    @property
    def nbytes(self) -> int:
        return sum(len(v) * (32 + 4 + 4 + 1) + 4 for v in self.views)

    def to_arrays(self) -> dict[str, np.ndarray]:
        """Flat arrays for an .npz sidecar (no pixels)."""
        if not self.views:
            z = np.zeros(0, np.float32)
            return {"heading": z, "view": np.zeros(0, np.int16), "theta": z, "phi": z,
                    "desc": np.zeros((0, 32), np.uint8), "cell": np.zeros(0, np.uint8)}  # fmt: skip
        return {
            "heading": np.array([v.heading_deg for v in self.views], np.float32),
            "view": np.concatenate([np.full(len(v), i, np.int16) for i, v in enumerate(self.views)]),
            "theta": np.concatenate([v.theta for v in self.views]).astype(np.float32),
            "phi": np.concatenate([v.phi for v in self.views]).astype(np.float32),
            "desc": np.concatenate([v.desc for v in self.views]).astype(np.uint8),
            "cell": np.concatenate([v.cell for v in self.views]).astype(np.uint8),
        }

    @staticmethod
    def from_arrays(a: dict[str, np.ndarray]) -> PlaceSignature:
        heading = np.asarray(a["heading"], np.float32)
        view = np.asarray(a["view"])
        out = []
        for i, h in enumerate(heading):
            m = view == i
            out.append(
                PlaceView(
                    float(h),
                    np.asarray(a["theta"], np.float32)[m],
                    np.asarray(a["phi"], np.float32)[m],
                    np.asarray(a["desc"], np.uint8)[m],
                    np.asarray(a["cell"], np.uint8)[m],
                )
            )
        return PlaceSignature(out)


@dataclass
class FrameKeypoints:
    theta: np.ndarray
    phi: np.ndarray
    desc: np.ndarray
    cell: np.ndarray
    response: np.ndarray

    def __len__(self) -> int:
        return len(self.desc)

    def take(self, idx: np.ndarray) -> FrameKeypoints:
        return FrameKeypoints(self.theta[idx], self.phi[idx], self.desc[idx], self.cell[idx], self.response[idx])


# ------------------------------------------------------------------ keypoints
def place_mask(h: int, w: int) -> np.ndarray:
    m = np.full((h, w), 255, np.uint8)
    for a, b, c, d in PLACE_MASK_OUT:
        m[int(b * h) : int(d * h), int(a * w) : int(c * w)] = 0
    return m


_ORB: list = []


def _orb():
    import cv2

    if not _ORB:
        _ORB.append(cv2.ORB_create(nfeatures=N_ORB, fastThreshold=10, edgeThreshold=15, patchSize=15))
    return _ORB[0]


def frame_keypoints(image: np.ndarray, *, hfov_deg: float = 95.0) -> FrameKeypoints:
    """ORB keypoints of one frame (BGR or grey, any size) as screen angles; HUD + character masked."""
    import cv2

    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h0, w0 = g.shape[:2]
    h = max(16, round(h0 * PLACE_W / w0))
    g = cv2.resize(g, (PLACE_W, h), interpolation=cv2.INTER_AREA)
    kps, desc = _orb().detectAndCompute(g, place_mask(h, PLACE_W))
    if desc is None or not kps:
        z = np.zeros(0, np.float32)
        return FrameKeypoints(z, z, np.zeros((0, 32), np.uint8), np.zeros(0, np.uint8), z)
    xy = np.array([k.pt for k in kps], np.float32) / np.array([PLACE_W, h], np.float32)
    return keypoints_from_xy(xy, desc, np.array([k.response for k in kps], np.float32), PLACE_W / h, hfov_deg)


def keypoints_from_xy(
    xy: np.ndarray, desc: np.ndarray, response: np.ndarray, aspect: float, hfov_deg: float
) -> FrameKeypoints:
    f = focal(hfov_deg)
    dx = xy[:, 0] - 0.5
    dy = (0.5 - xy[:, 1]) / aspect  # in frame widths, + up
    theta = np.degrees(np.arctan2(dx, f)).astype(np.float32)
    # elevation of the ray (pinhole, no pitch): invariant to a turn about the vertical axis
    phi = np.degrees(np.arctan2(dy, np.hypot(f, dx))).astype(np.float32)
    cx = np.clip((xy[:, 0] * GRID[0]).astype(int), 0, GRID[0] - 1)
    cy = np.clip((xy[:, 1] * GRID[1]).astype(int), 0, GRID[1] - 1)
    cell = (cx * GRID[1] + cy).astype(np.uint8)
    return FrameKeypoints(theta, phi, desc.astype(np.uint8), cell, response.astype(np.float32))


# ------------------------------------------------------------------ matching primitives
_BF: list = []


def knn_ratio(da: np.ndarray, db: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices of ratio-test matches a -> b (Hamming)."""
    import cv2

    if len(da) < 2 or len(db) < 2:
        return np.zeros(0, int), np.zeros(0, int)
    if not _BF:
        _BF.append(cv2.BFMatcher(cv2.NORM_HAMMING))
    ia, ib = [], []
    for pair in _BF[0].knnMatch(da, db, k=2):
        if len(pair) == 2 and pair[0].distance <= HAMMING_MAX and pair[0].distance < RATIO * pair[1].distance:
            ia.append(pair[0].queryIdx)
            ib.append(pair[0].trainIdx)
    return np.asarray(ia, int), np.asarray(ib, int)


def _densest(vals: np.ndarray, tol: float) -> np.ndarray:
    """Mask of the largest group of values within +-tol of one centre (vals sorted or not)."""
    if len(vals) == 0:
        return np.zeros(0, bool)
    s = np.sort(vals)
    hi = np.searchsorted(s, s + 2 * tol, side="right")
    k = int(np.argmax(hi - np.arange(len(s))))
    centre = s[k] + tol
    m = np.abs(vals - centre) <= tol
    if m.any():  # re-centre on the members
        m = np.abs(vals - float(np.mean(vals[m]))) <= tol
    return m


@dataclass(frozen=True, slots=True)
class ViewMatch:
    inliers: int
    spread: int
    d_theta: float  # theta_a - theta_b of the consensus translation (deg)
    d_phi: float


def match_view_keypoints(
    a_theta: np.ndarray,
    a_phi: np.ndarray,
    a_desc: np.ndarray,
    a_cell: np.ndarray,
    b_theta: np.ndarray,
    b_phi: np.ndarray,
    b_desc: np.ndarray,
    *,
    tol: float = TOL_DEG,
) -> tuple[ViewMatch, np.ndarray, np.ndarray]:
    """Ratio-test matches + one screen translation in angle space. Returns the match and the inlier
    index arrays into a and b."""
    ia, ib = knn_ratio(a_desc, b_desc)
    none = ViewMatch(0, 0, 0.0, 0.0)
    if len(ia) < 4:
        return none, ia[:0], ib[:0]
    dth = a_theta[ia] - b_theta[ib]
    m1 = _densest(dth, tol)
    dph = a_phi[ia] - b_phi[ib]
    m2 = np.zeros_like(m1)
    m2[m1] = _densest(dph[m1], tol)
    if not m2.any():
        return none, ia[:0], ib[:0]
    ia, ib = ia[m2], ib[m2]
    spread = int(np.sum(np.minimum(np.bincount(a_cell[ia], minlength=GRID[0] * GRID[1]), PER_CELL)))
    return ViewMatch(len(ia), spread, float(np.mean(dth[m2])), float(np.mean(dph[m2]))), ia, ib


def match_views(a: PlaceView, b: PlaceView, *, tol: float = TOL_DEG) -> ViewMatch:
    vm, _ia, _ib = match_view_keypoints(a.theta, a.phi, a.desc, a.cell, b.theta, b.phi, b.desc, tol=tol)
    return vm


@dataclass(frozen=True, slots=True)
class PlaceMatch:
    spread: int  # spread score of the best view pair
    inliers: int  # inliers of that pair
    support: int  # view pairs (spread >= SUPPORT_SPREAD) agreeing on the drift within SUPPORT_TOL_DEG
    diversity: int  # distinct screen shifts (DIVERSITY_BIN_DEG bins) among the agreeing view pairs
    drift_deg: float  # dead-reckoned heading of B minus that of A for the same true direction
    drift_sd_deg: float  # spread of the drift over the agreeing view pairs (>= 1 deg)
    view_a: int
    view_b: int

    @property
    def same_place(self) -> bool:
        return self.spread >= SAME_SPREAD and self.diversity >= SAME_DIVERSITY

    @property
    def confidence(self) -> float:
        """0..1, monotone in the evidence; 0.5 at the decision threshold."""
        if self.spread <= 0 or self.diversity <= 0:
            return 0.0
        x = min(self.spread / SAME_SPREAD, 3.0) * min(self.diversity / SAME_DIVERSITY, 2.0)
        return round(float(x / (1.0 + x)), 3)


NO_MATCH = PlaceMatch(0, 0, 0, 0, 0.0, 180.0, -1, -1)


def match_places(a: PlaceSignature, b: PlaceSignature, *, tol: float = TOL_DEG) -> PlaceMatch | None:
    """Best view pair + agreeing view pairs. ``None`` when either signature is empty.

    ``diversity`` is what separates a place from a repeated ASSET at the orbit pivot (the generator
    being repaired, the hook): such an object sits at the same screen spot in every view, so every
    view pair "agrees" only with a screen shift of ~0 and the drift it implies is just the heading
    difference of that pair. A real place is confirmed by view pairs with DIFFERENT screen shifts that
    imply the same drift."""
    if not a.views or not b.views:
        return None
    pairs: list[tuple[int, int, float, float, int, int]] = []  # spread, inliers, d_theta, drift, i, j
    for i, va in enumerate(a.views):
        for j, vb in enumerate(b.views):
            vm = match_views(va, vb, tol=tol)
            if vm.inliers == 0:
                continue
            # same world direction: heading_a + theta_a == heading_b + theta_b - drift
            drift = float(wrap180((vb.heading_deg - va.heading_deg) - vm.d_theta))
            pairs.append((vm.spread, vm.inliers, vm.d_theta, drift, i, j))
    if not pairs:
        return NO_MATCH
    pairs.sort(key=lambda p: (-p[0], -p[1]))
    best = pairs[0]
    if best[0] < SUPPORT_SPREAD:
        return PlaceMatch(best[0], best[1], 0, 0, best[3], 180.0, best[4], best[5])
    agree = [p for p in pairs if p[0] >= SUPPORT_SPREAD and abs(wrap180(p[3] - best[3])) <= SUPPORT_TOL_DEG]
    w = np.array([p[0] for p in agree], float)
    d = np.array([wrap180(p[3] - best[3]) for p in agree], float)
    mean = float(np.sum(w * d) / np.sum(w))
    sd = float(max(1.0, math.sqrt(np.sum(w * (d - mean) ** 2) / np.sum(w))))
    diversity = len({round(p[2] / DIVERSITY_BIN_DEG) for p in agree})
    return PlaceMatch(best[0], best[1], len(agree), diversity, float(wrap180(best[3] + mean)), sd, best[4], best[5])


# ------------------------------------------------------------------ repeated assets
ASSET_HAMMING = 20  # 40 stripped 88 % of all keypoints on the recordings, 20 about a third
ASSET_MIN_SPREAD = 4


class AssetFilter:
    """Descriptors of the game's REPEATED assets (generator, hook, totem ...), learned without labels:
    keypoints that match, geometrically consistently, between two stops known to be different places
    (stops on different maps) can only be an object that exists in many places. ``strip`` removes
    them from a signature so that two different generators no longer look like one place."""

    def __init__(self, desc: np.ndarray | None = None, *, hamming: int = ASSET_HAMMING) -> None:
        self.desc = np.zeros((0, 32), np.uint8) if desc is None else np.asarray(desc, np.uint8)
        self.hamming = hamming

    def __len__(self) -> int:
        return len(self.desc)

    @staticmethod
    def learn(
        signatures: list[PlaceSignature],
        groups: list[str] | None = None,
        *,
        views_per_place: int = 6,
        max_desc: int = 4000,
    ) -> AssetFilter:
        """``groups[i]``: what makes two signatures certainly different places (the map id); pairs in
        the same group are skipped. Without groups every pair counts as two different places."""
        out: list[np.ndarray] = []
        for i in range(len(signatures)):
            for j in range(i + 1, len(signatures)):
                if groups is not None and groups[i] == groups[j]:
                    continue
                for va in _spread_views(signatures[i], views_per_place):
                    for vb in _spread_views(signatures[j], views_per_place):
                        vm, ia, ib = match_view_keypoints(va.theta, va.phi, va.desc, va.cell, vb.theta, vb.phi, vb.desc)
                        if vm.inliers >= 6 and vm.spread >= ASSET_MIN_SPREAD:
                            out.append(va.desc[ia])
                            out.append(vb.desc[ib])
        if not out:
            return AssetFilter()
        d = np.concatenate(out)
        if len(d) > max_desc:  # keep a deterministic, evenly spaced subset
            d = d[np.linspace(0, len(d) - 1, max_desc).astype(int)]
        return AssetFilter(d)

    def asset_mask(self, desc: np.ndarray) -> np.ndarray:
        """True for descriptors within ``hamming`` of a known asset descriptor."""
        import cv2

        if len(self.desc) == 0 or len(desc) == 0:
            return np.zeros(len(desc), bool)
        d = np.array([m.distance for m in cv2.BFMatcher(cv2.NORM_HAMMING).match(desc, self.desc)])
        return d <= self.hamming

    def strip(self, sig: PlaceSignature) -> PlaceSignature:
        views = []
        for v in sig.views:
            keep = ~self.asset_mask(v.desc)
            views.append(PlaceView(v.heading_deg, v.theta[keep], v.phi[keep], v.desc[keep], v.cell[keep]))
        return PlaceSignature(views)


def balanced(cell: np.ndarray, response: np.ndarray, n: int) -> np.ndarray:
    """Indices of at most ``n`` keypoints, taken round-robin over the screen cells (strongest first in
    each cell): the spread score rewards coverage, so the kept points should cover the view."""
    if len(cell) <= n:
        return np.arange(len(cell))
    order = np.lexsort((-response, cell))  # by cell, strongest first inside a cell
    c = cell[order]
    starts = np.searchsorted(c, c, side="left")
    rank = np.arange(len(c)) - starts  # rank inside its cell
    pick = order[np.lexsort((-response[order], rank))][:n]
    return np.sort(pick)


def _spread_views(sig: PlaceSignature, n: int) -> list[PlaceView]:
    if len(sig.views) <= n:
        return sig.views
    return [sig.views[i] for i in np.linspace(0, len(sig.views) - 1, n).astype(int)]


# ------------------------------------------------------------------ building
class SignatureBuilder:
    """Incremental: feed frames (or their keypoints) with the dead-reckoned camera heading while the
    player stands at one spot. A frame becomes a view when the camera was still since the previous
    frame (heading change <= ``STABLE_TURN_DEG``; with ``require_stable`` the keypoints must also be
    confirmed by that frame) and no kept view has a similar heading AND pitch within ``REVIEW_S``.
    Bounded: at most ``max_views`` x ``per_view`` keypoints; a weaker view at a similar heading is
    replaced."""

    def __init__(
        self,
        *,
        hfov_deg: float = 95.0,
        max_views: int = MAX_VIEWS,
        per_view: int = PER_VIEW,
        spacing_deg: float = VIEW_SPACING_DEG,
        require_stable: bool = False,
    ) -> None:
        self.hfov = hfov_deg
        self.require_stable = require_stable
        self.max_views = max_views
        self.per_view = per_view
        self.spacing = spacing_deg
        self.views: list[PlaceView] = []
        self._meta: list[tuple[float, float, float]] = []  # (heading, pitch, time) per view
        self._prev: tuple[float, FrameKeypoints] | None = None
        self.frames = 0

    def add_frame(self, image: np.ndarray, heading_deg: float, pitch_deg: float = 0.0, t_s: float = 0.0) -> bool:
        return self.add_keypoints(frame_keypoints(image, hfov_deg=self.hfov), heading_deg, pitch_deg, t_s)

    def add_keypoints(self, kp: FrameKeypoints, heading_deg: float, pitch_deg: float = 0.0, t_s: float = 0.0) -> bool:
        """Returns True when a view was added or replaced. ``pitch_deg`` / ``t_s``: a view at a known
        heading is still new when the camera looks up / down differently or when ``REVIEW_S`` have
        passed (teammates, the killer and particles differ between moments)."""
        self.frames += 1
        prev, self._prev = self._prev, (heading_deg, kp)
        if prev is None or len(kp) < MIN_VIEW_POINTS:
            return False
        h0, kp0 = prev
        dh = float(wrap180(heading_deg - h0))
        if abs(dh) > STABLE_TURN_DEG:
            return False
        if self.require_stable:
            vm, ia, _ib = match_view_keypoints(kp.theta, kp.phi, kp.desc, kp.cell, kp0.theta, kp0.phi, kp0.desc)
            # a fixed scene point moves on screen by about -dh between the frames
            if vm.inliers < MIN_VIEW_POINTS or abs(vm.d_theta + dh) > 2.0 * TOL_DEG:
                return False
            stable = kp.take(ia)
        else:
            stable = kp
        stable = stable.take(balanced(stable.cell, stable.response, self.per_view))
        view = PlaceView(heading_deg, stable.theta, stable.phi, stable.desc, stable.cell)
        near = [
            i
            for i, (h, p, t) in enumerate(self._meta)
            if abs(wrap180(h - heading_deg)) < self.spacing
            and abs(p - pitch_deg) < self.spacing / 2
            and abs(t - t_s) < REVIEW_S
        ]
        if near:
            i = max(near, key=lambda k: len(self.views[k]))
            if len(view) > len(self.views[i]) * 1.2 and len(near) == 1:
                self.views[i] = view
                self._meta[i] = (heading_deg, pitch_deg, t_s)
                return True
            return False
        if len(self.views) >= self.max_views:
            weakest = min(range(len(self.views)), key=lambda k: len(self.views[k]))
            if len(self.views[weakest]) >= len(view):
                return False
            self.views.pop(weakest)
            self._meta.pop(weakest)
        self.views.append(view)
        self._meta.append((heading_deg, pitch_deg, t_s))
        return True

    def signature(self) -> PlaceSignature:
        return PlaceSignature(list(self.views))
