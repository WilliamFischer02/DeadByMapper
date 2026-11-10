"""Exit gates: "where was that gate I saw?" - remembered for the player, never guessed.

Two parts, both precision-first (a wrong gate marker is worse than none):

1. ``GateOpeningInference`` - the player opened an exit gate (language-free).
   Since 2026-11-10 the label is known ("OPEN ESCAPE", prompts.en.json) and marks the gate the moment
   the player starts on it; a labelled bar is not a run here. This inference stays as the fallback for
   a label that cannot be read (another language, a changed string):
   after the HUD showed the gates powered (generator icon replaced by the exit door), the player held
   an action whose progress BAR was on screen but whose label is none of the verified actions, for
   >= ``MIN_OPEN_S`` (an exit gate takes 20 s), and the End Game Collapse timer appeared within
   ``CONFIRM_S`` of that action ending. The collapse timer starts when the FIRST gate is opened, so
   this confirms the first gate the player opens; a second gate (timer already running) is not
   inferred. Output: ``InteractionObserved(EXIT_GATE)`` start + stop, ``detail="inferred: collapse
   timer"``, confidence 0.7. Verified live on 2026-11-10_155752 (the player's gate at 537-556 s was
   inferred, 3 s after it opened); 2026-11-09_225642 has a teammate opening one at 3956-3976 s.

2. ``GateSighter`` - an exit gate on screen -> ``ObjectSighted(kind="exit_gate", bearing, range)``.
   No game art ships: the appearance model is HARVESTED at runtime by the ``gate_appearance``
   learner from the player's own gate openings (ORB keypoints of the static scene in front of the
   camera while the lever is held - the switch box, the gate frame, the wall) and kept in the user's
   knowledge folder as binary descriptors + positions (never pixels). A model is only used once two
   openings from DIFFERENT sessions agree on the same keypoints (the intersection is the gate's own
   appearance; scenery around one particular gate spot does not survive it). Until then the
   sighter is silent.

   Bearing: horizontal screen position of the matched points through the horizontal FOV (the game's
   FieldOfView setting is horizontal), clockwise from camera forward. Range: the model was harvested
   at interaction distance (camera ~``REF_CAMERA_RANGE_M`` from the switch box, an estimate: the
   player stands at the box, the camera boom is ~2.5 m); apparent scale ``s`` of the match gives
   ``range_camera = REF / s`` and the player is ~``BOOM_M`` in front of the camera. Expected error:
   +-40 % (boom length and stand-off are not measured; scale from a similarity fit of a few dozen
   points is good to ~10-15 % at <= 15 m). Sightings need ``agree`` consecutive checks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..core.events import InteractionKind, InteractionObserved, ObjectSighted

# ------------------------------------------------------------------ 1. opening inference

MIN_OPEN_S = 12.0  # gate opening is 20 s (perks can shorten it); heals 16 s / totems 14 s carry labels
CONFIRM_S = 4.0  # the collapse timer must appear within this of the action ending (reader lag ~1.5 s)
BAR_GAP_S = 1.2  # a bar-only action survives OCR / skill-check gaps this long


class GateOpeningInference:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._run: tuple[int, int] | None = None  # (first, last) ts with a bar and no known label
        self._done: list[tuple[int, int]] = []  # finished long runs awaiting the collapse timer
        self._collapse_ns: int | None = None
        self.published = False

    def update(
        self, ts_ns: int, *, gates_powered: bool, bar_visible: bool, label_known: bool, collapse_ns: int | None
    ) -> list[InteractionObserved]:
        """Call at ~2 Hz while in a trial. ``collapse_ns``: when the collapse timer was first seen."""
        if self.published:
            return []
        if collapse_ns is not None and self._collapse_ns is None:
            self._collapse_ns = collapse_ns
        if label_known:
            # a verified label (BEING HEALED, HEAL, CLEANSE TOTEM...) owns this bar: whatever ran
            # before it is not a gate (2026-11-09_225642: a 15.5 s heal ended 0.5 s before a
            # teammate's gate started the collapse timer)
            self._run = None
        elif gates_powered and bar_visible:
            if self._run is None or ts_ns - self._run[1] > BAR_GAP_S * 1e9:
                self._close_run()
                self._run = (ts_ns, ts_ns)
            else:
                self._run = (self._run[0], ts_ns)
        elif self._run is not None and ts_ns - self._run[1] > BAR_GAP_S * 1e9:
            self._close_run()
        return self._confirm(ts_ns)

    def _close_run(self) -> None:
        if self._run is not None and (self._run[1] - self._run[0]) >= MIN_OPEN_S * 1e9:
            self._done.append(self._run)
        self._run = None

    def _confirm(self, ts_ns: int) -> list[InteractionObserved]:
        c = self._collapse_ns
        if c is None:
            self._done = [r for r in self._done if ts_ns - r[1] <= CONFIRM_S * 1e9 + 3e9]
            return []
        runs = list(self._done)
        if self._run is not None and self._run[1] - self._run[0] >= MIN_OPEN_S * 1e9:
            runs.append(self._run)  # the timer can be read before the bar has fully faded
        for t0, t1 in runs:
            if -2e9 <= c - t1 <= CONFIRM_S * 1e9:
                self.published = True
                self._run, self._done = None, []
                d = "inferred: collapse timer"
                return [
                    InteractionObserved(
                        ts_ns=t0, kind=InteractionKind.EXIT_GATE, active=True, confidence=0.7, detail=d
                    ),
                    InteractionObserved(
                        ts_ns=t1, kind=InteractionKind.EXIT_GATE, active=False, confidence=0.7, detail=d
                    ),
                ]
        return []


# ------------------------------------------------------------------ 2. appearance + sightings

ORB_W = 640  # analysis width for keypoints (720p grey / 2)
HARVEST_ROI = (0.22, 0.10, 0.78, 0.80)  # x0, y0, x1, y1: in front of the camera while holding the lever
EXCLUDE = (
    (0.40, 0.30, 0.60, 1.00),  # own character
    (0.00, 0.30, 0.13, 1.00),  # portraits, counter
    (0.80, 0.62, 1.00, 1.00),  # perks
    (0.00, 0.00, 1.00, 0.07),  # top bar
    (0.38, 0.74, 0.62, 0.90),  # action label + progress bar
)
HAMMING_MAX = 48
RATIO = 0.8
MIN_MODEL_POINTS = 20
MIN_INLIERS = 14
REF_CAMERA_RANGE_M = 3.5
BOOM_M = 2.5


@dataclass
class Keypoints:
    pts: np.ndarray  # (N, 2) float32, fractions of the frame (x / width, y / height)
    size: np.ndarray  # (N,) float32, keypoint diameter as a fraction of the width
    desc: np.ndarray  # (N, 32) uint8 ORB descriptors

    def __len__(self) -> int:
        return len(self.pts)

    @staticmethod
    def empty() -> Keypoints:
        return Keypoints(np.zeros((0, 2), np.float32), np.zeros(0, np.float32), np.zeros((0, 32), np.uint8))


@dataclass
class GateModel:
    """One harvested gate appearance (binary descriptors + positions in the reference view)."""

    kp: Keypoints
    sessions: list[str] = field(default_factory=list)
    maps: list[str] = field(default_factory=list)
    ref_range_m: float = REF_CAMERA_RANGE_M

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {"pts": self.kp.pts, "size": self.kp.size, "desc": self.kp.desc}

    @staticmethod
    def from_arrays(a: dict[str, np.ndarray], **kw) -> GateModel:
        return GateModel(
            Keypoints(
                np.asarray(a["pts"], np.float32), np.asarray(a["size"], np.float32), np.asarray(a["desc"], np.uint8)
            ),
            **kw,
        )


def _mask(h: int, w: int, roi: tuple[float, float, float, float] | None) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    x0, y0, x1, y1 = roi or (0.0, 0.0, 1.0, 1.0)
    m[int(y0 * h) : int(y1 * h), int(x0 * w) : int(x1 * w)] = 255
    for a, b, c, d in EXCLUDE:
        m[int(b * h) : int(d * h), int(a * w) : int(c * w)] = 0
    return m


_ORB_CACHE: dict[int, object] = {}


def _orb(n: int):
    import cv2

    o = _ORB_CACHE.get(n)
    if o is None:
        o = _ORB_CACHE[n] = cv2.ORB_create(nfeatures=n, fastThreshold=12, edgeThreshold=15, patchSize=15)
    return o


def orb_keypoints(image: np.ndarray, roi: tuple[float, float, float, float] | None = None, n: int = 600) -> Keypoints:
    """ORB keypoints of a frame (BGR or grey, any size) at ``ORB_W`` px, HUD + own character masked."""
    import cv2

    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h0, w0 = g.shape[:2]
    h = max(16, round(h0 * ORB_W / w0))
    g = cv2.resize(g, (ORB_W, h), interpolation=cv2.INTER_AREA)
    kps, desc = _orb(n).detectAndCompute(g, _mask(h, ORB_W, roi))
    if desc is None or not kps:
        return Keypoints.empty()
    pts = np.array([[k.pt[0] / ORB_W, k.pt[1] / h] for k in kps], np.float32)
    size = np.array([k.size / ORB_W for k in kps], np.float32)
    return Keypoints(pts, size, desc.astype(np.uint8))


def match(a: Keypoints, b: Keypoints) -> list[tuple[int, int]]:
    """Mutual-ish matches a -> b (Hamming <= HAMMING_MAX, Lowe ratio test)."""
    import cv2

    if len(a) < 2 or len(b) < 2:
        return []
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    out = []
    for pair in bf.knnMatch(a.desc, b.desc, k=2):
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance <= HAMMING_MAX and m.distance < RATIO * n.distance:
            out.append((m.queryIdx, m.trainIdx))
    return out


def similarity(a_pts: np.ndarray, b_pts: np.ndarray, *, aspect: float = 16 / 9, thr: float = 0.012):
    """RANSAC similarity a -> b in a frame with true pixel aspect -> (scale, inlier mask) or None."""
    import cv2

    if len(a_pts) < 4:
        return None
    sa = a_pts * np.array([aspect, 1.0], np.float32)
    sb = b_pts * np.array([aspect, 1.0], np.float32)
    m, inl = cv2.estimateAffinePartial2D(sa, sb, method=cv2.RANSAC, ransacReprojThreshold=thr, maxIters=500)
    if m is None or inl is None:
        return None
    scale = float(math.hypot(m[0, 0], m[1, 0]))
    return scale, inl.ravel().astype(bool)


def stable_keypoints(views: list[Keypoints], *, min_views: int = 3, tol: float = 0.012) -> Keypoints:
    """Keypoints of the middle view that re-appear at (almost) the same screen position in at least
    ``min_views - 1`` other views: the static scene in front of a camera held still (lever pulled)."""
    if not views:
        return Keypoints.empty()
    ref = views[len(views) // 2]
    hits = np.zeros(len(ref), int)
    for k, v in enumerate(views):
        if k == len(views) // 2:
            continue
        for i, j in match(ref, v):
            if np.abs(ref.pts[i] - v.pts[j]).max() <= tol:
                hits[i] += 1
    keep = hits >= (min_views - 1)
    return Keypoints(ref.pts[keep], ref.size[keep], ref.desc[keep])


def intersect_harvests(harvests: list[tuple[str, str, Keypoints]]) -> GateModel | None:
    """(session, map, keypoints) of several gate openings -> the shared appearance, or None.

    Keeps keypoints of the richest harvest that match, geometrically consistently, a harvest from a
    DIFFERENT session. Needs >= MIN_MODEL_POINTS such points."""
    if len({s for s, _m, _k in harvests}) < 2:
        return None
    best: GateModel | None = None
    for ai, (sa, ma, ka) in enumerate(harvests):
        support = np.zeros(len(ka), bool)
        others: list[str] = []
        for bi, (sb, _mb, kb) in enumerate(harvests):
            if bi == ai or sb == sa:
                continue
            pairs = match(ka, kb)
            if len(pairs) < MIN_MODEL_POINTS:
                continue
            ia = np.array([p[0] for p in pairs])
            ib = np.array([p[1] for p in pairs])
            sim = similarity(ka.pts[ia], kb.pts[ib], thr=0.02)
            if sim is None or sim[1].sum() < MIN_MODEL_POINTS:
                continue
            support[ia[sim[1]]] = True
            others.append(sb)
        if support.sum() >= MIN_MODEL_POINTS and (best is None or support.sum() > len(best.kp)):
            kp = Keypoints(ka.pts[support], ka.size[support], ka.desc[support])
            best = GateModel(kp, sessions=sorted({sa, *others}), maps=sorted({ma for _s, ma, _k in harvests if ma}))
    return best


@dataclass(frozen=True, slots=True)
class GateHit:
    ts_ns: int
    bearing_deg: float
    range_m: float
    inliers: int
    scale: float
    confidence: float


class GateSighter:
    def __init__(
        self,
        models: list[GateModel] | None = None,
        *,
        hfov_deg: float = 95.0,
        period_s: float = 1.0,
        agree: int = 2,
        republish_s: float = 5.0,
    ) -> None:
        self.models = list(models or [])
        self.hfov = hfov_deg
        self.period_ns = int(period_s * 1e9)
        self.agree = agree
        self.republish_ns = int(republish_s * 1e9)
        self._last_ns = -(10**18)
        self._streak: list[GateHit] = []
        self._pub_ns = -(10**18)
        self.checks = 0
        self.hits = 0

    @property
    def active(self) -> bool:
        return bool(self.models)

    def reset(self) -> None:
        self._streak, self._pub_ns, self._last_ns = [], -(10**18), -(10**18)

    def due(self, ts_ns: int) -> bool:
        return self.active and ts_ns - self._last_ns >= self.period_ns

    def detect(self, kp: Keypoints, ts_ns: int) -> GateHit | None:
        best: GateHit | None = None
        for m in self.models:
            pairs = match(m.kp, kp)
            if len(pairs) < MIN_INLIERS:
                continue
            ia = np.array([p[0] for p in pairs])
            ib = np.array([p[1] for p in pairs])
            sim = similarity(m.kp.pts[ia], kp.pts[ib])
            if sim is None:
                continue
            scale, inl = sim
            n = int(inl.sum())
            if n < MIN_INLIERS or not 0.12 <= scale <= 3.0:
                continue
            cx = float(np.mean(kp.pts[ib[inl], 0]))
            f = 0.5 / math.tan(math.radians(self.hfov) / 2.0)  # focal in frame widths
            bearing = math.degrees(math.atan((cx - 0.5) / f))
            r_cam = m.ref_range_m / scale
            rng = max(0.5, r_cam - BOOM_M * math.cos(math.radians(bearing)))
            conf = min(0.9, 0.35 + 0.025 * n)
            hit = GateHit(ts_ns, bearing, rng, n, scale, conf)
            if best is None or hit.inliers > best.inliers:
                best = hit
        return best

    def update(self, image: np.ndarray, ts_ns: int) -> list[ObjectSighted]:
        if not self.due(ts_ns):
            return []
        self._last_ns = ts_ns
        self.checks += 1
        hit = self.detect(orb_keypoints(image), ts_ns)
        if hit is None:
            self._streak = []
            return []
        if self._streak and abs(hit.bearing_deg - self._streak[-1].bearing_deg) > 30.0:
            self._streak = []  # not the same thing twice
        self._streak.append(hit)
        if len(self._streak) < self.agree or ts_ns - self._pub_ns < self.republish_ns:
            return []
        self._pub_ns = ts_ns
        self.hits += 1
        return [
            ObjectSighted(
                ts_ns=ts_ns,
                kind="exit_gate",
                bearing_deg=round(hit.bearing_deg, 1),
                range_m=round(hit.range_m, 1),
                confidence=round(hit.confidence, 3),
            )
        ]
