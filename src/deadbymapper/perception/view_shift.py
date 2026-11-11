"""Heading check from the picture: how far did the camera REALLY turn between two frames?

DBD's survivor camera orbits the character. Turning by ``a`` degrees shifts a scene point at distance D
from the orbit pivot by about ``a * D / (D + r)`` on screen: far scenery moves by almost the full turn,
the object at the pivot (the generator being repaired, the hook) hardly at all, and while the player
runs, near objects add parallax. A single "screen shift" of a frame pair is therefore a set of
CLUSTERS (groups of matched keypoints that moved together), not one number.

The robust use (docs/LOCALIZATION.md "Heading audit") is gain-free: compare two frames whose views
OVERLAP with a small shift. Whatever the orbit gain, a small shift means a small true turn, so

    loss = counted_turn - shift        (degrees, wrapped to [-180, 180))

is how much the dead-reckoned heading (gated mouse counts x turn rate) gained against the picture
between the two frames. A pair whose counted turn is 140 deg but whose views coincide (shift ~0)
measures a 140-deg loss directly - no gain, no chaining through the flick.

Two traps, both handled here:
- the PIVOT object stays at the same screen spot whatever the heading, so a cluster below the
  horizon near the screen centre (``ShiftCluster.pivot_like``) is never used;
- repeated assets / blur give small false clusters: a usable cluster needs ``min_n`` keypoints that
  span ``min_span_deg`` of the screen width.

Fair play: the player's own screen only (keypoints via ``perception.place.frame_keypoints``, HUD,
own character and name column masked); nothing but angles is kept.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .place import FrameKeypoints, knn_ratio

CLUSTER_TOL_DEG = 1.0  # keypoints within +-this of a common screen shift form a cluster
MIN_CLUSTER = 40  # keypoints in a usable cluster (inside stops: 0 % of claims > 10 deg at 40, 2.5 % at 20)
MIN_SPAN_DEG = 25.0  # ... spanning at least this much of the screen width
MAX_SHIFT_DEG = 30.0  # beyond this the orbit gain (0.8-1.0) makes the loss uncertain
STRONG_LOSS_DEG = 20.0  # a pair claiming a loss above this needs STRONG_CLUSTER keypoints
STRONG_CLUSTER = 60
PIVOT_PHI_DEG = -3.0  # below the horizon ...
PIVOT_THETA_DEG = 20.0  # ... and near the screen centre: the orbit pivot object
SAME_SPOT_M = 2.0  # at the same spot the farthest-moving cluster is the far scenery
GAIN_COMP = 1.1  # 1 / typical far-scenery gain (screen shift per degree of turn, measured 0.85-0.95)


@dataclass(frozen=True, slots=True)
class ShiftCluster:
    shift_deg: float  # theta_a - theta_b: positive = the scene moved left = the camera turned right
    n: int
    span_deg: float  # horizontal extent of the members on screen (frame a)
    phi_deg: float  # median elevation of the members (above the screen centre = +)
    abs_theta_deg: float  # median |horizontal angle| of the members

    @property
    def pivot_like(self) -> bool:
        return self.phi_deg < PIVOT_PHI_DEG and self.abs_theta_deg < PIVOT_THETA_DEG

    def usable(self, min_n: int = MIN_CLUSTER, min_span_deg: float = MIN_SPAN_DEG) -> bool:
        return self.n >= min_n and self.span_deg >= min_span_deg and not self.pivot_like


def wrap180(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _densest(vals: np.ndarray, tol: float) -> np.ndarray:
    s = np.sort(vals)
    hi = np.searchsorted(s, s + 2 * tol, side="right")
    k = int(np.argmax(hi - np.arange(len(s))))
    m = np.abs(vals - (s[k] + tol)) <= tol
    if m.any():
        m = np.abs(vals - float(np.mean(vals[m]))) <= tol
    return m


def shift_clusters(
    d_theta: np.ndarray,
    theta: np.ndarray,
    phi: np.ndarray,
    *,
    tol: float = CLUSTER_TOL_DEG,
    k: int = 3,
    min_n: int = 6,
) -> list[ShiftCluster]:
    """Up to ``k`` groups of matched keypoints sharing one horizontal screen shift (greedy densest
    windows of +-``tol``), largest first. ``theta`` / ``phi``: the keypoints' angles in frame a."""
    d_theta = np.asarray(d_theta, np.float64)
    theta = np.asarray(theta, np.float64)
    phi = np.asarray(phi, np.float64)
    rest = np.ones(len(d_theta), bool)
    out: list[ShiftCluster] = []
    for _ in range(k):
        if rest.sum() < min_n:
            break
        idx = np.flatnonzero(rest)[_densest(d_theta[rest], tol)]
        if len(idx) < min_n:
            break
        out.append(
            ShiftCluster(
                float(np.mean(d_theta[idx])),
                len(idx),
                float(np.ptp(theta[idx])),
                float(np.median(phi[idx])),
                float(np.median(np.abs(theta[idx]))),
            )
        )
        rest[idx] = False
    return out


def match_clusters(a: FrameKeypoints, b: FrameKeypoints, *, min_matches: int = MIN_CLUSTER) -> list[ShiftCluster]:
    """Ratio-test matches between two frames' keypoints, grouped into shift clusters."""
    ia, ib = knn_ratio(a.desc, b.desc)
    if len(ia) < min_matches:
        return []
    return shift_clusters(a.theta[ia] - b.theta[ib], a.theta[ia], a.phi[ia])


def view_shift(
    clusters: list[ShiftCluster],
    *,
    same_spot: bool,
    min_n: int = MIN_CLUSTER,
    min_span_deg: float = MIN_SPAN_DEG,
) -> ShiftCluster | None:
    """The cluster that stands for the camera turn: never the pivot object; at the same spot the one
    that moved farthest (far scenery shifts the most under the orbit camera), elsewhere the largest
    (near objects move incoherently under translation, far scenery together)."""
    ok = [c for c in clusters if c.usable(min_n, min_span_deg)]
    if not ok:
        return None
    if same_spot:
        return max(ok, key=lambda c: abs(c.shift_deg))
    return max(ok, key=lambda c: c.n)


STATIC_TOL_DEG = 0.25  # a keypoint that kept its screen position within this ...
STATIC_TURN_DEG = 15.0  # ... while the camera turned at least this much is screen-space HUD
STATIC_CELL_DEG = 1.0
STATIC_MIN_HITS = 3


class StaticMask:
    """Screen-space overlays the fixed masks miss (status-effect icons and their labels, notifications):
    keypoints that stay at the SAME screen position across a real camera turn cannot be scenery. They
    would read as "the view did not move" and fake a heading loss of the whole counted turn - seen on
    Azarov after an unhook (ELUSIVE / HASTE / ENDURANCE icons). Learned per trial from frame pairs with
    a large counted turn; ``filter`` drops keypoints in (and next to) the learned cells."""

    def __init__(self, cell_deg: float = STATIC_CELL_DEG) -> None:
        self.cell_deg = cell_deg
        self.hits: dict[tuple[int, int], int] = {}

    def _cells(self, theta: np.ndarray, phi: np.ndarray) -> list[tuple[int, int]]:
        ix = np.floor(np.asarray(theta) / self.cell_deg).astype(int)
        iy = np.floor(np.asarray(phi) / self.cell_deg).astype(int)
        return list(zip(ix.tolist(), iy.tolist(), strict=True))

    def observe(self, a: FrameKeypoints, b: FrameKeypoints, counted_turn_deg: float) -> int:
        """Count keypoints of ``a`` that did not move in ``b`` although the camera turned; returns how many."""
        if abs(counted_turn_deg) < STATIC_TURN_DEG:
            return 0
        ia, ib = knn_ratio(a.desc, b.desc)
        if len(ia) == 0:
            return 0
        d_theta = np.abs(a.theta[ia] - b.theta[ib])
        d_phi = np.abs(a.phi[ia] - b.phi[ib])
        still = (d_theta <= STATIC_TOL_DEG) & (d_phi <= STATIC_TOL_DEG)
        sel = ia[still]
        for c in self._cells(a.theta[sel], a.phi[sel]):
            self.hits[c] = self.hits.get(c, 0) + 1
        return int(still.sum())

    def cells(self, min_hits: int = STATIC_MIN_HITS) -> set[tuple[int, int]]:
        return {c for c, n in self.hits.items() if n >= min_hits}

    def filter(self, kp: FrameKeypoints, min_hits: int = STATIC_MIN_HITS) -> FrameKeypoints:
        bad = self.cells(min_hits)
        if not bad or len(kp) == 0:
            return kp
        grown = {(x + dx, y + dy) for x, y in bad for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
        keep = np.array([c not in grown for c in self._cells(kp.theta, kp.phi)], bool)
        return kp.take(np.flatnonzero(keep))


@dataclass(frozen=True, slots=True)
class HeadingLoss:
    """One gain-free measurement: how many degrees the counted heading gained on the picture."""

    loss_deg: float  # counted turn - true turn, wrapped to [-180, 180)
    sigma_deg: float
    cluster: ShiftCluster


def heading_loss(
    counted_turn_deg: float,
    cluster: ShiftCluster | None,
    *,
    gain_comp: float = GAIN_COMP,
    max_shift_deg: float = MAX_SHIFT_DEG,
) -> HeadingLoss | None:
    """``counted_turn_deg``: counted heading of frame b minus frame a (any size). None when the pair
    cannot say (no cluster, shift too large for the gain to be harmless, weak cluster for a big claim)."""
    if cluster is None or abs(cluster.shift_deg) > max_shift_deg:
        return None
    loss = wrap180(counted_turn_deg - gain_comp * cluster.shift_deg)
    if abs(loss) > STRONG_LOSS_DEG and cluster.n < STRONG_CLUSTER:
        return None
    sigma = 1.0 + 0.1 * abs(cluster.shift_deg) + 6.0 / math.sqrt(cluster.n)
    return HeadingLoss(loss, sigma, cluster)
