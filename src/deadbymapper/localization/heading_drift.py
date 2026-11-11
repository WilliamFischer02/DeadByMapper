"""Heading drift of the dead-reckoned camera heading, solved from picture measurements (offline).

The counted heading is gated mouse X counts x the learned turn rate. ``perception.view_shift`` turns a
pair of frames whose views overlap into a gain-free measurement ``loss = counted turn - true turn``
between their two times. Many such pairs (short and long, across flicks, stops and returns) are
solved together for the DRIFT CURVE

    d(t) = counted heading(t) - true heading(t),  d(trial start) = 0

by robust least squares on time nodes: every pair says ``d(t_b) - d(t_a) = loss``; a weak prior keeps
d constant where no pair says anything (an unobserved stretch is reported by ``coverage``, never
filled with invented turns). The 360-degree ambiguity of a loss is resolved against the current
estimate in every iteration. ``find_jumps`` locates abrupt changes; ``correct_samples`` removes the
drift from a stored track (offline correction for ``track.integrate``; live behaviour is unchanged).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .track import TrackSamples

F64 = NDArray[np.float64]
MAX_NODES = 2500  # dense normal equations: 2500^2 doubles = 50 MB
FREE_LINK_DEG = 30.0  # prior sigma on a link that some pair spans (the pairs decide there)
LOST_LINK_DEG = 1000.0  # prior sigma inside a free interval (heading lost: effectively no prior)


@dataclass(frozen=True, slots=True)
class LossPair:
    t_a_s: float
    t_b_s: float
    loss_deg: float  # counted turn - true turn between t_a and t_b (wrapped; resolved mod 360)
    sigma_deg: float = 2.0


@dataclass
class DriftCurve:
    t_s: F64  # node times (s, same clock as the pairs)
    drift_deg: F64
    coverage: NDArray[np.int64]  # per link between consecutive nodes: pairs (kept) that span it
    pair_weight: F64  # robust weight per input pair (< 0.5 = treated as an outlier)
    pair_residual_deg: F64

    def at(self, t_s: F64 | float) -> F64:
        return np.interp(t_s, self.t_s, self.drift_deg)


@dataclass(frozen=True, slots=True)
class Jump:
    t0_s: float
    t1_s: float
    size_deg: float  # drift change over [t0, t1]
    step_t0_s: float  # the single largest node-to-node step inside
    step_t1_s: float
    step_deg: float
    coverage: int  # pairs spanning that step


def wrap180(a: F64 | float) -> F64:
    return (np.asarray(a, np.float64) + 180.0) % 360.0 - 180.0


def solve_drift(
    pairs: list[LossPair],
    t_start_s: float,
    t_end_s: float,
    *,
    node_s: float = 0.5,
    prior_deg: float | F64 = 1.0,
    huber: float = 2.0,
    iters: int = 10,
    free_intervals: list[tuple[float, float]] | None = None,
) -> DriftCurve:
    """Robust (Huber IRLS) least squares for d on nodes every ``node_s`` (widened so that there are at
    most ``MAX_NODES``). ``prior_deg``: sigma of the change between two consecutive nodes when no pair
    says anything (scalar or one per link). ``free_intervals``: (t0, t1) stretches where the heading
    is known to be lost (the killer carries the player and turns the camera - docs/LOCALIZATION.md
    "Heading audit"): no prior there at all, only pairs decide."""
    span = max(t_end_s - t_start_s, node_s)
    node_s = max(node_s, span / (MAX_NODES - 1))
    n = int(np.floor(span / node_s)) + 1
    t_nodes = t_start_s + node_s * np.arange(n)

    def node(t: float) -> int:
        return int(np.clip(round((t - t_start_s) / node_s), 0, n - 1))

    keep = [(node(p.t_a_s), node(p.t_b_s), p) for p in pairs]
    idx = [k for k, (a, b, _p) in enumerate(keep) if a != b]
    ei = np.array([keep[k][0] for k in idx], np.int64)
    ej = np.array([keep[k][1] for k in idx], np.int64)
    flip = ei > ej
    m0 = np.array([keep[k][2].loss_deg for k in idx], np.float64)
    m0 = np.where(flip, -m0, m0)
    ei, ej = np.minimum(ei, ej), np.maximum(ei, ej)
    sig = np.array([max(keep[k][2].sigma_deg, 1e-3) for k in idx], np.float64)
    prior = np.broadcast_to(np.asarray(prior_deg, np.float64), (max(n - 1, 0),)).copy()
    # the prior only speaks where no pair does: on spanned links it is loosened so that it does not
    # shrink measured jumps
    span_diff = np.zeros(n + 1, np.int64)
    np.add.at(span_diff, ei, 1)
    np.add.at(span_diff, ej, -1)
    spanned = np.cumsum(span_diff)[: max(n - 1, 0)] > 0
    prior = np.where(spanned, np.maximum(prior, FREE_LINK_DEG), prior)
    for f0, f1 in free_intervals or ():
        hit = (t_nodes[1:] > f0) & (t_nodes[:-1] < f1)
        prior[hit] = LOST_LINK_DEG
    wp = 1.0 / np.maximum(prior, 1e-3) ** 2
    d = np.zeros(n)
    w_rob = np.ones(len(m0))
    m = m0.copy()
    lk = np.arange(n - 1)
    for _ in range(iters):
        m = (d[ej] - d[ei]) + wrap180(m0 - (d[ej] - d[ei]))
        w = w_rob / sig**2
        A = np.zeros((n, n))
        rhs = np.zeros(n)
        np.add.at(A, (ei, ei), w)
        np.add.at(A, (ej, ej), w)
        np.add.at(A, (ei, ej), -w)
        np.add.at(A, (ej, ei), -w)
        np.add.at(rhs, ej, w * m)
        np.add.at(rhs, ei, -w * m)
        A[lk, lk] += wp
        A[lk + 1, lk + 1] += wp
        A[lk, lk + 1] -= wp
        A[lk + 1, lk] -= wp
        A[0, 0] += 1.0  # d(start) = 0
        d = np.linalg.solve(A, rhs)
        r = (d[ej] - d[ei] - m) / sig
        w_rob = np.where(np.abs(r) <= huber, 1.0, huber / np.maximum(np.abs(r), 1e-9))
    cover = np.zeros(max(n - 1, 0), np.int64)
    diff = np.zeros(n + 1, np.int64)
    good = w_rob >= 0.5
    np.add.at(diff, ei[good], 1)
    np.add.at(diff, ej[good], -1)
    cover[:] = np.cumsum(diff)[: n - 1]
    pw = np.ones(len(pairs))
    pr = np.full(len(pairs), np.nan)
    for q, k in enumerate(idx):
        pw[k] = w_rob[q]
        pr[k] = (d[ej[q]] - d[ei[q]] - m[q]) * (-1.0 if flip[q] else 1.0)
    return DriftCurve(t_nodes, d, cover, pw, pr)


LOST_STATUSES = ("carried",)  # the game turns the camera (the killer carries the player)
LOST_PAD_S = 2.0  # the hooking / drop animation after the carry belongs to it


def lost_heading_intervals(statuses: list[tuple[float, str]], pad_s: float = LOST_PAD_S) -> list[tuple[float, float]]:
    """(t0, t1) spans in which the counted heading cannot follow the camera: from the start of each
    ``carried`` status to ``pad_s`` after the next status change. ``statuses``: [(t_s, status value)]."""
    ch = sorted((float(t), str(s)) for t, s in statuses)
    out: list[tuple[float, float]] = []
    for k, (t, s) in enumerate(ch):
        if s in LOST_STATUSES and (k == 0 or ch[k - 1][1] != s):
            end = next((t2 for t2, s2 in ch[k + 1 :] if s2 != s), None)
            out.append((t, (end if end is not None else t) + pad_s))
    return out


def find_jumps(curve: DriftCurve, *, window_s: float = 3.0, min_deg: float = 4.0) -> list[Jump]:
    """Windows of ``window_s`` over which the drift changes by at least ``min_deg`` (non-overlapping,
    scanned forward), each with its largest single node step."""
    t, d = curve.t_s, curve.drift_deg
    out: list[Jump] = []
    k = 0
    n = len(t)
    while k < n - 1:
        kk = min(max(int(np.searchsorted(t, t[k] + window_s)), k + 1), n - 1)
        dd = float(d[kk] - d[k])
        if abs(dd) >= min_deg:
            q = k + int(np.argmax(np.abs(np.diff(d[k : kk + 1]))))
            cov = int(curve.coverage[q]) if len(curve.coverage) else 0
            out.append(Jump(float(t[k]), float(t[kk]), dd, float(t[q]), float(t[q + 1]), float(d[q + 1] - d[q]), cov))
            k = kk
        else:
            k += 1
    return out


def correct_samples(tr: TrackSamples, curve: DriftCurve, t_offset_s: float, deg_per_count: float) -> TrackSamples:
    """Stored track samples with the drift removed from the yaw: the corrected heading is the counted
    heading minus d(t). ``t_offset_s``: curve time of the track's t_ms = 0 (the trial start)."""
    t = t_offset_s + tr.t_ms / 1000.0
    d0 = float(curve.at(t_offset_s))
    corr = (curve.at(t) - d0) / deg_per_count
    yaw = np.round(tr.yaw - corr).astype(np.int64)
    return TrackSamples(tr.t_ms.copy(), yaw, tr.keys.copy(), None if tr.tp is None else tr.tp.copy())
