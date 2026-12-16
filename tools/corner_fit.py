"""Offline corner fit: F8 presses in outline corners + the dead-reckoned route -> a TRUE pose track (or "ambiguous").

    uv run python tools/corner_fit.py --map thompson_house --trial <trial.json> [--out fit.json]
    uv run python tools/corner_fit.py --selftest          # synthetic trials only (also tests/test_corner_fit.py)

Research tool (docs/research/2026-12-16/observability.md, "corner protocol"). Nothing live uses it.

Input (``--trial``): JSON ``{"track": [[t, x, y], ...], "presses": [t, ...]}`` - the dead-reckoned route in the
ODOMETRY frame (metres, +y down, as `localization` integrates it from the player's own keys and mouse) and the
times of the F8 presses the player made standing in outline corners. Making that file from a learn session is not
done here (the `trial_tracks` evidence holds the route; the F8 marks are in the session's events).

Method: every press is "in some corner of the outline, or (rarely) not at a corner at all"; the protocol walks along
the outer wall, so pressed corners are neighbours along the outline. The fit enumerates such assignments (pruned by
leg length), and scores each leg between two presses against its corner-to-corner vector: the length ratio (speed
scale) and the heading offset, where consecutive offsets may differ by a small drift or a heading JUMP (a mixture,
as docs/LOCALIZATION.md measures them); a fixed cost per press called "not a corner"; and the share of the pinned
route (every leg sent onto its two corners by a 2-point similarity) that lies outside the outline. All distinct
solutions are kept; the answer is UNIQUE only when the best beats the runner-up by a likelihood ratio of at least
``UNIQUE_LR``. A symmetric outline (a square, a
rectangle, Azarov's 180 deg twin) returns its twins as equal - the fit never picks one of them.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from deadbymapper.core.geometry import points_in_polygon  # noqa: E402

INSET_M = 1.5  # where a player stands in a corner: this far from both walls
SIGMA_M = 2.0  # corner standing error (m)
FALSE_COST = 4.0  # nats per press called "not a corner" (an inner wall taken for the outer one)
OUTSIDE_COST = 1.0  # nats per metre the pinned route lies outside the outline beyond its tolerance (mean)
OUT_TOL_M = 2.0  # tolerance at a pinned corner ...
OUT_TOL_PER_M = 0.15  # ... growing with the distance from the nearest pinned corner (a heading jump inside a leg)
UNIQUE_LR = 20.0  # best / runner-up likelihood ratio needed to call the fit unique
MAX_FALSE = 1


def corner_stands(poly: list[list[float]] | np.ndarray, inset: float = INSET_M) -> np.ndarray:
    """The point inside each outline corner that is ``inset`` m from both walls (convex and concave corners)."""
    P = np.asarray(poly, dtype=float)
    n = len(P)
    area2 = float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))
    sgn = 1.0 if area2 > 0 else -1.0
    out = np.zeros_like(P)
    for i in range(n):
        a, v, b = P[i - 1], P[i], P[(i + 1) % n]
        e1 = (v - a) / max(1e-9, float(np.hypot(*(v - a))))
        e2 = (b - v) / max(1e-9, float(np.hypot(*(b - v))))
        n1 = sgn * np.array([-e1[1], e1[0]])
        n2 = sgn * np.array([-e2[1], e2[0]])
        out[i] = v + inset * (n1 + n2) / max(1.0 + float(n1 @ n2), 0.2)
    return out


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _angle(v: np.ndarray) -> float:
    return math.degrees(math.atan2(float(v[1]), float(v[0])))


def pin_leg(d0: np.ndarray, d1: np.ndarray, s0: np.ndarray, s1: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """The 2-point similarity that sends d0 -> s0 and d1 -> s1, applied to ``pts`` (complex arithmetic)."""
    zd0, zd1, zs0, zs1 = (complex(*x) for x in (d0, d1, s0, s1))
    a = (zs1 - zs0) / (zd1 - zd0) if abs(zd1 - zd0) > 1e-9 else 1.0
    z = (pts[:, 0] + 1j * pts[:, 1] - zd0) * a + zs0
    return np.stack([z.real, z.imag], axis=1)


def outside_excess(poly: list[list[float]], pts: np.ndarray, tol: np.ndarray) -> np.ndarray:
    """Metres each point lies outside the outline BEYOND its tolerance (0 inside)."""
    P = np.asarray(poly, dtype=float)
    inside = points_in_polygon(pts[:, 0], pts[:, 1], poly)
    a, b = P, np.roll(P, -1, axis=0)
    ab = b - a
    t = np.clip(((pts[:, None, :] - a[None]) * ab[None]).sum(-1) / np.maximum((ab**2).sum(-1), 1e-9)[None], 0.0, 1.0)
    q = a[None] + t[..., None] * ab[None]
    d = np.hypot(*(pts[:, None, :] - q).transpose(2, 0, 1)).min(axis=1)
    return np.where(inside, 0.0, np.maximum(0.0, d - tol))


@dataclass
class Candidate:
    assignment: list[int]  # corner index per press, -1 = "not a corner"
    heading_deg: float  # odometry -> map rotation on the first leg
    scale: float  # median leg length ratio (dead reckoned / outline)
    worst_turn_jump_deg: float  # largest heading change between consecutive legs
    outside_share: float
    score: float  # log-likelihood (nats), higher is better
    track: list[list[float]] = field(default_factory=list, repr=False)


@dataclass
class FitResult:
    status: str  # "unique" / "ambiguous" / "no fit" / "too few presses"
    candidates: list[Candidate] = field(default_factory=list)
    lr_best_vs_next: float | None = None
    track: list[list[float]] | None = None  # [t, x, y] in the MAP frame, only when unique


SCALE_SIGMA = 0.06  # leg length ratio spread (speed scale, haste, pushes)
TURN_SIGMA = 4.0  # deg: heading change between two legs without a jump
JUMP_SIGMA = 20.0  # deg: ... with a heading jump
JUMP_P = 0.3


def fit(
    poly: list[list[float]],
    track: np.ndarray,
    presses: list[float],
    sigma: float = SIGMA_M,
    keep: int = 8,
    consecutive: bool = True,
) -> FitResult:
    """``track``: (N, 3) [t, x, y] dead-reckoned (odometry frame); ``presses``: F8 times (s). ``consecutive``: the
    protocol - the player follows the outer wall, so the pressed corners are neighbours along the outline, in one
    direction (a press may still be "not a corner"; the sequence then continues at the next real corner).

    Each leg between two presses is compared with its corner-to-corner vector: the length ratio (scale) and the
    heading offset; consecutive offsets may differ by a small drift or a heading jump (a mixture). The pose track
    pins every leg at both of its corners (a 2-point similarity per leg), so a heading jump costs one leg, not the
    whole trial."""
    track = np.asarray(track, dtype=float)
    presses = sorted(float(p) for p in presses)
    if len(presses) < 2:
        return FitResult("too few presses")
    S = corner_stands(poly)
    D = np.stack([np.interp(presses, track[:, 0], track[:, i]) for i in (1, 2)], axis=1)
    n, nc = len(presses), len(S)
    CC = np.hypot(*(S[:, None, :] - S[None, :, :]).transpose(2, 0, 1))
    sub = track[:: max(1, len(track) // 400)]
    cands: list[Candidate] = []

    def leg_ok(i: int, j: int, ci: int, cj: int) -> bool:
        dd = float(np.hypot(*(D[i] - D[j])))
        return abs(dd - CC[ci, cj]) <= 3.0 * sigma * 1.42 + 3.0 * SCALE_SIGMA * max(dd, CC[ci, cj])

    def feasible(assign: list[int], i: int, c: int) -> bool:
        real = [(k, x) for k, x in enumerate(assign) if x >= 0]
        if any(x == c for _, x in real):
            return False
        if consecutive and real:
            if len(real) >= 2:
                step = (real[1][1] - real[0][1]) % nc
                if (c - real[-1][1]) % nc != step:
                    return False
            elif (c - real[0][1]) % nc not in (1, nc - 1):
                return False
        return not real or leg_ok(real[-1][0], i, real[-1][1], c)

    def evaluate(assign: list[int]) -> None:
        inl = [k for k, c in enumerate(assign) if c >= 0]
        if len(inl) < 2:
            return
        score = -math.log(nc) - math.log(2.0 if consecutive else nc) * (len(inl) > 1) - FALSE_COST * (n - len(inl))
        offs, ratios = [], []
        for a, b in itertools.pairwise(inl):
            d = D[b] - D[a]
            v = S[assign[b]] - S[assign[a]]
            lv, ld = float(np.hypot(*v)), float(np.hypot(*d))
            if lv < 1e-6 or ld < 1e-6:
                return
            sr = math.hypot(SCALE_SIGMA, 1.42 * sigma / lv)
            ratios.append(ld / lv)
            score += -0.5 * ((ld / lv - 1.0) / sr) ** 2 - math.log(sr)
            offs.append(_angle(v) - _angle(d))
        jumps = [abs(_wrap_deg(b - a)) for a, b in itertools.pairwise(offs)]
        for dj in jumps:
            g1 = (1 - JUMP_P) * math.exp(-0.5 * (dj / TURN_SIGMA) ** 2) / TURN_SIGMA
            g2 = JUMP_P * math.exp(-0.5 * (dj / JUMP_SIGMA) ** 2) / JUMP_SIGMA
            score += math.log(g1 + g2 + 1e-12) + math.log(JUMP_SIGMA)
        # the pose track: each leg pinned at its corners; before / after: the first / last leg's transform
        tt = sub[:, 0]
        mapped = np.zeros((len(sub), 2))
        bounds = [presses[k] for k in inl]
        for li, (a, b) in enumerate(itertools.pairwise(inl)):
            lo = -np.inf if li == 0 else presses[a]
            hi = np.inf if li == len(inl) - 2 else presses[b]
            m = (tt >= lo) & (tt <= hi)
            mapped[m] = pin_leg(D[a], D[b], S[assign[a]], S[assign[b]], sub[m, 1:])
        span = (tt >= bounds[0] - 30.0) & (tt <= bounds[-1] + 30.0)
        pins = S[[assign[k] for k in inl]]
        mp = mapped[span]
        dpin = np.hypot(*(mp[:, None, :] - pins[None]).transpose(2, 0, 1)).min(axis=1)
        exc = outside_excess(poly, mp, OUT_TOL_M + OUT_TOL_PER_M * dpin) if len(mp) else np.zeros(1)
        outside = float(np.mean(exc > 0))
        score -= OUTSIDE_COST * float(np.sum(exc)) / max(1.0, len(mp) / 10.0)
        cands.append(
            Candidate(
                list(assign),
                offs[0] % 360.0,
                float(np.median(ratios)),
                max(jumps) if jumps else 0.0,
                outside,
                score,
                [[float(t), float(x), float(y)] for t, (x, y) in zip(tt, mapped, strict=True)],
            )
        )

    def rec(assign: list[int]) -> None:
        i = len(assign)
        if i == n:
            evaluate(assign)
            return
        for c in range(nc):
            if feasible(assign, i, c):
                rec([*assign, c])
        if sum(1 for c in assign if c < 0) < MAX_FALSE and n >= 3:
            rec([*assign, -1])

    rec([])
    if not cands:
        return FitResult("no fit")
    cands.sort(key=lambda c: -c.score)
    # one placement = one solution, whichever presses it calls corners (median route distance < 3 m)
    distinct: list[Candidate] = []
    for c in cands:
        a = np.array([[x, y] for _, x, y in c.track])
        if not any(np.median(np.hypot(*(a - np.array([[x, y] for _, x, y in d.track])).T)) < 3.0 for d in distinct):
            distinct.append(c)
        if len(distinct) >= keep:
            break
    best = distinct[0]
    lr = math.exp(min(50.0, best.score - distinct[1].score)) if len(distinct) > 1 else float("inf")
    out = FitResult("unique" if lr >= UNIQUE_LR else "ambiguous", distinct, lr)
    if out.status == "unique":  # the full-rate track for the winner
        inl = [k for k, c in enumerate(best.assignment) if c >= 0]
        tt = track[:, 0]
        mapped = np.zeros((len(track), 2))
        for li, (a, b) in enumerate(itertools.pairwise(inl)):
            lo = -np.inf if li == 0 else presses[a]
            hi = np.inf if li == len(inl) - 2 else presses[b]
            m = (tt >= lo) & (tt <= hi)
            mapped[m] = pin_leg(D[a], D[b], S[best.assignment[a]], S[best.assignment[b]], track[m, 1:])
        out.track = [[float(t), float(x), float(y)] for t, (x, y) in zip(tt, mapped, strict=True)]
    return out


# ------------------------------------------------------------------------------------------- synthetic trials
def synthetic_trial(
    poly: list[list[float]],
    rng: np.random.Generator,
    n_press: int = 4,
    false_press: bool = False,
    heading_jump_deg: float = 8.0,
    scale_err: float = 0.05,
) -> tuple[dict, dict]:  # type: ignore[type-arg]
    """A route that walks along the outline through ``n_press`` consecutive corners, seen through dead reckoning
    (unknown rotation + shift, a scale error, a heading jump halfway, 0.5 m noise). Returns (trial, truth)."""
    S = corner_stands(poly)
    k0 = int(rng.integers(len(S)))
    step = 1 if rng.uniform() < 0.5 else -1
    idx = [(k0 + step * i) % len(S) for i in range(n_press)]
    pts, times, presses, t = [S[idx[0]]], [0.0], [0.0], 0.0
    for a, b in itertools.pairwise(idx):
        L = float(np.hypot(*(S[b] - S[a])))
        for u in np.linspace(0, 1, max(2, int(L / 1.0)))[1:]:
            t += L / max(2, int(L / 1.0)) / 4.0
            pts.append(S[a] + u * (S[b] - S[a]))
            times.append(t)
        presses.append(t)
    true_xy = np.array(pts)
    if false_press:  # one extra press in the middle of a leg (an inner wall taken for a corner)
        j = len(times) // 2 + 1
        presses.append(times[j])
    # dead reckoning: true steps rotated by an unknown heading, scaled, with a heading jump halfway
    th0 = rng.uniform(0, 2 * math.pi)
    sc = 1.0 + rng.normal(0, scale_err)
    steps = np.diff(true_xy, axis=0)
    hd = np.full(len(steps), th0)
    hd[len(steps) // 2 :] += math.radians(rng.normal(0, heading_jump_deg))
    c, s_ = np.cos(hd), np.sin(hd)
    odo_steps = sc * np.stack([c * steps[:, 0] - s_ * steps[:, 1], s_ * steps[:, 0] + c * steps[:, 1]], axis=1)
    odo = np.vstack([[0.0, 0.0], np.cumsum(odo_steps, axis=0)]) + rng.normal(0, 0.5, (len(true_xy), 2))
    trial = {"track": [[tt, x, y] for tt, (x, y) in zip(times, odo, strict=True)], "presses": sorted(presses)}
    truth = {"xy": true_xy.tolist(), "corners": idx}
    return trial, truth


def track_error(res: FitResult, truth: dict) -> float:  # type: ignore[type-arg]
    if res.track is None:
        return float("nan")
    a = np.array([[x, y] for _, x, y in res.track])
    b = np.array(truth["xy"])
    return float(np.median(np.hypot(*(a - b).T)))


L_SHAPE = [[0, 0], [96, 0], [96, 40], [56, 40], [56, 112], [0, 112]]
SQUARE = [[0, 0], [96, 0], [96, 96], [0, 96]]


def selftest() -> int:
    rng = np.random.default_rng(7)
    ok = wrong = 0
    for i in range(20):
        trial, truth = synthetic_trial(L_SHAPE, rng, n_press=4, false_press=(i % 5 == 4))
        r = fit(L_SHAPE, np.array(trial["track"]), trial["presses"])
        e = track_error(r, truth)
        ok += r.status == "unique" and e < 3.0
        wrong += r.status == "unique" and not e < 3.0
        print(f"L-shape {i:2d}: {r.status:9} lr {r.lr_best_vs_next or 0:9.1f} median error {e:5.2f} m")
    tr, _ = synthetic_trial(SQUARE, rng)
    rs = fit(SQUARE, np.array(tr["track"]), tr["presses"])
    print(f"square: {rs.status}, {len(rs.candidates)} distinct solutions")
    print(f"{ok} of 20 L-shape trials unique and within 3 m, {wrong} unique and wrong")
    return 0 if ok >= 16 and wrong == 0 and rs.status == "ambiguous" else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map")
    ap.add_argument("--trial", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if not (a.map and a.trial):
        ap.error("--map and --trial are required (or --selftest)")
    hits = list((ROOT / "data" / "maps").glob(f"*/{a.map}.json"))
    if not hits:
        ap.error(f"unknown map {a.map}")
    poly = json.loads(hits[0].read_text(encoding="utf-8"))["bounds_polygon_m"]
    trial = json.loads(a.trial.read_text(encoding="utf-8"))
    r = fit(poly, np.array(trial["track"], dtype=float), trial["presses"])
    print(f"{r.status}: {len(r.candidates)} distinct solutions, best / next likelihood ratio {r.lr_best_vs_next}")
    for c in r.candidates[:4]:
        print(
            f"  heading {c.heading_deg:6.1f} scale {c.scale:.3f} worst turn jump {c.worst_turn_jump_deg:5.1f} deg"
            f" outside {c.outside_share:.2f} corners {c.assignment} score {c.score:.1f}"
        )
    if a.out:
        a.out.write_text(json.dumps(asdict(r), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
