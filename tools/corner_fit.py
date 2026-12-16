"""Offline corner fit: F8 presses in outline corners + the dead-reckoned route -> a TRUE pose track (or "ambiguous").

    uv run python tools/corner_fit.py --map thompson_house --trial <trial.json> [--out fit.json]
    uv run python tools/corner_fit.py --session <learn session folder> --out <scratch>/fit.json [--dpc 0.11]
    uv run python tools/corner_fit.py --selftest          # synthetic trials only (also tests/test_corner_fit.py)

Research tool (docs/research/2026-12-16/observability.md, "corner protocol"). Nothing live uses it.

Input (``--trial``): JSON ``{"track": [[t, x, y], ...], "presses": [t, ...]}`` - the dead-reckoned route in the
ODOMETRY frame (metres, +y down, as `localization` integrates it from the player's own keys and mouse) and the
times of the F8 presses the player made standing in outline corners.

``--session``: the same from a recorded learn session, READ ONLY - map, trial span and own HUD status from its
events, the route from the knowledge folder's ``trial_tracks`` evidence (else ``track.integrate`` on the recorded
input), F8 notes inside the trial. Presses while downed / carried / hooked are ignored, presses within 3 s merged, a
new leg set starts after every such stretch. Prints one sentence; writes the JSON (never into the user folder):
true pose track, turn rate, speed scale, heading drift per minute, outline scale per leg, median corner error.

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
import os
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


# ------------------------------------------------------------------------------------------- recorded sessions
BAD_STATUSES = {"downed", "carried", "hooked"}  # the camera is not the player's: presses ignored, heading lost
MERGE_S = 3.0  # presses closer than this are one press


def _map_poly(map_id: str) -> list[list[float]] | None:
    hits = list((ROOT / "data" / "maps").glob(f"*/{map_id}.json"))
    if not hits:
        return None
    return json.loads(hits[0].read_text(encoding="utf-8")).get("bounds_polygon_m")


class _ReadOnlyKnowledge:
    """``section()`` like the KnowledgeStore, without creating or writing anything."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def section(self, name: str) -> dict:  # type: ignore[type-arg]
        try:
            d = json.loads((self.root / f"{name}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return d if isinstance(d, dict) else {}


def _user_root() -> Path | None:
    env = os.environ.get("DBM_USER_DIR")
    if env:
        return Path(env)
    lad = os.environ.get("LOCALAPPDATA")
    return Path(lad) / "DeadByMapper" if lad else None


def _inside_user_folder(path: Path) -> bool:
    roots = [r for r in (_user_root(),) if r is not None]
    lad = os.environ.get("LOCALAPPDATA")
    if lad:
        roots.append(Path(lad) / "DeadByMapper")
    rp = path.resolve()
    return any(rp == r.resolve() or r.resolve() in rp.parents for r in roots)


def turn_rate_for(session_meta: dict, knowledge: Path | None) -> tuple[float, str]:  # type: ignore[type-arg]
    """The turn rate the app would integrate this session with (learned for its settings, else the seed)."""
    from deadbymapper.input.turn_prior import load_seed, select_prior
    from deadbymapper.learning.learners.mouse_yaw import learned_yaw

    gs = session_meta.get("game_settings") if isinstance(session_meta.get("game_settings"), dict) else {}
    if knowledge is not None and knowledge.exists():
        ro = _ReadOnlyKnowledge(knowledge)
        got = learned_yaw(ro, gs)  # type: ignore[arg-type]
        if got is not None:
            return got[0], "learned"
        prior = select_prior(ro.section("mouse_yaw").get("by_settings", {}), gs, load_seed())
    else:
        prior = select_prior({}, gs, load_seed())
    if prior.deg_per_count is not None:
        return float(prior.deg_per_count), str(prior.source)
    return 0.04, "placeholder"


def _procrustes(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Residuals (m) after the best rotation + scale + shift of ``src`` onto ``dst``."""
    zs = src[:, 0] + 1j * src[:, 1]
    zd = dst[:, 0] + 1j * dst[:, 1]
    zs0, zd0 = zs - zs.mean(), zd - zd.mean()
    a = (np.conj(zs0) @ zd0) / max(1e-9, float(np.real(np.conj(zs0) @ zs0)))
    return np.abs(zs0 * a - zd0)


def measure(
    cand: Candidate,
    poly: list[list[float]],
    presses: list[float],
    t_s: np.ndarray,
    xy: np.ndarray,
    yaw: np.ndarray,
    dpc_used: float,
) -> dict:  # type: ignore[type-arg]
    """What a unique fit measures: turn rate, speed scale, heading drift, outline scale per leg."""
    S = corner_stands(poly)
    D = np.stack([np.interp(presses, t_s, xy[:, i]) for i in (0, 1)], axis=1)
    inl = [k for k, c in enumerate(cand.assignment) if c >= 0]
    legs = []
    step = np.hypot(*np.diff(xy, axis=0).T)
    for a, b in itertools.pairwise(inl):
        d = D[b] - D[a]
        v = S[cand.assignment[b]] - S[cand.assignment[a]]
        m = (t_s[1:] > presses[a]) & (t_s[1:] <= presses[b]) & (step > 1e-6)
        ybar = float(np.average(yaw[1:][m], weights=step[m])) if m.any() else float(np.interp(presses[a], t_s, yaw))
        legs.append(
            {
                "corners": [cand.assignment[a], cand.assignment[b]],
                "t_mid_s": 0.5 * (presses[a] + presses[b]),
                "outline_m": float(np.hypot(*v)),
                "route_m": float(np.hypot(*d)),
                "offset_deg": _angle(v) - _angle(d),
                "yaw_counts": ybar,
            }
        )
    out: dict = {"legs": len(legs)}  # type: ignore[type-arg]
    ratios = np.array([lg["outline_m"] / max(lg["route_m"], 1e-6) for lg in legs])
    out["speed_scale"] = float(np.median(ratios))  # true / dead-reckoned distance
    offs = np.unwrap(np.radians([lg["offset_deg"] for lg in legs]))
    offs = np.degrees(offs)
    ys = np.array([lg["yaw_counts"] for lg in legs])
    if len(legs) >= 2 and np.ptp(ys) > 1.0 / max(dpc_used, 1e-6) * 30.0:
        A = np.vstack([ys, np.ones_like(ys)]).T
        slope, c0 = np.linalg.lstsq(A, offs, rcond=None)[0]
        out["turn_rate_deg_per_count"] = float(dpc_used + slope)
        out["turn_rate_vs_used"] = float((dpc_used + slope) / dpc_used - 1.0)
        resid = offs - (slope * ys + c0)
    else:
        out["turn_rate_deg_per_count"] = None  # the legs did not turn enough between them to tell
        resid = offs - offs.mean()
    if len(legs) >= 3:
        tm = np.array([lg["t_mid_s"] for lg in legs]) / 60.0
        out["heading_drift_deg_per_min"] = float(np.median(np.abs(np.diff(resid)) / np.maximum(np.diff(tm), 1e-3)))
    else:
        out["heading_drift_deg_per_min"] = None
    out["outline_scale_per_leg"] = [
        {"corners": lg["corners"], "scale": float(r / out["speed_scale"])} for lg, r in zip(legs, ratios, strict=True)
    ]
    out["legs_detail"] = legs
    return out


def analyse_session(
    session_dir: Path,
    trial_index: int | None = None,
    map_id: str | None = None,
    dpc: float | None = None,
    knowledge: Path | None = None,
) -> dict:  # type: ignore[type-arg]
    """The recorded session -> the corner fit per leg set, the verdict and the measured errors."""
    from deadbymapper.core.events import PlayerStatusObserved, UserMark
    from deadbymapper.learning.session import SessionData
    from deadbymapper.localization.input_trace import InputTrace
    from deadbymapper.localization.track import TRACK_HZ, TrackSamples, integrate, sample_trace

    sess = SessionData(session_dir)
    trials = sess.trials
    if not trials:
        return {"verdict": "no trial in this session", "session": sess.id}
    marks_all = [e for e in sess.events_of(UserMark) if e.kind == "note"]
    if trial_index is None:  # the trial with the most F8 notes
        trial_index = max(
            range(len(trials)),
            key=lambda k: sum(1 for m in marks_all if trials[k].start_ns <= m.ts_ns <= trials[k].end_ns),
        )
    tr = trials[trial_index]
    mid = map_id or tr.map_id
    poly = _map_poly(mid) if mid else None
    if poly is None:
        return {"verdict": f"map unknown ({mid})", "session": sess.id, "trial": trial_index}
    if knowledge is None:
        ur = _user_root()
        knowledge = ur / "knowledge" if ur else None
    if dpc is not None:
        dpc_used, dpc_src = float(dpc), "given"
    else:
        dpc_used, dpc_src = turn_rate_for(sess.meta, knowledge)
    # the route: trial_tracks evidence when the knowledge has it (read only), else the same integration
    samples = None
    route_src = "integrated"
    if knowledge is not None:
        try:
            doc = json.loads((knowledge / "evidence" / "trial_tracks" / f"{sess.id}.json").read_text(encoding="utf-8"))
            for it in doc.get("items", []):
                if it.get("kind") == "track" and abs(int(it["start_ns"]) - tr.start_ns) < 30_000_000_000:
                    samples = TrackSamples.from_json(it["samples"])
                    start_ns = int(it["start_ns"])
                    route_src = "trial_tracks evidence"
                    break
        except (OSError, ValueError, KeyError):
            samples = None
    if samples is None:
        start_ns = tr.start_ns
        samples = sample_trace(InputTrace.from_events(sess.events), tr.start_ns, tr.end_ns, TRACK_HZ)
    statuses = [
        ((e.ts_ns - start_ns) / 1e9, str(e.status.value))
        for e in sess.events_of(PlayerStatusObserved, tr.start_ns, tr.end_ns)
    ]
    route = integrate(samples, dpc_used, statuses=statuses)
    t_s = route.t_s
    xy = np.stack([route.x, route.y], axis=1)
    yaw = samples.yaw.astype(float)

    def status_at(t: float) -> str:
        cur = "healthy"
        for ts, st in statuses:
            if ts <= t:
                cur = st
        return cur

    raw = sorted((m.ts_ns - start_ns) / 1e9 for m in marks_all if tr.start_ns <= m.ts_ns <= tr.end_ns)
    ignored = [t for t in raw if status_at(t) in BAD_STATUSES]
    kept: list[float] = []
    merged = 0
    for t in (t for t in raw if status_at(t) not in BAD_STATUSES):
        if kept and t - kept[-1] < MERGE_S:
            merged += 1
            continue
        kept.append(t)
    # leg sets: a new one after every stretch in which the camera was not the player's
    breaks = []
    cur_bad = None
    for ts, st in statuses:
        if st in BAD_STATUSES and cur_bad is None:
            cur_bad = ts
        elif st not in BAD_STATUSES and cur_bad is not None:
            breaks.append((cur_bad, ts))
            cur_bad = None
    if cur_bad is not None:
        breaks.append((cur_bad, float(t_s[-1])))
    edges = [float(t_s[0])] + [x for b in breaks for x in b] + [float(t_s[-1])]
    spans = [(edges[i], edges[i + 1]) for i in range(0, len(edges) - 1, 2)]
    sets = []
    for lo, hi in spans:
        ps = [t for t in kept if lo <= t <= hi]
        m = (t_s >= lo) & (t_s <= hi)
        entry: dict = {"span_s": [round(lo, 2), round(hi, 2)], "presses_s": [round(t, 2) for t in ps]}  # type: ignore[type-arg]
        if len(ps) < 2:
            entry["status"] = "too few presses"
            sets.append(entry)
            continue
        track = np.column_stack([t_s[m], xy[m]])
        r = fit(poly, track, ps)
        entry["status"] = r.status
        entry["lr_best_vs_next"] = r.lr_best_vs_next
        entry["candidates"] = [{k: v for k, v in asdict(c).items() if k != "track"} for c in r.candidates[:4]]
        if r.status == "unique":
            best = r.candidates[0]
            meas = measure(best, poly, ps, t_s[m], xy[m], yaw[m], dpc_used)
            # corner error: re-integrate with the measured turn rate and speed scale, one rigid fit
            dpc2 = meas["turn_rate_deg_per_count"] or dpc_used
            r2 = integrate(samples, dpc2, speed_scale=meas["speed_scale"], statuses=statuses)
            xy2 = np.stack([r2.x, r2.y], axis=1)
            inl = [k for k, c in enumerate(best.assignment) if c >= 0]
            D2 = np.stack([np.interp([ps[k] for k in inl], t_s, xy2[:, i]) for i in (0, 1)], axis=1)
            S = corner_stands(poly)
            res = _procrustes(D2, S[[best.assignment[k] for k in inl]])
            meas["median_corner_error_m"] = float(np.median(res))
            entry["measured"] = meas
            pt = np.array(r.track or [])
            if len(pt):
                keep = (pt[:, 0] >= ps[0]) & (pt[:, 0] <= ps[-1])
                entry["true_pose_track"] = [[round(a, 2), round(b, 2), round(c, 2)] for a, b, c in pt[keep]]
        sets.append(entry)
    uniq = [e for e in sets if e["status"] == "unique"]
    amb = [e for e in sets if e["status"] == "ambiguous"]
    if uniq:
        e = min(uniq, key=lambda x: x["measured"]["median_corner_error_m"])
        n = sum(1 for c in e["candidates"][0]["assignment"] if c >= 0)
        verdict = f"unique, {e['measured']['median_corner_error_m']:.1f} m median corner error ({n} corners)"
    elif amb:
        k = max(2, sum(1 for c in amb[0]["candidates"] if c["score"] >= amb[0]["candidates"][0]["score"] - 3.0))
        verdict = "two places fit equally" if k == 2 else f"{k} places fit equally"
    elif any(e["status"] == "no fit" for e in sets):
        verdict = "no corner sequence fits (not the outer wall, or the outline is wrong)"
    else:
        verdict = "too few corners"
    return {
        "verdict": verdict,
        "session": sess.id,
        "trial": trial_index,
        "map_id": mid,
        "route_source": route_src,
        "turn_rate_used": dpc_used,
        "turn_rate_source": dpc_src,
        "presses": {"recorded": len(raw), "ignored_downed_carried_hooked": len(ignored), "merged": merged},
        "leg_sets": sets,
    }


def write_synthetic_session(
    out_dir: Path,
    poly: list[list[float]],
    map_id: str,
    rng: np.random.Generator,
    *,
    corners: tuple[int, ...] = (4,),
    dpc_true: float = 0.11,
    speed_true: float = 0.95,
    hook_turn_deg: float = 120.0,
    false_press: bool = False,
    double_press: bool = True,
    press_while_hooked: bool = True,
    heading_noise_deg: float = 1.5,
) -> dict:  # type: ignore[type-arg]
    """A session folder in the recorder's format (events.jsonl + meta.json) of a trial that follows the corner
    protocol: ``corners`` = presses per leg set; between sets the player is downed, carried and hooked (the
    camera turns by ``hook_turn_deg`` without counts and the player ends up elsewhere). Synthetic only."""
    from deadbymapper.core.events import (
        InputFocusChanged,
        KeyEvent,
        MapIdentified,
        MapSource,
        MatchState,
        MatchStateChanged,
        MouseDelta,
        PlayerStatus,
        PlayerStatusObserved,
        UserMark,
        to_record,
    )
    from deadbymapper.input.keymap import Action, KeyMap

    km = KeyMap.load()
    vk_fwd = min(km.bindings[Action.MOVE_FORWARD])
    vk_run = min(km.bindings[Action.SPRINT])
    out_dir.mkdir(parents=True, exist_ok=True)
    S = corner_stands(poly)
    nc = len(S)
    ev: list = []  # type: ignore[type-arg]
    t = 1_000_000_000_000
    counts = 0.0
    offset = float(rng.uniform(0, 360))  # true heading = counts * dpc_true + offset
    pos = S[int(rng.integers(nc))].copy()
    truth: dict = {"presses": [], "corners": []}  # type: ignore[type-arg]

    def at(dt_s: float) -> int:
        return t + int(dt_s * 1e9)

    ev.append(MatchStateChanged(ts_ns=t - 6_000_000_000, state=MatchState.LOADING))
    ev.append(MapIdentified(ts_ns=t - 5_000_000_000, map_id=map_id, confidence=1.0, source=MapSource.OCR_INTRO))
    ev.append(MatchStateChanged(ts_ns=t, state=MatchState.IN_MATCH))
    ev.append(InputFocusChanged(ts_ns=t + 1000, camera_control=True))
    ev.append(PlayerStatusObserved(ts_ns=t + 2000, status=PlayerStatus.HEALTHY))
    t += 1_000_000_000

    def walk_to(target: np.ndarray) -> None:
        nonlocal t, counts, pos
        v = target - pos
        L = float(np.hypot(*v))
        if L < 0.1:
            return
        hdg = math.degrees(math.atan2(v[0], -v[1]))  # 0 = up, clockwise
        cur = counts * dpc_true + offset
        dc = round(((hdg - cur + 180.0) % 360.0 - 180.0 + rng.normal(0, heading_noise_deg)) / dpc_true)
        counts += dc
        ev.append(MouseDelta(ts_ns=t, dx=int(dc), dy=0))
        t += 50_000_000
        ev.append(KeyEvent(ts_ns=t, vk=vk_run, down=True))
        ev.append(KeyEvent(ts_ns=t + 1000, vk=vk_fwd, down=True))
        dur = L / (4.0 * speed_true)
        t = at(dur)
        ev.append(KeyEvent(ts_ns=t, vk=vk_fwd, down=False))
        ev.append(KeyEvent(ts_ns=t + 1000, vk=vk_run, down=False))
        pos = target.copy()
        t += 300_000_000

    def press() -> None:
        nonlocal t
        ev.append(UserMark(ts_ns=t, kind="note"))
        truth["presses"].append(t)
        t += 1_000_000_000

    for si, n in enumerate(corners):
        if si > 0:  # downed, carried, hooked: heading lost, the player ends up somewhere else
            for st in (PlayerStatus.DOWNED, PlayerStatus.CARRIED, PlayerStatus.HOOKED):
                ev.append(PlayerStatusObserved(ts_ns=t, status=st))
                t += 5_000_000_000
                if st == PlayerStatus.HOOKED and press_while_hooked:
                    ev.append(UserMark(ts_ns=t, kind="note"))
                    t += 2_000_000_000
            ev.append(PlayerStatusObserved(ts_ns=t, status=PlayerStatus.INJURED))
            offset += hook_turn_deg
            pos = S[int(rng.integers(nc))] + rng.normal(0, 1.0, 2)
            t += 1_000_000_000
        k = int(np.argmin(np.hypot(*(S - pos).T)))
        direction = 1 if rng.uniform() < 0.5 else -1
        walk_to(S[k])
        press()
        truth["corners"].append([k])
        if double_press:
            ev.append(UserMark(ts_ns=t - 200_000_000, kind="note"))
        for j in range(1, n):
            k = (k + direction) % nc
            if false_press and si == 0 and j == 2:
                mid = (pos + S[k]) / 2
                walk_to(mid)
                ev.append(UserMark(ts_ns=t, kind="note"))
                t += 1_000_000_000
            walk_to(S[k])
            press()
            truth["corners"][-1].append(k)
    ev.append(MatchStateChanged(ts_ns=t + 5_000_000_000, state=MatchState.POST_MATCH))
    ev.sort(key=lambda e: e.ts_ns)
    with (out_dir / "events.jsonl").open("w", encoding="utf-8") as f:
        for e in ev:
            f.write(json.dumps(to_record(e), separators=(",", ":")) + "\n")
    (out_dir / "meta.json").write_text(json.dumps({"synthetic": True, "game_settings": {}}), encoding="utf-8")
    truth.update({"dpc_true": dpc_true, "speed_true": speed_true})
    return truth


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map")
    ap.add_argument("--trial", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--session", type=Path, help="a recorded learn session folder (read only)")
    ap.add_argument("--trial-index", type=int, help="which trial of the session (default: most F8 notes)")
    ap.add_argument("--dpc", type=float, help="turn rate to integrate with (default: learned / seed, read only)")
    ap.add_argument("--knowledge", type=Path, help="knowledge folder to read the turn rate / routes from")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.out and _inside_user_folder(a.out):
        print(f"refusing to write into the user folder: {a.out}")
        return 2
    if a.session:
        res = analyse_session(a.session, a.trial_index, a.map, a.dpc, a.knowledge)
        print(res["verdict"])
        out = a.out or Path.cwd() / f"corner_fit_{res.get('session', 'session')}_t{res.get('trial', 0)}.json"
        if _inside_user_folder(out):
            print(f"refusing to write into the user folder: {out}")
            return 2
        out.write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(f"written: {out}")
        return 0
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
        a.out.write_text(json.dumps(asdict(r), indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
