"""B3: from accepted switch icons to points (MEASURED). Research only.
Parameters FROZEN 2026-12-17 after the development trials, before any held-out scan was read.

    uv run python b3_triangulate.py <scan dir> [--json out.json] [--shuffle N]

Per trial, only icons inside the TIME GATE (from the HUD's "gates powered" to +``GATE_S``) are used. Each icon is a
ray: origin = the camera (the dead-reckoned character position, ``BOOM_M`` behind it along the counted heading),
direction = counted heading + the icon's horizontal angle in the picture. The rays are split between at most two gates
by a grid vote (a point collects the rays passing within ``TOL_DEG``), each gate's point is refined by least squares
on its rays. A point is REPORTED only if its rays are >= ``MIN_RAYS``, from camera positions >= ``MIN_BASE_M`` apart
and crossing at >= ``MIN_CROSS_DEG``: else the range along the ray is not bounded. Scores: (a) distance to where the
player then stood at an exit gate (the route's "exit_gate" stop, same frame); (b) on the owner's placed trials, the
same rays in MAP coordinates (solved route, counted heading + the solver's turn): distance of the point to the outline
(gates sit in the outer wall) and to the owner's own exit-gate points. Controls: the bearings shuffled in time
(``--shuffle``), and the same pipeline on no-power windows (a point there is false)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import common
import gates_common as gc
import numpy as np

from deadbymapper.localization.track import TrackSamples, integrate

GATE_S = 15.0
BOOM_M = 2.6  # GUESS (camera behind the character; outlook.md P2 used the same)
TOL_DEG = 5.0
MIN_RAYS = 4
MIN_BASE_M = 3.0
MIN_CROSS_DEG = 8.0
LAT_S = 0.025  # picture ~25 ms behind the input timestamps


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def track_of(session: str, trial: int) -> dict | None:
    for it in common.evidence("trial_tracks", session):
        if it.get("kind") == "track" and int(it.get("trial", 0)) == trial:
            return it
    return None


def route_frame(it: dict):
    """(t_s, x, y, heading_deg) of the dead-reckoned route, as trial_tracks made it."""
    s = TrackSamples.from_json(it["samples"])
    sts = [(float(x["t_s"]), str(x["status"])) for x in it.get("statuses", [])]
    dpc = float(it["dpc_used"])
    r = integrate(s, dpc, statuses=sts)
    return r.t_s, r.x, r.y, s.yaw.astype(float) * dpc


def rays_from(icons: list[tuple[float, float]], t, x, y, h, hfov: float) -> np.ndarray:
    """icons: (t_s, picture x) -> rows (ox, oy, bearing_deg, t, cx, cy)."""
    out = []
    for ti, px in icons:
        tt = ti - LAT_S
        hi = float(np.interp(tt, t, h))
        cx, cy = float(np.interp(tt, t, x)), float(np.interp(tt, t, y))
        hr = math.radians(hi)
        ox, oy = cx - BOOM_M * math.sin(hr), cy + BOOM_M * math.cos(hr)
        out.append((ox, oy, hi + gc.bearing_deg(px, hfov), ti, cx, cy))
    return np.array(out, float).reshape(-1, 6)


def ray_err(px: float, py: float, R: np.ndarray) -> np.ndarray:
    """Signed angle (deg) between each ray and the direction from its origin to the point; inf behind the camera."""
    d = np.degrees(np.arctan2(px - R[:, 0], -(py - R[:, 1])))
    return wrap(d - R[:, 2])


def refine(R: np.ndarray, p0: tuple[float, float]) -> tuple[np.ndarray, float]:
    p = np.array(p0, float)
    for _ in range(30):
        e = np.radians(ray_err(p[0], p[1], R))
        J = np.zeros((len(R), 2))
        for k in range(2):
            dp = np.zeros(2)
            dp[k] = 0.05
            J[:, k] = (np.radians(ray_err(*(p + dp), R)) - e) / 0.05
        w = 1.0 / np.sqrt(1.0 + (np.degrees(e) / 2.0) ** 2)  # soft L1, 2 deg scale
        A = J.T @ (J * w[:, None]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(A, -(J.T @ (w * e)))
        p = p + np.clip(step, -10, 10)
        if np.hypot(*step) < 1e-3:
            break
    return p, float(np.median(np.abs(ray_err(p[0], p[1], R))))


def two_gates(R: np.ndarray) -> list[dict]:
    if len(R) < MIN_RAYS:
        return []
    cx, cy = R[:, 0].mean(), R[:, 1].mean()
    g = np.arange(-160, 161, 2.0)
    GX, GY = np.meshgrid(g + cx, g + cy)
    X, Y = GX.ravel(), GY.ravel()
    E = np.abs(wrap(np.degrees(np.arctan2(X[:, None] - R[None, :, 0], -(Y[:, None] - R[None, :, 1]))) - R[None, :, 2]))
    near = np.min(np.hypot(X[:, None] - R[None, :, 0], Y[:, None] - R[None, :, 1]), axis=1) < 4.0
    S = np.where(E < TOL_DEG, 1 - (E / TOL_DEG) ** 2, 0.0)
    S[near] = 0
    out = []
    free = np.ones(len(R), bool)
    for _ in range(2):
        if free.sum() < MIN_RAYS:
            break
        sc = S[:, free].sum(1)
        i = int(sc.argmax())
        mine = free & (E[i] < TOL_DEG)
        if mine.sum() < MIN_RAYS:
            break
        p, med = refine(R[mine], (X[i], Y[i]))
        Rm = R[mine]
        mine2 = free & (np.abs(ray_err(p[0], p[1], R)) < TOL_DEG)
        if mine2.sum() < 2:
            free &= ~mine
            continue
        Rm = R[mine2]
        org = Rm[:, :2]
        base = float(np.max(np.hypot(org[:, 0, None] - org[None, :, 0], org[:, 1, None] - org[None, :, 1])))
        dirs = np.degrees(np.arctan2(p[0] - org[:, 0], -(p[1] - org[:, 1])))
        cross = float(np.ptp(np.unwrap(np.radians(dirs))) * 180 / math.pi)
        rng = float(np.median(np.hypot(p[0] - org[:, 0], p[1] - org[:, 1])))
        ok = len(Rm) >= MIN_RAYS and base >= MIN_BASE_M and cross >= MIN_CROSS_DEG
        out.append({"x": float(p[0]), "y": float(p[1]), "n": int(len(Rm)), "base": base, "cross": cross,
                    "range": rng, "med_err": med, "reported": bool(ok),
                    "t0": float(Rm[:, 3].min()), "t1": float(Rm[:, 3].max())})  # fmt: skip
        free &= ~mine2
    return out


MAX_PER_FRAME = 2  # two gates exist: a frame with more accepted icons is dropped whole (fail closed)


def icons_in_gate(d: dict, t0: float, t1: float) -> list[tuple[float, float]]:
    out = []
    for f in d["frames"]:
        if not (t0 <= f["t"] <= t1):
            continue
        ok = [c for c in f["c"] if c["ok"]]
        if len(ok) <= MAX_PER_FRAME:
            out += [(f["t"], c["x"]) for c in ok]
    return out


def analyse(d: dict, shuffle: int = 0, rng=None) -> dict:
    it = track_of(d["session"], d["trial"])
    res = {"key": f"{d['session']}#{d['trial']}", "map_id": d["map_id"], "power_s": d["power_s"]}
    if it is None:
        return res
    t, x, y, h = route_frame(it)
    P = d["power_s"]
    windows = [(P, P + GATE_S)] if P is not None else [(lo, lo + GATE_S) for lo in (120.0, 135.0, 150.0, 165.0)]
    pts = []
    for lo, hi in windows:
        R = rays_from(icons_in_gate(d, lo, hi), t, x, y, h, d["hfov"])
        res.setdefault("icons", 0)
        res["icons"] += len(R)
        pts += two_gates(R)
    res["points"] = pts
    stops = [s for s in it.get("stops", []) if s.get("what") == "exit_gate" and P is not None and s["t0_s"] >= P]
    res["stops"] = [(s["t0_s"], s["x"], s["y"]) for s in stops]

    def dmin(ps: list[dict]) -> float:
        return min(math.hypot(p["x"] - s0["x"], p["y"] - s0["y"]) for p in ps for s0 in stops)

    if stops and pts:
        rep = [p for p in pts if p["reported"]]
        res["d_stop_all"] = dmin(pts)
        if rep:
            res["d_stop"] = dmin(rep)
        if shuffle and P is not None:
            R = rays_from(icons_in_gate(d, P, P + GATE_S), t, x, y, h, d["hfov"])
            ds = []
            for _ in range(shuffle):
                Rs = R.copy()
                Rs[:, 2] = Rs[:, 2] - np.array(
                    [gc.bearing_deg(px, d["hfov"]) for _t, px in icons_in_gate(d, P, P + GATE_S)]
                )
                az = np.array([gc.bearing_deg(px, d["hfov"]) for _t, px in icons_in_gate(d, P, P + GATE_S)])
                Rs[:, 2] += rng.permutation(az)
                q = [p for p in two_gates(Rs) if p["reported"]]
                if q:
                    ds.append(dmin(q))
            res["shuffled"] = {"n_with_point": len(ds), "runs": shuffle, "median": float(np.median(ds)) if ds else None}
    if P is not None and PLACED and res["key"] in PLACED:
        pl = PLACED[res["key"]]
        if pl.heading is not None and len(pl.anchors) >= MIN_PLAYER_POINTS:
            R = rays_from(icons_in_gate(d, P, P + GATE_S), pl.t, pl.x, pl.y, pl.heading, d["hfov"])
            mp = two_gates(R)
            from deadbymapper.localization.truth_ledger import distance_to_outline

            gates = [(a[2], a[3]) for a in pl.anchors if a[1] == "exit_gate"]
            res["map_points"] = [
                {**q, "d_wall": distance_to_outline(q["x"], q["y"], pl.outline) if len(pl.outline) else None,
                 "d_pin": min((math.hypot(q["x"] - gx, q["y"] - gy) for gx, gy in gates), default=None)}
                for q in mp
            ]  # fmt: skip
            res["player_points"] = len(pl.anchors)
            res["gate_pins"] = len(gates)
    return res


PLACED: dict = {}
MIN_PLAYER_POINTS = 3  # older whole-route placements (no keyframes) were made at other turn rates: not used


def main() -> int:
    src = Path(sys.argv[1])
    shuffle = int(sys.argv[sys.argv.index("--shuffle") + 1]) if "--shuffle" in sys.argv else 0
    rng = np.random.default_rng(0)
    if "--placed" in sys.argv:
        import placed

        PLACED.update(placed.placed_trials())
    out = []
    # --fov16x10 X: sensitivity only (decided before the held-out read): the laptop's 16:9 trial picture measures about
    # 96 deg wide (A2), its ini says 87. The frozen score uses the ini value.
    fov_lap = float(sys.argv[sys.argv.index("--fov16x10") + 1]) if "--fov16x10" in sys.argv else 0.0
    for p in sorted(src.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if fov_lap and d["hfov"] < 94:
            d["hfov"] = fov_lap
        out.append(analyse(d, shuffle, rng))
    rows = []
    for r in out:
        pts = r.get("points", [])
        desc = "; ".join(f"{'R' if q['reported'] else '-'} n{q['n']} base {q['base']:.0f} cross {q['cross']:.0f} "
                         f"rng {q['range']:.0f} err {q['med_err']:.1f}" for q in pts)  # fmt: skip
        rows.append(
            [
                r["key"],
                (r["map_id"] or "")[:20],
                r.get("icons", 0),
                desc or "-",
                r.get("stops", [None])[0][0] if r.get("stops") else "-",
                r.get("d_stop", float("nan")),
                r.get("d_stop_all", float("nan")),
                (r.get("shuffled") or {}).get("median") or float("nan"),
                f"{(r.get('shuffled') or {}).get('n_with_point', '-')}/{(r.get('shuffled') or {}).get('runs', '-')}",
            ]
        )
    print(common.md_table(["trial", "map", "icons in gate", "points (R = reported)", "gate stop t", "d stop (reported)",
                           "d stop (any)", "shuffled median", "shuffled runs w/ point"], rows))  # fmt: skip
    mrows = []
    for r in out:
        for q in r.get("map_points", []):
            nan = float("nan")
            dw = nan if q["d_wall"] is None else q["d_wall"]
            dp = nan if q["d_pin"] is None else q["d_pin"]
            rep = "R" if q["reported"] else "-"
            key, mid = r["key"], (r["map_id"] or "")[:22]
            mrows.append([key, mid, r.get("player_points"), r.get("gate_pins"), rep, q["n"], round(q["range"]), dw, dp])
    if mrows:
        print()
        print(common.md_table(["trial", "map", "player points", "gate pins", "reported", "rays", "range m",
                               "point to outline m", "point to nearest gate pin m"], mrows))  # fmt: skip
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
