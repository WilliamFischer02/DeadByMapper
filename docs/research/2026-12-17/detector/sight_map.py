# ruff: noqa
# Research script of lane m20/detector (2026-12-17, round 2), runs in the worktree env, not shipped.
"""What a generator sighting is worth on the map (round 2, step 4), on the trials the PLAYER placed with keyframes.

Pose at a picture's time: the route solved through ALL the player's own points (``route_solve.solve_route`` - the
solver the Routes page draws with; the truth ledger's ``load``), heading on the map = counted heading + the solved
turn. Only pieces holding at least one of the player's points; nothing inside a gap (carry / hook).
The camera stands R_M behind the character. A sighting's ray: camera heading + the box's bearing.

(a) Miss: distance of the nearest generator pin (the player's own ``generator`` points of that trial) from the ray,
    among pins 0 < along <= RANGE_M ahead; pictures inside a generator stop (+-1 s) are left out. Controls: the heading
    turned by a random angle (30-330 deg), and ANOTHER placed trial's sightings (time, bearing) on this route.
(b) Triangulation: pairwise ray intersections (cameras >= 4 m apart, rays >= 20 deg apart, both 1-30 m ahead),
    clustered (radius 4 m, >= 3 intersections from >= 3 sightings at >= 2 distinct times); clusters vs pins.
(c) Pieces after a carry (heading unknown, median jump 84 deg): do this piece's rays hit OTHER pieces' pins better at
    the player's placement than with the piece turned by 30 / 60 / 90 / 180 deg about its first point?

usage: DBM_USER_DIR=<scratch user> uv run python sight_map.py <sightings dir> <out json> [--r 3.0] [--fov measured|ini]
"""

import json
import math
import os
import sys

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from deadbymapper.config.paths import knowledge_dir  # noqa: E402
from deadbymapper.learning.store import KnowledgeStore  # noqa: E402
from deadbymapper.localization import truth_ledger as tl  # noqa: E402
from deadbymapper.localization.layout_learning import map_trials  # noqa: E402
from deadbymapper.localization.route_edit import RouteEdit  # noqa: E402
from deadbymapper.localization.route_solve import route_input_from, solve_route  # noqa: E402

MEASURED_FOV = {"desktop": 95.4, "laptop": 96.1}  # lane m20/scripted (the laptop's ini says 87: 14 % off)
FOV_MODE = sys.argv[sys.argv.index("--fov") + 1] if "--fov" in sys.argv else "measured"
RANGE_M = 20.0
HIT_M = 5.0
FAR_FROM_PIN_M = 6.0


def rel_bearing(cx: float, hfov: float) -> float:
    return math.degrees(math.atan((2.0 * cx - 1.0) * math.tan(math.radians(hfov) / 2.0)))


def wrap(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def load(store, session, map_id):
    for td in map_trials(store, map_id, rejected=True):
        if td.key.startswith(session + "#") and td.manual is not None:
            r = td.route(td.aligned_dpc)
            anchors = td.edit_anchors(r, (*td.manual[:3], td.manual_scale))
            return td, route_input_from(td, td.aligned_dpc, r), RouteEdit(*td.manual[:3], td.manual_scale, anchors, td.joins, td.splits)
    return None


def unit(h_deg):
    h = np.radians(h_deg)
    return np.sin(h), -np.cos(h)


def miss_of(cx, cy, ray_deg, pins, range_m=RANGE_M):
    """Smallest perpendicular distance of a pin 0 < along <= range from the ray; (miss_m, angle_deg, along) or None."""
    ux, uy = unit(ray_deg)
    best = None
    for px, py in pins:
        dx, dy = px - cx, py - cy
        along = dx * ux + dy * uy
        if not (0.0 < along <= range_m):
            continue
        perp = abs(dx * uy - dy * ux)
        ang = abs(float(wrap(math.degrees(math.atan2(dx, -dy)) - ray_deg)))
        if best is None or perp < best[0]:
            best = (perp, ang, along)
    return best


def main() -> int:
    sight_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    r_m = float(sys.argv[sys.argv.index("--r") + 1]) if "--r" in sys.argv else 3.0
    store = KnowledgeStore(knowledge_dir())
    labels = sorted((knowledge_dir() / "labels").glob("*.review.json"))
    rng = np.random.default_rng(20261217)
    trials = []
    skipped = []
    for lf in labels:
        sid = lf.name.split(".")[0]
        sf = sight_dir / f"{sid}.json"
        doc = store.evidence_doc("trial_tracks", sid) or {}
        tracks = [t for t in doc.get("items", []) if t.get("kind") == "track"]
        if not sf.exists() or not tracks:
            skipped.append((sid, "no sightings" if not sf.exists() else "no track"))
            continue
        items = json.loads(sf.read_text(encoding="utf-8"))["items"]
        pics = {int(e["trial"]): e for e in store.evidence_doc("trial_pictures", sid)["items"] if e.get("kind") == "pictures"}
        for tr in tracks:
            trial = int(tr["trial"])
            got = load(store, sid, str(tr.get("map_id") or ""))
            if got is None or not got[0].key.endswith(f"#{trial}"):
                continue
            td, inp, edit = got
            mine = [a for a in edit.anchors if a.source == "player"]
            if not mine:
                skipped.append((sid, "no player keyframes"))
                continue
            if inp.yaw is None or trial not in pics:
                skipped.append((sid, "no heading or no pictures"))
                continue
            sol = solve_route(inp, edit)
            pieces = inp.pieces
            keyed = {tl.piece_of(inp, a.t) for a in mine} - {-1}
            pins = [(a.x, a.y, a.t, tl.piece_of(inp, a.t)) for a in mine if a.kind == "generator"]
            ini = float(pics[trial].get("hfov") or 95.0)
            hfov = MEASURED_FOV["laptop" if sid.startswith("2026-12") else "desktop"] if FOV_MODE == "measured" else ini
            gstops = [(a, b) for a, b, w in inp.stops if w == "generator"]
            rays = []
            for s in items:
                if s["kind"] != "sighting" or int(s["trial"]) != trial or s["cls"] != "generator":
                    continue
                t = float(s["t_s"])
                k = tl.piece_of(inp, t)
                if k not in keyed:
                    continue
                in_stop = any(a - 1.0 <= t <= b + 1.0 for a, b in gstops)
                if in_stop != ("--in-stops" in sys.argv):
                    continue  # (``--in-stops``: ONLY the pictures at a generator - the sanity check of the heading)
                x, y = sol.at(t, inp.t)
                H = float(np.interp(t, inp.t, inp.yaw)) + float(np.interp(t, inp.t, sol.turn))
                ux, uy = unit(H)
                cx, cy = x - r_m * ux, y - r_m * uy
                beta = rel_bearing(0.5 * (s["box"][0] + s["box"][2]), hfov)
                rays.append({"t": t, "piece": k, "x": x, "y": y, "cx": cx, "cy": cy, "H": H, "beta": beta,
                             "w": s["box"][2] - s["box"][0], "score": s["score"]})
            trials.append({"sid": sid, "trial": trial, "map": td.key, "inp": inp, "sol": sol, "pins": pins,
                           "rays": rays, "keyed": sorted(keyed), "pieces": len(pieces), "hfov": hfov,
                           "dur": float(inp.t[-1]), "player_points": len(mine)})
    print(f"{len(trials)} placed trials with player keyframes; skipped {skipped}", flush=True)

    # ------------------------------------------------------------------ (a)
    def score(ray_list, pins_xy, turn=0.0):
        res = []
        for q in ray_list:
            m = miss_of(q["cx"], q["cy"], q["H"] + q["beta"] + turn, pins_xy)
            far = min((math.hypot(q["x"] - px, q["y"] - py) for px, py in pins_xy), default=1e9) >= FAR_FROM_PIN_M
            res.append((m, far))
        return res

    def summ(res, only_far=False):
        sel = [m for m, far in res if (far or not only_far)]
        have = [m for m in sel if m is not None]
        miss = np.array([m[0] for m in have])
        ang = np.array([m[1] for m in have])
        return {"sightings": len(sel), "with_pin_ahead": len(have),
                "median_miss_m": float(np.median(miss)) if len(miss) else None,
                "median_angle_deg": float(np.median(ang)) if len(ang) else None,
                "hit_rate": float(np.sum(miss < HIT_M) / max(1, len(sel)))}

    per, A_own, A_rot, A_other = [], [], [], []
    lens = sorted(trials, key=lambda T: T["dur"])
    for T in trials:
        pins_xy = [(p[0], p[1]) for p in T["pins"]]
        if not pins_xy:
            continue
        own = score(T["rays"], pins_xy)
        rot = []
        for q in T["rays"]:
            rot += score([q], pins_xy, turn=float(rng.uniform(30, 330)))
        # another placed trial of similar length: its (t, bearing) on this route
        others = [o for o in lens if o is not T and o["rays"]]
        other = min(others, key=lambda o: abs(o["dur"] - T["dur"])) if others else None
        oth = []
        if other is not None:
            for q in other["rays"]:
                t = q["t"]
                if t > T["dur"]:
                    continue
                k = tl.piece_of(T["inp"], t)
                if k not in T["keyed"]:
                    continue
                x, y = T["sol"].at(t, T["inp"].t)
                H = float(np.interp(t, T["inp"].t, T["inp"].yaw)) + float(np.interp(t, T["inp"].t, T["sol"].turn))
                ux, uy = unit(H)
                oth += score([{"x": x, "y": y, "cx": x - r_m * ux, "cy": y - r_m * uy, "H": H, "beta": q["beta"]}], pins_xy)
        A_own += own
        A_rot += rot
        A_other += oth
        per.append({"trial": T["map"], "pins": len(pins_xy), "rays": len(T["rays"]), "player_points": T["player_points"],
                    "pieces": T["pieces"], "keyed_pieces": len(T["keyed"]),
                    "own": summ(own), "own_far": summ(own, True), "turned": summ(rot), "other_trial": summ(oth),
                    "other": other["map"] if other else None})
    agg = {"own": summ(A_own), "own_far_from_pins": summ(A_own, True), "turned": summ(A_rot),
           "turned_far": summ(A_rot, True), "other_trial": summ(A_other), "other_trial_far": summ(A_other, True)}
    print("(a) all placed trials:", json.dumps(agg, indent=1), flush=True)

    # ------------------------------------------------------------------ (b)
    tri = []
    for T in trials:
        R = T["rays"]
        pts = []
        for i in range(len(R)):
            for j in range(i + 1, len(R)):
                a, b = R[i], R[j]
                if math.hypot(a["cx"] - b["cx"], a["cy"] - b["cy"]) < 4.0:
                    continue
                da, db = a["H"] + a["beta"], b["H"] + b["beta"]
                if abs(float(wrap(da - db))) < 20.0:
                    continue
                ux, uy = unit(da)
                vx, vy = unit(db)
                den = ux * vy - uy * vx
                if abs(den) < 1e-6:
                    continue
                wx, wy = b["cx"] - a["cx"], b["cy"] - a["cy"]
                s1 = (wx * vy - wy * vx) / den
                s2 = (wx * uy - wy * ux) / den
                if 1.0 <= s1 <= 30.0 and 1.0 <= s2 <= 30.0:
                    pts.append((a["cx"] + s1 * ux, a["cy"] + s1 * uy, i, j))
        # greedy densest-cluster extraction
        clusters = []
        left = list(pts)
        while left:
            P = np.array([[p[0], p[1]] for p in left])
            cnt = [(np.hypot(P[:, 0] - p[0], P[:, 1] - p[1]) <= 4.0).sum() for p in P]
            c = int(np.argmax(cnt))
            near = np.hypot(P[:, 0] - P[c, 0], P[:, 1] - P[c, 1]) <= 4.0
            members = [left[k] for k in np.flatnonzero(near)]
            sights = {m[2] for m in members} | {m[3] for m in members}
            times = {round(R[k]["t"]) for k in sights}
            if len(members) < 3 or len(sights) < 3 or len(times) < 2:
                break
            cx_, cy_ = float(np.median([m[0] for m in members])), float(np.median([m[1] for m in members]))
            clusters.append({"x": cx_, "y": cy_, "pairs": len(members), "sightings": len(sights)})
            left = [left[k] for k in np.flatnonzero(~near)]
        pins_xy = [(p[0], p[1]) for p in T["pins"]]
        for c in clusters:
            c["pin_m"] = min((math.hypot(c["x"] - px, c["y"] - py) for px, py in pins_xy), default=None)
        # pins NOT on any cluster
        found = sum(1 for px, py in pins_xy if any(math.hypot(c["x"] - px, c["y"] - py) <= 5.0 for c in clusters))
        # random-heading control: same rays turned
        tri.append({"trial": T["map"], "pins": len(pins_xy), "clusters": len(clusters),
                    "clusters_on_pin_5m": sum(1 for c in clusters if c["pin_m"] is not None and c["pin_m"] <= 5.0),
                    "clusters_away_from_pins": sum(1 for c in clusters if c["pin_m"] is None or c["pin_m"] > 8.0),
                    "pins_found": found, "pin_dist": sorted(round(c["pin_m"], 1) for c in clusters if c["pin_m"] is not None)})
    print("(b) triangulation:", json.dumps(tri, indent=1), flush=True)

    # ------------------------------------------------------------------ (c)
    cres = []
    for T in trials:
        if T["pieces"] < 2:
            continue
        for k in T["keyed"]:
            others = [(p[0], p[1]) for p in T["pins"] if p[3] != k and p[3] >= 0]
            R = [q for q in T["rays"] if q["piece"] == k]
            if not others or not R:
                continue
            i0, _i1 = T["inp"].pieces[k]
            ox, oy = float(T["sol"].x[i0]), float(T["sol"].y[i0])

            def hits(theta):
                c, s_ = math.cos(math.radians(theta)), math.sin(math.radians(theta))
                n = 0
                for q in R:
                    # rotate the camera position about the piece's first point (clockwise theta in map frame: +y down)
                    dx, dy = q["cx"] - ox, q["cy"] - oy
                    rx, ry = ox + c * dx - s_ * dy, oy + s_ * dx + c * dy
                    m = miss_of(rx, ry, q["H"] + q["beta"] + theta, others, 25.0)
                    n += int(m is not None and m[0] < 3.0)
                return int(n)

            h0 = hits(0.0)
            alts = {th: hits(th) for th in (-90, -60, -30, 30, 60, 90, 180)}
            cres.append({"trial": T["map"], "piece": k, "rays": len(R), "other_pins": len(others), "hits_player": h0,
                         "hits_turned": alts, "wins": sum(h0 > v for v in alts.values()),
                         "ties": sum(h0 == v for v in alts.values())})
    print("(c) pieces:", json.dumps(cres, indent=1), flush=True)
    out_path.write_text(json.dumps({"r": r_m, "per_trial": per, "agg": agg, "triangulation": tri, "pieces": cres,
                                    "skipped": skipped}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
