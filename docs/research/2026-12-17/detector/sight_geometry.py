# ruff: noqa
# Research script of lane m20/detector (2026-12-17, round 2), runs in the worktree env, not shipped.
"""Bearing and range from generator boxes (round 2, steps 2 and 3), in the ROUTE frame of each trial (no map needed).

* bearing of a box centre: atan((2 cx - 1) tan(hfov / 2)), hfov = the session's FieldOfView (measured horizontal; the
  laptop's 16:10 trial picture is the game's 16:9 picture with black bars, full width).
* REPAIR scatter: during a generator stop the largest generator box's bearing (the generator sits near the camera's
  orbit pivot, the own character).
* approach runs: the pictures of the last APPROACH_S before a generator stop, same piece (no carry / hook between),
  camera = character - r * forward. The generator = where the character stands at the stop + OFF_M ahead (camera
  heading at the stop). The box nearest the expected bearing is that generator's box (within MATCH_DEG).
  Bearing error = box bearing - expected bearing. Range: w * D * 2 tan(hfov/2) = k (the generator's physical width
  as seen), k fitted on FIT sessions (median), scored on the others; boxes cut by the picture edge are not used.

FOV: ``--fov ini`` = the session's FieldOfView; ``--fov measured`` = the picture's horizontal FOV measured by lane
m20/scripted from the opening camera swing (desktop 95.4, laptop 96.1 deg: the laptop's ini says 87 and is 14 % off).
The approach pairs also give their own fit: tan(expected) = (2 cx - 1) tan(hfov / 2), least squares over matched boxes.

usage: DBM_USER_DIR=<scratch user> uv run python sight_geometry.py <sightings dir> <out json> [--fov ini|measured]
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
from deadbymapper.localization.layout_learning import trial_data_from_track  # noqa: E402
from deadbymapper.localization.route_solve import route_input_from  # noqa: E402

MEASURED_FOV = {"desktop": 95.4, "laptop": 96.1}  # lane m20/scripted, a5_focal.json / scripted.md A2
APPROACH_S = 20.0
OFF_M = 1.0
MATCH_DEG = 12.0
EDGE = 0.01
TEST_MAPS = {"ormond.ormond_lake_mine", "ormond.mount_ormond_resort", "autohaven_wreckers.wreckers_yard",
             "red_forest.grim_pantry", "grave_of_glenvale.dead_dawg_saloon", "macmillan_estate.coal_tower",
             "crotus_prenn.family_residence"}  # the detector's held-out maps (detector.md)


def rel_bearing(cx: float, hfov: float) -> float:
    return math.degrees(math.atan((2.0 * cx - 1.0) * math.tan(math.radians(hfov) / 2.0)))


def wrap(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def piece_of(pieces, t_arr, tv):
    j = int(np.searchsorted(t_arr, tv))
    for k, (i0, i1) in enumerate(pieces):
        if i0 <= j < i1:
            return k
    return -1


def load_trials(store: KnowledgeStore, sight_dir: Path):
    yaw_k = store.section("mouse_yaw")
    out = []
    for f in sorted(sight_dir.glob("20*.json")):
        sid = f.stem
        items = json.loads(f.read_text(encoding="utf-8"))["items"]
        pics = {int(e["trial"]): e for e in store.evidence_doc("trial_pictures", sid)["items"] if e.get("kind") == "pictures"}
        tracks = {int(t["trial"]): t for t in (store.evidence_doc("trial_tracks", sid) or {}).get("items", []) if t.get("kind") == "track"}
        for trial, pe in pics.items():
            tr = tracks.get(trial)
            if tr is None or int(tr["start_ns"]) != int(pe["start_ns"]):
                continue
            td = trial_data_from_track({**tr, "_session": sid}, yaw_k, session=sid)
            if td is None:
                continue
            inp = route_input_from(td)
            if inp.yaw is None:
                continue
            sights = [i for i in items if i["kind"] == "sighting" and int(i["trial"]) == trial and i["cls"] == "generator"]
            scan = next((i for i in items if i["kind"] == "scan" and int(i["trial"]) == trial), None)
            ini = float(pe.get("hfov") or 95.0)
            machine = "laptop" if sid.startswith("2026-12") else "desktop"
            hfov = MEASURED_FOV[machine] if FOV_MODE == "measured" else ini
            out.append({"sid": sid, "trial": trial, "map": pe.get("map_id", ""), "hfov": hfov, "machine": machine, "ini": ini, "file": str(pe.get("file", "")),
                        "inp": inp, "td": td, "sights": sights, "pics": int(pe.get("n", 0)), "scan": scan})
    return out


def picture_times(store, sid, fname):
    from deadbymapper.learning.learners.trial_pictures import iter_pictures
    import zipfile

    path = store.evidence_dir("trial_pictures", sid) / fname
    if not fname or not path.is_file():
        return []
    with zipfile.ZipFile(path) as z:
        return sorted(int(n.split(".")[0]) / 1000.0 for n in z.namelist() if n.endswith(".webp"))


FOV_MODE = sys.argv[sys.argv.index("--fov") + 1] if "--fov" in sys.argv else "ini"


def main() -> int:
    sight_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    print("FOV:", FOV_MODE, flush=True)
    store = KnowledgeStore(knowledge_dir())
    trials = load_trials(store, sight_dir)
    print(f"{len(trials)} trials with pictures, a route and sightings", flush=True)
    rows_repair, rows_app = [], []
    for T in trials:
        inp, hfov = T["inp"], T["hfov"]
        t, pieces = inp.t, inp.pieces
        by_t: dict[float, list] = {}
        for s in T["sights"]:
            by_t.setdefault(float(s["t_s"]), []).append(s)
        ptimes = picture_times(store, T["sid"], T["file"])
        gens = [(a, b) for a, b, w in inp.stops if w == "generator"]
        machine = T["machine"]
        for a, b in gens:
            # REPAIR scatter
            for pt in ptimes:
                if a + 1.0 <= pt <= b - 0.5:
                    ss = by_t.get(pt, [])
                    if ss:
                        big = max(ss, key=lambda s: (s["box"][2] - s["box"][0]) * (s["box"][3] - s["box"][1]))
                        cx = 0.5 * (big["box"][0] + big["box"][2])
                        rows_repair.append({"sid": T["sid"], "machine": machine, "bearing": rel_bearing(cx, hfov),
                                            "w": big["box"][2] - big["box"][0]})
                    else:
                        rows_repair.append({"sid": T["sid"], "machine": machine, "bearing": None, "w": 0.0})
            # approach
            kp = piece_of(pieces, t, a)
            if kp < 0:
                continue
            ga = float(np.interp(a, t, inp.x)), float(np.interp(a, t, inp.y))
            # the generator lies ahead of where she walked into it: the direction of the last metre walked
            j1 = int(np.searchsorted(t, a))
            j0 = j1
            while j0 > pieces[kp][0] and math.hypot(inp.x[j1 - 1] - inp.x[j0], inp.y[j1 - 1] - inp.y[j0]) < 1.0:
                j0 -= 1
            vx, vy = inp.x[min(j1, len(t) - 1)] - inp.x[j0], inp.y[min(j1, len(t) - 1)] - inp.y[j0]
            nv = math.hypot(vx, vy)
            if nv < 0.5:
                continue
            ux_a, uy_a = vx / nv, vy / nv
            for pt in ptimes:
                if not (a - APPROACH_S <= pt <= a - 0.3) or piece_of(pieces, t, pt) != kp:
                    continue
                if any(gg[1] > pt and gg[0] < a and gg[0] != a for gg in gens):
                    continue  # another generator stop between: not an approach
                px, py = float(np.interp(pt, t, inp.x)), float(np.interp(pt, t, inp.y))
                h = float(np.interp(pt, t, inp.yaw))
                rows_app.append({"sid": T["sid"], "map": T["map"], "machine": machine, "hfov": hfov, "pt": pt, "a": a,
                                 "px": px, "py": py, "h": h, "ax": ga[0], "ay": ga[1], "ux": ux_a, "uy": uy_a,
                                 "boxes": [s["box"] for s in by_t.get(pt, [])]})
    # ---------------------------------------------------------------- REPAIR scatter
    rep = {}
    for m in ("desktop", "laptop"):
        rr = [r for r in rows_repair if r["machine"] == m]
        bb = np.array([r["bearing"] for r in rr if r["bearing"] is not None])
        rep[m] = {"pictures": len(rr), "with_box": int(len(bb)),
                  "median_deg": float(np.median(bb)) if len(bb) else None,
                  "abs_p50": float(np.percentile(np.abs(bb), 50)) if len(bb) else None,
                  "abs_p90": float(np.percentile(np.abs(bb), 90)) if len(bb) else None,
                  "within5": float(np.mean(np.abs(bb) <= 5)) if len(bb) else None,
                  "within10": float(np.mean(np.abs(bb) <= 10)) if len(bb) else None,
                  "iqr": [float(np.percentile(bb, 25)), float(np.percentile(bb, 75))] if len(bb) else None}
    print("REPAIR scatter", json.dumps(rep, indent=1), flush=True)

    # ---------------------------------------------------------------- approach: match boxes for a camera offset r
    def match(r_m: float, off: float = OFF_M):
        out = []
        for q in rows_app:
            hr = math.radians(q["h"])
            cx_, cy_ = q["px"] - r_m * math.sin(hr), q["py"] + r_m * math.cos(hr)
            gx, gy = q["ax"] + off * q["ux"], q["ay"] + off * q["uy"]
            dx, dy = gx - cx_, gy - cy_
            D = math.hypot(dx, dy)
            exp = float(wrap(math.degrees(math.atan2(dx, -dy)) - q["h"]))
            if D < 2.0 or abs(exp) > q["hfov"] / 2 - 2:
                continue
            best, bd = None, 1e9
            for bx in q["boxes"]:
                d = float(wrap(rel_bearing(0.5 * (bx[0] + bx[2]), q["hfov"]) - exp))
                if abs(d) < abs(bd):
                    best, bd = bx, d
            out.append({**q, "D": D, "exp": exp, "box": best if abs(bd) <= MATCH_DEG else None,
                        "diff": bd if best is not None else None})
        return out

    scan_r = {}
    fit_sids = {q["sid"] for q in rows_app if q["map"] not in TEST_MAPS}  # the detector's training maps; test = its held-out maps
    for r_m in (0.0, 1.0, 2.0, 3.0, 4.0):
        for off in (0.5, 1.0, 1.5, 2.0):
            mm = [q for q in match(r_m, off) if q["sid"] in fit_sids and q["diff"] is not None and q["D"] >= 5.0]
            d = np.abs([q["diff"] for q in mm])
            scan_r[f"r={r_m} off={off}"] = {"r": r_m, "off": off, "n": len(mm), "abs_p50": float(np.median(d)) if len(d) else 99}
    best = min((v for v in scan_r.values() if v["n"] >= 50), key=lambda v: v["abs_p50"])
    r_best, off_best = best["r"], best["off"]
    print("camera offset / generator offset scan (training maps, D >= 5 m):",
          {k: (v["n"], round(v["abs_p50"], 2)) for k, v in scan_r.items()}, "->", best, flush=True)
    M = match(r_best, off_best)

    def summ(sel):
        d = np.array([q["diff"] for q in sel if q["diff"] is not None])
        n_view = len(sel)
        return {"in_view": n_view, "matched": int(len(d)), "match_rate": round(len(d) / max(1, n_view), 3),
                "median": float(np.median(d)) if len(d) else None,
                "abs_p50": float(np.median(np.abs(d))) if len(d) else None,
                "abs_p90": float(np.percentile(np.abs(d), 90)) if len(d) else None}

    bins = [(2, 5), (5, 10), (10, 20), (20, 40)]
    bear = {}
    for m in ("desktop", "laptop"):
        for part, sel in (("train maps", lambda q: q["sid"] in fit_sids), ("held-out maps", lambda q: q["sid"] not in fit_sids)):
            for lo, hi in bins:
                bear[f"{m} {part} {lo}-{hi} m"] = summ([q for q in M if q["machine"] == m and sel(q) and lo <= q["D"] < hi])
    print("approach bearing", json.dumps(bear, indent=1), flush=True)
    fov_fit = {}
    for m, dmin in (("desktop", 5.0), ("laptop", 5.0), ("desktop", 8.0), ("laptop", 8.0)):
        mm = [q for q in M if q["machine"] == m and q["box"] is not None and q["D"] >= dmin]
        if len(mm) < 15:
            continue
        u = np.array([2 * 0.5 * (q["box"][0] + q["box"][2]) - 1 for q in mm])
        v = np.tan(np.radians([q["exp"] for q in mm]))
        tf = float(np.sum(u * v) / np.sum(u * u))
        boot = []
        rb = np.random.default_rng(3)
        for _ in range(500):
            ix = rb.integers(0, len(u), len(u))
            boot.append(2 * math.degrees(math.atan(float(np.sum(u[ix] * v[ix]) / np.sum(u[ix] * u[ix])))))
        fov_fit[f"{m} D>={dmin:.0f}"] = {"n": len(mm), "fov_deg": 2 * math.degrees(math.atan(tf)),
                      "ci90": [float(np.percentile(boot, 5)), float(np.percentile(boot, 95))]}
    print("FOV fitted from approach pairs (D >= 5 m):", fov_fit, flush=True)
    # control: the same pictures, expected bearing of a RANDOM other approach's generator (same trial)
    rng = np.random.default_rng(7)
    ctrl = []
    for q in M:
        boxes = q["boxes"]
        e = float(rng.uniform(-q["hfov"] / 2 + 2, q["hfov"] / 2 - 2))
        ok = any(abs(float(wrap(rel_bearing(0.5 * (b[0] + b[2]), q["hfov"]) - e))) <= MATCH_DEG for b in boxes)
        ctrl.append(ok)
    print("control: a random expected bearing finds a box within MATCH_DEG in", round(float(np.mean(ctrl)), 3), flush=True)

    # ------------------------------------------------- FOV x camera offset on ONE fixed set of pictures (fair comparison)
    # pictures of an approach with exactly one generator box; the expected bearing of the approached generator within
    # +-35 deg and D >= 5 m for every r tried; median |box bearing - expected| per (fov, r), no matching window at all
    fixed = []
    for q in rows_app:
        if len(q["boxes"]) != 1:
            continue
        ok = True
        for r_m in (0.0, 2.0, 4.0, 6.0):
            hr = math.radians(q["h"])
            cx_, cy_ = q["px"] - r_m * math.sin(hr), q["py"] + r_m * math.cos(hr)
            gx, gy = q["ax"] + off_best * q["ux"], q["ay"] + off_best * q["uy"]
            D = math.hypot(gx - cx_, gy - cy_)
            e = float(wrap(math.degrees(math.atan2(gx - cx_, -(gy - cy_))) - q["h"]))
            ok &= D >= 5.0 and abs(e) <= 35.0
        if ok:
            fixed.append(q)
    grid = {}
    for m in ("desktop", "laptop"):
        sel = [q for q in fixed if q["machine"] == m]
        for fov in (87.0, 90.0, 95.4, 96.1, 100.0):
            for r_m in (0.0, 1.0, 2.0, 3.0, 4.0, 6.0):
                d = []
                for q in sel:
                    hr = math.radians(q["h"])
                    cx_, cy_ = q["px"] - r_m * math.sin(hr), q["py"] + r_m * math.cos(hr)
                    gx, gy = q["ax"] + off_best * q["ux"], q["ay"] + off_best * q["uy"]
                    e = float(wrap(math.degrees(math.atan2(gx - cx_, -(gy - cy_))) - q["h"]))
                    b = q["boxes"][0]
                    d.append(abs(float(wrap(rel_bearing(0.5 * (b[0] + b[2]), fov) - e))))
                if d:
                    grid[f"{m} fov={fov} r={r_m}"] = (len(d), round(float(np.median(d)), 2), round(float(np.mean(np.array(d) <= 5)), 3))
    print("fixed-set grid (n, median |diff| deg, share within 5 deg):", json.dumps(grid, indent=0), flush=True)

    # ---------------------------------------------------------------- range
    use = [q for q in M if q["box"] is not None and abs(q["diff"]) <= 6.0 and q["box"][0] > EDGE and q["box"][2] < 1 - EDGE]
    for q in use:
        q["k"] = (q["box"][2] - q["box"][0]) * q["D"] * 2 * math.tan(math.radians(q["hfov"]) / 2)
    fit = [q for q in use if q["sid"] in fit_sids]
    k = float(np.median([q["k"] for q in fit]))
    rng_rows = {}
    for name, sel in (("fit: training maps, both machines", fit),
                      ("held-out maps, desktop", [q for q in use if q["sid"] not in fit_sids and q["machine"] == "desktop"]),
                      ("held-out maps, laptop", [q for q in use if q["sid"] not in fit_sids and q["machine"] == "laptop"]),
                      ("training maps, desktop only", [q for q in fit if q["machine"] == "desktop"]),
                      ("training maps, laptop only", [q for q in fit if q["machine"] == "laptop"])):
        for lo, hi in ((3, 7.5), (7.5, 15), (15, 30)):
            s = [q for q in sel if lo <= q["D"] < hi]
            if not s:
                continue
            est = np.array([k / ((q["box"][2] - q["box"][0]) * 2 * math.tan(math.radians(q["hfov"]) / 2)) for q in s])
            true = np.array([q["D"] for q in s])
            rel = np.abs(est - true) / true
            rng_rows[f"{name} | {lo}-{hi} m"] = {"n": len(s), "rel_p50": float(np.median(rel)),
                                                 "rel_p90": float(np.percentile(rel, 90)),
                                                 "bias": float(np.median((est - true) / true))}
    print("k (generator width as seen, m) =", round(k, 3), json.dumps(rng_rows, indent=1), flush=True)
    out_path.write_text(json.dumps({"repair": rep, "r_scan": scan_r, "r": r_best, "off": off_best, "bearing": bear,
                                    "control_random": float(np.mean(ctrl)), "k": k, "fov_mode": FOV_MODE, "fov_fit": fov_fit, "fixed_grid": grid, "range": rng_rows,
                                    "fit_sessions": sorted(fit_sids)}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
