"""Offline 3-D scan of a map from a trial the player placed by hand (lane m17/recon; localization/scan_map.py).

    # 1. frames + depth (needs onnxruntime: run with the depth lane's venv), into a scratch folder OUTSIDE the repo
    <venv>/python tools/scan_map.py 2026-12-16_130138 --out <scratch> --stage depth \
        --model <depth-anything-v2-small/onnx/model.onnx>
    # 2. scale, grid, scores, preview (any venv with the project's deps)
    uv run python tools/scan_map.py 2026-12-16_130138 --out <scratch> --stage scan [--scale motion|ground|fixed]

Poses: the route solved through the player's keyframes (``route_solve.solve_route``; map heading = counted camera
heading + the solver's ``turn``). Frames: only inside ``playback.safe_video_windows`` and with the name column blacked
out (``name_mask_rects``); the HUD and the own character are masked out (``motion_flow.MASK_BOXES``). Small grey copies
and depth maps go to ``--out`` only (game pictures never go into the repo). Stops by itself when the game starts or
free memory falls under 2.5 GB. Nothing here feeds the live app.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "3"

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from deadbymapper.localization import scan_map as sm  # noqa: E402

KNOW = Path(os.environ.get("LOCALAPPDATA", "")) / "DeadByMapper" / "knowledge"
RECS = Path(os.environ.get("LOCALAPPDATA", "")) / "DeadByMapper" / "recordings"
W, H = 504, 284  # model input (16:9, multiple of 14 wide; height resized to 280 for the model)
OWN_CAMERA = ("healthy", "injured")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# ------------------------------------------------------------------------------------------------ guards
def game_running() -> bool:
    try:
        out = subprocess.run(
            ["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=10, check=False
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return "deadbydaylight-win64-shipping" in out.lower()


def free_gb() -> float:
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-c", "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory"],
            capture_output=True, text=True, timeout=20, check=False,
        ).stdout  # fmt: skip
        return float(out.strip()) / 1024 / 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        return 99.0


def low_priority() -> None:
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)


# ------------------------------------------------------------------------------------------------- poses
def solved_poses(session: str, trial: int = 0) -> dict:
    """The trial's route solved through the player's keyframes: t, x, y, map heading per sample, and context."""
    from deadbymapper.learning.store import KnowledgeStore
    from deadbymapper.localization.layout_learning import map_trials
    from deadbymapper.localization.route_edit import RouteEdit
    from deadbymapper.localization.route_solve import route_input_from, solve_route

    store = KnowledgeStore(KNOW)
    doc = store.evidence_doc("trial_tracks", session) or {}
    tr = next(it for it in doc.get("items", []) if it.get("kind") == "track" and int(it.get("trial", -1)) == trial)
    key, mid = f"{session}#{trial}", str(tr.get("map_id"))
    td = next(x for x in map_trials(store, mid) if x.key == key)
    if td.manual is None:
        raise SystemExit(f"{key} is not placed by the player")
    x0, y0, psi, dpc = td.manual
    dpc = float(dpc or td.dpc)
    r = td.route(dpc)
    inp = route_input_from(td, dpc, r)
    an = td.edit_anchors(r, (x0, y0, psi, td.manual_scale))
    sol = solve_route(inp, RouteEdit(x0, y0, psi, td.manual_scale, an, td.joins, td.splits))
    cam = np.asarray(td.samples.yaw, np.float64) * dpc
    walked = np.zeros(len(inp.t), bool)
    for i0, i1 in inp.pieces:
        walked[i0:i1] = True
    tl = (store.evidence_doc("trial_timeline", session) or {}).get("items", [])
    return {
        "t": np.asarray(inp.t), "x": np.asarray(sol.x), "y": np.asarray(sol.y), "head": cam + np.asarray(sol.turn),
        "walked": walked, "strain": np.asarray(sol.strain), "map_id": mid,
        "start_ns": int(tr["start_ns"]), "end_ns": int(tr["end_ns"]), "statuses": sorted(td.statuses),
        "gens": [(float(a), float(b)) for a, b, w in inp.stops if w == "generator"],
        "anchors": [(a.t, a.x, a.y) for a in an if a.source == "player"],
        "residual_m": {float(k): float(v) for k, v in sol.residual_m.items()},
        "timeline": tl, "samples": td.samples,
    }  # fmt: skip


def status_at(statuses: list, t: float) -> str:
    s = "healthy"
    for ts, v in statuses:
        if ts <= t:
            s = v
        else:
            break
    return s


def own_camera(statuses: list, t: float, pad: float = 3.0) -> bool:
    return status_at(statuses, t) in OWN_CAMERA and not any(abs(ts - t) < pad for ts, _ in statuses)


# ------------------------------------------------------------------------------------------------ frames
def crop169(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    hh = int(round(w * 9 / 16))
    if h > hh + 4:
        y0 = (h - hh) // 2
        return img[y0 : y0 + hh]
    return img


def valid_mask(h: int, w: int) -> np.ndarray:
    from deadbymapper.perception.motion_flow import MASK_BOXES

    m = np.ones((h, w), bool)
    for x0, y0, x1, y1 in MASK_BOXES:
        m[int(y0 * h) : int(math.ceil(y1 * h)), int(x0 * w) : int(math.ceil(x1 * w))] = False
    return m


def stage_depth(session: str, out: Path, model: Path, every_s: float, trial: int) -> None:
    import cv2
    import onnxruntime as ort

    from deadbymapper.learning.session import SessionData
    from deadbymapper.ui.playback import blacken, name_mask_rects, recorded_hud_scales, safe_video_windows

    cv2.setNumThreads(3)
    low_priority()
    P = solved_poses(session, trial)
    wins = safe_video_windows(P["timeline"], P["start_ns"], P["end_ns"], P["samples"])
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = 3, 1
    sess = ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    sd = SessionData(RECS / session)
    rects = None
    times, grays, disps = [], [], []
    a0 = P["start_ns"]
    c0 = time.perf_counter()
    n = 0
    for w0, w1 in wins:
        for ts in np.arange(w0 + 1e9, w1 - 0.5e9, every_s * 1e9):
            t = (ts - a0) / 1e9
            if not own_camera(P["statuses"], t):
                continue
            if n % 20 == 0:
                if game_running():
                    print("the game started: stopping", flush=True)
                    sd.close()
                    return _save_depth(out, session, times, grays, disps)
                for _ in range(12):  # memory is shared with other jobs: wait a minute for it before giving up
                    if free_gb() >= 2.5:
                        break
                    time.sleep(5)
                if free_gb() < 2.5:
                    print("memory low: stopping", flush=True)
                    sd.close()
                    return _save_depth(out, session, times, grays, disps)
            fr = sd.frame_at(int(ts))
            if fr is None:
                continue
            img = fr[1]
            if rects is None:
                rects = name_mask_rects(img.shape[1], img.shape[0], recorded_hud_scales(RECS / session))
            img = crop169(blacken(img, rects))
            small = cv2.resize(img, (W, 280), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            x = ((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
            d = sess.run(None, {name: x})[0][0]
            d = cv2.resize(d, (W, H))
            times.append(t)
            grays.append(cv2.cvtColor(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
            disps.append(d.astype(np.float16))
            n += 1
            if n % 50 == 0:
                print(f"{n} frames, t={t:.0f} s, {time.perf_counter() - c0:.0f} s", flush=True)
    sd.close()
    _save_depth(out, session, times, grays, disps)


def _save_depth(out: Path, session: str, times: list, grays: list, disps: list) -> None:
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"depth_{session}.npz", t=np.asarray(times), gray=np.asarray(grays),
                        disp=np.asarray(disps))  # fmt: skip
    print(f"saved {len(times)} frames", flush=True)


# ------------------------------------------------------------------------------------------------- scale
def pose_at(P: dict, t: float) -> tuple[float, float, float]:
    x = float(np.interp(t, P["t"], P["x"]))
    y = float(np.interp(t, P["t"], P["y"]))
    h = float(np.interp(t, P["t"], np.unwrap(np.radians(P["head"]))))
    return x, y, math.degrees(h)


def motion_points(P: dict, cam: sm.Camera, g1: np.ndarray, t1: float, g2: np.ndarray, t2: float, mask: np.ndarray):
    """ORB matches between two frames, triangulated with the KNOWN poses. Returns (u, v, depth along frame 1's
    optical axis) of the matches that triangulate cleanly."""
    import cv2

    orb = cv2.ORB_create(1500)
    m8 = mask.astype(np.uint8) * 255
    k1, d1 = orb.detectAndCompute(g1, m8)
    k2, d2 = orb.detectAndCompute(g2, m8)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        return None
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    ms = bf.match(d1, d2)
    if len(ms) < 10:
        return None
    u1 = np.array([k1[m.queryIdx].pt for m in ms])
    u2 = np.array([k2[m.trainIdx].pt for m in ms])
    x1, y1, h1 = pose_at(P, t1)
    x2, y2, h2 = pose_at(P, t2)
    c1 = np.array([*sm.camera_xy(x1, y1, h1, cam), cam.height_m])
    c2 = np.array([*sm.camera_xy(x2, y2, h2, cam), cam.height_m])
    if np.hypot(*(c1[:2] - c2[:2])) < 0.8:
        return None  # too short a baseline
    r1 = sm.dirs_to_map(sm.ray_dirs(u1[:, 0], u1[:, 1], W, H, cam), h1, cam)
    r2 = sm.dirs_to_map(sm.ray_dirs(u2[:, 0], u2[:, 1], W, H, cam), h2, cam)
    _pts, s, gap = sm.triangulate(r1, c1, r2, c2)
    # angle between the rays: below ~2 deg depth is noise
    cosang = np.einsum("ij,ij->i", r1, r2) / np.linalg.norm(r1, axis=1) / np.linalg.norm(r2, axis=1)
    ok = (s > 1.5) & (s < 25) & (gap < 0.25 + 0.03 * s) & (cosang < math.cos(math.radians(2.0)))
    if ok.sum() < 8:
        return None
    return u1[ok, 0], u1[ok, 1], s[ok]  # s: depth along frame 1's z (ray_dirs have z = 1)


def ground_scale(zm: np.ndarray, mask: np.ndarray, cam: sm.Camera) -> float | None:
    """Scale from the floor (flat floor, known camera height and pitch) in the lower picture beside the character."""
    f = cam.fx(W)
    v = np.arange(H)[:, None] * np.ones((1, W))
    p = math.radians(cam.pitch_deg)
    den = (v - H / 2.0) / f * math.cos(p) + math.sin(p)
    zt = np.where(den > 0.05, cam.height_m / np.maximum(den, 1e-6), np.nan)
    band = mask & (v > 0.7 * H)
    r = sm.robust_scale(zm[band], zt[band], min_n=50)
    return r[0] if r else None


# ------------------------------------------------------------------------------------------------- scan
def build(P: dict, D: dict, cam: sm.Camera, scale_mode: str, *, head_noise: np.ndarray | None = None,
          t_range: tuple[float, float] | None = None, grid: sm.ScanGrid | None = None, stats: dict | None = None,
          fixed_scale: float | None = None, keep_t=None) -> sm.ScanGrid:  # fmt: skip
    mask = valid_mask(H, W)
    vs, us = np.mgrid[4:H:6, 4:W:6]
    sel = mask[vs, us]
    us, vs = us[sel].astype(np.float64), vs[sel].astype(np.float64)
    g = grid or sm.ScanGrid.around(P["x"], P["y"], pad_m=15.0)
    t, gray, disp = D["t"], D["gray"], D["disp"]
    st = stats if stats is not None else {}
    for k in range(len(t)):
        if t_range and not (t_range[0] <= t[k] < t_range[1]):
            continue
        if keep_t is not None and not keep_t(float(t[k])):
            continue
        d = disp[k].astype(np.float32)
        zm = 1.0 / np.maximum(d, 1e-3 * float(d.max()))
        s = None
        if scale_mode in ("motion", "motion_or_ground"):
            for dk in (1, 2, -1, -2, 3):
                j = k + dk
                if 0 <= j < len(t) and 0.7 <= abs(t[j] - t[k]) <= 3.5:
                    mp = motion_points(P, cam, gray[k], t[k], gray[j], t[j], mask)
                    if mp is None:
                        continue
                    r = sm.robust_scale(zm[mp[1].astype(int), mp[0].astype(int)], mp[2])
                    if r is not None and r[1] < 0.35:
                        s = r[0]
                        st.setdefault("motion_spread", []).append(r[1])
                        st.setdefault("motion_n", []).append(r[2])
                        break
        gs = ground_scale(zm, mask, cam)
        if s is not None and gs is not None:
            st.setdefault("motion_vs_ground", []).append(math.log(s / gs))
        if s is None and scale_mode in ("ground", "motion_or_ground"):
            s = gs
        if scale_mode == "fixed":
            s = fixed_scale
        if s is None:
            st["no_scale"] = st.get("no_scale", 0) + 1
            continue
        st["scaled"] = st.get("scaled", 0) + 1
        x, y, h = pose_at(P, t[k])
        if head_noise is not None:
            h += float(head_noise[k])
        cxy = sm.camera_xy(x, y, h, cam)
        z = zm[vs.astype(int), us.astype(int)] * s
        pc = sm.backproject(z, us, vs, W, H, cam)
        g.add_frame(sm.camera_to_map(pc, cxy, h, cam), cxy, float(t[k]))
    return g


def score(
    P: dict, g: sm.ScanGrid, mp, cam: sm.Camera, st: np.ndarray | None = None, walk_keep: np.ndarray | None = None
) -> dict:
    """Walked cells must not be structure; generators (0.9 m ahead at the repair's start) and the published outer wall
    should be; the main building / shack boxes: structure share inside vs. outside."""
    st = g.state() if st is None else st
    w = P["walked"] if walk_keep is None else P["walked"] & walk_keep
    wx, wy = P["x"][w][::4], P["y"][w][::4]
    ws = sm.lookup(st, g, wx, wy)
    seen = ws > 0
    out = {"walked_seen": int(seen.sum()), "walked_as_structure": float(np.mean(ws[seen] == 2)) if seen.any() else None}
    gx, gy = [], []
    for t0, _t1 in P["gens"]:
        x, y, h = pose_at(P, t0)
        gx.append(x + 0.9 * math.sin(math.radians(h)))
        gy.append(y - 0.9 * math.cos(math.radians(h)))
    if gx:
        gs = sm.lookup(st, g, np.array(gx), np.array(gy))
        near = sm.near_state(st, g, np.array(gx), np.array(gy), 1.0)
        out["gens"] = len(gx)
        out["gens_seen"] = int((gs > 0).sum())
        out["gen_structure_within_1m"] = float(np.mean(near))
    if mp is not None:
        poly = np.asarray(mp.bounds_polygon_m or [], float)
        if len(poly) >= 3:
            pts = []
            for a, b in zip(poly, np.roll(poly, -1, 0), strict=True):
                n = max(2, int(np.hypot(*(b - a)) / 0.5))
                pts.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
            pp = np.concatenate(pts)
            s0 = sm.lookup(st, g, pp[:, 0], pp[:, 1])
            near = sm.near_state(st, g, pp[:, 0], pp[:, 1], 1.5)
            seen_near = sm.near_state(st, g, pp[:, 0], pp[:, 1], 1.5, value=1) | near
            out["outline_pts_seen"] = int(seen_near.sum())
            out["outline_structure_within_1_5m"] = float(np.mean(near[seen_near])) if seen_near.any() else None
            del s0
        rows = []
        for s in mp.structures:
            if s.type not in ("main_building", "shack"):
                continue
            jj, ii = np.nonzero(st > 0)
            cx, cy = g.x0 + (ii + 0.5) * g.cell_m, g.y0 + (jj + 0.5) * g.cell_m
            inside = sm.inside_polygon(np.asarray(s.polygon_m, float), cx, cy)
            if inside.sum() < 5:
                continue
            rows.append({"type": str(s.type), "seen_inside": int(inside.sum()),
                         "struct_inside": float(np.mean(st[jj[inside], ii[inside]] == 2)),
                         "struct_outside": float(np.mean(st[jj[~inside], ii[~inside]] == 2))})  # fmt: skip
        out["boxes"] = rows
    return out


def stage_scan(session: str, out: Path, scale_mode: str, trial: int, preview: bool, seed: int = 7) -> dict:
    from deadbymapper.world.map_registry import MapRegistry

    P = solved_poses(session, trial)
    D = dict(np.load(out / f"depth_{session}.npz"))
    cam = sm.Camera()
    try:
        mp = MapRegistry.load().get(P["map_id"])
    except Exception:  # research tool: a map without data still scans
        mp = None
    stats: dict = {}
    c0 = time.perf_counter()
    g = build(P, D, cam, scale_mode, stats=stats)
    secs = time.perf_counter() - c0
    res: dict = {"session": session, "map_id": P["map_id"], "scale": scale_mode, "frames": len(D["t"]),
                 "seconds": round(secs, 1), "grid": g.summary()}  # fmt: skip
    for k in ("motion_spread", "motion_n", "motion_vs_ground"):
        if stats.get(k):
            v = np.asarray(stats[k])
            res[k] = {"median": round(float(np.median(v)), 3), "p90_abs": round(float(np.percentile(np.abs(v), 90)), 3),
                      "n": len(v)}  # fmt: skip
    res["scaled_frames"], res["unscaled_frames"] = stats.get("scaled", 0), stats.get("no_scale", 0)
    res["score"] = score(P, g, mp, cam)
    # controls that know nothing: (a) every frame turned to a random bearing, (b) the finished scan mirrored / turned
    rng = np.random.default_rng(seed)
    gr = build(P, D, cam, scale_mode, head_noise=rng.uniform(0, 360, len(D["t"])))
    res["control_random_bearing"] = score(P, gr, mp, cam)
    sq = sm.square(g)
    for how in ("mirror_x", "mirror_y", "rot90", "rot180"):
        res[f"control_{how}"] = score(P, sq, mp, cam, sm.transformed(sq.state(), how))
    # two passes: scans from separate halves of the trial; cells both saw
    tm = float(np.median(D["t"]))
    ga = build(P, D, cam, scale_mode, t_range=(-1, tm))
    gb = build(P, D, cam, scale_mode, t_range=(tm + 30, 1e9))
    rb = build(P, D, cam, scale_mode, t_range=(tm + 30, 1e9), head_noise=rng.uniform(0, 360, len(D["t"])))
    for k in (1, 2, 4):  # 0.5 / 1 / 2 m cells: the pose is good to a few metres, not to a cell
        res[f"passes_{k}"] = sm.pass_agreement(sm.coarse(ga, k).state(), sm.coarse(gb, k).state())
        res[f"passes_{k}_control_random_bearing"] = sm.pass_agreement(
            sm.coarse(ga, k).state(), sm.coarse(rb, k).state()
        )
    # pose error vs depth error (lane truth: the pose is good only near the player's points): frames and walked
    # samples < 5 s from a player's point against > 15 s
    at = np.asarray(sorted(a[0] for a in P["anchors"]))

    def dt_anchor(tv):
        return (
            np.min(np.abs(np.asarray(tv, float)[..., None] - at[None, :]), axis=-1)
            if len(at)
            else np.full(np.shape(tv), 1e9)
        )

    dts = dt_anchor(P["t"])
    for name, lo, hi in (("near_points_5s", -1.0, 5.0), ("far_points_15s", 15.0, 1e9)):

        def keep(tv, lo=lo, hi=hi):
            return lo <= float(dt_anchor(np.array([tv]))[0]) < hi

        wk = (dts >= lo) & (dts < hi)
        gn = build(P, D, cam, scale_mode, keep_t=keep)
        gc = build(P, D, cam, scale_mode, keep_t=keep, head_noise=rng.uniform(0, 360, len(D["t"])))
        res[name] = {"frames": int(sum(keep(v) for v in D["t"])), "score": score(P, gn, mp, cam, walk_keep=wk),
                     "control_random_bearing": score(P, gc, mp, cam, walk_keep=wk)}  # fmt: skip
    res["coverage"] = {"views_hist": np.bincount(np.minimum(g.views[g.state() > 0], 5)).tolist()}
    res["anchor_residual_m"] = {"median": float(np.median(list(P["residual_m"].values()))),
                                "p90": float(np.percentile(list(P["residual_m"].values()), 90))}  # fmt: skip
    (out / f"scan_{session}_{scale_mode}.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    np.savez_compressed(out / f"grid_{session}_{scale_mode}.npz", floor=g.floor, struct=g.struct, free=g.free,
                        hmax=g.hmax, views=g.views, x0=g.x0, y0=g.y0, cell=g.cell_m)  # fmt: skip
    if preview:
        draw(P, g, mp, out / f"scan_{session}_{scale_mode}.png", gr)
    return res


def draw(P: dict, g: sm.ScanGrid, mp, path: Path, gr: sm.ScanGrid | None = None) -> None:
    import cv2

    px = 4
    panels = [g] + ([gr] if gr is not None else [])
    imgs = []
    for gg in panels:
        st, band = gg.state(), gg.band()
        img = np.full((gg.ny, gg.nx, 3), 25, np.uint8)
        img[st == 1] = (70, 70, 70)
        colours = {1: (60, 160, 230), 2: (40, 90, 230), 3: (30, 30, 200)}
        for b, c in colours.items():
            img[(st == 2) & (band == b)] = c
        img = cv2.resize(img, (gg.nx * px, gg.ny * px), interpolation=cv2.INTER_NEAREST)

        def to_px(x, y, gg=gg):
            return int((x - gg.x0) / gg.cell_m * px), int((y - gg.y0) / gg.cell_m * px)

        if mp is not None:
            poly = np.asarray(mp.bounds_polygon_m or [], float)
            if len(poly) >= 3:
                cv2.polylines(img, [np.array([to_px(*p) for p in poly], np.int32)], True, (255, 255, 255), 1)
            for s in mp.structures:
                if s.type in ("main_building", "shack"):
                    cv2.polylines(img, [np.array([to_px(*p) for p in s.polygon_m], np.int32)], True, (0, 220, 255), 1)
        w = P["walked"]
        pts = np.array([to_px(x, y) for x, y in zip(P["x"][w][::5], P["y"][w][::5], strict=True)], np.int32)
        for a, b in itertools.pairwise(pts):
            if abs(a[0] - b[0]) + abs(a[1] - b[1]) < 40:
                cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), (80, 220, 80), 1)
        for t0, _t1 in P["gens"]:
            x, y, h = pose_at(P, t0)
            cv2.circle(img, to_px(x + 0.9 * math.sin(math.radians(h)), y - 0.9 * math.cos(math.radians(h))), 5,
                       (255, 0, 255), 1)  # fmt: skip
        for _t, x, y in P["anchors"]:
            cv2.drawMarker(img, to_px(x, y), (255, 255, 0), cv2.MARKER_CROSS, 7, 1)
        imgs.append(img)
    cv2.imwrite(str(path), np.concatenate(imgs, 1) if len(imgs) > 1 else imgs[0])


def teacher_frames(session: str, root: Path, height_ref: float = 1.70) -> dict:
    """Lane depth's teacher depth (MapAnything, scratch/m17/depth/teacher/<session>): windows not rejected, every
    frame, rescaled to metres by the window's floor height (x 1.70 / height_m; the teacher is not metric)."""
    rows = json.loads((root / session / "checks.json").read_text(encoding="utf-8"))
    out: dict = {"t": [], "z": [], "valid": []}
    for r in rows:
        if r.get("rejected", True) or not r.get("height_m"):
            continue
        d = np.load(root / session / f"{r['win']}.npz")
        k = height_ref / float(r["height_m"])
        for i in range(len(d["t_s"])):
            out["t"].append(float(d["t_s"][i]))
            out["z"].append(d["depth_m"][i].astype(np.float32) * k)
            out["valid"].append(d["rgb"][i].max(-1) > 12)
    return {k: np.asarray(v) for k, v in out.items()}


def build_teacher(P: dict, T: dict, cam: sm.Camera, *, head_noise: np.ndarray | None = None,
                  keep_t=None, t_range: tuple[float, float] | None = None) -> sm.ScanGrid:  # fmt: skip
    g = sm.ScanGrid.around(P["x"], P["y"], pad_m=15.0)
    hh, ww = T["z"].shape[1:]
    mask = valid_mask(hh, ww)
    vs, us = np.mgrid[0:hh:2, 0:ww:2]
    for k in range(len(T["t"])):
        tk = float(T["t"][k])
        if (keep_t is not None and not keep_t(tk)) or (t_range and not (t_range[0] <= tk < t_range[1])):
            continue
        if not own_camera(P["statuses"], tk):
            continue
        sel = (mask & T["valid"][k])[vs, us]
        u, v = us[sel].astype(np.float64) + 0.5, vs[sel].astype(np.float64) + 0.5
        z = T["z"][k][vs[sel], us[sel]].astype(np.float64)
        x, y, h = pose_at(P, tk)
        if head_noise is not None:
            h += float(head_noise[k])
        cxy = sm.camera_xy(x, y, h, cam)
        g.add_frame(sm.camera_to_map(sm.backproject(z, u, v, ww, hh, cam), cxy, h, cam), cxy, tk)
    return g


def stage_teacher(session: str, out: Path, root: Path, seed: int = 7) -> dict:
    """The same scores and controls with the teacher depth instead of Depth Anything (one comparison row)."""
    from deadbymapper.world.map_registry import MapRegistry

    P = solved_poses(session, 0)
    T = teacher_frames(session, root)
    cam = sm.Camera()
    mp = MapRegistry.load().get(P["map_id"])
    rng = np.random.default_rng(seed)
    g = build_teacher(P, T, cam)
    res: dict = {"session": session, "source": "teacher", "frames": len(T["t"]), "grid": g.summary()}
    res["score"] = score(P, g, mp, cam)
    res["control_random_bearing"] = score(
        P, build_teacher(P, T, cam, head_noise=rng.uniform(0, 360, len(T["t"]))), mp, cam
    )
    tm = float(np.median(T["t"]))
    ga, gb = build_teacher(P, T, cam, t_range=(-1, tm)), build_teacher(P, T, cam, t_range=(tm + 30, 1e9))
    rb = build_teacher(P, T, cam, t_range=(tm + 30, 1e9), head_noise=rng.uniform(0, 360, len(T["t"])))
    for k in (1, 2, 4):
        res[f"passes_{k}"] = sm.pass_agreement(sm.coarse(ga, k).state(), sm.coarse(gb, k).state())
        res[f"passes_{k}_control_random_bearing"] = sm.pass_agreement(
            sm.coarse(ga, k).state(), sm.coarse(rb, k).state()
        )
    (out / f"scan_{session}_teacher.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    draw(P, g, mp, out / f"scan_{session}_teacher.png")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=("depth", "scan", "teacher"), default="scan")
    ap.add_argument("--teacher", type=Path, help="lane depth's teacher folder (stage teacher)")
    ap.add_argument("--model", type=Path)
    ap.add_argument("--every", type=float, default=1.0)
    ap.add_argument("--trial", type=int, default=0)
    ap.add_argument("--scale", default="motion", choices=("motion", "ground", "motion_or_ground"))
    ap.add_argument("--no-preview", action="store_true")
    a = ap.parse_args()
    if ROOT in a.out.resolve().parents:
        raise SystemExit("--out must be outside the repository (game pictures never go into git)")
    if a.stage == "depth":
        if a.model is None:
            raise SystemExit("--model is needed for the depth stage")
        stage_depth(a.session, a.out, a.model, a.every, a.trial)
    elif a.stage == "teacher":
        print(json.dumps(stage_teacher(a.session, a.out, a.teacher), indent=1, default=float))
    else:
        res = stage_scan(a.session, a.out, a.scale, a.trial, not a.no_preview)
        print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
