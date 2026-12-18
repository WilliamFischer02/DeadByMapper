"""B, second round: score the FROZEN reader v2 (MEASURED). Research only. Stop rule: scripted.md "Second round".

    uv run python b5_v2_score.py heldout <recs copy dir> <out json> <session ...>   # sessions v1 never read
    uv run python b5_v2_score.py relook <out json>                                   # v1's held-out trials, a SECOND look

Per trial: frames only from the HUD's "gates powered" to +15 s while the own status is healthy / injured (none known =
no frame), own trials only (begun on screen after loading / lobby), ColorBlindMode 0 only. The no-power control: the
same reader on 120-180 s of own trials without power (healthy / injured frames). Kept per frame: the accepted icons'
(x, h) and a count per rejection reason - never a rejected blob's position. Points: the frozen B3 rules
(``b3_triangulate``) with the measured field of view per machine, then the per-trial shuffle check of the stop rule.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import b3_triangulate as b3
import common
import cv2
import gates_v2 as v2
import numpy as np

from deadbymapper.learning.learners.picture_fov import swing_starts
from deadbymapper.learning.session import SessionData

OWN = ("healthy", "injured")
MEASURED_FOV = {"desktop": 95.4, "laptop": 96.1}  # RULES C (A2); +-3 deg is reported beside it
SHUFFLES, SHUFFLE_MAX = 50, 5
CONTROL = (120.0, 180.0)


def machine(meta: dict) -> str:
    x = str(meta.get("game_settings", {}).get("ResolutionSizeX", ""))
    return "laptop" if x == "2560" else "desktop" if x == "1920" else "?"


def status_at(statuses: list[dict], t: float) -> str | None:
    st = None
    for x in statuses:
        if float(x["t_s"]) <= t:
            st = str(x["status"])
    return st


def own_trials(session: str) -> set[int]:
    return {int(i) for i, _a in swing_starts(common.evidence("trial_timeline", session))}


def scan(recs: Path, session: str, track: dict, lo: float, hi: float) -> list[dict]:
    a = int(track["start_ns"])
    out = []
    sd = SessionData(recs / session)
    try:
        for ts, img in sd.iter_frames(a + int(lo * 1e9), a + int(hi * 1e9)):
            t = (ts - a) / 1e9
            if status_at(track.get("statuses", []), t) not in OWN:
                continue
            acc, why = v2.read_frame(img)
            out.append({"t": round(t, 3), "acc": acc, "why": why})
    finally:
        sd.close()
    return out


def points(frames: list[dict], track: dict, fov: float, lo: float, hi: float, rng) -> dict:
    t, x, y, h = b3.route_frame(track)
    icons = [(f["t"], a[0]) for f in frames if lo <= f["t"] <= hi for a in f["acc"]]
    R = b3.rays_from(icons, t, x, y, h, fov)
    pts = b3.two_gates(R)
    az = np.array([b3.gc.bearing_deg(px, fov) for _t, px in icons])
    for p in pts:
        if not p["reported"]:
            p["counts"] = False
            continue
        hits = 0
        for _ in range(SHUFFLES):
            Rs = R.copy()
            Rs[:, 2] = Rs[:, 2] - az + rng.permutation(az)
            hits += any(q["reported"] and q["n"] >= p["n"] for q in b3.two_gates(Rs))
        p["shuffle_hits"] = hits
        p["counts"] = hits <= SHUFFLE_MAX
    return {"icons": len(icons), "points": pts}


def score_trial(recs: Path, session: str, track: dict, meta: dict, rng) -> dict:
    P = next((c["t_s"] for c in track.get("cues", []) if c.get("kind") == "gates_powered"), None)
    m = machine(meta)
    res = {"key": f"{session}#{track['trial']}", "map_id": track["map_id"], "machine": m, "power_s": P}
    lo, hi = (P, P + b3.GATE_S) if P is not None else CONTROL
    frames = scan(recs, session, track, lo, hi)
    res["frames"] = len(frames)
    res["frames_with_icon"] = sum(1 for f in frames if f["acc"])
    res["why"] = {}
    for f in frames:
        for k, v in f["why"].items():
            res["why"][k] = res["why"].get(k, 0) + v
    if m == "?":
        return res
    stops = [s for s in track.get("stops", []) if s.get("what") == "exit_gate" and P is not None and s["t0_s"] >= P]
    for tag, fov in (("measured", MEASURED_FOV[m]), ("minus3", MEASURED_FOV[m] - 3), ("plus3", MEASURED_FOV[m] + 3)):
        wins = [(lo, hi)] if P is not None else [(w, w + b3.GATE_S) for w in (120.0, 135.0, 150.0, 165.0)]
        pts, n_icons = [], 0
        for wlo, whi in wins:
            r = points(frames, track, fov, wlo, whi, rng)
            pts += r["points"]
            n_icons += r["icons"]
        counted = [p for p in pts if p.get("counts")]
        kept = [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in p.items()} for p in pts]
        row = {"icons": n_icons, "reported": sum(p["reported"] for p in pts), "counted": len(counted), "points": kept}
        if stops and counted:
            ds = [min(math.hypot(p["x"] - s["x"], p["y"] - s["y"]) for s in stops) for p in counted]
            row["d_stop"] = round(min(ds), 2)
        if len(counted) == 2:
            # the angle between the two gates seen from the route's mean position over the window
            t, x, y, _h = b3.route_frame(track)
            sel = (t >= lo) & (t <= hi)
            cx, cy = float(np.mean(x[sel])), float(np.mean(y[sel]))
            b = [math.degrees(math.atan2(p["x"] - cx, -(p["y"] - cy))) for p in counted]
            row["two_gate_angle"] = round(abs(b3.wrap(b[0] - b[1])), 1)
        res[tag] = row
    res["stops"] = len(stops)
    return res


def run(recs: Path, sessions: list[str], out: Path, seed: int = 7) -> None:
    common.below_normal()
    cv2.setNumThreads(2)
    rng = np.random.default_rng(seed)
    res = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    for s in sessions:
        meta = json.loads((recs / s / "meta.json").read_text(encoding="utf-8"))
        if not v2.colour_ok(meta.get("game_settings", {})):
            print(s, "ColorBlindMode not 0 / unknown: skipped", flush=True)
            continue
        own = own_trials(s)
        for tr in common.evidence("trial_tracks", s):
            if tr.get("kind") != "track":
                continue
            key = f"{s}#{tr['trial']}"
            if key in res:
                continue
            if int(tr["trial"]) not in own:
                print(key, "not begun on screen: skipped", flush=True)
                continue
            if common.game_running():
                print("GAME - stop", flush=True)
                sys.exit(9)
            r = score_trial(recs, s, tr, meta, rng)
            res[key] = r
            out.write_text(json.dumps(res, indent=1), encoding="utf-8")
            mm = r.get("measured", {})
            print(key, "power", r["power_s"], "frames", r["frames"], "with icon", r["frames_with_icon"], flush=True)
            print(
                "   reported", mm.get("reported"), "counted", mm.get("counted"), "d_stop", mm.get("d_stop"), flush=True
            )


def main() -> int:
    if sys.argv[1] == "heldout":
        run(Path(sys.argv[2]), sys.argv[4:], Path(sys.argv[3]))
    elif sys.argv[1] == "relook":
        held = sorted({p.name.split("_t")[0] for p in (common.SCRATCH / "b2held").glob("*.json")})
        run(common.RECS, held, Path(sys.argv[2]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
