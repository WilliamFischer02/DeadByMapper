"""B1: run the research gate-aura reader over stored frames (MEASURED). Output stays in scratch.

    uv run python b1_scan.py split                      # print the trial split (chosen before any reader number)
    uv run python b1_scan.py scan <dev|held|nopower> <out dir>
    uv run python b1_scan.py sheet <scan json> <out.jpg> [accepted|rejected|all] [t_lo t_hi]

The split: every trial whose HUD said "gates powered" while the own status was healthy / injured, in time order;
odd positions (1st, 3rd, ...) = development, even = held out. No-power control: 10 trials without power, the window
120-180 s of the trial (own camera checked from the statuses).
Per frame the candidates (centre, size, the features) and the verdict; nothing else of the frame.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import common
import cv2
import gates_common as gc
import numpy as np

from deadbymapper.learning.session import SessionData

OWN = ("healthy", "injured")
PRE_S, POST_S = 62.0, 22.0


def gate_trials() -> list[dict]:
    out = []
    for s in common.sessions_with("trial_tracks"):
        for it in common.evidence("trial_tracks", s):
            if it.get("kind") != "track":
                continue
            g = [c["t_s"] for c in it.get("cues", []) if c.get("kind") == "gates_powered"]
            st = None
            for x in it.get("statuses", []):
                if g and x["t_s"] <= g[0]:
                    st = x["status"]
            out.append(
                {
                    "session": s,
                    "trial": int(it["trial"]),
                    "map_id": it["map_id"],
                    "start_ns": int(it["start_ns"]),
                    "power_s": g[0] if g else None,
                    "status": st,
                    "dur": it["duration_s"],
                    "statuses": it.get("statuses", []),
                }
            )
    return out


def starved(t: dict) -> bool:
    p = common.ODO_PAIRS / f"{t['session']}_t{t['trial']:02d}.json"
    if not p.exists():
        return True
    return float(json.loads(p.read_text(encoding="utf-8")).get("starved_frac") or 0.0) > 0.1


def split() -> dict[str, list[dict]]:
    allt = gate_trials()
    own = [t for t in allt if t["power_s"] is not None and t["status"] in OWN and common.has_video(t["session"])]
    dev, held = own[0::2], own[1::2]
    nop = []
    for t in allt:
        if t["power_s"] is not None or t["dur"] < 200 or not common.has_video(t["session"]) or starved(t):
            continue
        sts = [x for x in t["statuses"] if x["t_s"] <= 180]
        if sts and all(x["status"] in OWN for x in sts if x["t_s"] >= 110) and sts[-1]["status"] in OWN:
            nop.append(t)
    step = max(1, len(nop) // 10)
    return {"dev": dev, "held": held, "nopower": nop[::step][:10]}


def hfov_of(session: str) -> float:
    gs = common.meta(session).get("game_settings", {})
    try:
        return float(gs.get("FieldOfView", 87))
    except ValueError:
        return 87.0


def strip(c: gc.Cand) -> dict:
    d = dict(c.__dict__)
    if not c.ok:
        d.pop("x"), d.pop("y")
    return d


def scan(group: str, out: Path) -> None:
    common.below_normal()
    cv2.setNumThreads(2)
    out.mkdir(parents=True, exist_ok=True)
    for t in split()[group]:
        dst = out / f"{t['session']}_t{t['trial']:02d}.json"
        if dst.exists():
            continue
        if common.game_running():
            print("game running: stop", flush=True)
            sys.exit(2)
        if t["power_s"] is not None:
            lo, hi = t["power_s"] - PRE_S, t["power_s"] + POST_S
        else:
            lo, hi = 120.0, 180.0
        a = t["start_ns"]
        sd = SessionData(common.RECS / t["session"])
        frames = []
        try:
            for ts, img in sd.iter_frames(a + int(lo * 1e9), a + int(hi * 1e9)):
                box = gc.box16x9(img)
                cs = gc.candidates(box)
                # accepted: centre + size + features; rejected: features and the reason only, NO position (a rejected
                # blob may be a teammate's hook icon: where it was is not ours to keep)
                frames.append({"t": round((ts - a) / 1e9, 3), "c": [strip(c) for c in cs]})
        finally:
            sd.close()
        res = {k: t[k] for k in ("session", "trial", "map_id", "start_ns", "power_s", "status")}
        res["hfov"] = hfov_of(t["session"])
        res["frames"] = frames
        dst.write_text(json.dumps(res), encoding="utf-8")
        n_ok = sum(1 for f in frames for c in f["c"] if c["ok"])
        print(t["session"], t["trial"], len(frames), "frames", n_ok, "accepted", flush=True)


def pick(which: str, ok: bool, why: str) -> bool:
    """all / accepted / rejected / why:<exact reason list>."""
    if which.startswith("why:"):
        return why == which[4:]
    return which == "all" or (ok if which == "accepted" else not ok)


def sheet(path: Path, out: str, which: str, t_lo: float, t_hi: float) -> None:
    """Crops around candidates, recomputed from the video (rejected positions are never stored)."""
    d = json.loads(path.read_text(encoding="utf-8"))
    a = d["start_ns"]
    p = d["power_s"] or 0.0
    sd = SessionData(common.RECS / d["session"])
    tiles = []
    for f in d["frames"]:
        rel = f["t"] - p
        if not (t_lo <= rel <= t_hi):
            continue
        if not any(pick(which, c["ok"], c.get("why", "")) for c in f["c"]):
            continue
        r = sd.frame_at(a + int(f["t"] * 1e9))
        if r is None:
            continue
        box = gc.box16x9(r[1])
        cs = [c for c in gc.candidates(box) if pick(which, c.ok, c.why)]
        for c in cs:
            D = int(max(c.w, c.h) * 1.8) + 10
            pad = cv2.copyMakeBorder(box, D, D, D, D, cv2.BORDER_CONSTANT)
            x0, y0 = int(c.x - D), int(c.y - D)
            crop = pad[y0 + D : y0 + 3 * D, x0 + D : x0 + 3 * D]
            crop = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA)
            col = (0, 255, 0) if c.ok else (0, 0, 255)
            cv2.putText(crop, f"{rel:+.1f}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
            cv2.putText(crop, (c.why or "ok")[:18], (2, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.33, col, 1)
            tiles.append(crop)
    sd.close()
    if not tiles:
        print("nothing")
        return
    cols = 12
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    img = np.vstack([np.hstack(tiles[k : k + cols]) for k in range(0, len(tiles), cols)])
    cv2.imwrite(out, img[: 128 * 40], [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(len(tiles), "tiles")


def main() -> int:
    cmd = sys.argv[1]
    if cmd == "split":
        for k, v in split().items():
            print(k, len(v))
            for t in v:
                print("  ", t["session"], t["trial"], t["map_id"], t["power_s"], t["status"])
    elif cmd == "scan":
        scan(sys.argv[2], Path(sys.argv[3]))
    elif cmd == "sheet":
        which = sys.argv[4] if len(sys.argv) > 4 else "all"
        lo, hi = (float(sys.argv[5]), float(sys.argv[6])) if len(sys.argv) > 6 else (-1e9, 1e9)
        sheet(Path(sys.argv[2]), sys.argv[3], which, lo, hi)
    return 0


if __name__ == "__main__":
    sys.exit(main())
