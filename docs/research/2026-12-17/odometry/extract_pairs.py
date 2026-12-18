"""m20/odometry: per frame pair of camera_motion, the recorded input and context (read-only on recordings).

    uv run python extract_pairs.py <knowledge copy> <recordings dir> <out dir> [session ...]

Writes <out>/<session>_tNN.npz (columns) + <out>/<session>_tNN.json (context). Skips sessions already done.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import common  # noqa: F401  (caps the thread pools before numpy)
import numpy as np

from deadbymapper.core.events import ServiceHealth
from deadbymapper.learning.learners import mouse_yaw as my
from deadbymapper.learning.learners.camera_motion import COLUMNS, load_motion
from deadbymapper.learning.session import SessionData
from deadbymapper.localization.input_trace import InputTrace
from deadbymapper.localization.track import TrackSamples

LAT_NS = 25_000_000  # picture ~25 ms behind the input timestamps (heading audit)
STATUS_CODE = {"healthy": 0, "injured": 1, "downed": 2, "carried": 3, "hooked": 4, "dead": 5, "escaped": 6,
               "in_locker": 7, "unknown": 9}  # fmt: skip


def game_running() -> bool:
    out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, check=False).stdout
    return "deadbydaylight-win64" in out.lower()


def status_at(times: np.ndarray, statuses: list[tuple[int, str]]) -> np.ndarray:
    st = sorted((t, s) for t, s in statuses if s and s != "unknown")
    out = np.full(len(times), 9, np.int8)
    if not st:
        return out
    tt = np.array([t for t, _ in st], np.int64)
    cc = np.array([STATUS_CODE.get(s, 9) for _, s in st], np.int8)
    k = np.searchsorted(tt, times, side="right") - 1
    ok = k >= 0
    out[ok] = cc[k[ok]]
    return out


def below_normal() -> None:
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)


def main() -> int:
    below_normal()
    kdir, rdir, odir = (Path(a) for a in sys.argv[1:4])
    only = set(sys.argv[4:])
    odir.mkdir(parents=True, exist_ok=True)
    cm = kdir / "evidence" / "camera_motion"
    sessions = sorted(p.stem for p in cm.glob("*.json"))
    for s in sessions:
        if only and s not in only:
            continue
        ev = json.loads((cm / f"{s}.json").read_text(encoding="utf-8"))
        items = [it for it in ev.get("items", []) if it.get("kind") == "motion" and it.get("n")]
        if not items:
            continue
        if all((odir / f"{s}_t{int(it['trial']):02d}.npz").exists() for it in items):
            continue
        while game_running():
            print("game running - waiting", flush=True)
            time.sleep(60)
        tick = time.time()
        sess = SessionData(rdir / s)
        if not (rdir / s / "events.jsonl").exists():
            print(s, "no events", flush=True)
            continue
        trace = InputTrace.from_events(sess.events)
        tl_path = kdir / "evidence" / "trial_timeline" / f"{s}.json"
        timeline = json.loads(tl_path.read_text(encoding="utf-8")).get("items", []) if tl_path.exists() else []
        tr_path = kdir / "evidence" / "trial_tracks" / f"{s}.json"
        tracks = json.loads(tr_path.read_text(encoding="utf-8")).get("items", []) if tr_path.exists() else []
        fps_reps = []
        for e in sess.events_of(ServiceHealth):
            if e.service == "capture.wgc":
                m = my._FPS_RE.search(e.detail)
                fps_reps.append((e.ts_ns, float(m.group(1)) if m else 0.0))
        for it in items:
            a = int(it["start_ns"])
            mo = load_motion(cm / s / it["file"])
            track = next((x for x in tracks if x.get("kind") == "track" and int(x["start_ns"]) == a), None)
            b = int(track["end_ns"]) if track else a + int(float(mo["t_ms"][-1]) * 1e6) + 1
            statuses = [(int(x["t_ns"]), str(x["status"])) for x in timeline
                        if x.get("kind") == "status" and a - 5e9 <= int(x["t_ns"]) <= b]  # fmt: skip
            inter = [(int(x["t0_ns"]), int(x["t1_ns"]), str(x.get("what", ""))) for x in timeline
                     if x.get("kind") == "interaction" and int(x["t1_ns"]) >= a and int(x["t0_ns"]) <= b]  # fmt: skip
            t1 = a + (mo["t_ms"].astype(np.float64) * 1e6).astype(np.int64)
            t0 = t1 - (mo["dt_ms"].astype(np.float64) * 1e6).astype(np.int64)
            cols = {k: mo[k].astype(np.float32) for k in COLUMNS}
            cols["counts"] = (trace.yaw_at(t1 - LAT_NS) - trace.yaw_at(t0 - LAT_NS)).astype(np.float32)
            cols["counts0"] = (trace.yaw_at(t1) - trace.yaw_at(t0)).astype(np.float32)
            ii = np.clip(trace.index_at(t1 - LAT_NS), 0, None)
            cols["pitch_cum"] = (trace.pitch[ii] if len(trace) else np.zeros(len(t1))).astype(np.float32)
            cols["yaw_cum"] = trace.yaw_at(t1 - LAT_NS).astype(np.float64)
            mv = trace.moving_between(t0, t1)
            st = trace.any_between(trace.strafing, t0, t1)
            fw = trace.any_between(trace.forward & trace.control, t0, t1)
            sp = trace.any_between(trace.sprint & trace.control, t0, t1)
            cr = trace.any_between(trace.crouch & trace.control, t0, t1)
            m1 = trace.any_between(trace.m1, t0, t1)
            noctl = trace.any_between(~trace.control, t0, t1)
            flags = (mv * 1 | st * 2 | fw * 4 | sp * 8 | cr * 16 | m1 * 32 | noctl * 64).astype(np.uint8)
            cols["flags"] = flags
            cols["status"] = status_at(t1, statuses)
            foreign = my.foreign_camera_intervals(statuses, a, b)
            cols["foreign"] = my.inside_any(t1, foreign).astype(np.uint8)
            starved, frac = my.starved_intervals(sess, a, b)
            cols["starved"] = my.inside_any(t1, starved).astype(np.uint8)
            stalls = my.input_stall_intervals(sess, a, b)
            cols["stalled"] = my.inside_any(t1, stalls).astype(np.uint8)
            inter_iv = my.merge_intervals([(x, y) for x, y, _ in inter])
            cols["interacting"] = my.inside_any(t1, inter_iv).astype(np.uint8)
            name = f"{s}_t{int(it['trial']):02d}"
            np.savez_compressed(odir / f"{name}.npz", **cols)
            ctx = {
                "session": s, "trial": int(it["trial"]), "map_id": it.get("map_id", ""), "start_ns": a, "end_ns": b,
                "hfov": it.get("hfov"), "settings": (track or {}).get("settings", ""),
                "dpc_used": (track or {}).get("dpc_used"), "dpc_source": (track or {}).get("dpc_source"),
                "statuses": [(t - a, x) for t, x in statuses], "interactions": [(x - a, y - a, w) for x, y, w in inter],
                "starved_frac": frac, "fps_reps": [(t - a, f) for t, f in fps_reps if a - 5e9 <= t <= b],
                "has_track": track is not None,
                "foreign": [(x - a, y - a) for x, y in foreign],
            }  # fmt: skip
            if track is not None:
                ts = TrackSamples.from_json(track["samples"])
                np.savez_compressed(odir / f"{name}_track.npz", t_ms=ts.t_ms, yaw=ts.yaw, keys=ts.keys)
            (odir / f"{name}.json").write_text(json.dumps(ctx), encoding="utf-8")
        del sess, trace
        print(s, len(items), f"{time.time() - tick:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
