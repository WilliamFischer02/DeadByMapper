"""Where did the killer carry the player? Two-view geometry of the stored picture through every carry (read only).

    uv run python tools/carry_probe.py <session dir> [<session dir> ...] [--knowledge <dir>] [--out <dir>]

For each carry in the digested ``trial_timeline`` (own status ``carried`` until ``hooked`` / ``injured`` / ``downed``):
every stored frame from 4 s before the carried reading to 3 s after its end (6 s after the unhook when it ended on a
hook) is matched with the next one - RootSIFT on the 16:9 trial box at 640 px, an essential matrix with the game's
FOV as intrinsics (MAGSAC), the pose recovered - giving the camera's yaw (gain-free), the direction of travel
relative to the camera and the parallax left after the rotation (the camera translates when it is > 2 px). The
end of the carry is matched with the picture after the unhook (``cross``): the picture's turn across the hook,
to compare with the counted mouse turn. Then ``localization.carry_motion.carry_estimate`` per carry, printed.

What is looked at: only frames inside ``ui.playback.safe_video_windows`` (the player's own trial picture), never
the centre column where the own character and the carrier stand (a fixed mask: nothing about the killer is
detected, stored or printed), never the HUD edges or the name column. Nothing but numbers is written, and only to
``--out``. Refuses to start, and stops between sessions, while DeadByDaylight-Win64-Shipping.exe runs (no video
decoding next to the game). Thread pools are capped. docs/research/2026-12-16/carry.md.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import argparse  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

GAME_EXE = "DeadByDaylight-Win64-Shipping.exe"
W, H = 640, 360
PITCH_DEG = 14.0  # camera pitch (depth lane / VO 13.6-17.0 deg), only to project onto the ground
PAR_MOVE = 2.0  # px of rotation-free parallax: the camera translates (own camera standing: 0.05-0.5 px)
CUT_PAR = 60.0  # px: more than this is a cut or a broken pair
MIN_INL = 25
TAU_NS = 25_000_000  # the picture lags the input timestamps by ~25 ms
OWN = {"healthy", "injured"}
S = 1_000_000_000


def game_running(name: str = GAME_EXE) -> bool:
    """The full image name in the CSV form of tasklist (the table form cuts long names)."""
    if sys.platform != "win32":
        return False
    out = subprocess.run(
        ["tasklist", "/FO", "CSV", "/NH"], check=False, capture_output=True, text=True, errors="replace"
    ).stdout
    return any(row and row[0].lower() == name.lower() for row in csv.reader(io.StringIO(out)))


def to169(img: np.ndarray) -> np.ndarray:
    import cv2

    h, w = img.shape[:2]
    hh = int(round(w * 9 / 16))
    if h > hh + 4:  # 16:10: the game letterboxes the trial picture
        y0 = (h - hh) // 2
        img = img[y0 : y0 + hh]
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def make_mask() -> np.ndarray:
    m = np.full((H, W), 255, np.uint8)
    for x0, y0, x1, y1 in (
        (0.0, 0.30, 0.22, 1.0),  # portraits and the name column side
        (0.0, 0.0, 0.30, 0.14),  # objectives / generator counter
        (0.0, 0.86, 1.0, 1.0),  # progress label, prompts
        (0.72, 0.62, 1.0, 1.0),  # perks / item
        (0.32, 0.18, 0.68, 1.0),  # centre column: own character / carrier - never looked at
    ):
        m[int(y0 * H) : int(y1 * H), int(x0 * W) : int(x1 * W)] = 0
    return m


class TwoView:
    def __init__(self, hfov_deg: float) -> None:
        import cv2

        self.cv2 = cv2
        f = (W / 2) / math.tan(math.radians(hfov_deg) / 2)
        self.K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
        self.mask = make_mask()
        self.sift = cv2.SIFT_create(nfeatures=1500, contrastThreshold=0.02)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        p = math.radians(PITCH_DEG)
        self.up = np.array([0.0, -math.cos(p), -math.sin(p)])
        self.fwd = np.array([0.0, -math.sin(p), math.cos(p)])

    def feats(self, bgr: np.ndarray):
        g = self.cv2.cvtColor(to169(bgr), self.cv2.COLOR_BGR2GRAY)
        kp, d = self.sift.detectAndCompute(g, self.mask)
        if d is None or len(kp) < 20:
            return None
        d = np.sqrt(d / (np.abs(d).sum(1, keepdims=True) + 1e-7)).astype(np.float32)  # RootSIFT
        return np.float32([k.pt for k in kp]), d

    def geometry(self, fa, fb, min_inl: int = 20) -> dict | None:
        cv2 = self.cv2
        if fa is None or fb is None:
            return None
        mm = self.bf.knnMatch(fa[1], fb[1], k=2)
        good = [m[0] for m in mm if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
        if len(good) < 15:
            return None
        pa = fa[0][[g.queryIdx for g in good]]
        pb = fb[0][[g.trainIdx for g in good]]
        E, msk = cv2.findEssentialMat(pa, pb, self.K, method=cv2.USAC_MAGSAC, prob=0.999, threshold=1.0)
        if E is None or E.shape != (3, 3):
            return None
        _n, R, t, _m = cv2.recoverPose(E, pa, pb, self.K, mask=msk.copy())
        inl = msk.ravel().astype(bool)
        if inl.sum() < min_inl:
            return None
        yaw = -math.degrees(float(cv2.Rodrigues(R.T)[0].ravel() @ self.up))  # + = the camera turned right
        h1 = np.c_[pa[inl], np.ones(inl.sum())] @ np.linalg.inv(self.K).T
        pr = h1 @ R.T @ self.K.T
        par = float(np.median(np.linalg.norm(pr[:, :2] / pr[:, 2:3] - pb[inl], axis=1)))
        d = (-R.T @ t).ravel()  # camera 2 centre in camera-1 coordinates
        travel = math.degrees(math.atan2(float(d[0]), float(d @ self.fwd)))
        elev = math.degrees(math.asin(max(-1.0, min(1.0, float(d @ self.up) / (np.linalg.norm(d) + 1e-9)))))
        cells = len({(int(x // 80), int(y // 60)) for x, y in pb[inl]})
        return {"yaw": yaw, "travel": travel, "elev": elev, "parallax": par, "inl": int(inl.sum()), "cells": cells}


def pair_ok(r: dict) -> bool:
    return "yaw" in r and r["inl"] >= MIN_INL and r["parallax"] < CUT_PAR


def stable(statuses: list[tuple[int, str]], min_hold: float = 1.0) -> list[tuple[int, str]]:
    rows = [(int(t), str(v)) for t, v in statuses if v != "unknown"]
    out: list[tuple[int, str]] = []
    for k, (t, v) in enumerate(rows):
        nxt = rows[k + 1][0] if k + 1 < len(rows) else None
        if (nxt is None or (nxt - t) / S >= min_hold) and (not out or out[-1][1] != v):
            out.append((t, v))
    return out


def probe(session_dir: Path, knowledge: Path) -> dict:
    from deadbymapper.learning.session import SessionData
    from deadbymapper.localization import carry_motion as cm
    from deadbymapper.localization.input_trace import InputTrace
    from deadbymapper.ui.playback import safe_video_windows

    sid = session_dir.name
    p = knowledge / "evidence" / "trial_timeline" / f"{sid}.json"
    if not p.exists():
        return {"sid": sid, "skip": "no digested timeline"}
    tl = json.loads(p.read_text(encoding="utf-8"))["items"]
    s = SessionData(session_dir)
    gs = s.game_settings  # the session's OWN game settings (CLAUDE.md: never this PC's ini)
    laptop = str(gs.get("ResolutionSizeX", "")) == "2560" or (not gs and sid.startswith("2026-12"))
    dpc = 0.1324 if laptop else 0.1087  # the learned turn rate of each known PC (CLAUDE.md)
    try:
        hfov = float(gs.get("FieldOfView", ""))
    except ValueError:
        hfov = 87.0 if laptop else 95.0
    tv = TwoView(hfov)
    trace = InputTrace.from_events(s.events)
    yaw_at = lambda t: float(trace.yaw_at(np.array([t - TAU_NS]))[0]) * dpc  # noqa: E731
    st = stable(sorted((i["t_ns"], i["status"]) for i in tl if i.get("kind") == "status" and "t_ns" in i))
    out: dict = {"sid": sid, "hfov": hfov, "dpc": dpc, "carries": []}
    for tr in [i for i in tl if i.get("kind") == "trial"]:
        a, b = int(tr["start_ns"]), int(tr["end_ns"])
        wins = safe_video_windows(tl, a, b)
        inside = lambda lo, hi, w=wins: any(x <= lo and hi <= y for x, y in w)  # noqa: E731
        s2 = [(t, v) for t, v in st if a - 2 * S <= t <= b + 2 * S]
        for k, (t0, v) in enumerate(s2):
            if v != "carried":
                continue
            prev = s2[k - 1][1] if k else "?"
            t1, end = s2[k + 1] if k + 1 < len(s2) else (b, "trial_end")
            rec: dict = {"trial": tr.get("index"), "t0": (t0 - a) / S, "dur": (t1 - t0) / S, "prev": prev, "end": end}
            lo, hi, tu = t0 - 4 * S, t1 + 3 * S, None
            if end == "hooked":
                after = [(t, x) for t, x in st if t > t1 and x != "hooked"]
                if after and after[0][1] in OWN and inside(lo, after[0][0] + 6 * S):
                    tu, hi = after[0][0], after[0][0] + 6 * S
            if not inside(lo, hi):
                rec["skip"] = "outside the player's own trial picture"
                out["carries"].append(rec)
                continue
            fr = [(ts, tv.feats(img)) for ts, img in s.iter_frames(lo, hi)]
            pairs, kk = [], 0
            while kk + 1 < len(fr):
                g, j = None, kk + 1
                for jj in (kk + 1, kk + 2):  # a failed pair is retried over two steps
                    if jj < len(fr) and (g := tv.geometry(fr[kk][1], fr[jj][1])) is not None:
                        j = jj
                        break
                ta, tb = fr[kk][0], fr[j][0]
                pairs.append({"ta": ta, "tb": tb, "counted": yaw_at(tb) - yaw_at(ta), **(g or {})})
                kk = j
            walk_end = t1 - int(cm.HOOK_CUT_S * S) if end == "hooked" else t1
            cps = [
                cm.CarryPair((r["tb"] - r["ta"]) / S, r["counted"])
                if not pair_ok(r)
                else cm.CarryPair(
                    (r["tb"] - r["ta"]) / S,
                    r["counted"],
                    r["yaw"],
                    r["travel"],
                    bool(r["parallax"] > PAR_MOVE and abs(r["elev"]) < 35),
                )
                for r in pairs
                if t0 <= r["ta"] < walk_end
            ]
            est = cm.carry_estimate(
                cps, carried_s=(t1 - t0) / S, ended_on_hook=end == "hooked", after_down=prev == "downed"
            )
            rec["estimate"] = {
                "dx": round(est.dx, 2), "dy": round(est.dy, 2), "straight": round(math.hypot(est.dx, est.dy), 2),
                "sd_m": round(math.sqrt((est.cov[0][0] + est.cov[1][1]) / 2), 2), "path_m": round(est.path_m, 1),
                "limit_m": round(est.limit_m, 1), "soft_limit_m": round(est.soft_limit_m, 1),
                "measured": round(est.measured, 2), "uncounted_deg": round(est.uncounted_deg, 1), "source": est.source,
            }  # fmt: skip
            if tu is not None:  # the picture's turn from the end of the walk to after the unhook
                fa = [(ts, f) for ts, f in fr if t1 - 3.4 * S <= ts <= t1 - 1.6 * S][::2]
                fb = [(ts, f) for ts, f in fr if tu + 0.3 * S <= ts <= tu + 6 * S][::3]
                best = None
                for ta, f1 in fa:
                    for tb, f2 in fb:
                        g = tv.geometry(f1, f2, min_inl=15)
                        if g and (best is None or g["inl"] > best["inl"]):
                            best = {**g, "ta": ta, "tb": tb}
                if best:
                    best["counted_all"] = yaw_at(best["tb"]) - yaw_at(best["ta"])
                    best["counted_hooked"] = yaw_at(tu) - yaw_at(t1)
                rec["cross"] = best
            rec["pairs"] = pairs
            out["carries"].append(rec)
    s.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sessions", nargs="+", type=Path)
    ap.add_argument(
        "--knowledge", type=Path, default=Path(os.environ.get("LOCALAPPDATA", ".")) / "DeadByMapper" / "knowledge"
    )
    ap.add_argument("--out", type=Path, default=None, help="folder for one JSON per session (numbers only)")
    args = ap.parse_args()
    import cv2

    cv2.setNumThreads(2)
    for sd in args.sessions:
        if game_running():
            print(f"{GAME_EXE} is running: no video decoding next to the game - stopped")
            return 2
        res = probe(sd, args.knowledge)
        for c in res.get("carries", []):
            e = c.get("estimate")
            line = f"{res['sid']} t {c['t0']:7.1f} {c['dur']:5.1f} s {c['prev']}->{c['end']}"
            if e:
                line += f"  straight {e['straight']:5.1f} m +- {e['sd_m']:4.1f} {e['source']}"
                line += f" (soft {e['soft_limit_m']:5.1f}, hard {e['limit_m']:5.1f})"
            x = c.get("cross")
            if x:
                w = (x["yaw"] - x["counted_all"] + 180.0) % 360.0 - 180.0
                line += f"  hook: picture - counts {w:+6.1f} deg ({x['cells']} cells)"
            print(line if "skip" not in c else f"{line}  skipped: {c['skip']}")
        if args.out is not None:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / f"{res['sid']}.json").write_text(json.dumps(res), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
