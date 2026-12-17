"""Depth bench on the owner's recordings (lane m14/depth): motion stereo with a known baseline, and a learned depth
model checked against it. Nothing is written into the recordings; frames are only read.

Windows used: only the forward key held (sprint held or not throughout), the mouse still (< 0.75 deg yaw and pitch over
1.6 s), the picture says "moving" (recorded MotionObserved >= 0.6), healthy / injured, 3 s away from any status change.
The camera then TRANSLATES by speed x dt. Per window: LK tracks over 5 frames, focus of expansion (-> pitch), metric
depth of every track (perception/depth_stereo.py), the camera height from the floor tracks.

With ``--onnx <Depth Anything V2 style model.onnx>`` (onnxruntime must be installed - it is NOT a dependency of the app)
the model's depth at frame A (1 / disparity) is compared with the triangulated depth: per-window scale spread and the
shape (model / stereo by range).

    uv run python tools/bench_depth.py 2026-11-11_004523 2026-12-15_203427 [--onnx model.onnx] [--per-trial 6]
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import argparse  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from deadbymapper.core.events import MotionObserved, PlayerStatusObserved  # noqa: E402
from deadbymapper.learning.session import SessionData  # noqa: E402
from deadbymapper.localization.input_trace import InputTrace  # noqa: E402
from deadbymapper.localization.track import (  # noqa: E402
    K_BACK,
    K_CONTROL,
    K_CROUCH,
    K_FWD,
    K_LEFT,
    K_M1,
    K_RIGHT,
    K_SPRINT,
    sample_trace,
)
from deadbymapper.perception.depth import focal_px, usable_mask  # noqa: E402
from deadbymapper.perception.depth_stereo import (  # noqa: E402
    camera_height_from_floor,
    focus_of_expansion,
    triangulate_forward,
)

cv2.setNumThreads(2)
RECORDINGS = Path(os.environ.get("LOCALAPPDATA", "")) / "DeadByMapper" / "recordings"
BAD = {"downed", "carried", "hooked", "dead", "escaped", "in_locker"}
RUN, WALK = 4.0, 2.26
STEP_FRAMES = 5


def crop169(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    hh = int(round(w * 9 / 16))
    return img[(h - hh) // 2 : (h - hh) // 2 + hh] if h > hh + 4 else img


def windows(s: SessionData, per_trial: int, dpc: float) -> list[tuple[int, bool]]:
    trace = InputTrace.from_events(s.events)
    mo = s.events_of(MotionObserved)
    mts = np.array([e.ts_ns for e in mo], np.int64)
    mtp = np.array([e.translating_prob for e in mo])
    out: list[tuple[int, bool]] = []
    for t in s.trials:
        if t.duration_s < 120 or not len(mts):
            continue
        tr = sample_trace(trace, t.start_ns, t.end_ns)
        ts = t.start_ns + tr.t_ms * 1_000_000
        j = np.clip(np.searchsorted(mts, ts) - 1, 0, len(mts) - 1)
        tp = np.where(np.abs(mts[j] - ts) > 400_000_000, 1.0, mtp[j])
        pitch = trace.pitch[np.clip(trace.index_at(ts), 0, None)]
        sts = [(e.ts_ns, e.status.value) for e in s.events_of(PlayerStatusObserved, t.start_ns, t.end_ns)]
        k = tr.keys
        fwd = ((k & K_FWD) != 0) & ((k & (K_BACK | K_LEFT | K_RIGHT | K_CROUCH | K_M1)) == 0) & ((k & K_CONTROL) != 0)
        spr = (k & K_SPRINT) != 0
        chosen: list[int] = []
        for i in range(12, len(ts) - 22, 2):
            a, b = i - 12, i + 20
            if not fwd[a : b + 1].all() or not (spr[a : b + 1].all() or (~spr[a : b + 1]).all()):
                continue
            if (
                abs(tr.yaw[b] - tr.yaw[a]) * dpc > 0.75
                or abs(pitch[b] - pitch[a]) * dpc > 0.75
                or tp[i : b + 1].min() < 0.6
            ):
                continue
            st = "healthy"
            for tsn, v in sts:
                if tsn <= ts[i]:
                    st = v
            if st in BAD or any(abs(tsn - ts[i]) < 3e9 for tsn, _ in sts) or ts[i] - t.start_ns < 15e9:
                continue
            if all(abs(ts[i] - c) > 10e9 for c in chosen):
                chosen.append(int(ts[i]))
                out.append((int(ts[i]), bool(spr[i])))
            if len(chosen) >= per_trial:
                break
    return out


def track(imgs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    g = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in imgs]
    h, w = g[0].shape
    m = usable_mask(h, w).astype(np.uint8)
    feats = []
    for j in range(9):
        for i in range(16):
            mm = np.zeros_like(g[0])
            ys, xs = slice(j * h // 9, (j + 1) * h // 9), slice(i * w // 16, (i + 1) * w // 16)
            mm[ys, xs] = m[ys, xs] * 255
            c = cv2.goodFeaturesToTrack(g[0], 5, 0.002, 6, mask=mm)
            if c is not None:
                feats.append(c.reshape(-1, 2))
    if not feats:
        return np.zeros((0, 2)), np.zeros((0, 2))
    pts = np.concatenate(feats).astype(np.float32)
    cur, ok = pts.copy(), np.ones(len(pts), bool)
    for j in range(1, len(g)):
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(g[j - 1], g[j], cur, None, winSize=(25, 25), maxLevel=4)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(g[j], g[j - 1], nxt, None, winSize=(25, 25), maxLevel=4)
        ok &= (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(back - cur, axis=1) < 0.8)
        cur = nxt
    ins = ok & (cur[:, 0] >= 0) & (cur[:, 0] < w - 1) & (cur[:, 1] >= 0) & (cur[:, 1] < h - 1)
    ins[ins] &= m[cur[ins, 1].astype(int), cur[ins, 0].astype(int)] > 0
    return pts[ins].astype(np.float64), cur[ins].astype(np.float64)


class DisparityModel:
    def __init__(self, path: str, size: tuple[int, int] = (280, 504)) -> None:
        import onnxruntime as ort  # optional; not an app dependency

        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0].name
        self.size = size

    def depth(self, bgr: np.ndarray) -> np.ndarray:
        h, w = self.size
        rgb = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB).astype(np.float32)
        x = ((rgb / 255 - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)).transpose(2, 0, 1)[None].astype(np.float32)
        d = cv2.resize(self.s.run(None, {self.inp: x})[0][0], (w, h))
        return 1.0 / np.maximum(d, 1e-3 * float(d.max()))


def rcv(x: list[float]) -> str:
    a = np.asarray([v for v in x if v is not None and np.isfinite(v)])
    if len(a) < 3:
        return f"n={len(a)}"
    med = float(np.median(a))
    return f"n={len(a)} median {med:.2f} robust-CV {1.4826 * np.median(np.abs(a - med)) / abs(med) * 100:.0f}%"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--onnx", default=None)
    ap.add_argument("--per-trial", type=int, default=6)
    args = ap.parse_args(argv)
    model = DisparityModel(args.onnx) if args.onnx else None
    heights, pitches, foe_u, scales = [], [], [], []
    shape: dict[tuple[int, int], list[float]] = {}
    for name in args.sessions:
        s = SessionData(RECORDINGS / name if not Path(name).is_dir() else Path(name))
        if not s.has_video:
            print(name, "no video")
            continue
        laptop = s.id >= "2026-12"
        dpc, hfov = (0.1324, 87.0) if laptop else (0.1087, 95.0)
        hfov = float(s.game_settings.get("FieldOfView") or hfov)
        n_ok = 0
        for t0, sprint in windows(s, args.per_trial, dpc):
            k0 = s.frame_index_at(t0)
            if k0 is None:
                continue
            imgs, tss = [], []
            for k in range(k0, k0 + STEP_FRAMES + 1):
                im = s.read_frame(k)
                if im is None:
                    break
                imgs.append(crop169(im))
                tss.append(s.frames_index[k][2])
            if len(imgs) < STEP_FRAMES + 1:
                continue
            a, b = track(imgs)
            h, w = imgs[0].shape[:2]
            fx = focal_px(hfov, w)
            foe = focus_of_expansion(a, b)
            if foe is None or foe.outward_frac < 0.8 or abs(foe.u - w / 2) > 120:
                continue
            pitch = math.degrees(math.atan2(h / 2 - foe.v, fx))
            base = (RUN if sprint else WALK) * (tss[-1] - tss[0]) / 1e9
            z, par = triangulate_forward(a, b, fx, w / 2, h / 2, base, pitch)
            z = np.where((par > 3.0) & (z > 0.3) & (z < 60), z, np.nan)
            heights.append(camera_height_from_floor(a, z, fx, w / 2, h / 2, pitch, 0.55 * h) or float("nan"))
            pitches.append(pitch)
            foe_u.append(foe.u - w / 2)
            n_ok += 1
            if model is not None:
                zm = model.depth(imgs[0])
                sx = zm.shape[1] / w
                ui = np.clip((a[:, 0] * sx).astype(int), 0, zm.shape[1] - 1)
                vi = np.clip((a[:, 1] * sx).astype(int), 0, zm.shape[0] - 1)
                ok = np.isfinite(z)
                if ok.sum() >= 8:
                    ratio = zm[vi[ok], ui[ok]] / z[ok]
                    med = float(np.median(ratio))
                    scales.append(med)
                    for lo, hi in ((0, 3), (3, 6), (6, 12), (12, 25), (25, 60)):
                        sel = (z[ok] >= lo) & (z[ok] < hi)
                        shape.setdefault((lo, hi), []).extend((ratio[sel] / med).tolist())
        print(f"{name}: {n_ok} windows")
        s.close()
    print(f"FOE column offset (px): {rcv(foe_u)}")
    print(f"pitch from FOE (deg): {rcv(pitches)}")
    print(f"camera height from triangulated floor (m): {rcv(heights)}")
    if model is not None:
        print(f"model scale per window (model units per metre): {rcv(scales)}")
        for (lo, hi), v in sorted(shape.items()):
            if len(v) > 15:
                print(f"  stereo {lo}-{hi} m: model/stereo vs window median {rcv(v)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
