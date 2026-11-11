"""Heading audit of a recorded learn session: where does the counted heading part ways with the picture?

    uv run python tools/heading_audit.py <session>                 # every trial of the session
    uv run python tools/heading_audit.py <session> --step 15       # coarse drift curve every 15 s
    uv run python tools/heading_audit.py <session> --save out.npz  # drift curve + pairs for later analysis

Method (docs/LOCALIZATION.md "Heading audit"): keyframes (~4/s, camera nearly still) -> ORB keypoints
(perception/place.py masks) -> screen-space HUD learned per trial and removed (view_shift.StaticMask)
-> every keyframe matched against every earlier keyframe of the last 60 s within 20 m of path and
without a carry in between -> the gain-free heading loss of each pair whose views overlap with a
small shift (view_shift.heading_loss) -> robust drift curve d(t) = counted - picture heading
(localization/heading_drift.solve_drift) -> jumps with their context and a table of where the drift
changed (own status, interaction, turn speed, input, recording gaps).

Read-only on the recording and the knowledge folder; one thread. Times are seconds since the session's
FIRST event. A stretch no pair spans ("unobserved") is reported, never filled in.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

DPC_DEFAULT = 0.10172
TAU_NS = 25_000_000  # the recorded picture is ~25 ms behind the input timestamps (measured on 222643)
KF_MIN_S, KF_MAX_S, KF_N = 0.25, 1.0, 400
WIN_S, PATH_M = 60.0, 20.0


def _labels(items: list[dict], kind: str) -> list[tuple[int, int, str]]:
    if kind == "interaction":
        return [(int(i["t0_ns"]), int(i["t1_ns"]), str(i["what"])) for i in items if i.get("kind") == "interaction"]
    st = sorted((int(i["t_ns"]), str(i["status"])) for i in items if i.get("kind") == "status")
    return [(t, st[k + 1][0] if k + 1 < len(st) else t + 10**13, s) for k, (t, s) in enumerate(st)]


def _at(spans: list[tuple[int, int, str]], ts: int, default: str) -> str:
    for a, b, s in spans:
        if a <= ts < b:
            return s
    return default


def audit_trial(sd, trace, items: list[dict], trial: dict, dpc: float, args) -> dict:
    import cv2

    from deadbymapper.localization.heading_drift import LossPair, find_jumps, lost_heading_intervals, solve_drift
    from deadbymapper.localization.track import integrate, sample_trace
    from deadbymapper.perception.place import balanced, frame_keypoints
    from deadbymapper.perception.view_shift import SAME_SPOT_M, StaticMask, heading_loss, match_clusters, view_shift

    cv2.setNumThreads(1)
    t0 = sd.events[0].ts_ns
    a, b = int(trial["start_ns"]), int(trial["end_ns"])
    sec = lambda ns: (ns - t0) / 1e9  # noqa: E731
    statuses = _labels(items, "status")
    inter = _labels(items, "interaction")
    st_rel = [((s - a) / 1e9, v) for s, _e, v in statuses if a <= s <= b]
    # the intro fly-by (map title) is the game's camera, not the player's: start at the first own-status
    # reading inside the trial (the HUD is up). Before it, "losses" of 30-40 deg resting on 1-2 pairs
    # were seen on 4 of 6 trials.
    a_play = min((s for s, _e, _v in statuses if a <= s <= b), default=a)
    route = integrate(sample_trace(trace, a, b), dpc, statuses=st_rel)
    r_ts = a + (route.t_s * 1e9).astype(np.int64)
    carried = np.zeros(len(r_ts), bool)
    for c in route.carries:
        carried[c.i0 : c.i1 + 1] = True
    carry_cum = np.cumsum(carried)
    c0 = time.perf_counter()
    kts, kh, kpath, kcarry, kps = [], [], [], [], []
    last = -(10**18)
    for ts, img in sd.iter_frames(a_play, b):
        rate = abs(float(trace.yaw_at(ts - TAU_NS + 50_000_000) - trace.yaw_at(ts - TAU_NS - 50_000_000))) * dpc / 0.1
        gap = (ts - last) / 1e9
        if gap < KF_MIN_S or (rate > 30.0 and gap < KF_MAX_S):
            continue
        kp = frame_keypoints(img)
        if len(kp) < 30:
            continue
        last = ts
        kps.append(kp.take(balanced(kp.cell, kp.response, KF_N)))
        kts.append(ts)
        kh.append(float(trace.yaw_at(ts - TAU_NS)) * dpc)
        ri = min(int(np.searchsorted(r_ts, ts)), len(r_ts) - 1)
        kpath.append(float(route.length[ri]))
        kcarry.append(int(carry_cum[ri]))
    sd.close()
    kts_a, kh_a, kpath_a, kcarry_a = np.array(kts, np.int64), np.array(kh), np.array(kpath), np.array(kcarry)
    sm = StaticMask()
    for j in range(len(kps)):
        for i in range(max(0, j - 8), j):
            if kts_a[j] - kts_a[i] < 5e9:
                sm.observe(kps[i], kps[j], kh_a[j] - kh_a[i])
    kps = [sm.filter(k) for k in kps]
    pairs: list = []
    for j in range(len(kps)):
        lo = int(np.searchsorted(kts_a, kts_a[j] - int(WIN_S * 1e9)))
        for i in range(lo, j):
            if abs(kpath_a[j] - kpath_a[i]) > PATH_M or kcarry_a[j] != kcarry_a[i]:
                continue
            cl = view_shift(match_clusters(kps[i], kps[j]), same_spot=abs(kpath_a[j] - kpath_a[i]) < SAME_SPOT_M)
            hl = heading_loss(kh_a[j] - kh_a[i], cl)
            if hl is not None:
                pairs.append(LossPair(sec(kts_a[i]), sec(kts_a[j]), hl.loss_deg, hl.sigma_deg))
    curve = solve_drift(pairs, sec(a_play), sec(b))
    lost = lost_heading_intervals([(sec(s), v) for s, _e, v in statuses if a <= s <= b])
    jumps = find_jumps(curve, min_deg=args.jump)
    n_out = int((curve.pair_weight < 0.5).sum())
    print(
        f"\n== {sd.id} trial {trial.get('index', 0)} {trial.get('map_id', '?')}  {sec(a):.1f}-{sec(b):.1f} s "
        f"(audited from {sec(a_play):.1f} s, HUD up): "
        f"{len(kps)} keyframes, static HUD cells {len(sm.cells())}, heading pairs {len(pairs)} (outliers {n_out}), "
        f"{time.perf_counter() - c0:.0f} s"
    )
    d = curve.drift_deg
    unobs = curve.coverage == 0
    print(
        f"   drift at the end {d[-1]:+.1f} deg, range {d.min():+.1f} .. {d.max():+.1f}; "
        f"unobserved {unobs.mean():.0%} of the trial"
    )
    if lost:
        spans = ", ".join(f"{f0:.0f}-{f1:.0f} s" for f0, f1 in lost)
        print(f"   carried (the game turns the camera; no pair can span it, the loss there is NOT measured): {spans}")
    step = max(1, int(round(args.step / (curve.t_s[1] - curve.t_s[0])))) if len(d) > 1 else 1
    print("   drift (s:deg): " + "  ".join(f"{curve.t_s[k]:.0f}:{d[k]:+.0f}" for k in range(0, len(d), step)))
    # recording gaps
    fts = np.array([x[2] for x in sd.frames_index if a <= x[2] <= b], np.int64)
    fgaps = [(int(fts[k]), int(fts[k + 1])) for k in np.flatnonzero(np.diff(fts) > 0.25e9)]

    def context(ta: int, tb: int) -> dict:
        yy = trace.yaw_at(np.arange(ta - TAU_NS, tb - TAU_NS + 1, 5_000_000)) * dpc
        rate = np.convolve(np.abs(np.diff(yy)), np.ones(6) / 6, mode="same") / 0.005 if len(yy) > 7 else np.zeros(1)
        sa, sb = _at(statuses, ta, "?"), _at(statuses, tb, "?")
        return {
            "status": sa if sa == sb else f"{sa}->{sb}",
            "inter": _at(inter, ta, "") or _at(inter, tb, "") or "-",
            "peak": float(rate.max()),
            "counted": float(yy[-1] - yy[0]) if len(yy) else 0.0,
            "moving": bool(trace.moving_between(np.array([ta]), np.array([tb]))[0]),
            "fgap": any(g0 < tb and g1 > ta for g0, g1 in fgaps),
        }  # fmt: skip

    net, tot = sum(j.size_deg for j in jumps), sum(abs(j.size_deg) for j in jumps)
    print(f"   jumps >= {args.jump} deg within 3 s: {len(jumps)} (sum {net:+.1f}, |sum| {tot:.1f})")
    for j in jumps:
        cx = context(int(j.step_t0_s * 1e9) + t0, int(j.step_t1_s * 1e9) + t0)
        print(
            f"     {j.t0_s:7.1f}-{j.t1_s:7.1f} s {j.size_deg:+6.1f} deg  "
            f"(step {j.step_t0_s:.1f}-{j.step_t1_s:.1f}: {j.step_deg:+.1f}, {j.coverage} pairs span it)  "
            f"{cx['status']}, {cx['inter']}, counted {cx['counted']:+.0f} deg, peak {cx['peak']:.0f} deg/s, "
            f"{'moving' if cx['moving'] else 'standing'}{', FRAME GAP' if cx['fgap'] else ''}"
        )
    # stratified: where did the drift change (node to node), by category
    table: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for k in range(len(d) - 1):
        ta, tb = int(curve.t_s[k] * 1e9) + t0, int(curve.t_s[k + 1] * 1e9) + t0
        cx = context(ta, tb)
        dd = float(d[k + 1] - d[k])
        obs = not unobs[k]
        sp = cx["peak"]
        keys = {
            "status": cx["status"],
            "interaction": cx["inter"],
            "turn speed": "<100" if sp < 100 else "100-300" if sp < 300 else "300-600" if sp < 600 else ">=600",
            "input": "moving" if cx["moving"] else "standing",
            "recording": "frame gap" if cx["fgap"] else "ok",
        }
        for cat, val in keys.items():
            table[cat][val].append(dd if obs else np.nan)
    for cat, vals in table.items():
        print(f"   by {cat}:")
        for val, dds in sorted(vals.items(), key=lambda kv: -len(kv[1])):
            x = np.array(dds)
            o = x[np.isfinite(x)]
            n = len(x)
            secs = n * (curve.t_s[1] - curve.t_s[0])
            print(
                f"     {val:20s} {secs:7.1f} s  observed {len(o) / n:4.0%}  "
                f"drift change net {o.sum():+7.1f}  |sum| {np.abs(o).sum():7.1f} deg"
            )
    parr = np.array([(p.t_a_s, p.t_b_s, p.loss_deg, p.sigma_deg) for p in pairs])
    return {"t": curve.t_s, "d": d, "coverage": curve.coverage, "pairs": parr}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path, help="learn session folder (or its name under the recordings folder)")
    ap.add_argument("--dpc", type=float, default=DPC_DEFAULT, help="turn rate deg/count (default 0.10172)")
    ap.add_argument("--step", type=float, default=15.0, help="coarse drift curve step (s)")
    ap.add_argument("--jump", type=float, default=6.0, help="report drift changes of at least this within 3 s")
    ap.add_argument("--save", type=Path, default=None)
    args = ap.parse_args()

    from deadbymapper.config.paths import recordings_dir
    from deadbymapper.learning.session import SessionData
    from deadbymapper.learning.store import KnowledgeStore
    from deadbymapper.localization.input_trace import InputTrace

    sdir = args.session if args.session.exists() else recordings_dir() / str(args.session)
    sd = SessionData(sdir)
    if not sd.has_video:
        print(f"{sd.id}: no video (pruned?)")
        return 1
    doc = KnowledgeStore().evidence_doc("trial_timeline", sd.id)
    items = list(doc.get("items", [])) if doc else []
    trials = [i for i in items if i.get("kind") == "trial" and (i["end_ns"] - i["start_ns"]) > 60e9]
    if not trials:
        print(f"{sd.id}: no trial in the trial_timeline evidence (digest the session first)")
        return 1
    trace = InputTrace.from_events(sd.events)
    out = {}
    for trial in trials:
        res = audit_trial(sd, trace, items, trial, args.dpc, args)
        for k, v in res.items():
            out[f"{trial.get('index', 0)}_{k}"] = v
    if args.save:
        np.savez_compressed(args.save, **out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
