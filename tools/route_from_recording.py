"""Dead reckoning on a REAL recording: reconstruct the route from the player's own input and check it
against what the picture says.

    uv run python tools/route_from_recording.py <session dir> --out <scratch dir> [--dpc 0.0806 --dpc-sigma 0.0108]

Writes route_trial<N>.png (route coloured by time, stops, start, 10 m grid, +-sigma deg/count routes
in grey, candidate revisits as lines) and prints:
  * time per gait, path length, extent, stops (interaction-like = interact held without moving);
  * the camera-relative movement convention checked on the picture: with the mouse still, W should
    expand the view, S contract it, A move the scene right, D left (cylinder-band flow);
  * moving-vs-standing agreement: movement keys held vs. measurable camera translation;
  * revisit candidates: interaction stops whose frames share many ORB matches (same place again) and
    how far apart the reconstructed route puts them (dead-reckoning closure error).
Debug images stay OUT of git.
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from deadbymapper.learning.learners.mouse_yaw import analyze_trial_yaw, trial_windows  # noqa: E402
from deadbymapper.learning.session import SessionData  # noqa: E402
from deadbymapper.localization.input_trace import InputTrace  # noqa: E402
from deadbymapper.localization.track import (  # noqa: E402
    K_BACK,
    K_FWD,
    K_LEFT,
    K_RIGHT,
    Route,
    find_stops,
    integrate,
    sample_trace,
)


def draw_route(path: Path, routes: list[tuple[Route, tuple[int, int, int], int]], stops, revisits, title: str) -> None:
    import cv2

    main = routes[0][0]
    allx = np.concatenate([r.x for r, _, _ in routes])
    ally = np.concatenate([r.y for r, _, _ in routes])
    x0, x1, y0, y1 = allx.min() - 5, allx.max() + 5, ally.min() - 5, ally.max() + 5
    size = 1000
    s = (size - 80) / max(x1 - x0, y1 - y0)
    img = np.full((size, size, 3), 255, np.uint8)

    def px(x: float, y: float) -> tuple[int, int]:
        return int(40 + (x - x0) * s), int(60 + (y - y0) * s)

    for gx in np.arange(math.floor(x0 / 10) * 10, x1, 10.0):
        cv2.line(img, px(gx, y0), px(gx, y1), (235, 235, 235), 1)
    for gy in np.arange(math.floor(y0 / 10) * 10, y1, 10.0):
        cv2.line(img, px(x0, gy), px(x1, gy), (235, 235, 235), 1)
    for r, col, th in routes[1:]:
        pts = np.array([px(a, b) for a, b in zip(r.x, r.y, strict=True)], np.int32)
        cv2.polylines(img, [pts], False, col, th, cv2.LINE_AA)
    n = len(main.x)
    for i in range(1, n):
        f = i / n
        col = (int(255 * (1 - f)), 60, int(255 * f))  # blue (start) -> red (end), BGR
        cv2.line(img, px(main.x[i - 1], main.y[i - 1]), px(main.x[i], main.y[i]), col, 2, cv2.LINE_AA)
    for st in stops:
        i = st.i0
        rad = int(3 + 2 * math.sqrt(st.duration_s))
        col = (0, 150, 0) if st.looks_like_interaction else (150, 150, 150)
        cv2.circle(img, px(main.x[i], main.y[i]), rad, col, 2, cv2.LINE_AA)
    for a, b, _inl in revisits:
        cv2.line(img, px(main.x[a.i0], main.y[a.i0]), px(main.x[b.i0], main.y[b.i0]), (0, 140, 255), 1, cv2.LINE_AA)
    cv2.circle(img, px(0.0, 0.0), 7, (0, 0, 0), -1)
    cv2.putText(img, title, (40, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(
        img,
        "grid 10 m | blue->red = time | green = interact stop | grey = idle stop / +-sigma routes | orange = revisit",
        (40, size - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (60, 60, 60),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(path), img)


def orb_frames(session: SessionData, ts_list: list[int]):
    import cv2

    orb = cv2.ORB_create(nfeatures=800)
    out = []
    for ts in ts_list:
        got = session.frame_at(ts)
        if got is None:
            out.append(None)
            continue
        img = cv2.cvtColor(cv2.resize(got[1], (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        mask = np.full(img.shape, 255, np.uint8)
        mask[int(0.36 * 360) :, : int(0.22 * 640)] = 0  # portraits / items (left)
        mask[int(0.70 * 360) :, int(0.78 * 640) :] = 0  # perks (bottom right)
        mask[int(0.40 * 360) :, int(0.38 * 640) : int(0.78 * 640)] = 0  # own character
        out.append(orb.detectAndCompute(img, mask))
    return out


def match_inliers(a, b) -> int:
    import cv2

    if a is None or b is None or a[1] is None or b[1] is None or len(a[0]) < 20 or len(b[0]) < 20:
        return 0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    good = []
    for m in bf.knnMatch(a[1], b[1], k=2):
        if len(m) == 2 and m[0].distance < 0.75 * m[1].distance:
            good.append(m[0])
    if len(good) < 15:
        return 0
    p1 = np.float32([a[0][m.queryIdx].pt for m in good])
    p2 = np.float32([b[0][m.trainIdx].pt for m in good])
    _f, inl = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, 2.0, 0.99)
    return int(inl.sum()) if inl is not None else 0


def main() -> int:
    import cv2

    cv2.setNumThreads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("session", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dpc", type=float, default=0.0806)
    ap.add_argument("--dpc-sigma", type=float, default=0.0108)
    ap.add_argument("--no-flow", action="store_true", help="skip the picture checks (input only)")
    ap.add_argument("--revisit-inliers", type=int, default=60, help="ORB inliers that count as 'same place'")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    s = SessionData(args.session)
    trace = InputTrace.from_events(s.events)
    for index, start, end in trial_windows(s, None):
        samples = sample_trace(trace, start, end)
        route = integrate(samples, args.dpc)
        lo = integrate(samples, args.dpc - args.dpc_sigma)
        hi = integrate(samples, args.dpc + args.dpc_sigma)
        ph = integrate(samples, 0.04)  # the uncalibrated placeholder the app used so far
        stops = find_stops(samples)
        dur = (end - start) / 1e9
        print(f"trial {index}: {dur:.0f} s, deg/count {args.dpc} +- {args.dpc_sigma}")
        dt = np.diff(route.t_s, append=route.t_s[-1])
        for g in sorted(set(route.gait)):
            t = float(np.sum(dt[np.array(route.gait) == g]))
            print(f"   gait {g:7s}: {t:6.1f} s")
        print(f"   path {route.length[-1]:.0f} m, extent {np.ptp(route.x):.0f} x {np.ptp(route.y):.0f} m")
        e_lo = math.hypot(lo.x[-1] - route.x[-1], lo.y[-1] - route.y[-1])
        e_hi = math.hypot(hi.x[-1] - route.x[-1], hi.y[-1] - route.y[-1])
        e_ph = math.hypot(ph.x[-1] - route.x[-1], ph.y[-1] - route.y[-1])
        print(
            f"   end point moves {e_lo:.0f} m / {e_hi:.0f} m at deg/count -/+ 1 sigma "
            f"({e_ph:.0f} m with the 0.04 placeholder)"
        )
        inter = [st for st in stops if st.looks_like_interaction]
        print(
            f"   stops >= 2 s: {len(stops)} ({sum(st.duration_s for st in stops):.0f} s), "
            f"interact-held: {len(inter)} ({sum(st.duration_s for st in inter):.0f} s)"
        )
        for st in inter:
            print(
                f"      t={st.t0_s:6.1f}..{st.t1_s:6.1f} s  m1 {st.m1_frac:.0%}  "
                f"at ({route.x[st.i0]:6.1f}, {route.y[st.i0]:6.1f}) m"
            )

        revisits = []
        if not args.no_flow:
            # ---- convention + moving/standing checks on the picture
            _cal, ser = analyze_trial_yaw(
                s, start, end, trace, fov_setting=float(s.game_settings.get("FieldOfView", 95))
            )
            fts = ser["ts"]
            prev = np.concatenate([[fts[0]], fts[:-1]])
            still_mouse = np.abs(ser["dc"]) < 3
            idx = trace.index_at(fts)
            pidx = trace.index_at(prev)

            def keyset(i: np.ndarray) -> np.ndarray:
                ii = np.clip(i, 0, None)
                return (
                    trace.forward[ii] * K_FWD
                    + trace.back[ii] * K_BACK
                    + trace.left[ii] * K_LEFT
                    + trace.right[ii] * K_RIGHT
                ).astype(int)

            ks_now, ks_prev = keyset(idx), keyset(pidx)
            same = (ks_now == ks_prev) & ser["consecutive"] & np.isfinite(ser["expand"])
            print("   picture check (mouse still, same keys over the frame): median expansion px/rad, median shift px")
            noise = None
            for name, mask in (
                ("none", 0),
                ("W", K_FWD),
                ("S", K_BACK),
                ("A", K_LEFT),
                ("D", K_RIGHT),
                ("W+A", K_FWD | K_LEFT),
                ("W+D", K_FWD | K_RIGHT),
            ):
                m = same & still_mouse & (ks_now == mask)
                if m.sum() < 5:
                    print(f"      {name:4s}: n={int(m.sum())}")
                    continue
                ex, sh = np.nanmedian(ser["expand"][m]), np.nanmedian(ser["shift_px"][m])
                print(f"      {name:4s}: n={int(m.sum()):4d} expansion {ex:+7.2f}  shift {sh:+6.2f}")
                if mask == 0:
                    noise = float(np.nanpercentile(np.abs(ser["expand"][m]), 90))
            if noise is not None:
                held = same & still_mouse & (ks_now != 0)
                moving_pic = np.abs(ser["expand"]) > noise
                print(
                    f"   movement keys held: picture shows translation in {np.mean(moving_pic[held]):.0%} of frames "
                    f"(threshold = 90th pct of |expansion| with no keys = {noise:.2f})"
                )
                idle = same & still_mouse & (ks_now == 0)
                print(
                    f"   no movement keys: picture shows translation in {np.mean(moving_pic[idle]):.0%} of frames "
                    "(10 % by construction)"
                )

            # ---- revisits: interaction stops that see the same place
            per_stop = 4  # the camera turns freely during a repair: compare several views per stop
            ts_all = [
                start + int(1e9 * (st.t0_s + (j + 0.5) * st.duration_s / per_stop))
                for st in inter
                for j in range(per_stop)
            ]
            flat = orb_frames(s, ts_all)
            feats = [flat[i * per_stop : (i + 1) * per_stop] for i in range(len(inter))]
            scored = []
            for (a, fa), (b, fb) in itertools.combinations(list(zip(inter, feats, strict=True)), 2):
                if b.t0_s - a.t1_s < 20:
                    continue
                n_in = max(match_inliers(x, y) for x in fa for y in fb)
                scored.append((n_in, a, b))
                if n_in >= args.revisit_inliers:
                    revisits.append((a, b, n_in))
            print("   strongest stop pairs by ORB inliers (same place seen again?):")
            for n_in, a, b in sorted(scored, key=lambda r: -r[0])[:6]:
                d = math.hypot(route.x[a.i0] - route.x[b.i0], route.y[a.i0] - route.y[b.i0])
                print(f"      {a.t0_s:6.1f} s vs {b.t0_s:6.1f} s: {n_in:3d} inliers, route distance {d:5.1f} m")
            for a, b, n_in in revisits:
                d = math.hypot(route.x[a.i0] - route.x[b.i0], route.y[a.i0] - route.y[b.i0])
                walked = route.length[b.i0] - route.length[a.i0]
                print(
                    f"   revisit? stops at {a.t0_s:.0f} s and {b.t0_s:.0f} s: {n_in} ORB inliers; route puts them "
                    f"{d:.1f} m apart after {walked:.0f} m walked ({100 * d / max(walked, 1):.1f} %)"
                )
        draw_route(
            args.out / f"route_trial{index}.png",
            [(route, (0, 0, 0), 2), (lo, (200, 200, 200), 1), (hi, (200, 200, 200), 1)],
            stops,
            revisits,
            f"trial {index}: {dur:.0f} s, {route.length[-1]:.0f} m, "
            f"deg/count {args.dpc:.4f} (+-{args.dpc_sigma:.4f} grey)",
        )
        draw_route(
            args.out / f"route_trial{index}_placeholder.png",
            [(ph, (0, 0, 0), 2)],
            find_stops(samples),
            [],
            f"trial {index}: same input with the 0.04 deg/count placeholder",
        )
        print(f"   wrote {args.out / f'route_trial{index}.png'}")
    s.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
