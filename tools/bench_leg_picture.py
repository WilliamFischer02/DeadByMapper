"""Bench of the footage check (localization/leg_picture.py) on REAL recorded trials with corrupted mouse counts.

    uv run python tools/bench_leg_picture.py --measure <cache dir> <session> ...   # frames -> keyframes + shifts
    uv run python tools/bench_leg_picture.py <cache dir>/*.pkl                    # score (no video needed)

Truth by construction: the picture's shifts do not depend on the counts, so the recorded counts are corrupted by a
known amount at a known moment - 35 or 20 degrees dropped at a random moment of a leg-like window, 1.08 over 30 s
(must NOT read as a jump), nothing (control) - and keys injected over standing spans (picture still while keys
held). Choose thresholds on some trials, score ONCE on others (docs/LOCALIZATION.md "Round 8b").

Read-only on the recordings and the knowledge folder (``--knowledge``: use a COPY); frames are read only inside
``ui.playback.safe_video_windows`` with the name column blacked out; the cache holds numbers only (keyframe times,
path, keys, pair shifts), no picture. Thread pools capped; run it at low priority next to the game.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import argparse  # noqa: E402
import pickle  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from deadbymapper.localization import leg_picture as lp  # noqa: E402

MOVE = 0x0F  # K_FWD | K_BACK | K_LEFT | K_RIGHT


def heading(d, yaw):
    return lp.counted_heading_at(d["t_ms"], yaw, d["dpc"], [k.t_s for k in d["kfs"]])


def drop(d, t_star, deg):
    y = d["yaw"].astype(np.float64).copy()
    y[d["t_ms"] / 1000.0 >= t_star] -= deg / d["dpc"]
    return y


def scale(d, s0, s1, f):
    y = d["yaw"].astype(np.float64)
    t = d["t_ms"] / 1000.0
    dy = np.diff(y, prepend=y[0])
    m = (t >= s0) & (t <= s1)
    dy[m] *= f
    return np.cumsum(dy)


def keys_kfs(d, keys):
    t_ms = d["t_ms"]
    out = []
    for k in d["kfs"]:
        i = min(int(np.searchsorted(t_ms, k.t_s * 1000)), len(keys) - 1)
        out.append(replace(k, keys=bool(keys[i] & MOVE)))
    return out


def still_spans_truth(d, a, b, min_s=5.0):
    """Spans with no movement key for >= min_s (standing: repairs, healing) inside [a, b]."""
    t = d["t_ms"] / 1000.0
    mv = (d["keys"] & MOVE) != 0
    m = (t >= a) & (t <= b)
    out, cur = [], None
    for ti, mi, inn in zip(t, mv, m, strict=True):
        if not inn:
            continue
        if not mi:
            cur = [ti, ti] if cur is None else [cur[0], ti]
        else:
            if cur is not None and cur[1] - cur[0] >= min_s:
                out.append(tuple(cur))
            cur = None
    if cur is not None and cur[1] - cur[0] >= min_s:
        out.append(tuple(cur))
    return out


def measure_sessions(knowledge: Path, recordings: Path, out: Path, sessions: list[str], window_s: float) -> None:
    """Keyframes and pair shifts of the first ``window_s`` of own play (from 30 s, before the first carry / hook /
    down) of every trial of the sessions, into ``out`` (one pickle per trial)."""
    import cv2

    from deadbymapper.learning import footage as fp
    from deadbymapper.learning.session import SessionData
    from deadbymapper.learning.store import KnowledgeStore
    from deadbymapper.localization.layout_learning import trial_data_from_track
    from deadbymapper.ui.playback import name_mask_rects, recorded_hud_scales, safe_video_windows

    cv2.setNumThreads(2)
    store = KnowledgeStore(knowledge)
    out.mkdir(parents=True, exist_ok=True)
    yaw = store.section("mouse_yaw")
    for t in store.evidence("trial_tracks"):
        sid = t.get("_session")
        if t.get("kind") != "track" or sid not in sessions or t.get("start_ns") is None:
            continue
        dest = out / f"{sid}_{t['trial']}.pkl"
        sd = SessionData(recordings / sid)
        if dest.exists() or not sd.has_video:
            print(sid, "cached" if dest.exists() else "no video (pruned?)")
            continue
        td = trial_data_from_track(t, yaw, session=sid)
        if td is None:
            continue
        r = td.route(td.dpc)
        a, b = int(t["start_ns"]), int(t["end_ns"])
        tl = (store.evidence_doc("trial_timeline", sid) or {}).get("items", [])
        wins = safe_video_windows(tl, a, b, td.samples)
        if not wins:
            print(sid, t["trial"], "no window that may be looked at")
            continue
        fr = sd.frame_at(wins[0][0] + int(5e9))
        sd.close()
        if fr is None:
            continue
        h, w = fr[1].shape[:2]
        rects = name_mask_rects(w, h, recorded_hud_scales(recordings / sid))
        foreign = [s for s, v in td.statuses if v in ("carried", "hooked", "downed")]
        start = 30.0
        stop = min([c - 10 for c in foreign if c > start + 60] + [(b - a) / 1e9 - 20, start + window_s])
        keys = (np.asarray(td.samples.keys) & MOVE) != 0
        t_ms = np.asarray(td.samples.t_ms, np.float64)
        foot = fp.Footage()
        c0 = time.perf_counter()
        fp.measure(sd, foot, a, start, stop, samples=td.samples, dpc=td.dpc,
                   path_at=lambda x, _r=r: float(np.interp(x, _r.t_s, _r.length)), carry_at=lambda x: 0,
                   keys_at=lambda x, _k=keys, _t=t_ms: bool(_k[min(int(np.searchsorted(_t, x * 1000)), len(_k) - 1)]),
                   windows_ns=wins, mask_rects=rects, deadline=time.monotonic() + 3600)  # fmt: skip
        print(f"{sid} {t['trial']} {start:.0f}-{stop:.0f} s: {len(foot.kfs)} keyframes, {len(foot.shifts)} pairs, "
              f"{foot.frames_read} frames, {time.perf_counter() - c0:.1f} s", flush=True)  # fmt: skip
        with dest.open("wb") as fh:
            pickle.dump({"kfs": foot.kfs, "shifts": foot.shifts, "t_ms": td.samples.t_ms, "yaw": td.samples.yaw,
                         "keys": td.samples.keys, "dpc": td.dpc, "win": (start, stop)}, fh)  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="cached trials (.pkl) - or, with --measure, the cache dir and sessions")
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--knowledge", type=Path, default=None, help="a COPY of the knowledge folder (--measure)")
    ap.add_argument("--recordings", type=Path, default=None)
    ap.add_argument("--window", type=float, default=150.0)
    ap.add_argument("--jmin", type=float, default=lp.JUMP_MIN_DEG)
    ap.add_argument("--minn", type=int, default=40)
    ap.add_argument("--sig", type=float, default=lp.JUMP_MIN_SIGMAS)
    ap.add_argument("--cover", type=int, default=lp.JUMP_MIN_COVER)
    ap.add_argument("--views", type=int, default=lp.JUMP_MIN_VIEWS)
    ap.add_argument("--n", type=int, default=8, help="corruptions per window and kind")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    if args.measure:
        from deadbymapper.config.paths import recordings_dir

        if args.knowledge is None:
            raise SystemExit("--measure needs --knowledge <a copy of the knowledge folder>")
        measure_sessions(args.knowledge, args.recordings or recordings_dir(), Path(args.files[0]), args.files[1:],
                         args.window)  # fmt: skip
        return 0
    lp.JUMP_MIN_SIGMAS = args.sig
    lp.JUMP_MIN_COVER = args.cover
    lp.JUMP_MIN_VIEWS = args.views
    kw = {"min_n": args.minn, "jump_min_deg": args.jmin}
    tot = dict(
        drops=0,
        hits=0,
        hit_obs=0,
        obs=0,
        miss=0,
        size_cov=0,
        wrong_place=0,
        ctrl_win=0,
        ctrl_alarm=0,
        ctrl_min=0.0,
        scale_alarm=0,
        scale_n=0,
        still_n=0,
        still_hit=0,
        run_n=0,
        run_alarm=0,
        secs=0.0,
    )
    errs = []
    for f in args.files:
        with open(f, "rb") as fh:
            d = pickle.load(fh)
        a, b = d["win"]
        rng = np.random.default_rng(int.from_bytes(os.path.basename(f).encode()[-8:], "little") % 2**32)
        h0 = heading(d, d["yaw"])
        for _ in range(args.n):
            # a leg-like window around a random moment
            ts = float(rng.uniform(a + 12, b - 12))
            w0, w1 = max(a, ts - rng.uniform(10, 40)), min(b, ts + rng.uniform(10, 40))
            c0 = time.perf_counter()
            ctrl = lp.check_window(d["kfs"], d["shifts"], h0, w0, w1, **kw)
            tot["secs"] += time.perf_counter() - c0
            tot["ctrl_win"] += 1
            tot["ctrl_min"] += (w1 - w0) / 60.0
            tot["ctrl_alarm"] += len(ctrl.jumps)
            for deg in (35.0, -35.0) if rng.random() < 0.5 else (20.0, -20.0):
                r = lp.check_window(d["kfs"], d["shifts"], heading(d, drop(d, ts, deg)), w0, w1, **kw)
                tot["drops"] += 1
                tk = np.array([k.t_s for k in d["kfs"]])
                observable = any(
                    tk[p.i] <= ts <= tk[p.j]
                    and p.n >= args.minn
                    and abs(p.shift_deg) <= 30
                    and tk[p.i] >= w0
                    and tk[p.j] <= w1
                    for p in d["shifts"]
                )
                tot["obs"] += observable
                # observed: some usable pair spans the moment
                spans = [j for j in r.jumps if j.t0_s - 1.0 <= ts <= j.t1_s + 1.0]
                ok = [j for j in spans if np.sign(j.size_deg) == -np.sign(deg) and abs(j.size_deg + deg) <= 12.0]
                ctrl_near = [j for j in ctrl.jumps if j.t0_s - 1.0 <= ts <= j.t1_s + 1.0]
                base = sum(j.size_deg for j in ctrl_near)
                if ok:
                    tot["hits"] += 1
                    tot["hit_obs"] += observable
                    j = ok[0]
                    e = j.size_deg - (-deg + base)
                    errs.append((e, j.sigma_deg))
                    tot["size_cov"] += abs(e) <= 2 * max(j.sigma_deg, 1e-6)
                else:
                    tot["miss"] += 1
                others = [
                    j for j in r.jumps if j not in spans and not any(abs(j.t0_s - c.t0_s) < 2 for c in ctrl.jumps)
                ]
                tot["wrong_place"] += len(others)
                if args.verbose and not ok:
                    print(
                        f"  miss {os.path.basename(f)} {deg:+.0f} at {ts:.1f} [{w0:.0f}-{w1:.0f}] "
                        f"obs {r.observed_frac:.2f}",
                        [(round(j.t0_s, 1), round(j.size_deg), round(j.sigma_deg, 1)) for j in r.jumps],
                    )
            # scale 1.08 over a stretch: gradual - must not read as a jump
            s0 = float(rng.uniform(a, b - 30))
            rs = lp.check_window(d["kfs"], d["shifts"], heading(d, scale(d, s0, s0 + 30, 1.08)), w0, w1, **kw)
            tot["scale_n"] += 1
            tot["scale_alarm"] += sum(1 for j in rs.jumps if not any(abs(j.t0_s - c.t0_s) < 2 for c in ctrl.jumps))
        # keys held while the picture stood still: inject the forward key over standing spans
        keys = d["keys"].copy()
        stand = still_spans_truth(d, a, b)
        t = d["t_ms"] / 1000.0
        for s0, s1 in stand:
            keys[(t >= s0 + 0.5) & (t <= s1 - 0.5)] |= 0x01
        kk = keys_kfs(d, keys)
        rs = lp.check_window(kk, d["shifts"], h0, a, b, **kw)
        for s0, s1 in stand:
            tot["still_n"] += 1
            tot["still_hit"] += any(x0 < s1 and x1 > s0 for x0, x1 in rs.still_spans)
        rc = lp.check_window(keys_kfs(d, d["keys"]), d["shifts"], h0, a, b, **kw)
        tot["run_n"] += 1
        tot["run_alarm"] += len(rc.still_spans)
    pct = lambda x, n: f"{x}/{n} ({100 * x / max(n, 1):.0f} %)"  # noqa: E731
    print(
        f"jmin {args.jmin} minn {args.minn} sig {args.sig} cover {args.cover} views {args.views} "
        f"files {len(args.files)}"
    )
    print(
        f"  drops: hit {pct(tot['hits'], tot['drops'])}; sizes within 2 sigma {pct(tot['size_cov'], tot['hits'])}; "
        f"median |size err| {np.median([abs(e) for e, _s in errs]) if errs else float('nan'):.1f} deg, "
        f"median sigma {np.median([s for _e, s in errs]) if errs else float('nan'):.1f}"
    )
    print(
        f"  observable moments (a usable pair spans it): {pct(tot['obs'], tot['drops'])}; hits among them "
        f"{pct(tot['hit_obs'], tot['obs'])}; hits where none spans {tot['hits'] - tot['hit_obs']}"
    )
    print(f"  false jumps elsewhere in corrupted windows: {tot['wrong_place']} in {tot['drops']} windows")
    print(
        f"  controls: {tot['ctrl_alarm']} jumps in {tot['ctrl_win']} windows ({tot['ctrl_min']:.0f} min) = "
        f"{tot['ctrl_alarm'] / max(tot['ctrl_min'], 1e-9):.2f} per min (natural or false: cannot tell)"
    )
    print(f"  scale 1.08 over 30 s: {tot['scale_alarm']} new jumps in {tot['scale_n']} windows")
    print(
        f"  keys held, picture still (injected): found {pct(tot['still_hit'], tot['still_n'])}; "
        f"real recordings (no injection): {tot['run_alarm']} still-with-keys spans in {tot['run_n']} windows"
    )
    print(f"  check cost: {1000 * tot['secs'] / max(tot['ctrl_win'], 1):.0f} ms per window (after measuring)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
