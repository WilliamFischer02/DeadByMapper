"""Body motion and the Manhattan compass on recorded trials (read only; docs/research/2026-12-16/odometry.md).

    uv run python tools/bench_odometry.py features <session dir> [...] --scratch <dir> [--knowledge <dir>]
    uv run python tools/bench_odometry.py fit --scratch <dir> --dev <session id> [...]
    uv run python tools/bench_odometry.py score --scratch <dir> --dev <session id> [...] [--claims]
    uv run python tools/bench_odometry.py compass <session dir> [...] --scratch <dir> [--knowledge <dir>]

``features``: per trial (the digested ``trial_timeline`` trials, statuses and interactions when ``--knowledge`` is
given, else the recorded match states) every stored frame pair -> ``perception.body_motion.flow_features`` plus the
keys, the counted turn, the HUD status and the interaction flag at that moment, one ``.npz`` per trial in the scratch
folder (numbers only, no pixels). ``fit``: the translating logistic on the development sessions (keys held vs no
keys, own status, no interaction) - prints the constants for ``body_motion.py``. ``score``: on the OTHER sessions,
with the shipped constants: AUC, blocked seconds per trial-minute on untouched footage (``--claims`` lists them for
an eye check) and the injected test (forward + sprint keys put over standing spans: every such span is blocked by
construction). ``compass``: Manhattan readings every 0.5 s and the inserted-loss test (20 / 35 deg added to the
counted heading at a random moment: does heading + reading jump by that much?).

Nothing is written outside ``--scratch``. Thread pools are capped and the process runs at below-normal priority:
it can run next to the game.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

COLS = ("ts", "dt", "yaw", "yaw_resp", "resid", "expansion", "ground_down", "ground_mag", "side_mag", "texture", "vdiv",
        "resid_v", "resid_h", "dyaw_counts", "fwd", "back", "left", "right", "sprint", "crouch", "control", "held",
        "status", "interacting")  # fmt: skip
C = {c: i for i, c in enumerate(COLS)}
FEATS = COLS[1:13]
STATUS = {"healthy": 0, "injured": 1, "downed": 2, "carried": 3, "hooked": 4, "dead": 5, "escaped": 6}
INV = {v: k for k, v in STATUS.items()} | {9: "unknown"}
LAT_NS = 25_000_000  # the picture is ~25 ms behind the input timestamps (heading audit)
INTRO_S = 12.0  # the intro fly-by is not the player's camera
DEG_PER_COUNT = {"2560": 0.1324}  # the laptop; anything else: the desktop's 0.1087 (CLAUDE.md, turn rate)


def _low_priority() -> None:
    try:
        import psutil

        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if sys.platform == "win32" else 10)
    except Exception:
        pass
    import cv2

    cv2.setNumThreads(2)


def _timeline(knowledge: Path | None, sid: str) -> list[dict]:
    if knowledge is None:
        return []
    f = knowledge / "evidence" / "trial_timeline" / f"{sid}.json"
    return json.loads(f.read_text(encoding="utf-8"))["items"] if f.exists() else []


def _dpc(res: str) -> float:
    return DEG_PER_COUNT.get(res, 0.1087)


# ------------------------------------------------------------------------------------------------------ features
def features(sessions: list[Path], scratch: Path, knowledge: Path | None) -> None:
    from deadbymapper.learning.session import SessionData
    from deadbymapper.localization.input_trace import InputTrace
    from deadbymapper.perception.body_motion import FlowGeometry, flow_features, prepare_gray

    _low_priority()
    scratch.mkdir(parents=True, exist_ok=True)
    for path in sessions:
        sd = SessionData(path)
        if not sd.has_video:
            print(f"{path.name}: no video")
            continue
        items = _timeline(knowledge, sd.id)
        trials = [(int(i["start_ns"]), int(i["end_ns"]), int(i.get("index", 0))) for i in items if i["kind"] == "trial"]
        trials = trials or [(t.start_ns, t.end_ns, t.index) for t in sd.trials]
        sts = sorted((int(i["t_ns"]), STATUS.get(str(i["status"]), 9)) for i in items if i["kind"] == "status")
        st_t = np.array([t for t, _ in sts], np.int64)
        inter = [(int(i["t0_ns"]), int(i.get("t1_ns", i["t0_ns"]))) for i in items if i["kind"] == "interaction"]
        tr = InputTrace.from_events(sd.events)
        gs = sd.meta.get("game_settings") or {}
        res = str(gs.get("ResolutionSizeX", ""))
        hfov = float(gs.get("FieldOfView") or 95.0)
        for a, b, idx in trials:
            out = scratch / f"{sd.id}_t{idx}.npz"
            if b - a < 60e9 or out.exists():
                continue
            geo, prev, prev_ts, rows = None, None, None, []
            for ts, img in sd.iter_frames(a, b):
                g = prepare_gray(img)
                if geo is None or geo.shape != g.shape:
                    geo = FlowGeometry(g.shape[0], g.shape[1], hfov)
                cyl = geo.to_cylinder(g)
                if prev is not None and prev_ts is not None and 0 < ts - prev_ts <= 400_000_000:
                    f = flow_features(geo, prev, cyl, (ts - prev_ts) / 1e9)
                    j0 = int(np.searchsorted(tr.ts, prev_ts - LAT_NS, side="right")) - 1
                    j1 = int(np.searchsorted(tr.ts, ts - LAT_NS, side="right")) - 1
                    jm = max(int(np.searchsorted(tr.ts, (prev_ts + ts) // 2 - LAT_NS, side="right")) - 1, 0)
                    if j1 >= 0 and len(tr.ts):
                        dyaw = tr.yaw[j1] - tr.yaw[max(j0, 0)]
                        keys = [tr.forward[jm], tr.back[jm], tr.left[jm], tr.right[jm], tr.sprint[jm], tr.crouch[jm],
                                tr.control[jm]]  # fmt: skip
                        held = any(x[j1] and (j0 < 0 or x[j0]) for x in (tr.forward, tr.back, tr.left, tr.right))
                    else:
                        dyaw, keys, held = 0.0, [False] * 7, False
                    q = int(np.searchsorted(st_t, ts, side="right")) - 1
                    rows.append([ts, *(getattr(f, n) for n in ("dt_s", "yaw_deg", "yaw_resp", "resid", "expansion",
                                 "ground_down", "ground_mag", "side_mag", "texture", "vdiv", "resid_v", "resid_h")),
                                 dyaw, *map(float, keys), float(held), sts[q][1] if q >= 0 else 9,
                                 float(any(x0 <= ts <= x1 for x0, x1 in inter))])  # fmt: skip
                prev, prev_ts = cyl, ts
            np.savez_compressed(out, rows=np.array(rows, np.float64), res=res, start_ns=a)
            print(f"{out.name}: {len(rows)} frame pairs", flush=True)
        sd.close()


def _load(scratch: Path) -> list[dict]:
    out = []
    for f in sorted(scratch.glob("*_t*.npz")):
        z = np.load(f)
        r = z["rows"]
        if len(r) < 100:
            continue
        out.append(
            {
                "name": f.stem,
                "sid": f.stem.rsplit("_t", 1)[0],
                "r": r,
                "res": str(z["res"]),
                "start": int(z["start_ns"]),
            }
        )
    return out


def _derived(t: dict) -> dict:
    r = t["r"]
    turn = np.abs(r[:, C["dyaw_counts"]] * _dpc(t["res"]) / r[:, C["dt"]])
    st = r[:, C["status"]]
    since = (r[:, C["ts"]] - t["start"]) / 1e9
    own = ((st <= 1) | (st == 9)) & (r[:, C["interacting"]] == 0) & (r[:, C["control"]] == 1) & (since > INTRO_S)
    anykey = (r[:, C["fwd"]] + r[:, C["back"]] + r[:, C["left"]] + r[:, C["right"]]) > 0
    keyed = (r[:, C["fwd"]] != r[:, C["back"]]) | (r[:, C["left"]] != r[:, C["right"]])
    return {"turn": turn, "own": own, "anykey": anykey, "held": (r[:, C["held"]] == 1) & keyed}


def _flow(row: np.ndarray):
    from deadbymapper.perception.body_motion import FlowFeatures

    return FlowFeatures(*(float(row[C[c]]) for c in FEATS))


def _phi(t: dict, d: dict) -> np.ndarray:
    from deadbymapper.perception.body_motion import translating_features

    return np.array([translating_features(_flow(row), tu) for row, tu in zip(t["r"], d["turn"], strict=True)])


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = np.concatenate([pos, neg]).argsort().argsort() + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def fit(scratch: Path, dev: set[str], l2: float = 1e-2) -> None:
    X, y = [], []
    for t in _load(scratch):
        if t["sid"] not in dev:
            continue
        d = _derived(t)
        m = d["own"] & (d["held"] | ~d["anykey"])
        X.append(_phi(t, d)[m])
        y.append(d["held"][m].astype(float))
    Xa, ya = np.vstack(X), np.concatenate(y)
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-9
    Xb = np.hstack([(Xa - mu) / sd, np.ones((len(Xa), 1))])
    w = np.zeros(Xb.shape[1])
    for _ in range(30):  # Newton / IRLS
        p = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        g = Xb.T @ (p - ya) + l2 * w
        h = (Xb * (p * (1 - p))[:, None]).T @ Xb + l2 * np.eye(len(w))
        w -= np.linalg.solve(h, g)
    print(f"# fitted on {len(dev)} sessions, {len(ya)} frame pairs ({int(ya.sum())} keys held)")
    print("TRANSLATING_W = (" + ", ".join(f"{v:.4f}" for v in w[:-1]) + ")")
    print(f"TRANSLATING_B = {w[-1]:.4f}")
    print("TRANSLATING_MU = (" + ", ".join(f"{v:.4f}" for v in mu) + ")")
    print("TRANSLATING_SD = (" + ", ".join(f"{v:.4f}" for v in sd) + ")")


def _judge_all(t: dict, inject: np.ndarray | None = None) -> list:
    from deadbymapper.perception.body_motion import BodyMotionEstimator, KeyState

    r = t["r"]
    dpc = _dpc(t["res"])
    est = BodyMotionEstimator()
    out = []
    for i, row in enumerate(r):
        turn = float(row[C["dyaw_counts"]] * dpc)
        if inject is not None and inject[i]:
            keys = KeyState(forward=True, sprint=True, turn_deg=turn)
        elif row[C["control"]]:
            keys = KeyState(
                *(bool(row[C[c]]) for c in ("fwd", "back", "left", "right", "sprint", "crouch")), turn_deg=turn
            )
        else:
            keys = KeyState()
        out.append(est.judge(_flow(row), int(row[C["ts"]]), keys, status=INV.get(int(row[C["status"]]), "unknown"),
                             interacting=bool(row[C["interacting"]])))  # fmt: skip
    return out


def _spans(mask: np.ndarray, ts: np.ndarray, min_s: float) -> list[tuple[int, int]]:
    out, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j + 1 < len(mask) and mask[j + 1] and ts[j + 1] - ts[j] < 0.5:
                j += 1
            if ts[j] - ts[i] >= min_s:
                out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def score(scratch: Path, dev: set[str], claims: bool) -> None:
    from deadbymapper.perception.body_motion import BodyMode, translating_logit

    trials = [t for t in _load(scratch) if t["sid"] not in dev]
    pos, neg, minutes, blocked_s, n_inj, n_found, inj_s, inj_b = [], [], 0.0, 0.0, 0, 0, 0.0, 0.0
    for t in trials:
        r, d = t["r"], _derived(t)
        ts = r[:, C["ts"]] / 1e9
        z = np.array([translating_logit(_flow(row), tu) for row, tu in zip(r, d["turn"], strict=True)])
        pos.append(z[d["own"] & d["held"]])
        neg.append(z[d["own"] & ~d["anykey"]])
        s = _judge_all(t)
        b = np.array([x.mode == BodyMode.BLOCKED for x in s])
        minutes += (ts[-1] - ts[0]) / 60
        blocked_s += float(r[b, C["dt"]].sum())
        if claims:
            for i, j in _spans(b, ts, 0.0):
                print(
                    f"  claim {t['name']} {(r[i, C['ts']] - t['start']) / 1e9:7.1f}-"
                    f"{(r[j, C['ts']] - t['start']) / 1e9:7.1f} s (trial time)"
                )
        stand = _spans(d["own"] & ~d["anykey"], ts, 2.0)
        inj = np.zeros(len(r), bool)
        for i, j in stand:
            inj[i : j + 1] = True
        b2 = np.array([x.mode == BodyMode.BLOCKED for x in _judge_all(t, inj)])
        for i, j in stand:
            n_inj += 1
            n_found += bool(b2[i : j + 1].any())
            inj_s += ts[j] - ts[i]
            inj_b += float(r[i : j + 1, C["dt"]][b2[i : j + 1]].sum())
    print(f"held-out trials {len(trials)}, {minutes:.0f} trial-min")
    print(f"translating AUC (keys held vs none, own status): {_auc(np.concatenate(pos), np.concatenate(neg)):.3f}")
    print(f"untouched: {blocked_s:.1f} s called blocked ({blocked_s / max(minutes, 1e-9):.2f} s per trial-minute)")
    print(
        f"injected keys over standing spans: {n_found}/{n_inj} spans found, {inj_b:.0f} of {inj_s:.0f} s called blocked"
    )


# ------------------------------------------------------------------------------------------------------- compass
def _wrap(d: np.ndarray | float, p: float = 90.0) -> np.ndarray:
    return (np.asarray(d) + p / 2) % p - p / 2


def compass(sessions: list[Path], scratch: Path, knowledge: Path | None, seed: int = 0) -> None:
    from deadbymapper.learning.session import SessionData
    from deadbymapper.localization.input_trace import InputTrace
    from deadbymapper.perception.vo_compass import manhattan_yaw

    _low_priority()
    rng = np.random.default_rng(seed)
    n_win = ctrl_big = ok_win = 0
    short = []
    for path in sessions:
        sd = SessionData(path)
        items = _timeline(knowledge, sd.id)
        trials = [(int(i["start_ns"]), int(i["end_ns"])) for i in items if i["kind"] == "trial"]
        trials = trials or [(t.start_ns, t.end_ns) for t in sd.trials]
        sts = sorted((int(i["t_ns"]), str(i["status"])) for i in items if i["kind"] == "status")
        st_t = np.array([t for t, _ in sts], np.int64)
        tr = InputTrace.from_events(sd.events)
        gs = sd.meta.get("game_settings") or {}
        hfov, dpc = float(gs.get("FieldOfView") or 95.0), _dpc(str(gs.get("ResolutionSizeX", "")))
        for a, b in trials:
            if b - a < 60e9:
                continue
            rows = []
            for ts, img in sd.iter_frames(a + int(INTRO_S * 1e9), b, every_s=0.5):
                q = int(np.searchsorted(st_t, ts, side="right")) - 1
                if q >= 0 and sts[q][1] in ("carried", "hooked", "dead", "escaped"):
                    continue
                rd = manhattan_yaw(img, hfov)
                j = int(np.searchsorted(tr.ts, ts - LAT_NS, side="right")) - 1
                if rd is not None and j >= 0:
                    rows.append((ts / 1e9, tr.yaw[j] * dpc, rd.yaw_deg, rd.margin))
            arr = np.array(rows)
            if len(arr) < 40:
                continue
            arr = arr[arr[:, 3] >= 1.3]
            psi = (arr[:, 1] + arr[:, 2]) % 90
            for i in range(len(arr)):  # short-range agreement: pairs 0.4-3 s apart, camera turned > 15 deg
                j = np.flatnonzero((arr[:, 0] - arr[i, 0] > 0.4) & (arr[:, 0] - arr[i, 0] <= 3.0))
                j = j[np.abs(_wrap(arr[j, 1] - arr[i, 1], 360)) > 15]
                short.extend(np.abs(_wrap(psi[j] - psi[i])))
            for _ in range(30):
                t = rng.uniform(arr[0, 0] + 45, arr[-1, 0] - 45)
                bm, am = (arr[:, 0] >= t - 45) & (arr[:, 0] < t), (arr[:, 0] > t) & (arr[:, 0] <= t + 45)
                seg = arr[(arr[:, 0] >= t - 45) & (arr[:, 0] <= t + 45), 0]
                if bm.sum() < 12 or am.sum() < 12 or np.diff(seg).max() > 6.0:
                    continue
                n_win += 1
                grid = np.arange(-45, 45, 0.5)
                dd = _wrap(psi[am][None, :] - psi[bm][:, None]).ravel()
                dens = np.array([np.exp(20 * (np.cos(np.radians(4 * (dd - s))) - 1)).sum() for s in grid])
                jump = float(grid[int(np.argmax(dens))])
                ctrl_big += abs(jump) > 10
                # the estimate is shift-equivariant: an inserted loss L moves it by exactly L, so the loss is found
                # within 7 deg exactly when the untouched window reads within 7 deg of no jump
                ok_win += abs(jump) <= 7
        sd.close()
    s = np.array(short)
    print(
        f"short-range pairs {len(s)}: within 3 deg {100 * np.mean(s < 3):.0f} % (chance 7 %), "
        f"median {np.median(s):.1f} deg"
    )
    print(
        f"windows {n_win}: untouched jump > 10 deg in {ctrl_big}; "
        f"an inserted 20 / 35 deg loss found within 7 deg in {ok_win}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("features", "fit", "score", "compass"))
    ap.add_argument("sessions", nargs="*", type=Path)
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--knowledge", type=Path, default=None)
    ap.add_argument("--dev", nargs="*", default=[])
    ap.add_argument("--claims", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "features":
        features(a.sessions, a.scratch, a.knowledge)
    elif a.cmd == "fit":
        fit(a.scratch, set(a.dev))
    elif a.cmd == "score":
        score(a.scratch, set(a.dev), a.claims)
    else:
        compass(a.sessions, a.scratch, a.knowledge)
    return 0


if __name__ == "__main__":
    sys.exit(main())
