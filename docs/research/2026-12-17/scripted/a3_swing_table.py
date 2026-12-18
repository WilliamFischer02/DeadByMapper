"""A3: the opening swing per trial from the A2 rotations (MEASURED). Prints markdown tables.

    uv run python a3_swing_table.py <a2 dir> [--json out.json]

Per trial: the cut from the loading screen (largest grey change near the start), the swing's onset / end (camera rate above
/ below ``MOVE_DPS``), its duration, the integrated yaw from the essential matrix (homography rotation where the essential
matrix failed: small moves), the same integrated from the homography alone (biased toward near scenery), the shares, and
the control window (the same integration over standing still later in the trial).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import common
import numpy as np

MOVE_DPS = 3.0
GAP_MAX_S = 0.6
STARVED = {"2026-11-10_183932", "2026-11-10_224642", "2026-11-10_231840"}


def rate_series(rots: list[dict], a: int, prefer: str = "E") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tm, rate, src = [], [], []
    for r in rots:
        dt = (r["t1"] - r["t0"]) / 1e9
        if dt <= 0:
            continue
        y = None
        s = 0
        if prefer == "E" and "yaw" in r:
            y, s = r["yaw"], 1
        elif "yaw_h" in r:
            y, s = r["yaw_h"], 2
        elif "yaw" in r:
            y, s = r["yaw"], 1
        tm.append(((r["t0"] + r["t1"]) / 2 - a) / 1e9)
        rate.append(np.nan if y is None else y / dt)
        src.append(s)
    return np.array(tm), np.array(rate, float), np.array(src)


def despike(tm: np.ndarray, rate: np.ndarray, win: int = 5) -> np.ndarray:
    """Replace single outliers (ill-conditioned essential matrices at low speed) by the running median of their
    neighbours: a value off the median by more than 35 % and 8 deg/s."""
    out = rate.copy()
    n = len(rate)
    for k in range(n):
        lo, hi = max(0, k - win // 2), min(n, k + win // 2 + 1)
        nb = rate[lo:hi]
        nb = nb[np.isfinite(nb)]
        if len(nb) < 3 or not np.isfinite(rate[k]):
            continue
        med = float(np.median(nb))
        if abs(rate[k] - med) > max(8.0, 0.35 * abs(med)):
            out[k] = med
    return out


def integrate(tm: np.ndarray, rate: np.ndarray, lo: float, hi: float) -> tuple[float, float]:
    """Integral of the rate over [lo, hi] on a 10 ms grid; returns (angle, longest gap bridged)."""
    ok = np.isfinite(rate)
    if ok.sum() < 3:
        return float("nan"), float("inf")
    grid = np.arange(lo, hi, 0.01)
    r = np.interp(grid, tm[ok], rate[ok], left=0.0, right=0.0)
    tt = tm[ok][(tm[ok] >= lo) & (tm[ok] <= hi)]
    gap = float(np.max(np.diff(np.concatenate([[lo], tt, [hi]])))) if len(tt) else float("inf")
    return float(np.sum(r) * 0.01), gap


def analyse(d: dict) -> dict | None:
    sw = d.get("swing")
    if not sw or not sw["times"]:
        return None
    a = d["start_ns"]
    times = (np.array(sw["times"]) - a) / 1e9
    diff = np.array(sw["diff"])
    near = (times > -1.5) & (times < 1.0)
    cut = float(times[near][np.argmax(diff[near])]) if near.any() and diff[near].max() > 15 else float("nan")
    tm, rate, src = rate_series(sw["rots"], a, "E")
    rate = despike(tm, rate)
    tmh, rateh, _ = rate_series(sw["rots"], a, "H")
    rateh = despike(tmh, rateh)
    mv = np.isfinite(rate) & (np.abs(rate) > MOVE_DPS) & (tm > (cut if np.isfinite(cut) else -1) - 0.2)
    if not mv.any():
        return {"key": f"{d['session']}#{d['trial']}", "cut": cut, "onset": float("nan")}
    k0 = int(np.argmax(mv))
    onset = float(tm[k0])
    end = float("nan")
    for k in range(k0, len(tm)):
        if tm[k] < onset + 2.0:
            continue
        if np.isfinite(rate[k]) and abs(rate[k]) < MOVE_DPS:
            end = float(tm[k])
            break
        if tm[k] > onset + 4.5 and not np.isfinite(rate[k]):
            run = tm[(tm >= tm[k]) & (tm <= tm[k] + 0.3)]
            if np.all(~np.isfinite(rate[(tm >= tm[k]) & (tm <= tm[k] + 0.3)])) and len(run) >= 3:
                end = float(tm[k])
                break
    tl0 = common.timeline_in(d["session"], a - 2_000_000_000, a + 20_000_000_000)
    inm = next(((int(i["t_ns"]) - a) / 1e9 for i in tl0 if i["kind"] == "state" and i["state"] == "in_match"), None)
    capped = False
    if inm is not None and (not np.isfinite(end) or end > inm):
        end, capped = inm, True
    hi = end if np.isfinite(end) else onset + 6.5
    ang, gap = integrate(tm, rate, onset - 0.3, hi + 0.1)
    angh, _ = integrate(tmh, rateh, onset - 0.3, hi + 0.1)
    inside = (tm >= onset) & (tm <= hi)
    e_share = float(np.mean(src[inside] == 1)) if inside.any() else float("nan")
    half = float("nan")
    if np.isfinite(ang) and abs(ang) > 1:
        grid = np.arange(onset - 0.3, hi + 0.1, 0.01)
        ok = np.isfinite(rate)
        cum = np.cumsum(np.interp(grid, tm[ok], rate[ok], left=0, right=0)) * 0.01
        half = float(grid[np.argmax(np.abs(cum) >= abs(ang) / 2)])
    peak = float(np.nanmax(np.abs(rate[inside]))) if inside.any() else float("nan")
    res = {
        "key": f"{d['session']}#{d['trial']}",
        "session": d["session"],
        "map_id": d["map_id"],
        "hfov": d["hfov"],
        "cut": cut,
        "onset": onset,
        "end": end,
        "dur": hi - onset,
        "angle": ang,
        "angle_h": angh,
        "gap": gap,
        "e_share": e_share,
        "half": half,
        "peak": peak,
        "capped": capped,
        "starved": d["session"] in STARVED,
    }
    res["clean"] = bool(np.isfinite(cut) and not capped and gap <= 0.5 and e_share >= 0.5 and not res["starved"])
    c = d.get("control")
    if c and c.get("rots"):
        ct = d["control_t"]
        tmc, ratec, _ = rate_series(c["rots"], a, "E")
        res["control_angle"], _g = integrate(tmc, ratec, ct[0], ct[1])
        tmc, ratec, _ = rate_series(c["rots"], a, "H")
        res["control_h"], _g = integrate(tmc, ratec, ct[0], ct[1])
        res["control_dur"] = ct[1] - ct[0]
    tl = common.timeline_in(d["session"], a - 2_000_000_000, a + 20_000_000_000)
    res["in_match"] = next(
        ((int(i["t_ns"]) - a) / 1e9 for i in tl if i["kind"] == "state" and i["state"] == "in_match"), None
    )
    return res


def main() -> int:
    src = Path(sys.argv[1])
    rows = [r for p in sorted(src.glob("*.json")) if (r := analyse(json.loads(p.read_text(encoding="utf-8"))))]
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    head = [
        "trial",
        "pc",
        "map",
        "cut",
        "onset",
        "end",
        "in_match",
        "dur",
        "angle E",
        "angle H",
        "E share",
        "max gap",
        "half at",
        "peak dps",
        "control H deg",
        "clean",
    ]
    tab = []
    for r in rows:
        tab.append(
            [
                r["key"],
                "desk" if (r.get("hfov") or 0) >= 94 else "lap",
                (r.get("map_id") or "")[:24],
                r.get("cut"),
                r.get("onset"),
                r.get("end"),
                r.get("in_match"),
                r.get("dur"),
                r.get("angle"),
                r.get("angle_h"),
                r.get("e_share"),
                r.get("gap"),
                r.get("half"),
                r.get("peak"),
                r.get("control_h"),
                "yes" if r.get("clean") else "no",
            ]
        )

    def f(v):
        return float("nan") if v is None else v

    print(
        common.md_table(
            head,
            [
                [v if not isinstance(v, (int, float)) or isinstance(v, bool) else float(f(v)) for v in row]
                for row in tab
            ],
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
