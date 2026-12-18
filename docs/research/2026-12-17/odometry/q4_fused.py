"""Q4: hidden-point error of the route with (a) counts only, (b) picture inside chosen moments, (c) a filter over both.

q4_fused.py <dev|held|all> <out.json> [variant ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from common import F_MOVE, F_STRAFE, load_trials, slope0
from truth_base import DEV, HELD, TRUTH, load, store

from deadbymapper.localization import truth_ledger as tl
from deadbymapper.localization.route_solve import route_input_from
from deadbymapper.localization.track import TrackSamples

LOCAL_S = 30.0  # half window of the local picture gain


def local_gain(t: np.ndarray, y: np.ndarray, c: np.ndarray, ok: np.ndarray, g_trial: float) -> np.ndarray:
    """Robust slope of picture on counted turn within +-LOCAL_S around each pair (trial slope where too few)."""
    out = np.full(len(t), g_trial)
    centres = np.arange(0.0, t[-1] + 5.0, 5.0)
    gs = []
    for m0 in centres:
        sel = ok & (np.abs(t - m0) <= LOCAL_S)
        g, n = slope0(y[sel], c[sel])
        gs.append(g if n >= 40 and np.isfinite(g) and 0.3 < g < 1.5 else g_trial)
    return np.interp(t, centres, np.array(gs)) if len(centres) > 1 else out


def corrections(tr, dpc: float, variant: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per pair: (t_s, correction in degrees to ADD to the counted heading increment)."""
    z = tr.z
    y, c = z["yaw_deg"], z["counts"] * dpc
    t = z["t_ms"] / 1000.0
    fin = np.isfinite(y)
    flags = z["flags"]
    keys = (flags & (F_MOVE | F_STRAFE)) != 0
    own = tr.own()
    base = own & fin & ~keys & (np.abs(c) > 2) & (np.abs(c) < 25)
    g_trial, _ = slope0(y[base], c[base])
    if not np.isfinite(g_trial):
        return t, np.zeros(len(t))
    g = local_gain(t, y, c, base, g_trial) if variant.get("local") else np.full(len(t), g_trial)
    u = np.where(fin, y / g - c, 0.0)  # uncounted turn the picture claims
    gap = np.isin(z["status"], (3, 4))  # carried / hooked
    corr = np.zeros(len(t))
    kind = variant["kind"]
    if kind in ("gaps", "gaps+rest", "filter+gaps"):
        corr[gap] = u[gap]
    if kind in ("rest", "gaps+rest"):
        sel = own & fin & ~keys & (z["counts"] == 0)
        corr[sel] = u[sel]
    if kind in ("filter", "filter+gaps"):
        # per pair: picture noise by situation, prior on an uncounted camera turn sigma_q; weight q2 / (q2 + p2)
        sp = np.abs(c) / np.maximum(z["dt_ms"] / 1000.0, 1e-3)
        p = np.where(keys, variant["sig_run"], variant["sig_rest"]) + variant["sig_rel"] * np.abs(c)
        p = np.where(fin & own & (sp < 300), p, np.inf)
        q2 = variant["sig_q"] ** 2
        w = q2 / (q2 + p**2)
        sel = own & ~gap
        corr[sel] = (w * u)[sel]
    return t, corr


def fused_samples(samples: TrackSamples, t_pairs: np.ndarray, corr_deg: np.ndarray, dpc: float) -> TrackSamples:
    cum = np.concatenate([[0.0], np.cumsum(corr_deg)])
    tp = np.concatenate([[t_pairs[0] - 1e-3], t_pairs]) if len(t_pairs) else np.array([0.0])
    ts = samples.t_ms / 1000.0
    k = np.searchsorted(tp, ts, side="right") - 1
    add = np.where(k >= 0, cum[np.clip(k, 0, None)], 0.0) / dpc
    return TrackSamples(samples.t_ms, samples.yaw + np.round(add).astype(np.int64), samples.keys, samples.tp)


VARIANTS = {
    "a_counts": {"kind": "none"},
    "b_gaps": {"kind": "gaps"},
    "b_rest": {"kind": "rest"},
    "b_gaps_rest": {"kind": "gaps+rest"},
}
for sq in (0.3, 1.0, 3.0):
    for sr in (0.5, 2.0):
        VARIANTS[f"c_q{sq}_run{sr}"] = {"kind": "filter", "sig_q": sq, "sig_run": sr, "sig_rest": 0.15, "sig_rel": 0.1}
        VARIANTS[f"c_q{sq}_run{sr}_local"] = {"kind": "filter", "sig_q": sq, "sig_run": sr, "sig_rest": 0.15,
                                              "sig_rel": 0.1, "local": True}  # fmt: skip


def run(sessions: list[str], names: list[str], control: bool = False) -> dict:
    st = store()
    trials = {tr.session: tr for tr in load_trials()}
    res: dict = {}
    lengths = {s: float(trials[s].z["t_ms"][-1]) for s in TRUTH if s in trials}
    for s in sessions:
        v = load(st, s)
        if v is None or s not in trials:
            continue
        td, inp0, edit = v
        dpc = float(td.aligned_dpc)
        orig = td.samples
        res[s] = {}
        for name in names:
            var = VARIANTS[name]
            src = s
            if control:  # the picture record of another trial of the most similar length
                src = min((o for o in lengths if o != s), key=lambda o: abs(lengths[o] - lengths[s]))
            if var["kind"] == "none":
                inp = inp0
            else:
                t_p, corr = corrections(trials[src], dpc, var)
                td.samples = fused_samples(orig, t_p, corr, dpc)
                td._routes.clear()
                inp = route_input_from(td, dpc, td.route(dpc))
                td.samples = orig
                td._routes.clear()
            loo = tl.leave_one_out(inp, edit)
            res[s][name] = [h.err_m for h in loo]
    return res


def report(res: dict, names: list[str]) -> str:
    lines = []
    for name in names:
        per = {s: float(np.median(r[name])) for s, r in res.items() if r.get(name)}
        pooled = [e for r in res.values() for e in r.get(name, [])]
        lines.append(f"{name:28s} pooled median {np.median(pooled):6.2f}  per-trial " + " ".join(
            f"{s[5:]}:{per[s]:.1f}" for s in per))  # fmt: skip
    return "\n".join(lines)


if __name__ == "__main__":
    which = sys.argv[1]
    names = sys.argv[3:] or list(VARIANTS)
    sess = sorted(DEV) if which == "dev" else HELD if which == "held" else TRUTH
    control = "control" in which
    if which.startswith("control"):
        sess = HELD if "held" in which else sorted(DEV)
    res = run(sess, names, control=control)
    Path(sys.argv[2]).write_text(json.dumps(res, indent=0), encoding="utf-8")
    print(report(res, names))
