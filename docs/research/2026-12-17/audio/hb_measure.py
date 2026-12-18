# ruff: noqa
"""Goal 4: the terror-radius presence model across sessions and machines (threshold chosen in the training folds)."""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "2"
import json
import sys
from pathlib import Path

import numpy as np

repo, kdir, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, repo + "/src")
from deadbymapper.audio.tr_presence import _lda, auc
from deadbymapper.learning.learner import LearnerContext
from deadbymapper.learning.learners.heartbeat import HeartbeatLearner
from deadbymapper.learning.store import KnowledgeStore

store = KnowledgeStore(Path(kdir))
ev = store.evidence("heartbeat")
x, y, g, t = HeartbeatLearner()._load(ev, LearnerContext(store))
mach = np.array(["desktop" if s.startswith("2026-11") else "laptop" for s in g])
sessions = list(dict.fromkeys(g.tolist()))
print(
    "windows",
    len(y),
    "present",
    int((y == 1).sum()),
    "sessions",
    len(sessions),
    {m: len({s for s in sessions if (s.startswith("2026-11")) == (m == "desktop")}) for m in ("desktop", "laptop")},
)


def fit(tr):
    w, lo, sc = _lda(x[tr][y[tr] == 1], x[tr][y[tr] == 0], 0.3)
    return w, lo, sc


def best_thr(scores, yy):
    best, thr = -1, 0.5
    for c in np.linspace(-0.5, 1.5, 81):
        p = scores >= c
        b = 0.5 * (p[yy == 1].mean() + (~p[yy == 0]).mean())
        if b > best:
            best, thr = b, c
    return thr


def bacc(scores, yy, thr):
    p = scores >= thr
    return 0.5 * (p[yy == 1].mean() + (~p[yy == 0]).mean()), {
        "tp": int((p & (yy == 1)).sum()),
        "fn": int((~p & (yy == 1)).sum()),
        "fp": int((p & (yy == 0)).sum()),
        "tn": int((~p & (yy == 0)).sum()),
    }


def loso(labels):
    """held-out score per window; threshold per fold chosen on the TRAINING sessions' own held-in scores"""
    pred = np.zeros(len(labels), dtype=bool)
    sc_all = np.full(len(labels), np.nan)
    for s in sessions:
        te = g == s
        tr = ~te
        yy = labels
        if (yy[tr] == 1).sum() < 3 or (yy[tr] == 0).sum() < 3:
            continue
        w, lo, sc = _lda(x[tr][yy[tr] == 1], x[tr][yy[tr] == 0], 0.3)
        thr = best_thr((x[tr] @ w - lo) / sc, yy[tr])
        s_te = (x[te] @ w - lo) / sc
        sc_all[te] = s_te
        pred[te] = s_te >= thr
    return sc_all, pred


def report(name, sc, pred, labels, sel):
    ok = sel & ~np.isnan(sc)
    yy = labels[ok]
    p = pred[ok]
    b = 0.5 * (p[yy == 1].mean() + (~p[yy == 0]).mean())
    r = {
        "auc": round(auc(sc[ok], yy), 4),
        "balanced_acc": round(float(b), 4),
        "tp": int((p & (yy == 1)).sum()),
        "fn": int((~p & (yy == 1)).sum()),
        "fp": int((p & (yy == 0)).sum()),
        "tn": int((~p & (yy == 0)).sum()),
        "windows": int(ok.sum()),
    }
    # per-session balanced accuracy spread
    per = []
    for s in sessions:
        m = ok & (g == s)
        yy_s = labels[m]
        if (yy_s == 1).sum() >= 20 and (yy_s == 0).sum() >= 20:
            per.append(0.5 * (pred[m][yy_s == 1].mean() + (~pred[m][yy_s == 0]).mean()))
    if per:
        r["per_session_bacc_p10_p50_p90"] = [round(float(np.quantile(per, q)), 3) for q in (0.1, 0.5, 0.9)]
        r["sessions_scored"] = len(per)
    print(name, json.dumps(r))
    return r


res = {}
sc, pred = loso(y)
for m in ("desktop", "laptop", "all"):
    res[f"loso_{m}"] = report(f"loso test={m}", sc, pred, y, (mach == m) if m != "all" else np.ones(len(y), bool))
for a, b in (("desktop", "laptop"), ("laptop", "desktop")):
    tr = mach == a
    te = mach == b
    w, lo, s_ = fit(tr)
    thr = best_thr((x[tr] @ w - lo) / s_, y[tr])
    st = np.full(len(y), np.nan)
    st[te] = (x[te] @ w - lo) / s_
    res[f"cross_{a}_to_{b}"] = report(f"cross {a}->{b}", st, st >= thr, y, te)
# control: each session's labels circularly shifted by 25-75 % of its length
rng = np.random.default_rng(3)
ys = y.copy()
for s in sessions:
    idx = np.flatnonzero(g == s)
    k = int(rng.uniform(0.25, 0.75) * len(idx))
    ys[idx] = np.roll(y[idx], k)
sc, pred = loso(ys)
res["control_shifted"] = report("control shifted labels", sc, pred, ys, np.ones(len(y), bool))
Path(out).write_text(json.dumps(res, indent=1))
