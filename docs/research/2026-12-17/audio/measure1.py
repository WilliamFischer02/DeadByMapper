# ruff: noqa
"""Goal 1: re-measure today's detector, unchanged, on a knowledge copy.

Per cue: confirmed examples per machine; leave-one-session-out detection / false alarms per machine of the
held-out session; cross-machine (train desktop -> test laptop and reverse). Same fit and scoring as
``audio_cues.evaluate_cue`` (threshold chosen inside the training fold), broken down per test session.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "2"
import argparse, ctypes, json, sys, time, subprocess
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--knowledge", required=True)
ap.add_argument("--repo", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--cues", nargs="*")
ap.add_argument("--skip-loso", action="store_true")
args = ap.parse_args()
sys.path.insert(0, str(Path(args.repo) / "src"))
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
from deadbymapper.audio import cues as cuelib
from deadbymapper.core.events import TrialCue
from deadbymapper.learning.learner import LearnerContext
from deadbymapper.learning.learners import audio_cues as ac
from deadbymapper.learning.store import KnowledgeStore
import dataclasses

if os.environ.get("HOOK_SEARCH"):
    lo_, hi_ = (float(v) for v in os.environ["HOOK_SEARCH"].split(","))
    cuelib.CUE_SPECS[TrialCue.SURVIVOR_HOOKED] = dataclasses.replace(
        cuelib.CUE_SPECS[TrialCue.SURVIVOR_HOOKED], search=(lo_, hi_)
    )


def game_running() -> bool:
    out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout.lower()
    return "deadbydaylight-win64" in out


def machine(sid: str) -> str:
    return "desktop" if sid.startswith("2026-11") else "laptop"


store = KnowledgeStore(Path(args.knowledge))
ev = store.evidence("audio_cues")
ln = ac.AudioCuesLearner()
data = ln._load(ev, LearnerContext(store))
trial_s_by_m = {"desktop": 0.0, "laptop": 0.0}
for e in ev:
    if e.get("kind") == "summary":
        trial_s_by_m[machine(e["_session"])] += float(e.get("trial_s", 0.0))


def run_test(spec, model, examples, negs, refr):
    """hits, tested, fa, hours of ``model`` on these examples / background snippets."""
    hits = tested = fa = 0
    hours = 0.0
    for pe in examples:
        tested += 1
        sc = model.score_steps(pe.steps)
        lo = int(np.floor(pe.label_step + spec.search[0] / cuelib.STEP_S)) - 3
        hi = int(np.ceil(pe.label_step + spec.search[1] / cuelib.STEP_S)) + 3
        win = sc[max(lo, 0) : max(hi + 1, 0)]
        if (np.nan_to_num(win, nan=-np.inf) >= model.threshold).any():
            hits += 1
    for st in negs:
        fa += ac._crossings(model.score_steps(st), model.threshold, refr)
        valid = st.shape[0] - spec.pattern_steps - spec.bg_steps + 1
        hours += max(valid, 0) * cuelib.STEP_S / 3600.0
    return hits, tested, fa, hours


def prec(det, n_ex, trial_s, fa, hours):
    if not hours or not trial_s:
        return None
    per_h = n_ex / (trial_s / 3600.0)
    tp = det * per_h
    fa_hi = (fa + 3.0) / hours
    return round(tp / (tp + fa_hi), 3) if tp + fa_hi > 0 else 0.0


results = {}
cues = [TrialCue(c) for c in args.cues] if args.cues else list(data.positives)
for cue in cues:
    examples = data.positives.get(cue, [])
    spec = cuelib.CUE_SPECS[cue]
    t0 = time.time()
    stride = ac._neg_stride(data, examples, spec)
    model, rep = cuelib.fit_cue_model(spec, examples, data.negatives, neg_stride=stride)
    conf = [examples[i] for i in rep.accepted]
    refr = int(round(spec.refractory_s / cuelib.STEP_S))
    r = {
        "labelled": {m: sum(1 for pe in examples if machine(pe.session) == m) for m in ("desktop", "laptop")},
        "confirmed": {m: sum(1 for pe in conf if machine(pe.session) == m) for m in ("desktop", "laptop")},
        "sessions_with_confirmed": {
            m: len({pe.session for pe in conf if machine(pe.session) == m}) for m in ("desktop", "laptop")
        },
        "stride": stride,
    }
    # leave one session out, per test session
    per = {}
    if not args.skip_loso:
        sessions = sorted({pe.session for pe in conf} | set(data.negatives_by_session))
        for s in sessions:
            if game_running():
                print("GAME RUNNING - stop", flush=True)
                sys.exit(3)
            train = [x for x in conf if x.session != s]
            other = [st for t, v in data.negatives_by_session.items() if t != s for st in v]
            try:
                m, _ = cuelib.fit_cue_model(spec, train, other, loo=False, neg_stride=stride, confirm=False)
            except ValueError:
                continue
            per[s] = run_test(
                spec, m, [pe for pe in conf if pe.session == s], data.negatives_by_session.get(s, []), refr
            )
            cuelib.clear_row_cache() if len(cuelib._ROWS) > 15000 else None
        for mname in ("desktop", "laptop", "all"):
            rows = [v for s, v in per.items() if mname == "all" or machine(s) == mname]
            h, t, f, hr = (sum(x[i] for x in rows) for i in range(4))
            n_ex = sum(1 for pe in conf if mname == "all" or machine(pe.session) == mname)
            ts = data.trial_s if mname == "all" else trial_s_by_m[mname]
            det = h / t if t else None
            r[f"loso_{mname}"] = {
                "hits": h,
                "tested": t,
                "det": round(det, 3) if det is not None else None,
                "fa": f,
                "bg_h": round(hr, 3),
                "fa_per_h": round(f / hr, 2) if hr else None,
                "fa_upper_per_h": round((f + 3) / hr, 2) if hr else None,
                "prec_est": prec(det or 0, n_ex, ts, f, hr),
            }
    # cross-machine
    for tr_m, te_m in (("desktop", "laptop"), ("laptop", "desktop")):
        train = [x for x in conf if machine(x.session) == tr_m]
        negs_tr = [st for t, v in data.negatives_by_session.items() if machine(t) == tr_m for st in v]
        test = [x for x in conf if machine(x.session) == te_m]
        negs_te = [st for t, v in data.negatives_by_session.items() if machine(t) == te_m for st in v]
        key = f"cross_{tr_m}_to_{te_m}"
        if len(train) < 3 or not test:
            r[key] = {"skipped": f"train {len(train)} test {len(test)} confirmed examples"}
            continue
        try:
            m, _ = cuelib.fit_cue_model(spec, train, negs_tr, loo=False, neg_stride=stride, confirm=False)
        except ValueError as exc:
            r[key] = {"skipped": str(exc)}
            continue
        h, t, f, hr = run_test(spec, m, test, negs_te, refr)
        det = h / t if t else 0
        r[key] = {
            "train_examples": len(train),
            "hits": h,
            "tested": t,
            "det": round(det, 3),
            "fa": f,
            "bg_h": round(hr, 3),
            "fa_per_h": round(f / hr, 2) if hr else None,
            "prec_est": prec(det, len(test), trial_s_by_m[te_m], f, hr),
        }
    cuelib.clear_row_cache()
    r["seconds"] = round(time.time() - t0, 1)
    results[cue.value] = r
    print(cue.value, json.dumps(r), flush=True)
    Path(args.out).write_text(json.dumps({"trial_s": trial_s_by_m, "cues": results}, indent=1))
