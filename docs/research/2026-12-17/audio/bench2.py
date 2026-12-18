# ruff: noqa
"""Whole-trial bench, grouped by session, per machine, cross-machine, with a shifted-label control.

Trains the UNCHANGED audio_cues learner (fit only, held_out_quality False) on the evidence of the training sessions,
then runs every learned model (as if it published) over WHOLE held-out trials, replicating CueDetector's firing logic
on batch-scored steps (verified equal to the streaming detector on one trial with --verify), and matches published
cues to the HUD-derived moments exactly like tools/audio_cue_bench.py.

    --mode folds    K folds by session over all sessions with sound (each session tested once)
    --mode cross    train desktop -> test laptop trials, and train laptop -> test desktop trials
    --control       positives re-extracted from the full sound at label + U(20,60) s (sign random), tested against
                    the same shifted labels: must fall to chance
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "2"
import argparse
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--knowledge", required=True)
ap.add_argument("--recordings", required=True)
ap.add_argument("--repo", required=True)
ap.add_argument("--scratch", required=True)
ap.add_argument("--mode", choices=("folds", "cross"), default="folds")
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--control", action="store_true")
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--out", required=True)
ap.add_argument("--verify", action="store_true")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument(
    "--dense-neg", action="store_true", help="training negatives from the WHOLE trials of training sessions"
)
ap.add_argument("--chunk-s", type=float, default=30.0)
ap.add_argument(
    "--tune-thr",
    action="store_true",
    help="per cue threshold chosen by inner 5-fold whole-trial CV on the training sessions",
)
ap.add_argument("--target", type=float, default=0.85)
args = ap.parse_args()
sys.path.insert(0, str(Path(args.repo) / "src"))
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
os.environ["DBM_USER_DIR"] = str(Path(args.knowledge).parent)
import dataclasses

from deadbymapper.audio import cues as cuelib
from deadbymapper.audio.training import audio16k, cue_moments, trial_spans
from deadbymapper.core.events import MatchState, MatchStateChanged, TrialCue
from deadbymapper.learning.labels import manual_labels
from deadbymapper.learning.learner import LearnerContext
from deadbymapper.learning.learners.audio_cues import AudioCuesLearner, _Data
from deadbymapper.learning.session import SessionData
from deadbymapper.learning.store import KnowledgeStore

MATCH_SPECS = dict(cuelib.CUE_SPECS)  # matching always uses today's windows
if os.environ.get("HOOK_SEARCH"):
    lo_, hi_ = (float(v) for v in os.environ["HOOK_SEARCH"].split(","))
    cuelib.CUE_SPECS[TrialCue.SURVIVOR_HOOKED] = dataclasses.replace(
        cuelib.CUE_SPECS[TrialCue.SURVIVOR_HOOKED], search=(lo_, hi_)
    )
    print("hook search", cuelib.CUE_SPECS[TrialCue.SURVIVOR_HOOKED].search, flush=True)
SCR = Path(args.scratch)
SCR.mkdir(parents=True, exist_ok=True)
(SCR / "trials").mkdir(exist_ok=True)


def game_running() -> bool:
    out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout.lower()
    return "deadbydaylight-win64" in out


def guard():
    if game_running():
        print("GAME RUNNING - stopping", flush=True)
        sys.exit(3)


def machine(sid):
    return "desktop" if sid.startswith("2026-11") else "laptop"


know = KnowledgeStore(Path(args.knowledge))
evidence = know.evidence("audio_cues")
ev_sessions = sorted({e["_session"] for e in evidence})
rec = Path(args.recordings)


def timeline(sid):
    doc = know.evidence_doc("trial_timeline", sid) or {}
    return list(doc.get("items", [])) + manual_labels(know, sid)


def in_match_starts(session):
    out, prev = [], None
    for e in session.events_of(MatchStateChanged):
        if e.state == MatchState.IN_MATCH and prev != MatchState.IN_MATCH:
            out.append(e.ts_ns)
        prev = e.state
    return out


# ---------------------------------------------------------------- trials with full sound -> cached steps
def trial_cache(sid):
    """[(trial_no, s0, end, first_ns, steps_path, moments)] for one session; steps cached on disk."""
    meta_p = SCR / "trials" / f"{sid}.json"
    if meta_p.exists():
        return json.loads(meta_p.read_text())
    sdir = rec / sid
    out = {"sid": sid, "trials": [], "skipped": []}
    if not (sdir / "audio.idx").exists():
        out["skipped"].append("no sound")
        meta_p.write_text(json.dumps(out))
        return out
    session = SessionData(sdir)
    if not session.has_audio or not session.audio_game_only:
        out["skipped"].append("not game-only sound")
        meta_p.write_text(json.dumps(out))
        return out
    tl = timeline(sid)
    spans = trial_spans(session, tl)
    moments = cue_moments(tl, spans)
    starts = in_match_starts(session)
    for k, (a, b) in enumerate(spans):
        guard()
        s0 = min([t for t in starts if a - 30e9 <= t <= b] or [a])
        got = audio16k(session, int(s0 - 20e9), b)
        if got is None:
            out["skipped"].append(f"trial {k}: sound missing (starved)")
            continue
        y, first = got
        steps = cuelib.steps_of(y)
        p = SCR / "trials" / f"{sid}_{k}.npy"
        np.save(p, steps)
        ms = [
            {"cue": m.cue.value, "t_ns": m.t_ns, "conf": m.conf, "source": m.source}
            for m in moments
            if a <= m.t_ns <= b
        ]
        out["trials"].append(
            {
                "k": k,
                "s0": int(s0),
                "end": int(b),
                "first": int(first),
                "steps": p.name,
                "hours": (b - s0) / 3.6e12,
                "moments": ms,
            }
        )
    meta_p.write_text(json.dumps(out))
    return out


def step_ts(first, k):
    # step k is complete when frame 10k+9 is; frame j ends at sample 160 j + 1024, published at the end of its
    # 160-sample block -> sample 160 (10k + 16)
    return first + int((160 * (10 * k + 16)) * 1e9 / 16000)


def fire(models, steps, first, s0, thr=None, scores=None):
    """CueDetector._evaluate over batch scores: [(cue, ts, score)] that would publish (all models publish)."""
    pub = []
    for m in models:
        sc = scores[m.cue] if scores is not None else m.score_steps(steps)
        threshold = (thr or {}).get(m.cue, m.threshold)
        spec = cuelib.CUE_SPECS.get(m.cue)
        last_fire = last_guard = None
        for k in np.flatnonzero(np.nan_to_num(sc, nan=-np.inf) >= threshold):
            ts = step_ts(first, int(k) + m.pattern_steps - 1)  # scores index the pattern START
            too_soon = spec is not None and ts >= s0 and ts - s0 < spec.earliest_s * 1e9
            # before s0 the detector is inactive (hits recorded, not published), its clock still runs
            if too_soon:
                if last_guard is not None and ts - last_guard < m.refractory_s * 1e9:
                    continue
                last_guard = ts
                continue
            if last_fire is not None and ts - last_fire < m.refractory_s * 1e9:
                continue
            last_fire = ts
            if ts >= s0:
                pub.append((m.cue, ts, float(sc[k])))
    return pub


def match(pub, moments, trial_s0):
    rows = {}
    used = set()
    for cue in MATCH_SPECS:
        spec = MATCH_SPECS[cue]
        ms = [m for m in moments if m["cue"] == cue.value]
        hits, lags = 0, []
        for m in ms:
            lo = m["t_ns"] + int((spec.search[0] - 0.5) * 1e9)
            hi = m["t_ns"] + int((spec.search[1] + spec.pattern_s + 1.5) * 1e9)
            cand = [i for i, e in enumerate(pub) if e[0] == cue and lo <= e[1] <= hi and i not in used]
            if cand:
                used.add(cand[0])
                hits += 1
                lags.append((pub[cand[0]][1] - m["t_ns"]) / 1e9)
        fas = [e for i, e in enumerate(pub) if e[0] == cue and i not in used]
        rows.setdefault("_pub", [])
        rows[cue.value] = {
            "labels": len(ms),
            "hits": hits,
            "false": len(fas),
            "lags": lags,
            "false_at_s": [round((e[1] - trial_s0) / 1e9, 1) for e in fas],
            "false_scores": [round(e[2], 3) for e in fas],
        }
    rows["_pub"] = [[e[0].value, int(e[1]), round(e[2], 3), i in used] for i, e in enumerate(pub)]
    return rows


# ---------------------------------------------------------------- control: shifted positives from full sound
rng = np.random.default_rng(args.seed)
SHIFT = {}


def shift_for(sid, t_ns):
    key = (sid, t_ns)
    if key not in SHIFT:
        SHIFT[key] = int(rng.choice([-1, 1]) * rng.uniform(20, 60) * 1e9)
    return SHIFT[key]


def shifted_positives(sid):
    """PositiveExamples at label + shift, from the session's full sound (None when there is none)."""
    sdir = rec / sid
    if not (sdir / "audio.idx").exists():
        return None
    session = SessionData(sdir)
    tl = timeline(sid)
    spans = trial_spans(session, tl)
    out = []
    for m in cue_moments(tl, spans):
        spec = cuelib.CUE_SPECS.get(m.cue)
        if spec is None:
            continue
        t = m.t_ns + shift_for(sid, m.t_ns)
        if not any(a <= t <= b for a, b in spans):
            continue
        lo, hi = spec.snippet_window()
        got = audio16k(session, t + int(lo * 1e9), t + int(hi * 1e9))
        if got is None:
            continue
        y, first = got
        trusted = m.source == "manual" or m.conf >= 0.8
        out.append((m.cue, cuelib.PositiveExample(cuelib.steps_of(y), (t - first) / 1e9 / cuelib.STEP_S, sid, trusted)))
    return out


# ---------------------------------------------------------------- training
learner = AudioCuesLearner()
learner.held_out_quality = False
full = learner._load(evidence, LearnerContext(know))  # steps of every snippet (cached per session)
learner._cache = None


def subset(train_sessions, shifted=None):
    ts = set(train_sessions)
    pos = {c: [pe for pe in v if pe.session in ts] for c, v in full.positives.items()}
    if shifted is not None:
        pos = {}
        for sid in train_sessions:
            for cue, pe in shifted.get(sid) or []:
                pos.setdefault(cue, []).append(pe)
    nb = {s: v for s, v in full.negatives_by_session.items() if s in ts}
    if args.dense_neg:
        for sid in train_sessions:
            c = caches.get(sid)
            if not c or not c["trials"]:
                continue  # no full sound: its snippets stay
            chunks = []
            for tr in c["trials"]:
                st = np.load(SCR / "trials" / tr["steps"])
                ok = np.ones(st.shape[0], bool)
                k0 = int((tr["s0"] - tr["first"]) / 1e8)  # nothing before IN_MATCH
                ok[: max(k0, 0)] = False
                for m in tr["moments"]:  # +-15 s around every labelled moment of any cue (sacrifice leads by 14 s)
                    k = int((m["t_ns"] - tr["first"]) / 1e8)
                    ok[max(k - 180, 0) : k + 100] = False
                L = int(args.chunk_s * 10)
                k = 0
                while k < st.shape[0]:
                    if not ok[k]:
                        k += 1
                        continue
                    e = k
                    while e < st.shape[0] and ok[e] and e - k < L:
                        e += 1
                    if e - k >= 60:
                        chunks.append(st[k:e])
                    k = e
            nb[sid] = chunks
    negs = [st for s in sorted(nb, key=lambda s: ev_sessions.index(s)) for st in nb[s]]
    trial_s = sum(float(e.get("trial_s", 0)) for e in evidence if e.get("kind") == "summary" and e["_session"] in ts)
    return _Data({c: v for c, v in pos.items() if v}, negs, nb, 0.0, 0, trial_s)


class _Store(KnowledgeStore):
    pass


def train(train_sessions, shifted=None):
    guard()
    data = subset(train_sessions, shifted)
    store = KnowledgeStore(SCR / "store")
    ln = AudioCuesLearner()
    ln.held_out_quality = False
    ln._load = lambda ev, ctx, data=data: data  # the training subset, already loaded
    sec = ln.aggregate([], LearnerContext(store))
    models = cuelib.models_from_knowledge(sec, store.section_dir(cuelib.SECTION))
    for m in models:
        m.publish = True
    return models, {c: v.get("examples") for c, v in sec.get("cues", {}).items()}


# ---------------------------------------------------------------- run
sessions = [s for s in ev_sessions if (rec / s / "audio.idx").exists()]
if args.limit:
    sessions = sessions[: args.limit]
caches = {}
for sid in sessions:
    caches[sid] = trial_cache(sid)
    print("trials", sid, len(caches[sid]["trials"]), caches[sid]["skipped"], flush=True)
tested = [s for s in sessions if caches[s]["trials"]]
shifted = None
if args.control:
    shifted = {}
    for sid in ev_sessions:
        guard()
        shifted[sid] = shifted_positives(sid)
    print("shifted positives", sum(len(v or []) for v in shifted.values()), flush=True)

if args.mode == "folds":
    order = list(tested)
    rng2 = np.random.default_rng(args.seed + 1)
    rng2.shuffle(order)
    folds = [order[i :: args.k] for i in range(args.k)]
    plans = [(f"fold{i}", [s for s in ev_sessions if s not in set(f)], f) for i, f in enumerate(folds)]
else:
    plans = [
        (
            "desktop->laptop",
            [s for s in ev_sessions if machine(s) == "desktop"],
            [s for s in tested if machine(s) == "laptop"],
        ),
        (
            "laptop->desktop",
            [s for s in ev_sessions if machine(s) == "laptop"],
            [s for s in tested if machine(s) == "desktop"],
        ),
    ]

if args.verify:  # batch firing == streaming detector on the first tested trial
    sid = tested[0]
    tr = caches[sid]["trials"][0]
    models, _ = train([s for s in ev_sessions if s != sid])
    steps = np.load(SCR / "trials" / tr["steps"])
    pub_b = fire(models, steps, tr["first"], tr["s0"])
    session = SessionData(rec / sid)
    y, first = audio16k(session, tr["s0"] - int(20e9), tr["end"])
    pub_s = []
    det = cuelib.CueDetector(models, publish=pub_s.append, active=False)
    for i in range(0, len(y), 160):
        ts = first + int((i + 160) * 1e9 / 16000)
        if not det.active and ts >= tr["s0"]:
            det.active = True
            det.trial_started(tr["s0"])
        det.feed(y[i : i + 160], ts)
    a = [(c.value, t) for c, t, _ in pub_b]
    b = [(e.cue.value, e.ts_ns) for e in pub_s]
    print("verify batch", len(a), "stream", len(b), "equal", a == b, a[:5], b[:5], flush=True)

GRID = np.round(np.arange(0.5, 3.01, 0.1), 2)


def tune(train_s):
    """inner 5-fold CV over the training sessions with sound: per cue, the lowest threshold whose inner prec-est >= target"""
    inner = [s for s in train_s if s in caches and caches[s]["trials"]]
    rng3 = np.random.default_rng(99)
    rng3.shuffle(inner)
    folds_i = [inner[i::5] for i in range(5)]
    tally = {}  # (cue, thr) -> [labels, hits, false]
    hours = 0.0
    for fi in folds_i:
        mods, _ = train([s for s in train_s if s not in set(fi)])
        for sid in fi:
            for tr in caches[sid]["trials"]:
                guard()
                steps = np.load(SCR / "trials" / tr["steps"])
                sc = {m.cue: m.score_steps(steps) for m in mods}
                hours += tr["hours"]
                for t in GRID:
                    pub = fire(mods, steps, tr["first"], tr["s0"], {m.cue: float(t) for m in mods}, sc)
                    rows = match(pub, tr["moments"], tr["s0"])
                    for m in mods:
                        row = rows[m.cue.value]
                        v = tally.setdefault((m.cue, float(t)), [0, 0, 0])
                        v[0] += row["labels"]
                        v[1] += row["hits"]
                        v[2] += row["false"]
    out = {}
    for cue in cuelib.CUE_SPECS:
        for t in GRID:
            v = tally.get((cue, float(t)))
            if not v or not v[0]:
                continue
            det = v[1] / v[0]
            tp = det * v[0] / hours
            hi = (v[2] + 3) / hours
            if det >= 0.5 and tp / (tp + hi) >= args.target:
                out[cue] = float(t)
                break
    return out, {f"{c.value}@{t}": v for (c, t), v in tally.items()}


results = []
tuned_log = {}
for name, train_s, test_s in plans:
    t0 = time.time()
    models, ex = train(train_s, shifted)
    thr = None
    if args.tune_thr:
        thr, _tal = tune(train_s)
        tuned_log[name] = {c.value: t for c, t in thr.items()}
        print(
            name,
            "tuned thresholds",
            tuned_log[name],
            "learned",
            {m.cue.value: round(m.threshold, 2) for m in models},
            flush=True,
        )
    for sid in test_s:
        for tr in caches[sid]["trials"]:
            guard()
            steps = np.load(SCR / "trials" / tr["steps"])
            pub = fire(models, steps, tr["first"], tr["s0"], thr)
            moments = tr["moments"]
            if args.control:
                moments = [{**m, "t_ns": m["t_ns"] + shift_for(sid, m["t_ns"])} for m in moments]
                moments = [m for m in moments if tr["s0"] <= m["t_ns"] <= tr["end"]]
            results.append(
                {
                    "plan": name,
                    "sid": sid,
                    "machine": machine(sid),
                    "trial": tr["k"],
                    "hours": tr["hours"],
                    "rows": match(pub, moments, tr["s0"]),
                }
            )
    print(
        name,
        "train sessions",
        len(train_s),
        "examples",
        ex,
        "tested",
        len(test_s),
        f"{time.time() - t0:.0f}s",
        flush=True,
    )
    Path(args.out).write_text(json.dumps(results))


# summary
def summarise(rows, label):
    h = sum(r["hours"] for r in rows)
    print(f"\n{label}: {len(rows)} trials, {h:.2f} trial-hours")
    print("cue                   labels hits  det   false FA/trial-h  precision")
    for cue in cuelib.CUE_SPECS:
        L = sum(r["rows"][cue.value]["labels"] for r in rows)
        H = sum(r["rows"][cue.value]["hits"] for r in rows)
        F = sum(r["rows"][cue.value]["false"] for r in rows)
        det = H / L if L else float("nan")
        prec = H / (H + F) if H + F else float("nan")
        print(f"{cue.value:<22}{L:6d}{H:5d}  {det:4.0%}  {F:5d}  {F / h if h else 0:8.1f}   {prec:5.0%}")


for name in dict.fromkeys(r["plan"] for r in results) if args.mode == "cross" else []:
    summarise([r for r in results if r["plan"] == name], name)
if args.mode == "folds":
    for m in ("desktop", "laptop"):
        summarise([r for r in results if r["machine"] == m], f"folds, test on {m}")
    summarise(results, "folds, all")
