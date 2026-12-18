# ruff: noqa
"""Run the audio_cues aggregate on a knowledge copy, time it, save the section (and optional profile)."""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "2"
import argparse
import cProfile
import ctypes
import json
import pstats
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--knowledge", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--profile", action="store_true")
ap.add_argument("--repo", required=True)
ap.add_argument("--exclude", nargs="*", default=[])
args = ap.parse_args()
sys.path.insert(0, str(Path(args.repo) / "src"))
k = ctypes.windll.kernel32
k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)
from deadbymapper.learning.learner import LearnerContext
from deadbymapper.learning.learners.audio_cues import AudioCuesLearner
from deadbymapper.learning.store import KnowledgeStore

store = KnowledgeStore(Path(args.knowledge))
ev = [e for e in store.evidence("audio_cues") if e["_session"] not in set(args.exclude)]
ln = AudioCuesLearner()
ctx = LearnerContext(store)
t0 = time.perf_counter()
if args.profile:
    pr = cProfile.Profile()
    pr.enable()
sec = ln.aggregate(ev, ctx)
dt = time.perf_counter() - t0
if args.profile:
    pr.disable()
    pstats.Stats(pr).sort_stats("cumulative").print_stats(40)
t1 = time.perf_counter()
met = ln.evaluate(ev, sec)
print(
    json.dumps(
        {
            "aggregate_s": round(dt, 2),
            "evaluate_s": round(time.perf_counter() - t1, 2),
            "items": len(ev),
            "sessions": len({e["_session"] for e in ev}),
        }
    )
)
Path(args.out).write_text(json.dumps({"section": sec, "metrics": met}, sort_keys=True, indent=1))
