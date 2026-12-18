# ruff: noqa
"""Run the audio_cues aggregate on a knowledge copy, time it, save the section (and optional profile)."""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "2"
import argparse, cProfile, json, pstats, sys, time, ctypes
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
from deadbymapper.learning.store import KnowledgeStore
from deadbymapper.learning.learner import LearnerContext
from deadbymapper.learning.learners.audio_cues import AudioCuesLearner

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


class PMC(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
        (n, ctypes.c_size_t)
        for n in (
            "PeakWorkingSetSize",
            "WorkingSetSize",
            "QuotaPeakPagedPoolUsage",
            "QuotaPagedPoolUsage",
            "QuotaPeakNonPagedPoolUsage",
            "QuotaNonPagedPoolUsage",
            "PagefileUsage",
            "PeakPagefileUsage",
        )
    ]


pmc = PMC()
pmc.cb = ctypes.sizeof(PMC)
_k = ctypes.windll.kernel32
_k.GetCurrentProcess.restype = ctypes.c_void_p
_k.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
_k.K32GetProcessMemoryInfo(_k.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
print(
    json.dumps(
        {"peak_private_mb": round(pmc.PeakPagefileUsage / 1e6), "peak_ws_mb": round(pmc.PeakWorkingSetSize / 1e6)}
    )
)
Path(args.out).write_text(json.dumps({"section": sec, "metrics": met}, sort_keys=True, indent=1))
