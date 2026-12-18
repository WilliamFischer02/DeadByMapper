# ruff: noqa
# Research script of lane m20/detector (2026-12-17); runs in a scratch torch venv (see ../detector.md), not part of the app.
"""Time and size of object_sightings per match, on COPIED sessions in the scratch user folder (DBM_USER_DIR).

usage (worktree env): DBM_USER_DIR=<scratch user> uv run python learner_bench.py <session> [<session> ...]"""

import json
import os
import sys
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

from types import SimpleNamespace  # noqa: E402

from deadbymapper.config.paths import knowledge_dir  # noqa: E402
from deadbymapper.learning.learner import LearnerContext  # noqa: E402
from deadbymapper.learning.learners.object_sightings import ObjectSightingsLearner  # noqa: E402
from deadbymapper.learning.store import KnowledgeStore  # noqa: E402


def private_mb() -> float:
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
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
                "PrivateUsage",
            )
        ]

    c = PMC()
    c.cb = ctypes.sizeof(c)
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return c.PrivateUsage / 1e6


def main() -> int:
    store = KnowledgeStore(knowledge_dir())
    ln = ObjectSightingsLearner()
    print("stamp", ln.input_stamp(store, sys.argv[1]))
    for sid in sys.argv[1:]:
        pics = store.evidence_doc("trial_pictures", sid)["items"]
        ctx = LearnerContext(store=store, session_evidence={"trial_pictures": pics})
        t0 = time.perf_counter()
        items = ln.extract(SimpleNamespace(id=sid), ctx)
        dt = time.perf_counter() - t0
        n = sum(int(e.get("n", 0)) for e in pics if e.get("kind") == "pictures")
        size = len(json.dumps({"learner": ln.name, "session": sid, "version": ln.version, "items": items}, indent=1))
        sight = [i for i in items if i["kind"] == "sighting"]
        print(
            f"{sid}: {n} pictures, {dt:.1f} s ({1000 * dt / max(1, n):.0f} ms/picture incl. decode), "
            f"{len(sight)} sightings, evidence {size / 1e3:.0f} kB, private {private_mb():.0f} MB"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
