# ruff: noqa
# Research script of lane m20/detector (2026-12-17, round 2), runs in the worktree env (the app's own code), not shipped.
"""object_sightings on the graphics card over EVERY kept trial of a COPIED knowledge folder (DBM_USER_DIR), with the
video memory it holds (nvidia-smi: loaded, during a simulated pause, after the session) and the total time.

usage: DBM_USER_DIR=<scratch user> uv run python gpu_run.py <out dir> [--pause-session <id>] [--cpu]"""

import json
import os
import subprocess
import sys
import threading
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from deadbymapper.config.paths import knowledge_dir  # noqa: E402
from deadbymapper.learning.learner import LearnerContext  # noqa: E402
from deadbymapper.learning.learners import object_sightings as osl  # noqa: E402
from deadbymapper.learning.store import KnowledgeStore  # noqa: E402


def vram_mib() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True
    ).stdout
    return int(out.strip().splitlines()[0])


class Peak:
    def __init__(self) -> None:
        self.peak, self.stop = 0, False
        threading.Thread(target=self.run, daemon=True).start()

    def run(self) -> None:
        while not self.stop:
            self.peak = max(self.peak, vram_mib())
            time.sleep(1.0)


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    pause_sid = sys.argv[sys.argv.index("--pause-session") + 1] if "--pause-session" in sys.argv else ""
    store = KnowledgeStore(knowledge_dir())
    ln = osl.ObjectSightingsLearner()
    ln.use_gpu = "--cpu" not in sys.argv
    base = vram_mib()
    print(f"stamp {ln.input_stamp(store, '')}  vram before {base} MiB", flush=True)
    sids = sorted(p.stem for p in (knowledge_dir() / "evidence" / "trial_pictures").glob("*.json"))
    if "--only" in sys.argv:
        sids = [sys.argv[sys.argv.index("--only") + 1]]
    peak = Peak()
    total_t, total_n, rows = 0.0, 0, []
    for sid in sids:
        if (out / f"{sid}.json").exists():
            continue
        pics = store.evidence_doc("trial_pictures", sid)["items"]
        n = sum(int(e.get("n", 0)) for e in pics if e.get("kind") == "pictures")
        if not n:
            continue
        calls = {"n": 0}
        pause_log: dict = {}

        def wait() -> None:
            # the worker's gate blocks in the FIRST wait of a checkpoint (the one the learner runs on its helper thread)
            if threading.current_thread().name != "sightings-wait":
                return
            calls["n"] += 1
            if sid == pause_sid and calls["n"] == 3:  # a trial begins: the worker pauses
                pause_log["before"] = vram_mib()
                time.sleep(4.0)
                pause_log["during_4s"] = vram_mib()
                time.sleep(4.0)
                pause_log["during_8s"] = vram_mib()

        ctx = LearnerContext(store=store, session_evidence={"trial_pictures": pics}, wait=wait)
        t0 = time.perf_counter()
        items = ln.extract(SimpleNamespace(id=sid), ctx)
        dt = time.perf_counter() - t0
        after = vram_mib()
        scans = [i for i in items if i["kind"] == "scan"]
        (out / f"{sid}.json").write_text(json.dumps({"session": sid, "items": items}), encoding="utf-8")
        total_t += dt
        total_n += n
        row = {
            "session": sid,
            "pictures": n,
            "s": round(dt, 1),
            "sightings": sum(s["sightings"] for s in scans),
            "trials": len(scans),
            "provider": scans[0].get("provider") if scans else "",
            "vram_after": after,
            **({"pause": pause_log} if pause_log else {}),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    peak.stop = True
    summary = {"sessions": len(rows), "pictures": total_n, "seconds": round(total_t, 1), "vram_base": base,
               "vram_peak": peak.peak, "vram_end": vram_mib()}
    print(json.dumps(summary), flush=True)
    (out / "_summary.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
