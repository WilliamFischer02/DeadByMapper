# ruff: noqa
# Research script of lane m21/hud (2026-12-18). NOT app code.
"""The bill check: re-run trial_timeline v6 extract on a COPY of a session with today's code; compare with the stored evidence."""

import os, sys, json, time, shutil

os.environ.setdefault("OMP_NUM_THREADS", "2")
from pathlib import Path
import cv2

cv2.setNumThreads(2)
from deadbymapper.learning.store import KnowledgeStore
from deadbymapper.learning.session import SessionData
from deadbymapper.learning.learner import LearnerContext
from deadbymapper.learning.learners.trial_timeline import TrialTimelineLearner

try:
    from deadbymapper.learning.learners.trial_timeline import portraits_legacy
except ImportError:
    portraits_legacy = lambda sid: "base"

sid = sys.argv[1]
S = Path(os.environ["HUD_SCRATCH"])
src = Path(os.environ["LOCALAPPDATA"]) / "DeadByMapper" / "recordings" / sid
dst = S / "rerun" / sid
if not dst.exists():
    shutil.copytree(src, dst)
store = KnowledgeStore(S / "user" / "knowledge")
sess = SessionData(dst)
ctx = LearnerContext(store=store)
t = time.perf_counter()
items = TrialTimelineLearner().extract(sess, ctx)
wall = time.perf_counter() - t
old = json.loads(
    (S / "user" / "knowledge" / "evidence" / "trial_timeline" / f"{sid}.json").read_text(encoding="utf-8")
)["items"]


def norm(xs):
    out = []
    for i in xs:
        i = dict(i)
        if i.get("kind") == "eval":
            i = {k: v for k, v in i.items() if k not in ("stats",)}
        out.append(json.dumps(i, sort_keys=True))
    return out


a, b = norm(items), norm(old)
same = a == b
(S / "out" / f"rerun_{os.environ.get('TAG', 'x')}_{sid}.json").write_text(json.dumps(norm(items)), encoding="utf-8")
print(
    json.dumps(
        {
            "session": sid,
            "legacy": portraits_legacy(sid),
            "wall_s": round(wall, 1),
            "items_new": len(items),
            "items_stored": len(old),
            "identical_except_eval_stats": same,
        }
    )
)
if not same:
    sa, sb = set(a), set(b)
    print("only new:", len(sa - sb), [x[:200] for x in list(sa - sb)[:5]])
    print("only stored:", len(sb - sa), [x[:200] for x in list(sb - sa)[:5]])

# Run once with PYTHONPATH=<merge base>/src TAG=base and once with this branch TAG=m21 (an interpreter that has the
# windows extra: OCR); compare out/rerun_base_<sid>.json with out/rerun_m21_<sid>.json, all items but "eval".
