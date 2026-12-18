# ruff: noqa
# Research script of lane m20/detector (2026-12-17); runs in a scratch torch venv (see ../detector.md), not part of the app.
"""Index every kept picture: session, trial, map, time, size, weak label from the timeline; and the split.

Split (chosen BEFORE any teacher ran, seed fixed): whole MAPS held out for the final score; the rest split by SESSION
into train / val."""

import json
import random
import sys
import zipfile
from pathlib import Path

D = Path(__file__).resolve().parents[1]
DATA = D / "data"
SEED = 20261217
N_TEST_MAPS = 7


def weak(items, start_ns):
    """(kind, t0_s, t1_s) intervals of the trial, seconds since its start."""
    out = []
    for it in items:
        if it.get("kind") == "interaction" and it.get("t0_ns") and it.get("t1_ns"):
            out.append((str(it.get("what")), (it["t0_ns"] - start_ns) / 1e9, (it["t1_ns"] - start_ns) / 1e9))
    return out


def main() -> int:
    import cv2
    import numpy as np

    rows = []
    for ev in sorted((DATA / "trial_pictures").glob("*.json")):
        sess = ev.stem
        tl_path = DATA / "trial_timeline" / f"{sess}.json"
        tl = json.loads(tl_path.read_text())["items"] if tl_path.exists() else []
        for item in json.loads(ev.read_text())["items"]:
            if not item.get("n") or not item.get("file"):
                continue
            zp = DATA / "trial_pictures" / sess / item["file"]
            ivs = weak(tl, int(item["start_ns"]))
            with zipfile.ZipFile(zp) as z:
                names = sorted(z.namelist())
                img = cv2.imdecode(np.frombuffer(z.read(names[0]), np.uint8), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            for nm in names:
                t = int(nm.split(".")[0]) / 1000.0
                lab = sorted({k for k, a, b in ivs if a + 0.3 <= t <= b - 0.3})
                rows.append(
                    {
                        "id": f"{sess}/{item['file']}/{nm}",
                        "session": sess,
                        "trial": int(item["trial"]),
                        "map": item.get("map_id") or "",
                        "t": t,
                        "w": w,
                        "h": h,
                        "weak": lab,
                    }
                )
    maps = sorted({r["map"] for r in rows if r["map"]})
    rng = random.Random(SEED)
    test_maps = set(rng.sample(maps, N_TEST_MAPS))
    sessions = sorted({r["session"] for r in rows if r["map"] not in test_maps})
    rng.shuffle(sessions)
    val_sessions = set(sessions[: max(1, len(sessions) // 6)])
    for r in rows:
        r["split"] = (
            "test" if r["map"] in test_maps or not r["map"] else ("val" if r["session"] in val_sessions else "train")
        )
    (D / "index.json").write_text(json.dumps(rows))
    from collections import Counter

    print("pictures", len(rows), "maps", len(maps))
    print("test maps", sorted(test_maps))
    print("split", Counter(r["split"] for r in rows))
    print("sizes", Counter((r["w"], r["h"]) for r in rows))
    print("weak", Counter(k for r in rows for k in r["weak"]))
    print("weak by split", Counter((r["split"], k) for r in rows for k in r["weak"]))
    print("test sessions", len({r["session"] for r in rows if r["split"] == "test"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
