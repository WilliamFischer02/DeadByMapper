"""B (second round): the people / object test of reader v2 on DEVELOPMENT material only (MEASURED). Research only.

    uv run python b4_people.py <v1 dev scan dir> <v1 no-power scan dir> <out json>

For every icon v1 accepted inside the development trials' windows (power .. +15 s: switches, EYE in round one) and for
the 9 false accepts v1 made outside them on development / no-power material (2 shirt frames, 5 piston frames, 2 frames
of a bright patch), the v2 features (``fill``, ``ring_spread``) are recomputed from the video. Kept: the two numbers
and a label per icon - no position, no picture.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import common
import cv2
import gates_common as v1
import gates_v2 as v2

from deadbymapper.learning.session import SessionData


def feats_at(session: str, a: int, ts_list: list[float], want) -> list[dict]:
    sd = SessionData(common.RECS / session)
    out = []
    try:
        for t in ts_list:
            r = sd.frame_at(a + int(t * 1e9))
            if r is None:
                continue
            box = v1.box16x9(r[1])
            for c in v1.candidates(box):
                if c.ok and want(t, c):
                    out.append({"fill": c.fill, "ring_spread": round(v2.ring_spread(box, c), 4)})
    finally:
        sd.close()
    return out


def main() -> int:
    dev, nop, out_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    common.below_normal()
    cv2.setNumThreads(2)
    res: dict = {"switch": [], "false": []}
    for p in sorted(dev.glob("*.json")):
        if common.game_running():
            print("GAME - stop")
            return 2
        d = json.loads(p.read_text(encoding="utf-8"))
        P = d["power_s"]
        ts = [f["t"] for f in d["frames"] if 0 <= f["t"] - P <= 15 and any(c["ok"] for c in f["c"])]
        res["switch"] += feats_at(d["session"], d["start_ns"], ts, lambda t, c: True)
        pre = [f["t"] for f in d["frames"] if f["t"] - P < -2 and any(c["ok"] for c in f["c"])]
        res["false"] += [
            {**x, "what": "pre-power"} for x in feats_at(d["session"], d["start_ns"], pre, lambda t, c: True)
        ]
        print(d["session"], len(ts), "window frames", len(pre), "pre frames", flush=True)
    for p in sorted(nop.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        ts = [f["t"] for f in d["frames"] if any(c["ok"] for c in f["c"])]
        if ts:
            what = "no power: " + d["session"]
            res["false"] += [{**x, "what": what} for x in feats_at(d["session"], d["start_ns"], ts, lambda t, c: True)]
    out_p.write_text(json.dumps(res), encoding="utf-8")
    for x in res["false"]:
        print(x)
    sw = sorted(x["ring_spread"] for x in res["switch"])
    fl = sorted(x["fill"] for x in res["switch"])
    q = lambda v: [round(v[int(len(v) * k)], 3) for k in (0.5, 0.9, 0.95, 0.98, 0.99)] + [round(v[-1], 3)]  # noqa: E731
    print(
        "switches",
        len(sw),
        "ring_spread p50/90/95/98/99/max",
        q(sw),
        "fill p1/2/5",
        [fl[int(len(fl) * k)] for k in (0.01, 0.02, 0.05)],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
