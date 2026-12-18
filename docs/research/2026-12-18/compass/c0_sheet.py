# ruff: noqa
# Research script of lane m21/compass (2026-12-18). NOT app code. Sheets stay in scratch and are deleted at the end (R4).
"""Step 0 EYE sheets: sampled usable span frames and control frames of development trials.

uv run python c0_sheet.py sample <n_span> <n_ctrl> <out prefix> [--per 4] [--w 960]
    span frames: usable reads of CONFIRMED spans (no carried read of the slot, >= 6 hooked reads in a row,
    ended by unhook / death / the 135 s cap), at most 3 per span, spread over trials (round robin);
    control frames: random times inside the safe windows of the same trials, >= 15 s from every span and every
    teammate hook cue, own status healthy / injured, and all three teammate slots read healthy / injured there.
    Every frame: the 16:9 box, the HUD name column blacked out again, a label (index, s since the hook).
    A key file (index -> trial, time, slot) is written beside the sheets (scratch only).
uv run python c0_sheet.py one <session> <trial> <t_s> <out.jpg>   one masked frame at full 1280 width
"""

from __future__ import annotations

import sys

import common
import cv2
import numpy as np

from deadbymapper.learning.session import SessionData
from deadbymapper.perception.hud_reader import PortraitTracker


def confirmed(span: dict) -> bool:
    st = [r["s"][span["slot"]] for r in span["reads"] if "s" in r]
    if "carried" in st or span["end"] in ("carried", "downed", "empty"):
        return False
    run = best = 0
    for s in st:
        run = run + 1 if s == "hooked" else 0
        best = max(best, run)
    return best >= 6


def frame(session: str, t_abs_ns: int, hud: float, sd_cache: dict) -> np.ndarray | None:
    sd = sd_cache.get(session)
    if sd is None:
        for v in sd_cache.values():
            v.close()
        sd_cache.clear()
        sd = sd_cache[session] = SessionData(common.RECS / session)
    r = sd.frame_at(t_abs_ns)
    if r is None:
        return None
    return common.mask_names(common.box16x9(r[1]), hud)


def label(img, text, w):
    h0, w0 = img.shape[:2]
    img[: int(0.09 * h0), int(0.78 * w0) :] = 0  # top right: score feed and third-party overlays (a friend's name once)
    img = cv2.resize(img, (w, round(w * 9 / 16)), interpolation=cv2.INTER_AREA)
    cv2.rectangle(img, (0, 0), (len(text) * 9 + 6, 18), (0, 0, 0), -1)
    cv2.putText(img, text, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    return img


def sample(n_span: int, n_ctrl: int, prefix: str, per: int, w: int) -> None:
    common.gate()
    common.below_normal()
    rng = np.random.default_rng(7)
    sp = common.read_json(common.OUT / "split.json")
    files = sorted((common.OUT / "spans").glob("*.json"))
    docs = [common.read_json(f) for f in files if f.name[:17] in sp["dev"]]
    # span frames: round robin over trials
    pools = []
    for d in docs:
        cand = []
        for s in d["spans"]:
            if not confirmed(s):
                continue
            ok = [r for r in s["reads"] if r["ok"]]
            if ok:
                pick = [ok[i] for i in sorted(rng.choice(len(ok), size=min(3, len(ok)), replace=False))]
                cand += [(d, s, r) for r in pick]
        rng.shuffle(cand)
        if cand:
            pools.append(cand)
    rng.shuffle(pools)
    span_frames = []
    while len(span_frames) < n_span and any(pools):
        for p in pools:
            if p and len(span_frames) < n_span:
                span_frames.append(p.pop())
    # control frames
    ctrl = []
    tries = 0
    sd_cache: dict = {}
    while len(ctrl) < n_ctrl and tries < 20 * n_ctrl:
        tries += 1
        d = docs[int(rng.integers(len(docs)))]
        win = [(a, b) for a, b in d["windows"] if b - a > 30e9]
        if not win:
            continue
        a, b = win[int(rng.integers(len(win)))]
        t = int(rng.integers(a, b))
        rel = (t - d["start_ns"]) / 1e9
        if any(s["t0"] - 15 <= rel <= (s["t1"] or s["t0"]) + 15 for s in d["spans"]):
            continue
        if common.own_status_at(d["statuses"], t) not in common.OWN:
            continue
        common.gate()
        sd = sd_cache.get(d["session"]) or SessionData(common.RECS / d["session"])
        sd_cache.clear()
        sd_cache[d["session"]] = sd
        r = sd.frame_at(t)
        if r is None:
            continue
        box = common.box16x9(r[1])
        tr = PortraitTracker(hud_scale=d["hud"], learn_refs=False)
        st = [tr.read_slot(box, k, t).state for k in range(4)]
        if not all(x in common.OWN for x in st):
            continue
        ctrl.append((d, rel, common.mask_names(box, d["hud"])))
    # sheets
    tiles, key = [], []
    for i, (d, s, r) in enumerate(span_frames):
        common.gate()
        img = frame(d["session"], d["start_ns"] + int(r["t"] * 1e9), d["hud"], sd_cache)
        if img is None:
            continue
        key.append(
            {
                "i": f"S{i}",
                "session": d["session"],
                "trial": d["trial"],
                "t": r["t"],
                "slot": s["slot"],
                "since_hook": round(r["t"] - s["t0"], 1),
            }
        )
        tiles.append(label(img, f"S{i} +{r['t'] - s['t0']:.0f}s slot{s['slot']}", w))
    for j, (d, rel, img) in enumerate(ctrl):
        key.append({"i": f"C{j}", "session": d["session"], "trial": d["trial"], "t": round(rel, 2)})
        tiles.append(label(img, f"C{j}", w))
    for v in sd_cache.values():
        v.close()
    common.write_json(common.SCRATCH / "sheets" / f"{prefix}_key.json", key)
    order = list(range(len(tiles)))
    for k in range(0, len(order), per):
        grp = [tiles[i] for i in order[k : k + per]]
        while len(grp) < per:
            grp.append(np.zeros_like(tiles[0]))
        cols = 2
        rows = [np.hstack(grp[c : c + cols]) for c in range(0, per, cols)]
        out = common.SCRATCH / "sheets" / f"{prefix}_{k // per:02d}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(len(span_frames), "span frames,", len(ctrl), "control frames ->", (len(tiles) + per - 1) // per, "sheets")


def one(session: str, trial: int, t_s: float, out: str) -> None:
    common.gate()
    d = common.read_json(common.OUT / "spans" / f"{session}_t{trial:02d}.json")
    t = d["start_ns"] + int(t_s * 1e9)
    if not common.in_windows(d["windows"], t):
        print("outside the safe windows: refused")
        return
    img = frame(session, t, d["hud"], {})
    cv2.imwrite(out, img, [cv2.IMWRITE_JPEG_QUALITY, 92])


def strip(session: str, trial: int, t0: float, t1: float, step: float, out: str, w: int = 480) -> None:
    """Frames of one stretch (safe windows only), every ``step`` s, 4 per row."""
    common.gate()
    d = common.read_json(common.OUT / "spans" / f"{session}_t{trial:02d}.json")
    cache: dict = {}
    tiles = []
    t = t0
    while t <= t1:
        ta = d["start_ns"] + int(t * 1e9)
        if common.in_windows(d["windows"], ta):
            img = frame(session, ta, d["hud"], cache)
            if img is not None:
                tiles.append(label(img, f"{t:.1f}", w))
        t += step
    for v in cache.values():
        v.close()
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(
        out, np.vstack([np.hstack(tiles[k : k + 4]) for k in range(0, len(tiles), 4)]), [cv2.IMWRITE_JPEG_QUALITY, 88]
    )
    print(len(tiles), "tiles")


def main() -> int:
    if sys.argv[1] == "sample":
        per = int(sys.argv[sys.argv.index("--per") + 1]) if "--per" in sys.argv else 4
        w = int(sys.argv[sys.argv.index("--w") + 1]) if "--w" in sys.argv else 960
        sample(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], per, w)
    elif sys.argv[1] == "strip":
        strip(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]), sys.argv[7])
    elif sys.argv[1] == "one":
        one(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5])
    return 0


if __name__ == "__main__":
    sys.exit(main())
