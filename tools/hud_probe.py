"""Draw every HUD region box - and what each reader reads there - for every candidate HUD layout, side
by side, over frames of a learn session or over a still. The one-look check of a new resolution /
aspect ratio / HUD scale (docs/MAP_DETECTION.md "Other aspect ratios").

    uv run python tools/hud_probe.py <session dir> --out <dir outside the repo>
    uv run python tools/hud_probe.py <session dir> --out <dir> --at 41.5,96,130   # these seconds
    uv run python tools/hud_probe.py <screenshot.png> --out <dir> --hud 100
    uv run python tools/hud_probe.py <session dir> --out <dir> --model height,box  # only these models

Session mode first runs the screen classifier (every candidate layout, cheap features + 1 Hz text
anchors) over the whole session at ``--scan-fps`` and prints the layout decision it reaches; then it
picks up to ``--per-label`` frames of each screen kind (loading, intro, in-match, menu, lobby, tally)
unless ``--at`` names the seconds. For each picked frame one PNG holds one panel per model: the frame
with that model's boxes, and under it what the readers read through those boxes.

Privacy (docs/FAIR_PLAY.md): regions marked ``never_ocr`` (other players' names, the own name plate) are
BLACKED OUT in every panel under every candidate layout before anything is drawn; nothing is OCR'd
there. Raw OCR text is never printed - only whitelisted words, a matched map's own name, digits. The
PNGs contain game frames: they go only to the ``--out`` folder you give, which must be outside the repo.
They are NOT name-safe: lobby and tally screens show other players' names in places no region covers
(plates, the scoreboard). Record the probe session in a Custom Game with bots, look at the PNGs on this
PC only, and never share or commit them.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

COLOURS = {  # BGR per region group
    "text": (255, 200, 0),
    "hud": (0, 220, 255),
    "screen": (160, 160, 160),
    "names": (0, 0, 255),
}
TEXT_REGIONS = ("menu_button", "menu_back", "tally_buttons", "match_result")
PANEL_W = 800
LABEL_ORDER = ("loading", "intro", "in_match", "menu", "lobby", "tally", "unknown")


def _group(name: str, region) -> str:
    if region.never_ocr:
        return "names"
    if region.scope == "screen":
        return "screen"
    if name in (*TEXT_REGIONS, "intro_map_title", "menu_map_title", "match_details_hint", "progress_label"):
        return "text"
    return "hud"


def read_under(img: np.ndarray, layout, regs: dict, spotter, strings, registry, ocr) -> list[str]:
    """What each reader reads through this layout's boxes (privacy-safe strings only)."""
    from deadbymapper.perception.digits import GlyphDigitReader
    from deadbymapper.perception.hud_reader import (
        classify_slot,
        collapse_bar_score,
        light_fraction,
        portraits_legacy,
        slot_crop,
    )
    from deadbymapper.perception.map_title import split_title
    from deadbymapper.perception.prompt_reader import progress_bar_score
    from deadbymapper.perception.screen_features import (
        analysis_gray,
        letterbox_score,
        loading_bar_score,
        perk_cluster_score,
    )

    g = analysis_gray(img)
    out = [
        f"loading bar {loading_bar_score(g, regs['loading_bar']):.2f} (>= 0.75 on a loading screen)",
        f"perk diamonds {perk_cluster_score(img, layout):.2f} (>= 0.35 on the trial HUD)",
        f"letterbox {letterbox_score(g):.0f} (intro, layout-free)",
    ]
    d = GlyphDigitReader(ocr).read(regs["gen_counter"].crop(img))
    gi = light_fraction(regs["gen_icon"].crop(img))
    gt = light_fraction(regs["gates_icon"].crop(img))
    digit = d.value if d.value is not None else "-"
    out.append(f"gen counter digit {digit} ({d.source}); icons gen {gi:.2f} gates {gt:.2f}")
    legacy = portraits_legacy()  # the switch (hud_reader.PORTRAITS_M21_LIVE): the reader the app ships
    states = [classify_slot(slot_crop(img, k, layout), legacy=legacy).state for k in range(4)]
    out.append(f"portraits ({'v6' if legacy else 'm21'} reader) " + " / ".join(states))
    bar, collapse = progress_bar_score(img, layout), collapse_bar_score(regs["collapse_bar"].crop(img))
    out.append(f"progress bar {bar:.2f}; collapse bar {collapse:.2f}")
    if spotter.available:
        words = []
        for name in TEXT_REGIONS:
            words += [f"{name}:{w}" for w in spotter.phrases(img, regs[name], strings.screen_vocab(name))]
        out.append("words " + (", ".join(words) if words else "-"))
        label = spotter.phrases(img, regs["progress_label"], strings.progress_vocab, binarize_fallback=True)
        out.append("action label " + (", ".join(label) if label else "-"))
        title, _realm = split_title(spotter.lines(img, regs["intro_map_title"]))
        m = registry.match_title(title) if title else []
        out.append(f"title -> {registry.get(m[0].map_id).name} ({m[0].score:.0f})" if m else "title -> -")
    return out


def panel(img: np.ndarray, layout, regs: dict, masks: list, lines: list[str]) -> np.ndarray:
    import cv2

    h, w = img.shape[:2]
    view = img.copy()
    for r in masks:  # names: blacked out under EVERY candidate before anything else
        x, y, cw, ch = r.to_pixels(w, h)
        view[y : y + ch, x : x + cw] = 0
    s = PANEL_W / w
    view = cv2.resize(view, (PANEL_W, round(h * s)), interpolation=cv2.INTER_AREA)
    for name, r in regs.items():
        x, y, cw, ch = (round(v * s) for v in r.to_pixels(w, h))
        col = COLOURS[_group(name, r)]
        cv2.rectangle(view, (x, y), (x + cw, y + ch), col, 1)
        cv2.putText(view, name, (x + 2, y + 10), cv2.FONT_HERSHEY_PLAIN, 0.7, col, 1, cv2.LINE_AA)
    strip = np.zeros((18 * (len(lines) + 1) + 6, PANEL_W, 3), np.uint8)
    cv2.putText(strip, f"model '{layout.model}'", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    for k, line in enumerate(lines):
        cv2.putText(strip, line, (6, 34 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
    return np.vstack([view, strip])


def compose(panels: list[np.ndarray]) -> np.ndarray:
    h = max(p.shape[0] for p in panels)
    padded = [np.vstack([p, np.zeros((h - p.shape[0], p.shape[1], 3), np.uint8)]) for p in panels]
    rows = [np.hstack(padded[i : i + 2]) for i in range(0, len(padded), 2)]
    if len(rows) > 1 and rows[-1].shape[1] < rows[0].shape[1]:
        rows[-1] = np.hstack([rows[-1], np.zeros((h, rows[0].shape[1] - rows[-1].shape[1], 3), np.uint8)])
    return np.vstack(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="a learn session folder or an image file")
    ap.add_argument("--out", type=Path, required=True, help="folder for the PNGs (outside the repo)")
    ap.add_argument("--model", default="", help="comma-separated models to draw (default: every candidate)")
    ap.add_argument("--at", default="", help="comma-separated seconds since the session's first frame")
    ap.add_argument("--per-label", type=int, default=2, help="frames per screen kind (session mode)")
    ap.add_argument("--scan-fps", type=float, default=2.0, help="classifier scan rate (session mode)")
    ap.add_argument("--hud", type=float, default=None, help="HUD scale in %% (default: the session's, else 100)")
    ap.add_argument("--client", default="", help="game client size WxH (default: the session's, else the frame)")
    ap.add_argument("--no-ocr", action="store_true")
    args = ap.parse_args()

    out = args.out.resolve()
    if out == ROOT or ROOT in out.parents:
        print("--out must be outside the repo (the PNGs contain game frames)", file=sys.stderr)
        return 2
    import cv2

    cv2.setNumThreads(2)
    from deadbymapper.capture.regions import candidate_layouts, load_regions, union_region
    from deadbymapper.perception.ocr import NullOcr, best_backend
    from deadbymapper.perception.screen_text import TextSpotter, load_ui_strings
    from deadbymapper.perception.state_classifier import ScreenClassifier
    from deadbymapper.world.map_registry import MapRegistry

    session = None
    gs: dict[str, str] = {}
    if args.source.is_dir():
        from deadbymapper.learning.session import SessionData

        session = SessionData(args.source)
        if not session.has_video:
            print(f"no video in {args.source}", file=sys.stderr)
            return 2
        gs = session.game_settings
        first = session.read_frame(0)
    else:
        first = cv2.imread(str(args.source))
    if first is None:
        print(f"cannot read a frame from {args.source}", file=sys.stderr)
        return 2
    fh, fw = first.shape[:2]
    hud = (args.hud if args.hud is not None else float(gs.get("HudScaleFactor", "100") or 100)) / 100.0
    if args.client:
        cw, ch = (int(v) for v in args.client.lower().split("x"))
    else:
        try:
            cw, ch = int(gs["ResolutionSizeX"]), int(gs["ResolutionSizeY"])
            if abs(cw / ch - fw / fh) > 0.02:  # the ini resolution is not what was captured
                cw, ch = fw, fh
        except (KeyError, ValueError):
            cw, ch = fw, fh
    cands = candidate_layouts(cw, ch, hud)
    if args.model:
        want = [m.strip() for m in args.model.split(",") if m.strip()]
        cands = [c for c in cands if c.model in want] or cands
    base = load_regions()
    per_model = {c.model: c.regions(base) for c in cands}
    all_cands = candidate_layouts(cw, ch, hud)
    masks = [union_region([c.region(r) for c in all_cands]) for r in base.values() if r.never_ocr]
    lang = gs.get("Language", "en") or "en"
    ocr = NullOcr() if args.no_ocr else best_backend("en-US" if lang.startswith("en") else None)
    spotter = TextSpotter(ocr)
    strings = load_ui_strings("en")
    registry = MapRegistry.load()
    print(
        f"{args.source.name}: frames {fw}x{fh}, client {cw}x{ch}, HUD {hud * 100:.0f} %, "
        f"candidates {', '.join(c.model for c in all_cands)}, OCR {ocr.name}"
    )

    picks: list[tuple[str, int, np.ndarray]] = []  # (stem, ts, image)
    if session is None:
        clf = ScreenClassifier(spotter=spotter, hud_scale=hud, store_factory=lambda w, h: (None, (cw, ch)))
        r = clf.read(first, 0)
        print(f"screen: {r.label} ({r.reason}); {clf.layout_status()}")
        picks.append((f"{args.source.stem}_{r.label}", 0, first))
    else:
        t0 = session.frames_index[0][2]
        if args.at:
            for sec in (float(v) for v in args.at.split(",") if v.strip()):
                got = session.frame_at(t0 + int(sec * 1e9))
                if got is not None:
                    picks.append((f"{sec:07.1f}s", got[0], got[1]))
        else:
            clf = ScreenClassifier(spotter=spotter, hud_scale=hud, store_factory=lambda w, h: (None, (cw, ch)))
            seen: dict[str, list[int]] = defaultdict(list)
            labels: Counter[str] = Counter()
            for ts, img in session.iter_frames(every_s=1.0 / args.scan_fps):
                lab = clf.read(img, ts).label
                labels[lab] += 1
                seen[lab].append(ts)
            print("scan: " + ", ".join(f"{k} {v}" for k, v in labels.most_common()))
            print(clf.layout_status())
            for lab in LABEL_ORDER:
                ts_list = seen.get(lab, [])
                if not ts_list:
                    continue
                n = min(args.per_label, len(ts_list))
                for k in np.linspace(0, len(ts_list) - 1, n + 2)[1:-1].round().astype(int):
                    got = session.frame_at(ts_list[k])
                    if got is not None:
                        picks.append((f"{(got[0] - t0) / 1e9:07.1f}s_{lab}", got[0], got[1]))
    out.mkdir(parents=True, exist_ok=True)
    tally: dict[str, Counter[str]] = {c.model: Counter() for c in cands}
    for stem, _ts, img in picks:
        panels = []
        for c in cands:
            lines = read_under(img, c, per_model[c.model], spotter, strings, registry, ocr)
            for line in lines:
                if line.startswith("perk diamonds") and float(line.split()[2]) >= 0.35:
                    tally[c.model]["perks"] += 1
                if line.startswith("loading bar") and float(line.split()[2]) >= 0.75:
                    tally[c.model]["loading bar"] += 1
                if line.startswith("gen counter digit") and line.split()[3] != "-":
                    tally[c.model]["gen digit"] += 1
                if line.startswith("words ") and line != "words -":
                    tally[c.model]["words"] += 1
                if line.startswith("title -> ") and line != "title -> -":
                    tally[c.model]["title"] += 1
            panels.append(panel(img, c, per_model[c.model], masks, lines))
        path = out / f"{stem}.png"
        cv2.imwrite(str(path), compose(panels))
        print(f"  wrote {path}")
    print("\nwhat read, per model (picked frames):")
    for m, cnt in tally.items():
        print(f"  {m:<8} " + (", ".join(f"{k} {v}" for k, v in sorted(cnt.items())) or "nothing"))
    if session is not None:
        session.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
