"""Run the live perception pipeline over a recorded learn session and print what it saw.

    uv run python tools/perception_probe.py <session>                      # timeline + timings
    uv run python tools/perception_probe.py <session> --fps 8              # analyse 8 frames/s (default 15)
    uv run python tools/perception_probe.py <session> --from 240 --to 320  # a window (seconds)
    uv run python tools/perception_probe.py <session> --crops DIR          # debug crops of the HUD readers
    uv run python tools/perception_probe.py <session> --json out.json      # timeline items as JSON

Times are seconds since the session's first video frame. Output never contains raw OCR text except the
map title; debug crops never include the name column, name plates or the scoreboard (docs/FAIR_PLAY.md)
and are written only to the directory you pass (keep it outside the repo).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from deadbymapper.core.events import UserTrialControl  # noqa: E402

# Regions that can never show a player's name. NOT here on purpose: "progress_label" (it can read
# "BEING HEALED BY <name>") and "intro_map_title" (on lobby / tally screens that corner is the chat).
CROP_REGIONS = ("gen_counter", "perks", "match_result", "menu_button")


def _fmt(t_ns: int, t0: int) -> str:
    return f"{(t_ns - t0) / 1e9:7.1f}s"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--fps", type=float, default=15.0, help="analysis rate (frames per second of video)")
    ap.add_argument("--from", dest="t_from", type=float, default=None)
    ap.add_argument("--to", dest="t_to", type=float, default=None)
    ap.add_argument("--crops", type=Path, default=None, help="write debug crops here (outside the repo)")
    ap.add_argument("--crop-every", type=float, default=5.0, help="seconds between debug crop sets")
    ap.add_argument("--json", type=Path, default=None, help="write the timeline items here")
    ap.add_argument("--no-ocr", action="store_true", help="run without OCR (pure pixel features)")
    args = ap.parse_args()

    import cv2

    cv2.setNumThreads(1)
    from deadbymapper.learning.session import SessionData
    from deadbymapper.perception.hud_reader import slot_crop
    from deadbymapper.perception.ocr import NullOcr, best_backend
    from deadbymapper.perception.pipeline import PerceptionPipeline
    from deadbymapper.perception.timeline import run_frames
    from deadbymapper.world.map_registry import MapRegistry

    session = SessionData(args.session)
    if not session.has_video:
        print(f"no video in {args.session}", file=sys.stderr)
        return 2
    t0 = session.frames_index[0][2]
    hud = float(session.game_settings.get("HudScaleFactor", "100") or 100) / 100.0
    lang = session.game_settings.get("Language", "en") or "en"
    ocr = NullOcr() if args.no_ocr else best_backend("en-US" if lang == "en" else None)
    try:
        fov = float(session.game_settings.get("FieldOfView", "95") or 95)
    except ValueError:
        fov = 95.0
    pipeline = PerceptionPipeline(MapRegistry.load(), ocr, hud_scale=hud, hfov_deg=fov)
    lo = None if args.t_from is None else t0 + int(args.t_from * 1e9)
    hi = None if args.t_to is None else t0 + int(args.t_to * 1e9)

    crop_dir: Path | None = args.crops
    last_crop = [-(10**18)]
    decided: dict[str, tuple[int, str]] = {}  # layout group -> (when, model) it was decided (off 16:9)
    trial_starts: list[int] = []
    was_in_trial = [False]

    def dump(ts: int, r) -> None:  # debug crops (never the names: regions are whitelisted above)
        if r.in_trial and not was_in_trial[0]:
            trial_starts.append(ts)
        was_in_trial[0] = r.in_trial
        for g, a in pipeline.classifier.arbiters.items():
            if not a.reference and a.decided is not None and decided.get(g, (0, ""))[1] != a.decided:
                decided[g] = (ts, a.decided)
        if crop_dir is None or ts - last_crop[0] < args.crop_every * 1e9:
            return
        img = session.frame_at(ts)
        if img is None:
            return
        last_crop[0] = ts
        crop_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{(ts - t0) / 1e9:07.1f}_{r.reading.label}"
        for name in CROP_REGIONS:
            reg = pipeline.regions[name]
            if reg.never_ocr:
                continue
            cv2.imwrite(str(crop_dir / f"{stem}_{name}.png"), reg.crop(img[1]))
        cv2.imwrite(str(crop_dir / f"{stem}_own_portrait.png"), slot_crop(img[1], 0, pipeline.layout))

    print(f"session {session.id}: {session.duration_s:.0f} s, OCR backend: {ocr.name}, HUD scale {hud:.2f}")
    run = run_frames(session.iter_frames(lo, hi, every_s=1.0 / args.fps), pipeline, on_result=dump)
    session.close()

    # ---------------------------------------------------------------- report
    print(f"\nanalysed {run.frames} frames in {run.seconds:.1f} s ({run.frames / max(run.seconds, 1e-9):.0f} frames/s)")
    print("\n== screen states (held >= 2 readings)")
    for it in run.items:
        if it["kind"] == "state":
            print(f"  {_fmt(it['t_ns'], t0)}  {it['state']:<11} conf {it['conf']:.2f}")
    labels = Counter(lab for _t, lab, _c in run.readings)
    print("  per-frame labels: " + ", ".join(f"{k} {v}" for k, v in labels.most_common()))

    print("\n== trials")
    for it in run.items:
        if it["kind"] == "trial":
            dur = (it["end_ns"] - it["start_ns"]) / 1e9
            print(
                f"  #{it['index']}  {_fmt(it['start_ns'], t0)} -> {_fmt(it['end_ns'], t0)} ({dur:.0f} s)  "
                f"role {it['role']}  map {it['map_id']} ('{it['map_text']}', score {it['map_score']})  "
                f"outcome {it['outcome'] or '?'}"
            )
        elif it["kind"] == "trial_fragment":
            dur = (it["end_ns"] - it["start_ns"]) / 1e9
            print(f"  fragment {_fmt(it['start_ns'], t0)} -> {_fmt(it['end_ns'], t0)} ({dur:.0f} s): {it['why']}")
    print("\n== map title reads")
    for tr in run.title_reads:
        print(f"  {_fmt(tr['t_ns'], t0)}  '{tr['text']}' / '{tr['realm']}' -> {tr['map_id']} ({tr['score']})")
    starts = [it for it in run.items if it["kind"] == "state" and it["state"] == "intro"]
    trials = [it for it in run.items if it["kind"] == "trial" and it["map_id"]]
    if starts and run.title_reads:
        intro = starts[0]["t_ns"]
        good = [tr for tr in run.title_reads if trials and tr["map_id"] == trials[0]["map_id"]]
        if len(good) >= 2:
            print(f"  map identified (2nd agreeing read) {(good[1]['t_ns'] - intro) / 1e9:.1f} s after intro start")

    print("\n== generator counter (changes)")
    for it in run.items:
        if it["kind"] == "gen_counter":
            print(f"  {_fmt(it['t_ns'], t0)}  {it['remaining']} remaining")
    g = pipeline.gens
    print(
        f"  reads {g.reads}, unreadable {g.unreadable} ({100 * g.unreadable / max(g.reads, 1):.0f} %), "
        f"digit OCR calls {pipeline.digits.ocr_calls}, cached glyphs {len(pipeline.digits.templates)}"
    )

    print("\n== interactions")
    for it in run.items:
        if it["kind"] == "interaction":
            d = f" ({it['detail']})" if it.get("detail") else ""
            print(
                f"  {_fmt(it['t0_ns'], t0)} -> {_fmt(it['t1_ns'], t0)}  {it['what']}{d}  "
                f"{(it['t1_ns'] - it['t0_ns']) / 1e9:.1f} s"
            )

    print("\n== own status")
    for it in run.items:
        if it["kind"] == "status":
            hk = f" (hook {it['hook']})" if "hook" in it else ""
            print(f"  {_fmt(it['t_ns'], t0)}  {it['status']}{hk}  conf {it['conf']:.2f}")
    print("\n== trial cues (HUD)")
    for it in run.items:
        if it["kind"] == "cue":
            print(f"  {_fmt(it['t_ns'], t0)}  {it['cue']}  {it.get('detail', '')}")
    print("\n== visual terror-radius heart")
    for it in run.items:
        if it["kind"] == "terror":
            bpm = f"{it['bpm']:.0f} bpm" if it.get("bpm") else "bpm ?"
            lvl = f"glow {it['level']:.2f}" if it.get("level") else ""
            print(f"  {_fmt(it['t_ns'], t0)}  {'present' if it['present'] else 'absent '}  {bpm} {lvl}")

    if pipeline.flow is not None:
        print(f"\n== optical flow: {pipeline.flow.samples} MotionObserved samples (in-trial HUD frames)")

    if pipeline.layout_status:
        print(f"\n== {pipeline.layout_status}")
        for g, (ts, model) in decided.items():
            since = [x for x in trial_starts if x <= ts]
            rel = f", {(ts - since[-1]) / 1e9:.1f} s after the start of trial #{len(since) - 1}" if since else ""
            print(f"  {g} layout '{model}' decided at {_fmt(ts, t0)}{rel}")

    print("\n== recorded human marks (NOT detector output)")
    for e in session.events_of(UserTrialControl):
        print(f"  {_fmt(e.ts_ns, t0)}  manual trial {e.action}")

    print("\n== cost per call (ms)")
    for stage, (n, ms) in run.stage_ms.items():
        print(f"  {stage:<12} {n:6d} calls  {ms:6.2f} ms")
    print(f"  OCR: {run.ocr_calls} calls, mean {run.ocr_mean_ms:.1f} ms, max {run.ocr_max_ms:.1f} ms")
    total_ms = sum(n * ms for n, ms in run.stage_ms.values())
    span_s = (run.readings[-1][0] - run.readings[0][0]) / 1e9 if len(run.readings) > 1 else 1.0
    print(
        f"  pipeline total {total_ms / max(run.frames, 1):.2f} ms per analysed frame "
        f"(= {total_ms / max(span_s, 1e-9) / 10:.1f} % of one core over {span_s:.0f} s at {args.fps:g} fps; "
        "video decoding not included)"
    )
    for name, sel in (("in trial", ("intro", "in_match")), ("menus", ("menu", "lobby", "unknown", "tally"))):
        n_sel = sum(1 for _t, lab, _c in run.readings if lab in sel)
        if n_sel:
            print(f"  ({name}: {n_sel} frames)")

    if args.json:
        args.json.write_text(json.dumps(run.items, indent=1), encoding="utf-8")
        print(f"\nwrote {len(run.items)} items to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
