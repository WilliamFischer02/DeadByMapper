"""Replay a RECORDED trial through the Localizer, as fast as possible (no video, no Qt) and print what
the pane would have shown.

    uv run python tools/replay_localizer.py <session dir or id> [--dpc 0.10172 --rel-sigma 0.069]
                                            [--map <map id>] [--trial N] [--wall-first] [--live]

Feeds the session's own Tick / KeyEvent / MouseDelta / MouseButton / InputFocusChanged / MotionObserved
events, and the trial facts the live app had: MatchStateChanged / MapIdentified / InteractionObserved /
PlayerStatusObserved / ObjectSighted / UserMark / HeadingAnchorObserved. Sessions recorded before the
live detectors existed have none of those: then the trial windows, map, interactions and statuses come
from the knowledge folder's ``trial_timeline`` evidence (READ ONLY - this tool never writes there).

Per trial it prints: time to the first map-frame pose, time per status, the fraction of map-frame poses
that lie inside the map outline, jumps > 15 m between consecutive map-frame poses (< 1 s apart),
LOCKED time, the dead-reckoned route's extent vs. the map's bounding box, and the cost per tick.
``--live`` also prints the same numbers for the PoseEstimates the live app recorded in the session.
Round 4 ``display:`` line: display jumps (the DRAWN dot moved > 15 m more than the breadcrumb did between
two dot-level poses <= 10 s apart - bench_global's definition), seconds drawn as dot / area / none, first
AREA / DOT / estimate of any kind (trial-relative, and vs. the first generator), switches granted / withheld,
ms per publish. A pose without ``display`` (``--gov OFF``, older code) counts as a dot whenever it is not
relative - that is what the round-3 pane drew. ``--gov`` takes bench_global's overrides.

There is no ground truth for position in a recorded trial: these are self-consistency numbers only.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import deadbymapper.localization.localizer as localizer_mod  # noqa: E402
from deadbymapper.core.bus import EventBus  # noqa: E402
from deadbymapper.core.clock import ManualClock  # noqa: E402
from deadbymapper.core.events import (  # noqa: E402
    Event,
    HeadingAnchorObserved,
    InputFocusChanged,
    InteractionKind,
    InteractionObserved,
    KeyEvent,
    MapIdentified,
    MapSource,
    MatchState,
    MatchStateChanged,
    MotionObserved,
    MouseButton,
    MouseDelta,
    ObjectSighted,
    PlayerStatus,
    PlayerStatusObserved,
    PoseEstimate,
    PoseStatus,
    Role,
    Tick,
    UserMark,
)
from deadbymapper.localization.localizer import Localizer  # noqa: E402
from deadbymapper.localization.occupancy import Occupancy  # noqa: E402
from deadbymapper.recording.replayer import read_events  # noqa: E402
from deadbymapper.world.map_registry import MapRegistry  # noqa: E402

INPUT = (Tick, KeyEvent, MouseDelta, MouseButton, InputFocusChanged, MotionObserved)
FACTS = (
    MatchStateChanged,
    MapIdentified,
    InteractionObserved,
    PlayerStatusObserved,
    ObjectSighted,
    UserMark,
    HeadingAnchorObserved,
)
JUMP_M = 15.0
DISPLAY_JUMP_M = 15.0  # bench_global.display_metrics
DISPLAY_GAP_S = 10.0
# the absolute-fit test (round 3); getattr so the tool also runs against older code (before tables)
FIT_WINDOW_M = float(getattr(localizer_mod, "FIT_WINDOW_M", 160.0))
FIT_MIN_M = float(getattr(localizer_mod, "FIT_MIN_M", 60.0))
DEFAULT_DPC = 0.10172  # the owner's learned turn rate (2026-11-10) and its relative sigma
DEFAULT_REL_SIGMA = 0.069


def recordings_dir() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", ".")) / "DeadByMapper" / "recordings"


def knowledge_dir() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", ".")) / "DeadByMapper" / "knowledge"


@dataclass
class TrialWindow:
    index: int
    start_ns: int
    end_ns: int
    map_id: str | None
    facts: list[Event] = field(default_factory=list)  # synthesised from the timeline (empty: recorded)


def timeline_trials(session_id: str) -> list[TrialWindow]:
    """Trial windows + facts from the knowledge folder's trial_timeline evidence (read only)."""
    path = knowledge_dir() / "evidence" / "trial_timeline" / f"{session_id}.json"
    if not path.exists():
        return []
    items = json.loads(path.read_text(encoding="utf-8")).get("items", [])
    out: list[TrialWindow] = []
    for it in items:
        if it.get("kind") == "trial" and it.get("role", "survivor") == "survivor":
            out.append(
                TrialWindow(int(it.get("index", len(out))), int(it["start_ns"]), int(it["end_ns"]), it.get("map_id"))
            )
    for tw in out:
        f: list[Event] = []
        for it in items:
            kind = it.get("kind")
            if kind == "interaction":
                t0, t1 = int(it["t0_ns"]), int(it["t1_ns"])
                if not (tw.start_ns <= t0 <= tw.end_ns):
                    continue
                try:
                    k = InteractionKind(it.get("what", "other"))
                except ValueError:
                    k = InteractionKind.OTHER
                conf = float(it.get("conf", 0.85))
                f.append(InteractionObserved(ts_ns=t0, kind=k, active=True, confidence=conf))
                f.append(InteractionObserved(ts_ns=t1, kind=k, active=False, confidence=conf))
            elif kind == "status":
                t = int(it["t_ns"])
                if tw.start_ns <= t <= tw.end_ns:
                    with contextlib.suppress(ValueError):
                        f.append(PlayerStatusObserved(ts_ns=t, status=PlayerStatus(it["status"])))
        tw.facts = sorted(f, key=lambda e: e.ts_ns)
    return out


def recorded_trials(events: list[Event]) -> list[TrialWindow]:
    out: list[TrialWindow] = []
    start: int | None = None
    map_id: str | None = None
    for e in events:
        if isinstance(e, MapIdentified):
            map_id = e.map_id
        if isinstance(e, MatchStateChanged):
            if e.state == MatchState.IN_MATCH and start is None:
                start = e.ts_ns
            elif e.state != MatchState.IN_MATCH and start is not None:
                out.append(TrialWindow(len(out), start, e.ts_ns, map_id))
                start = None
    if start is not None and events:
        out.append(TrialWindow(len(out), start, events[-1].ts_ns, map_id))
    # a map identified shortly after the trial started belongs to it
    for tw in out:
        for e in events:
            if isinstance(e, MapIdentified) and tw.start_ns - 120e9 <= e.ts_ns <= tw.end_ns:
                tw.map_id = e.map_id
    return out


@dataclass
class Stats:
    first_map_s: float | None
    per_status: dict[str, float]
    inside_frac: float | None
    n_map_poses: int
    jumps: int
    locked_s: float
    route_extent: tuple[float, float]
    map_size: tuple[float, float]
    tick_ms: tuple[float, float] | None
    first_locked_s: float | None = None


def pose_stats(
    poses: list[PoseEstimate], t0_ns: int, t1_ns: int, inside: Occupancy | None, rel_ext: tuple[float, float],
    map_size: tuple[float, float], tick_ms: list[float] | None,
) -> Stats:  # fmt: skip
    ps = [p for p in poses if t0_ns <= p.ts_ns <= t1_ns]
    per: dict[str, float] = defaultdict(float)
    first = first_lock = None
    locked = 0.0
    inside_n = mapped = jumps = 0
    prev: PoseEstimate | None = None
    for i, p in enumerate(ps):
        nxt = ps[i + 1].ts_ns if i + 1 < len(ps) else t1_ns
        dt = max(0.0, (nxt - p.ts_ns) / 1e9)
        key = f"{p.status.value}{'*' if p.relative else ''}"
        per[key] += dt
        if p.status == PoseStatus.LOCKED and not p.relative:
            locked += dt
            if first_lock is None:
                first_lock = (p.ts_ns - t0_ns) / 1e9
        if p.relative:
            prev = None
            continue
        mapped += 1
        if first is None:
            first = (p.ts_ns - t0_ns) / 1e9
        if inside is not None and bool(inside.is_walkable_pt(p.x, p.y)):
            inside_n += 1
        if prev is not None and p.ts_ns - prev.ts_ns < 1e9 and math.hypot(p.x - prev.x, p.y - prev.y) > JUMP_M:
            jumps += 1
        prev = p
    tm = (float(np.mean(tick_ms)), float(np.percentile(tick_ms, 99))) if tick_ms else None
    return Stats(
        first, dict(per), inside_n / mapped if mapped and inside is not None else None, mapped, jumps, locked,
        rel_ext, map_size, tm, first_lock,
    )  # fmt: skip


def fmt_stats(name: str, st: Stats, dur: float) -> str:
    order = ["no_map*", "no_fix*", "searching", "converging", "locked", "lost"]
    keys = order + sorted(k for k in st.per_status if k not in order)
    per = ", ".join(f"{k} {st.per_status[k]:.0f}" for k in keys if st.per_status.get(k, 0.0) > 0.05)
    first = f"{st.first_map_s:.0f} s" if st.first_map_s is not None else "never"
    inside = f"{100 * st.inside_frac:.0f} %" if st.inside_frac is not None else "-"
    lock = f"{st.locked_s:.1f} s" + (f" (first at {st.first_locked_s:.0f} s)" if st.first_locked_s is not None else "")
    tick = f"{st.tick_ms[0]:.2f} / {st.tick_ms[1]:.1f} ms" if st.tick_ms else "-"
    return (
        f"  {name:6s} first map pose {first} | {per} (s of {dur:.0f}) | inside outline {inside} of {st.n_map_poses}"
        f" | jumps>{JUMP_M:.0f}m {st.jumps} | LOCKED {lock}"
        f" | route {st.route_extent[0]:.0f} x {st.route_extent[1]:.0f} m"
        f" vs map {st.map_size[0]:.0f} x {st.map_size[1]:.0f} m | tick {tick}"
    )


def pose_level(p: PoseEstimate) -> str:
    if p.relative:
        return "none"
    return getattr(p, "display", "") or "dot"


def display_line(poses: list[PoseEstimate], t0_ns: int, t1_ns: int, first_gen_s: float | None, loc: Localizer) -> str:
    ps = [p for p in poses if t0_ns <= p.ts_ns <= t1_ns]
    secs: dict[str, float] = defaultdict(float)
    first: dict[str, float] = {}
    jumps = 0
    last_dot: PoseEstimate | None = None
    for i, p in enumerate(ps):
        lvl = pose_level(p)
        nxt = ps[i + 1].ts_ns if i + 1 < len(ps) else t1_ns
        secs[lvl] += max(0.0, (nxt - p.ts_ns) / 1e9)
        t = (p.ts_ns - t0_ns) / 1e9
        first.setdefault(lvl, t)
        if lvl != "none":
            first.setdefault("est", t)
        if lvl == "dot":
            if last_dot is not None and (p.ts_ns - last_dot.ts_ns) / 1e9 <= DISPLAY_GAP_S:
                moved = math.hypot(p.x - last_dot.x, p.y - last_dot.y)
                walked = math.hypot(p.rel_xy[0] - last_dot.rel_xy[0], p.rel_xy[1] - last_dot.rel_xy[1])
                if moved > walked + DISPLAY_JUMP_M:
                    jumps += 1
            last_dot = p
        elif lvl == "none":
            last_dot = None

    def ft(k: str) -> str:
        return f"{first[k]:.0f} s" if k in first else "never"

    est = ft("est")
    if "est" in first and first_gen_s is not None:
        est += f" ({first['est'] - first_gen_s:+.0f} s vs. 1st gen)"
    diag = getattr(getattr(loc, "display", None), "diag", {}) or {}
    pm = list(getattr(loc, "publish_ms", []) or [])
    pub = f"{np.mean(pm):.3f} / {np.percentile(pm, 99):.2f} ms" if pm else "-"
    return (
        f"         display: jumps {jumps} | dot {secs['dot']:.0f} s, area {secs['area']:.0f} s,"
        f" none {secs['none']:.0f} s"
        f" | first AREA {ft('area')}, DOT {ft('dot')}, estimate {est}"
        f" | switches granted {diag.get('granted', 0)} / withheld {diag.get('withheld', 0)} | ms/publish {pub}"
    )


def first_generator_s(events: list[Event], tw: TrialWindow, use_recorded: bool) -> float | None:
    src = events if use_recorded else tw.facts
    ts = [
        e.ts_ns
        for e in src
        if isinstance(e, InteractionObserved) and e.kind == InteractionKind.GENERATOR and tw.start_ns <= e.ts_ns
    ]
    return (min(ts) - tw.start_ns) / 1e9 if ts else None


def run_trial(
    events: list[Event], tw: TrialWindow, reg: MapRegistry, *, dpc: float, rel_sigma: float | None,
    use_recorded_facts: bool, map_override: str | None, wall_first: bool, seed: int,
) -> tuple[list[PoseEstimate], list[float], tuple[float, float], Localizer]:  # fmt: skip
    clock = ManualClock()
    bus = EventBus(synchronous=True)
    kwargs = {"wall_first": True} if wall_first else {}
    loc = Localizer(clock, reg, deg_per_count=dpc, deg_per_count_rel_sigma=rel_sigma, seed=seed, **kwargs)
    loc.attach(bus)
    poses: list[PoseEstimate] = []
    bus.subscribe(PoseEstimate, poses.append)
    map_id = map_override or tw.map_id
    lead = int(30e9)  # input from 30 s before the trial (state machine resets the breadcrumb at IN_MATCH)
    stream: list[Event] = [e for e in events if isinstance(e, INPUT) and tw.start_ns - lead <= e.ts_ns <= tw.end_ns]
    if use_recorded_facts:
        facts = [
            e
            for e in events
            if isinstance(e, FACTS) and tw.start_ns - lead <= e.ts_ns <= tw.end_ns and not isinstance(e, MapIdentified)
        ]
    else:
        facts = [MatchStateChanged(ts_ns=tw.start_ns, state=MatchState.IN_MATCH, role=Role.SURVIVOR), *tw.facts]
        facts.append(MatchStateChanged(ts_ns=tw.end_ns, state=MatchState.POST_MATCH, role=Role.SURVIVOR))
    if map_id:
        facts.insert(0, MapIdentified(ts_ns=tw.start_ns - lead, map_id=map_id, confidence=1.0, source=MapSource.MANUAL))
    stream = sorted(stream + facts, key=lambda e: e.ts_ns)  # stable: facts keep their order at equal ts
    tick_ms: list[float] = []
    xs: list[float] = []
    ys: list[float] = []
    loc.misfit_trace = []  # type: ignore[attr-defined]  # (route m, misfit of the best placement / FIT_WINDOW_M)
    next_m = 0.0
    for e in stream:
        clock.set_ns(max(clock.now_ns(), e.ts_ns))
        if isinstance(e, Tick):
            t0 = time.perf_counter()
            bus.publish(e)
            if tw.start_ns <= e.ts_ns:
                tick_ms.append(1000 * (time.perf_counter() - t0))
                xs.append(loc.rel_x)
                ys.append(loc.rel_y)
                f = loc.feed
                if f is not None and hasattr(f, "misfit") and loc.rel_len >= next_m and f.length >= FIT_MIN_M:
                    next_m = loc.rel_len + 20.0
                    loc.misfit_trace.append((loc.rel_len, f.misfit(FIT_WINDOW_M)))  # type: ignore[attr-defined]
        else:
            bus.publish(e)
    ext = (float(np.ptp(xs)), float(np.ptp(ys))) if xs else (0.0, 0.0)
    return poses, tick_ms, ext, loc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="session folder or id under %%LOCALAPPDATA%%/DeadByMapper/recordings")
    ap.add_argument("--dpc", type=float, default=DEFAULT_DPC, help="deg per mouse count")
    ap.add_argument("--rel-sigma", type=float, default=DEFAULT_REL_SIGMA, help="its relative sigma (0 = none)")
    ap.add_argument("--map", default=None, help="map id (when the session lacks it)")
    ap.add_argument(
        "--map-file",
        type=Path,
        default=None,
        help="a MapData JSON that replaces the registry's map of the same id (what-if: e.g. spots as if learned)",
    )
    ap.add_argument("--trial", type=int, default=None, help="only this trial index")
    ap.add_argument("--wall-first", action="store_true", help="the player's 'outer wall first' habit is switched on")
    ap.add_argument("--live", action="store_true", help="also summarise the PoseEstimates the live app recorded")
    ap.add_argument("--timeline", choices=("auto", "events", "knowledge"), default="auto")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dump", type=Path, default=None, help="write the replayed poses as JSON lines here")
    ap.add_argument("--gov", nargs="*", default=[], metavar="NAME=VALUE", help="see tools/bench_global.py --gov")
    ap.add_argument(
        "--no-fit-gate", action="store_true", help="diagnostic: never act on the absolute fit (raw misfit numbers)"
    )
    args = ap.parse_args()
    if args.gov:
        sys.path.insert(0, str(ROOT / "tools"))
        from bench_global import apply_gov_overrides

        apply_gov_overrides(args.gov)
    if args.no_fit_gate:
        localizer_mod.FIT_BAD_NATS = float("inf")  # type: ignore[attr-defined]
        localizer_mod.FIT_OK_NATS = float("inf")  # type: ignore[attr-defined]
    sdir = Path(args.session)
    if not sdir.exists():
        sdir = recordings_dir() / args.session
    print(f"session {sdir.name}: reading events ...", flush=True)
    events = list(read_events(sdir, skip_types=()))
    events.sort(key=lambda e: e.ts_ns)
    have_facts = any(isinstance(e, InteractionObserved) for e in events)
    rec = recorded_trials(events)
    use_recorded = args.timeline == "events" or (args.timeline == "auto" and have_facts and rec)
    trials = rec if use_recorded else timeline_trials(sdir.name)
    if not trials:
        print("no trial windows (neither recorded match states nor timeline evidence)")
        return 1
    reg = MapRegistry.load()
    if args.map_file is not None:
        from deadbymapper.world.map_model import MapData

        alt = MapData.model_validate(json.loads(args.map_file.read_text(encoding="utf-8")))
        reg = MapRegistry({**{m.id: m for m in reg.all()}, alt.id: alt})
        n_g, n_e = len(alt.generators), len(alt.exit_gates)
        print(f"  map {alt.id} from {args.map_file} (what-if): {n_g} generator / {n_e} gate spots")
    s0 = events[0].ts_ns
    rs = args.rel_sigma if args.rel_sigma > 0 else None
    print(
        f"  facts from {'the recorded events' if use_recorded else 'the trial_timeline evidence (read only)'}; "
        f"deg/count {args.dpc} rel sigma {rs}; wall_first={args.wall_first}"
    )
    for tw in trials:
        if args.trial is not None and tw.index != args.trial:
            continue
        mid = args.map or tw.map_id
        m = reg.get(mid) if mid and mid in reg else None
        inside = Occupancy.from_map(m.model_copy(update={"structures": []})) if m is not None else None
        size = (float(m.width_m or 0.0), float(m.height_m or 0.0)) if m is not None else (0.0, 0.0)
        dur = (tw.end_ns - tw.start_ns) / 1e9
        print(
            f"trial {tw.index}: {mid} ({m.status if m else 'unknown map'}), {dur:.0f} s, "
            f"session-relative {(tw.start_ns - s0) / 1e9:.1f}-{(tw.end_ns - s0) / 1e9:.1f} s"
        )
        t = time.perf_counter()
        poses, tick_ms, ext, loc = run_trial(
            events, tw, reg, dpc=args.dpc, rel_sigma=rs, use_recorded_facts=bool(use_recorded),
            map_override=args.map, wall_first=args.wall_first, seed=args.seed,
        )  # fmt: skip
        wall = time.perf_counter() - t
        st = pose_stats(poses, tw.start_ns, tw.end_ns, inside, ext, size, tick_ms)
        print(fmt_stats("replay", st, dur) + f" | replay took {wall:.0f} s")
        print(display_line(poses, tw.start_ns, tw.end_ns, first_generator_s(events, tw, bool(use_recorded)), loc))
        if st.first_locked_s is not None:
            spans = _locked_spans(poses, tw.start_ns, s0)
            print("         LOCKED spans (session-relative s): " + ", ".join(f"{a:.1f}-{b:.1f}" for a, b in spans[:8]))
        ts = loc.turn_scale()
        print(
            f"         turn scale k {ts.k:.3f} +- {ts.sigma:.3f}, closures {ts.closures} "
            f"(log: {loc.turn.closure_log}), anchor closures {getattr(loc.turn, 'anchor_closures', 0)}, "
            f"diag {getattr(loc, 'diag', {})} marks {getattr(loc, 'diag_marks', {})}"
        )
        mt = np.array([m for _, m in loc.misfit_trace]) if loc.misfit_trace else None  # type: ignore[attr-defined]
        if mt is not None:
            print(
                f"         misfit of the best placement per {FIT_WINDOW_M:.0f} m: median {np.median(mt):.1f}, "
                f"p90 {np.percentile(mt, 90):.1f}, max {mt.max():.1f} nats ({len(mt)} samples every 20 m)"
            )
        if args.live:
            live = [e for e in events if isinstance(e, PoseEstimate)]
            if live:
                lst = pose_stats(live, tw.start_ns, tw.end_ns, inside, ext, size, None)
                print(fmt_stats("live", lst, dur))
                spans = _locked_spans(live, tw.start_ns, s0)
                if spans:
                    print(
                        "         live LOCKED spans (session-relative s): "
                        + ", ".join(f"{a:.1f}-{b:.1f}" for a, b in spans[:8])
                    )
        if args.dump is not None:
            args.dump.parent.mkdir(parents=True, exist_ok=True)
            with args.dump.open("a", encoding="utf-8") as fh:
                for p in poses:
                    if tw.start_ns <= p.ts_ns <= tw.end_ns:
                        fh.write(json.dumps({
                            "trial": tw.index, "t": round((p.ts_ns - tw.start_ns) / 1e9, 3), "status": p.status.value,
                            "rel": p.relative, "x": round(p.x, 2), "y": round(p.y, 2), "conf": round(p.confidence, 4),
                        }) + "\n")  # fmt: skip
    return 0


def _locked_spans(poses: list[PoseEstimate], t0_ns: int, s0: int) -> list[tuple[float, float]]:
    spans: list[tuple[float, float]] = []
    cur: list[float] | None = None
    for p in poses:
        if p.ts_ns < t0_ns:
            continue
        t = (p.ts_ns - s0) / 1e9
        if p.status == PoseStatus.LOCKED and not p.relative:
            if cur is None:
                cur = [t, t]
            cur[1] = t
        elif cur is not None:
            spans.append((cur[0], cur[1]))
            cur = None
    if cur is not None:
        spans.append((cur[0], cur[1]))
    return spans


if __name__ == "__main__":
    raise SystemExit(main())
