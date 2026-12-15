"""Benchmark: global localization from the map OUTLINE alone (no generator / gate knowledge).

    uv run python tools/bench_global.py                       # 3 maps x 20 seeds, 180 s roaming each
    uv run python tools/bench_global.py --seeds 50 --maps azarov_like_structures
    uv run python tools/bench_global.py --scenario trial --carry-at 90 --gate     # whole trials
    uv run python tools/bench_global.py --scenario trial --spots 6                # 6 learned spots

Scenarios: ``wander`` roams with no interactions at all; ``trial`` plays a whole survivor trial
(sim/simulator.py run_trial_scenario: 7 generators repaired, interrupted repairs resumed later = loop
closures, optionally a down -> carry -> hook at ``--carry-at`` s and an exit gate at the end). The app
gets the outline (+ structures) only, plus ``--spots`` of the true generator spots as LEARNED spots
(1 m position error) - how much do learned spots shorten the time to a fix?

Per map: how long (time and metres walked) until the dot is within 5 m of the truth, until LOCKED,
the FALSE-LOCKED rate (LOCKED samples with error > 5 m - must stay ~0; a symmetric outline must
NEVER lock), and cost per 60 Hz tick (mean and p99: the outline grid adds a few ms every 2 m walked).
Realistic dead-reckoning error: deg/count off by up to +-3 %, true speed off by up to +-3 % per seed.

Round 4 (what the PANE shows, a second table): display jumps per trial (the dot moved > 15 m more than the
breadcrumb did, between two consecutive dot-level poses <= 10 s apart), "dot shown while > 20 m wrong" (% of
dot-level samples), "AREA covers truth" (% of area-level samples with the truth inside one of the drawn
regions), time to the first AREA / DOT / LOCKED and to the first estimate of any kind (owner's rule: from the
first generator on), switches of the shown placement granted / withheld. A pose without ``display`` (the
code before the governor) counts as a dot whenever it is not relative.
``--realism [switch ...]`` (sim/simulator.py Realism; no switch named = all): heading jumps, a carry that
turns the camera, a per-trial turn-rate offset, late mouse-count bursts, unmapped obstacles, speed bursts.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from deadbymapper.core.bus import EventBus  # noqa: E402
from deadbymapper.core.clock import ManualClock  # noqa: E402
from deadbymapper.core.events import PoseEstimate, PoseStatus, Tick  # noqa: E402
from deadbymapper.localization.localizer import Localizer  # noqa: E402
from deadbymapper.localization.occupancy import Occupancy  # noqa: E402
from deadbymapper.sim.maps import azarov_like, strip_landmarks  # noqa: E402
from deadbymapper.sim.simulator import (  # noqa: E402
    REALISM_SWITCHES,
    Realism,
    SimResult,
    TrialPlan,
    run_trial_scenario,
    run_wander_scenario,
)
from deadbymapper.world.map_model import MapData, SpawnCandidate  # noqa: E402
from deadbymapper.world.map_registry import MapRegistry  # noqa: E402

DPC = 0.05


@dataclass
class RunMetrics:
    t_within5: float | None
    d_within5: float | None
    t_lock: float | None
    d_lock: float | None
    locked_samples: int
    false_locked: int
    final_err: float
    tick_ms: list[float]
    t_settled: float | None = None
    k_err: float | None = None  # |turn scale estimate - truth| at the end
    offmap: int = 0  # map-frame poses off the walkable area (must be 0)
    disp: DisplayMetrics | None = None
    # round 5: the map-frame estimate (dot OR area centre) from 5 to 60 s after a gate switch visit
    gate_errs: list[float] | None = None


@dataclass
class DisplayMetrics:
    """What the pane showed (round 4). Levels: none (relative / nothing), area (regions), dot."""

    jumps: int = 0
    dot_n: int = 0
    dot_wrong20: int = 0
    area_n: int = 0
    area_cover: int = 0
    area_r_sum: float = 0.0  # summed radius of the heaviest region (mean radius = how much an area says)
    t_area: float | None = None
    t_dot: float | None = None
    t_locked: float | None = None
    t_estimate: float | None = None  # first area OR dot
    t_first_gen: float | None = None
    granted: int | None = None
    withheld: int | None = None
    heading_jumps: int = 0  # realism: heading jumps in the truth this trial
    pub_ms: list[float] | None = None
    wrong20_t: list[float] | None = None  # round 6: times of the dot samples > 20 m wrong (paired false-mark rows)
    false_locked_t: list[float] | None = None  # round 6: times of the LOCKED samples > 5 m wrong


def pose_level(p: PoseEstimate) -> str:
    if p.relative:
        return "none"
    return p.display or "dot"


def display_metrics(
    poses: list[PoseEstimate],
    truth: dict[int, tuple[float, float]],
    *,
    first_gen_t: float | None = None,
    loc: object = None,
    realism_log: list[tuple] | None = None,
) -> DisplayMetrics:
    dm = DisplayMetrics(t_first_gen=first_gen_t, wrong20_t=[], false_locked_t=[])
    prev: tuple[float, float, float, float, float] | None = None  # (t, x, y, rel x, rel y) of the last dot
    for p in poses:
        key = round(p.ts_ns / 1e9 * 60)
        if key not in truth:
            continue
        t = p.ts_ns / 1e9
        lvl = pose_level(p)
        tx, ty = truth[key]
        if p.status == PoseStatus.LOCKED and dm.t_locked is None:
            dm.t_locked = t
        if p.status == PoseStatus.LOCKED and not p.relative and math.hypot(p.x - tx, p.y - ty) > 5.0:
            dm.false_locked_t.append(t)
        if lvl == "none":
            continue
        if dm.t_estimate is None:
            dm.t_estimate = t
        if lvl == "area":
            dm.area_n += 1
            dm.t_area = t if dm.t_area is None else dm.t_area
            regs = p.regions or ((p.x, p.y, max(p.sigma_m, 6.0) if math.isfinite(p.sigma_m) else 6.0, 1.0),)
            dm.area_cover += any(math.hypot(rx - tx, ry - ty) <= rr for rx, ry, rr, _w in regs)
            dm.area_r_sum += regs[0][2]
            continue
        dm.dot_n += 1
        dm.t_dot = t if dm.t_dot is None else dm.t_dot
        if math.hypot(p.x - tx, p.y - ty) > 20.0:
            dm.dot_wrong20 += 1
            dm.wrong20_t.append(t)
        rx, ry = p.rel_xy if p.rel_xy is not None else (0.0, 0.0)
        if prev is not None and t - prev[0] <= 10.0:
            moved = math.hypot(p.x - prev[1], p.y - prev[2]) - math.hypot(rx - prev[3], ry - prev[4])
            dm.jumps += moved > 15.0
        prev = (t, p.x, p.y, rx, ry)
    gov = getattr(loc, "display", None)
    diag = getattr(gov, "diag", None)
    if isinstance(diag, dict):
        dm.granted, dm.withheld = int(diag.get("granted", 0)), int(diag.get("withheld", 0))
    dm.heading_jumps = sum(1 for r in realism_log or () if r[0] == "heading_jump")
    return dm


def sim_maps() -> dict[str, MapData]:
    reg = MapRegistry.load()
    return {
        "test_arena_nolm": strip_landmarks(reg.get("test_realm.test_arena")),
        "azarov_like": azarov_like(),
        "azarov_like_structures": azarov_like(with_structures=True),
    }


def truth_maps() -> dict[str, MapData]:
    """For the trial scenario: maps WITH generator / gate spots (the truth the player walks in)."""
    reg = MapRegistry.load()
    return {
        "test_arena_nolm": reg.get("test_realm.test_arena"),
        "azarov_like": azarov_like(with_objects=True),
        "azarov_like_structures": azarov_like(with_structures=True, with_objects=True),
    }


def app_map(truth: MapData, spots: int, seed: int = 0) -> MapData:
    """What the app knows: outline (+ structures), plus ``spots`` true generator spots as learned ones."""
    m = strip_landmarks(truth)
    if spots <= 0:
        return m
    rng = np.random.default_rng(seed)
    gens = list(truth.generators)
    order = rng.permutation(len(gens))[:spots]
    learned = [
        SpawnCandidate(
            id=f"learned_g{i}",
            pos_m=(gens[j].pos_m[0] + float(rng.normal(0, 0.7)), gens[j].pos_m[1] + float(rng.normal(0, 0.7))),
            sigma_m=2.0,
        )
        for i, j in enumerate(order)
    ]
    return m.model_copy(update={"id": f"{m.id}_spots{spots}", "generators": learned})


def replay(
    m: MapData,
    res: SimResult,
    *,
    seed: int,
    dpc_believed: float,
    n_particles: int = 5000,
    rel_sigma: float | None = None,
    wall_first: bool = False,
    dpc_true: float = DPC,
) -> RunMetrics:
    reg = MapRegistry({m.id: m})
    clock = ManualClock()
    bus = EventBus(synchronous=True)
    extra = {"wall_first": True} if wall_first else {}  # (older code has no such parameter: before tables)
    loc = Localizer(
        clock, reg, deg_per_count=dpc_believed, deg_per_count_rel_sigma=rel_sigma, n_particles=n_particles, seed=seed,
        **extra,
    )  # fmt: skip
    occ = Occupancy.from_map(m)
    loc.attach(bus)
    poses: list[PoseEstimate] = []
    bus.subscribe(PoseEstimate, poses.append)
    tick_ms: list[float] = []
    for e in res.events:
        clock.set_ns(max(clock.now_ns(), e.ts_ns))
        if isinstance(e, Tick):
            t0 = time.perf_counter()
            bus.publish(e)
            tick_ms.append(1000 * (time.perf_counter() - t0))
        else:
            bus.publish(e)
    truth = {round(t * 60): (x, y) for t, x, y, _ in res.truth}
    walked = np.concatenate(
        [[0.0], np.cumsum(np.hypot(np.diff([r[1] for r in res.truth]), np.diff([r[2] for r in res.truth])))]
    )
    walked_at = {round(r[0] * 60): w for r, w in zip(res.truth, walked, strict=True)}
    t5 = d5 = tl = dl = None
    locked = false = offmap = 0
    err = float("inf")
    ok_t: list[tuple[float, bool]] = []
    for p in poses:
        key = round(p.ts_ns / 1e9 * 60)
        if key not in truth:
            continue
        t = p.ts_ns / 1e9
        if p.relative:  # no map-frame estimate at all
            err = float("inf")
            ok_t.append((t, False))
            continue
        err = math.hypot(p.x - truth[key][0], p.y - truth[key][1])
        offmap += occ is not None and not occ.is_walkable_pt(p.x, p.y)
        ok_t.append((t, err < 5.0))
        if t5 is None and err < 5.0:
            t5, d5 = t, walked_at[key]
        if p.status == PoseStatus.LOCKED:
            locked += 1
            false += err > 5.0
            if tl is None:
                tl, dl = t, walked_at[key]
    gate_t = [r[1] for r in res.realism_log if r[0] == "gate"]
    gate_errs: list[float] | None = None
    if gate_t:
        gate_errs = []
        for p in poses:
            t = p.ts_ns / 1e9
            key = round(t * 60)
            if gate_t[0] + 5.0 <= t <= gate_t[0] + 60.0 and key in truth:
                gate_errs.append(math.inf if p.relative else math.hypot(p.x - truth[key][0], p.y - truth[key][1]))
    k_err = abs(loc.turn_scale().k - dpc_true / dpc_believed) if dpc_believed > 0 else None
    first_gen = res.interaction_times[0] if res.interaction_times else None
    dm = display_metrics(poses, truth, first_gen_t=first_gen, loc=loc, realism_log=res.realism_log)
    dm.pub_ms = list(getattr(loc, "publish_ms", []) or [])
    return RunMetrics(t5, d5, tl, dl, locked, false, err, tick_ms, _settled(ok_t), k_err, offmap, dm, gate_errs)


def _settled(ok_t: list[tuple[float, bool]], frac: float = 0.8, min_span_s: float = 10.0) -> float | None:
    """Earliest time from which >= ``frac`` of all later samples are within 5 m (over >= min_span_s)."""
    if not ok_t:
        return None
    oks = np.array([o for _, o in ok_t], dtype=float)
    ts = np.array([t for t, _ in ok_t])
    suffix = np.cumsum(oks[::-1])[::-1] / np.arange(len(oks), 0, -1)
    good = np.flatnonzero((suffix >= frac) & (ts[-1] - ts >= min_span_s) & (oks > 0))
    return float(ts[good[0]]) if good.size else None


def summarize(name: str, runs: list[RunMetrics], seeds: int) -> list[str]:
    def med(v: list[float]) -> str:
        if not v:
            return "-"
        if len(v) < 4:
            return f"{np.median(v):.0f}"
        q1, q2, q3 = np.percentile(v, [25, 50, 75])
        return f"{q2:.0f} [{q1:.0f}-{q3:.0f}]"

    t5 = [r.t_within5 for r in runs if r.t_within5 is not None]
    d5 = [r.d_within5 for r in runs if r.d_within5 is not None]
    tl = [r.t_lock for r in runs if r.t_lock is not None]
    dl = [r.d_lock for r in runs if r.d_lock is not None]
    ts = [r.t_settled for r in runs if r.t_settled is not None]
    locked = sum(r.locked_samples for r in runs)
    false = sum(r.false_locked for r in runs)
    ticks = np.concatenate([r.tick_ms for r in runs])
    fin = sum(1 for r in runs if r.final_err < 5.0)
    cost = f"{ticks.mean():.2f} / {np.percentile(ticks, 99):.1f} ms"
    kerr = [r.k_err for r in runs if r.k_err is not None]
    kcol = f"{100 * np.median(kerr):.1f} %" if kerr else "-"
    offmap = sum(r.offmap for r in runs)
    ge = [e for r in runs for e in (r.gate_errs or [])]
    gcol = ""
    if any(r.gate_errs is not None for r in runs):
        fin_e = [e for e in ge if math.isfinite(e)]
        within = sum(1 for e in ge if e < 10.0) / max(len(ge), 1)
        gmed = float(np.median(fin_e)) if fin_e else float("nan")
        gcol = f" gate+5..60 s: estimate within 10 m {within:.0%}, median {gmed:.0f} m |"
    return [
        f"| {name} | {len(t5)}/{seeds}: {med(t5)} s / {med(d5)} m | {len(ts)}/{seeds}: {med(ts)} s "
        f"| {len(tl)}/{seeds}: {med(tl)} s / {med(dl)} m | {false / max(locked, 1):.2%} ({false}/{locked}; runs "
        f"{sum(1 for r in runs if r.false_locked)}/{sum(1 for r in runs if r.locked_samples)}) "
        f"| {fin}/{seeds} | {kcol} | {offmap} | {cost} |{gcol}"
    ]


def _med(v: list[float]) -> str:
    return f"{np.median(v):.0f}" if v else "-"


def summarize_display(name: str, runs: list[RunMetrics], seeds: int) -> str:
    ds = [r.disp for r in runs if r.disp is not None]
    jumps = [d.jumps for d in ds]
    dot_n = sum(d.dot_n for d in ds)
    wrong = sum(d.dot_wrong20 for d in ds)
    area_n = sum(d.area_n for d in ds)
    cover = sum(d.area_cover for d in ds)
    r_mean = sum(d.area_r_sum for d in ds) / max(area_n, 1)

    def when(attr: str) -> str:
        v = [getattr(d, attr) for d in ds if getattr(d, attr) is not None]
        return f"{len(v)}/{seeds}: {_med(v)} s"

    lead = [d.t_estimate - d.t_first_gen for d in ds if d.t_estimate is not None and d.t_first_gen is not None]
    gr = [d.granted for d in ds if d.granted is not None]
    wh = [d.withheld for d in ds if d.withheld is not None]
    sw = f"{sum(gr)} / {sum(wh)}" if gr else "-"
    hj = np.mean([d.heading_jumps for d in ds]) if ds else 0.0
    pub = np.concatenate([d.pub_ms for d in ds if d.pub_ms]) if any(d.pub_ms for d in ds) else None
    pubs = f"{pub.mean():.3f} / {np.percentile(pub, 99):.2f} ms" if pub is not None and pub.size else "-"
    return (
        f"| {name} | {np.mean(jumps) if jumps else 0:.1f} ({max(jumps) if jumps else 0}) "
        f"| {100 * wrong / max(dot_n, 1):.1f} % ({wrong}/{dot_n}; runs {sum(1 for d in ds if d.dot_wrong20)}/"
        f"{sum(1 for d in ds if d.dot_n)}) "
        f"| {f'{100 * cover / area_n:.0f} %, r {r_mean:.0f} m' if area_n else '-'} ({area_n}) "
        f"| {when('t_area')} | {when('t_dot')} | {when('t_locked')} "
        f"| {when('t_estimate')} ({'+' if lead and np.median(lead) >= 0 else ''}{_med(lead)} s vs. 1st gen) "
        f"| {sw} | {hj:.1f} | {pubs} |"
    )


PAIRED_HEADER = [
    "| map | false mark placed | dot > 20 m wrong AFTER the false mark: with it / same trial without it "
    "(samples, trials) | trials with such a dot ONLY because of the mark (extra samples) "
    "| false LOCKED after the mark: with / without |",
    "|---|---|---|---|---|",
]


def summarize_pairs(
    name: str, pairs: list[tuple[float | None, DisplayMetrics | None, DisplayMetrics | None]], seeds: int
) -> str:
    """Round 6: what a false mark ALONE caused - each seed replayed with and without it (the same trial)."""
    placed = [(t, a, b) for t, a, b in pairs if t is not None and a is not None and b is not None]

    def after(v: list[float] | None, t: float) -> int:
        return sum(1 for x in v or () if x >= t)

    wa = [after(a.wrong20_t, t) for t, a, _b in placed]
    wb = [after(b.wrong20_t, t) for t, _a, b in placed]
    only = [(x, y) for x, y in zip(wa, wb, strict=True) if x > 0 and y == 0]
    extra = sum(max(0, x - y) for x, y in zip(wa, wb, strict=True))
    la = sum(after(a.false_locked_t, t) for t, a, _b in placed)
    lb = sum(after(b.false_locked_t, t) for t, _a, b in placed)
    return (
        f"| {name} | {len(placed)}/{seeds} | {sum(wa)} ({sum(1 for x in wa if x)}) / {sum(wb)} "
        f"({sum(1 for x in wb if x)}) | **{len(only)}** ({extra}) | {la} / {lb} |"
    )


DISPLAY_HEADER = [
    "| map | display jumps / trial (max) | dot shown while > 20 m wrong | AREA covers truth, top radius (samples) "
    "| first AREA | first DOT | first LOCKED | first estimate (vs. first generator) | switches granted / withheld "
    "| truth heading jumps / trial | ms / publish mean / p99 |",
    "|---|---|---|---|---|---|---|---|---|---|---|",
]


def apply_gov_overrides(items: list[str]) -> None:
    """``--gov`` NAME=VALUE pairs onto localization/display.py; ``module.NAME=VALUE`` onto another module of
    localization/ (``grid_feed.HEADING_JUMPS=0``; ``particle_filter.HEADING_JUMP_PER_M=none``); OFF switches the
    governor off (localizer.DISPLAY_GOVERNOR = False); OLDHEADING = the round-3 Gaussian heading model (no
    heading jumps, no heading loss at a carry)."""
    if not items:
        return
    import importlib

    from deadbymapper.localization import localizer

    for it in items:
        if it.upper() == "OFF":
            localizer.DISPLAY_GOVERNOR = False
            continue
        if it.upper() == "OLDHEADING":
            items = [*items, "grid_feed.HEADING_JUMPS=0", "grid_feed.CARRY_LOSES_HEADING=0"]
            items.append("particle_filter.HEADING_JUMP_PER_M=none")
            continue
    for it in items:
        if it.upper() in ("OFF", "OLDHEADING"):
            continue
        name, _, val = it.partition("=")
        modname, _, const = name.rpartition(".")
        mod = importlib.import_module(f"deadbymapper.localization.{modname or 'display'}")
        if not hasattr(mod, const):
            raise SystemExit(f"--gov: no constant {const} in localization/{modname or 'display'}.py")
        cur = getattr(mod, const)
        if val.lower() == "none":
            new = None
        elif isinstance(cur, bool):
            new = bool(float(val))
        else:
            new = type(cur)(float(val)) if cur is not None else float(val)
        setattr(mod, const, new)
    print("overrides:", " ".join(items))


def _preamble_for(m: MapData) -> list:
    from deadbymapper.core.events import MapIdentified, MapSource, MatchState, MatchStateChanged, Role

    return [
        MatchStateChanged(ts_ns=0, state=MatchState.IN_MATCH, role=Role.SURVIVOR),
        MapIdentified(ts_ns=0, map_id=m.id, confidence=1.0, source=MapSource.DEMO),
    ]


HEADER = [
    "| map | first within 5 m (median t / walked) | settled within 5 m | LOCKED (median t / walked) "
    "| FALSE-LOCKED | within 5 m at the end | turn-scale error at the end (median) | dots off the map "
    "| ms/tick mean / p99 |",
    "|---|---|---|---|---|---|---|---|---|",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--first-seed", type=int, default=3000)
    ap.add_argument("--duration", type=float, default=180.0)
    ap.add_argument("--particles", type=int, default=5000)
    ap.add_argument("--maps", nargs="*", default=None)
    ap.add_argument("--err", type=float, default=0.03, help="max |relative| yaw-scale and speed error per seed")
    ap.add_argument(
        "--turn-sigma",
        type=float,
        default=0.0,
        help="instead of --err for the turn rate: believed deg/count off by N(0, sigma) (clipped 2.5 sigma) and "
        "the localizer told that relative sigma (0.15 = what ONE trial of mouse-yaw learning gives)",
    )
    ap.add_argument("--scenario", choices=("wander", "trial"), default="wander")
    ap.add_argument("--spots", type=int, default=0, help="trial scenario: learned generator spots the app knows")
    ap.add_argument("--carry-at", type=float, default=None, help="trial scenario: downed + carried at this time")
    ap.add_argument("--gate", action="store_true", help="trial scenario: finish at an exit gate")
    ap.add_argument(
        "--dpc-scale",
        type=float,
        default=None,
        help="the believed deg/count is THIS times the true one (0.1, -1, 0.5, 2: a wrong turn rate the app does "
        "not know about; told rel sigma = --turn-sigma or 0.069). False-LOCKED rows for a corrupted calibration.",
    )
    ap.add_argument("--start", choices=("", "wall", "tree"), default="", help="trial scenario: how the trial starts")
    ap.add_argument("--wall-first", action="store_true", help="the app assumes the 'outer wall first' habit")
    ap.add_argument("--anchor", action="store_true", help="a virtual heading anchor (moon) in the sky")
    ap.add_argument("--marks", action="store_true", help="trial scenario: F9 at every repair, F10 at gate switches")
    ap.add_argument(
        "--no-perceive", action="store_true", help="trial scenario: no InteractionObserved (marks are all the app gets)"
    )
    ap.add_argument("--gate-at", type=float, default=None, help="trial scenario: visit a gate switch at this time")
    ap.add_argument(
        "--wrong-gate-at", type=float, default=None, help="trial scenario: a FALSE F10 (mid-map) after this time"
    )
    ap.add_argument(
        "--wrong-gen-mark-at",
        type=float,
        default=None,
        help="trial scenario: a FALSE F9 ~10 m from an earlier repair spot, away from every generator, after this time",
    )
    ap.add_argument(
        "--paired",
        action="store_true",
        help="with a false mark: also replay every seed WITHOUT it (the same trial) and report what the false mark "
        "alone caused (dots > 20 m wrong, false LOCKED after it)",
    )
    ap.add_argument(
        "--realism",
        nargs="*",
        default=None,
        choices=sorted(REALISM_SWITCHES),
        help="simulator realism switches (none named = all of them)",
    )
    ap.add_argument(
        "--gov",
        nargs="*",
        default=[],
        metavar="NAME=VALUE",
        help="override display-governor constants (localization/display.py), e.g. DOT_MIN_MASS=0.4; "
        "OFF switches the governor off (localizer.DISPLAY_GOVERNOR)",
    )
    ap.add_argument(
        "--no-mark-evidence",
        action="store_true",
        help="the 'before' column of round 5: marks are dropped on outline maps (MARK_GATE_ON_OUTLINE, "
        "MARK_GEN_CLOSURE off)",
    )
    ap.add_argument("--gen-inside", action="store_true", help="switch GEN_INSIDE_FIELD on (built, off by default)")
    args = ap.parse_args()
    if args.no_mark_evidence or args.gen_inside:
        from deadbymapper.localization import localizer as localizer_mod

        if args.no_mark_evidence:
            localizer_mod.MARK_GATE_ON_OUTLINE = localizer_mod.MARK_GEN_CLOSURE = False
        if args.gen_inside:
            localizer_mod.GEN_INSIDE_FIELD = True
    realism = Realism.from_names(args.realism) if args.realism is not None else None
    apply_gov_overrides(args.gov)
    maps = sim_maps()
    truths = truth_maps()
    names = args.maps or list(maps)
    turn = f"turn N(0,{args.turn_sigma:.0%}) told" if args.turn_sigma else f"turn<=+-{args.err:.0%}"
    print(
        f"seeds={args.seeds} duration={args.duration:.0f}s particles={args.particles} "
        f"{turn} speed<=+-{args.err:.0%}  (times: median [p25-p75] of the runs that got there)"
    )
    if args.scenario == "trial":
        print(
            f"scenario=trial spots={args.spots} carry_at={args.carry_at} gate={args.gate} start={args.start!r} "
            f"marks={args.marks} perceive={not args.no_perceive} gate_at={args.gate_at} "
            f"wrong_gate_at={args.wrong_gate_at} wrong_gen_mark_at={args.wrong_gen_mark_at} paired={args.paired}"
        )
    if args.dpc_scale is not None:
        print(f"believed deg/count = {args.dpc_scale} x true (told rel sigma {args.turn_sigma or 0.069})")
    print(f"wall_first={args.wall_first} anchor={args.anchor} realism={realism}")
    lines = list(HEADER)
    dlines = list(DISPLAY_HEADER)
    plines = list(PAIRED_HEADER)
    for name in names:
        m = maps[name]
        if args.scenario == "trial":
            truth = truths[name]
            m = app_map(truth, args.spots)
        runs = []
        twins: list[RunMetrics] = []
        pairs: list[tuple[float | None, DisplayMetrics | None, DisplayMetrics | None]] = []
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            rng = np.random.default_rng(seed)
            e_yaw, e_speed = rng.uniform(-args.err, args.err, 2)
            if args.turn_sigma:
                s = args.turn_sigma
                e_yaw = float(np.clip(np.random.default_rng(seed + 77).normal(0.0, s), -2.5 * s, 2.5 * s))
            # new simulator knobs only when used, so this bench also runs against older code (before tables)
            sim_kw: dict[str, object] = (
                {"anchor_azimuth_deg": float(np.random.default_rng(seed + 5).uniform(0, 360))} if args.anchor else {}
            )
            if realism is not None:
                sim_kw["realism"] = realism
            if args.scenario == "trial":
                plan_kw: dict[str, object] = {"start": args.start} if args.start else {}
                # round-5 knobs only when used, so this bench also runs against older code (before tables)
                if args.marks:
                    plan_kw["marks"] = True
                if args.no_perceive:
                    plan_kw["perceive"] = False
                if args.gate_at is not None:
                    plan_kw["gate_at_s"] = args.gate_at
                if args.wrong_gate_at is not None:
                    plan_kw["wrong_gate_mark_at_s"] = args.wrong_gate_at
                if args.wrong_gen_mark_at is not None:
                    plan_kw["wrong_gen_mark_at_s"] = args.wrong_gen_mark_at
                plan = TrialPlan(duration_s=args.duration, carry_at_s=args.carry_at, end_at_gate=args.gate, **plan_kw)
                res = run_trial_scenario(
                    truth, seed=seed, plan=plan, deg_per_count_true=DPC, run_speed=4.0 * (1 + e_speed),
                    emit_preamble=False, **sim_kw,
                )  # fmt: skip
                res.events[:0] = _preamble_for(m)
                twin = None
                if args.paired and (args.wrong_gate_at is not None or args.wrong_gen_mark_at is not None):
                    plan_kw.pop("wrong_gate_mark_at_s", None)
                    plan_kw.pop("wrong_gen_mark_at_s", None)
                    plan0 = TrialPlan(
                        duration_s=args.duration, carry_at_s=args.carry_at, end_at_gate=args.gate, **plan_kw
                    )
                    twin = run_trial_scenario(
                        truth, seed=seed, plan=plan0, deg_per_count_true=DPC, run_speed=4.0 * (1 + e_speed),
                        emit_preamble=False, **sim_kw,
                    )  # fmt: skip
                    twin.events[:0] = _preamble_for(m)
            else:
                res = run_wander_scenario(
                    m, duration_s=args.duration, seed=seed, deg_per_count_true=DPC, run_speed=4.0 * (1 + e_speed),
                    **sim_kw,
                )  # fmt: skip
            believed = DPC * (1 + e_yaw)
            rel = args.turn_sigma or None
            if args.dpc_scale is not None:
                believed, rel = DPC * args.dpc_scale, args.turn_sigma or 0.069
            kw = dict(seed=seed, dpc_believed=believed, n_particles=args.particles, rel_sigma=rel)
            runs.append(replay(m, res, wall_first=args.wall_first, dpc_true=res.dpc_true or DPC, **kw))
            if args.scenario == "trial" and args.paired and twin is not None:
                mark_t = next((r[1] for r in res.realism_log if r[0] in ("wrong_gate_mark", "wrong_gen_mark")), None)
                base = replay(m, twin, wall_first=args.wall_first, dpc_true=twin.dpc_true or DPC, **kw)
                twins.append(base)
                pairs.append((mark_t, runs[-1].disp, base.disp))
        lines += summarize(name, runs, args.seeds)
        dlines.append(summarize_display(name, runs, args.seeds))
        print(lines[-1], flush=True)
        print(dlines[-1], flush=True)
        if twins:  # the same trials without the false mark
            lines += summarize(f"{name} (no false mark)", twins, args.seeds)
            dlines.append(summarize_display(f"{name} (no false mark)", twins, args.seeds))
        if pairs:
            plines.append(summarize_pairs(name, pairs, args.seeds))
            print(plines[-1], flush=True)
    print("\n".join(lines))
    print()
    print("\n".join(dlines))
    if len(plines) > len(PAIRED_HEADER):
        print()
        print("\n".join(plines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
