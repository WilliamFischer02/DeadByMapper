"""Bench: one generator is ONE generator (localization/route_objects.py) on simulated trials.

Rows per dead-reckoning drift (sim/route_visits.py): stops and true generators per trial, objects after grouping by
today's two rules and by route_objects, WRONG merges (a visit put into another generator's object - live, a generator
vanishes) and MISSED merges (one generator drawn twice; in one route piece / across a carry), trials above 7, and what
re-tethering does to the "around you" picture: the error of the trail and of earlier finds, relative to the player at
the revisit, before and after the correction is spread along the way.

    uv run python tools/bench_route_objects.py [--seeds 100] [--drifts 0.02,0.05,0.10]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from itertools import pairwise  # noqa: E402

import numpy as np  # noqa: E402

from deadbymapper.localization import route_objects as ro  # noqa: E402
from deadbymapper.localization.route_edit import RouteInput  # noqa: E402
from deadbymapper.sim.route_visits import VisitTrial, simulate  # noqa: E402


# ----------------------------------------------------------------------------------- today's rules (the baselines)
def reference_rule(vs: Sequence[ro.Visit]) -> list[list[float]]:
    """route_edit.group_objects as it was (M16 contract reference): 6 m from a group's FIRST place, one piece."""
    groups: list[tuple[str, int, float, float, list[float]]] = []
    for v in vs:
        hit = next(
            (g for g in groups if g[0] == v.kind and g[1] == v.piece and math.hypot(g[2] - v.x, g[3] - v.y) < 6.0), None
        )
        if hit is not None:
            hit[4].append(v.t0)
        else:
            groups.append((v.kind, v.piece, v.x, v.y, [v.t0]))
    return [g[4] for g in groups]


def live_rule(vs: Sequence[ro.Visit], counter: Sequence[tuple[float, int]]) -> list[list[float]]:
    """world/match_model.py before M16: 6 m from the FIRST place in one segment, 10 m within 20 s of the last visit
    unless that one is done; a done generator is reopened by a repair at it more than 3 s after its drop."""
    disc: list[list] = []  # kind, x, y, piece, state, done_t, visits
    last: dict[str, tuple[int, float]] = {}
    events: list[tuple[float, int, object]] = [(v.t0, 1, v) for v in vs] + [(v.t1, 0, v) for v in vs]
    events += [(t, 2, n) for t, n in counter]
    events.sort(key=lambda e: (e[0], e[1]))
    rem, active, letgo, piece = None, None, None, 0
    for t, o, w in events:
        if o == 1:
            assert isinstance(w, ro.Visit)
            v = w
            if v.piece != piece:
                piece, last = v.piece, {}
            merge = 6.0
            lv = last.get(v.kind)
            if lv is not None:
                d = disc[lv[0]]
                near = math.hypot(d[1] - v.x, d[2] - v.y)
                if d[4] != "completed" and v.t0 - lv[1] < 20 and near < 10:
                    merge = max(merge, near + 0.01)
            hit = next(
                (
                    i
                    for i, d in enumerate(disc)
                    if d[0] == v.kind and d[3] == v.piece and math.hypot(d[1] - v.x, d[2] - v.y) < merge
                ),
                None,
            )
            if hit is None:
                disc.append([v.kind, v.x, v.y, v.piece, "touched", None, [v.t0]])
                hit = len(disc) - 1
            else:
                d = disc[hit]
                if d[4] == "completed" and v.t0 - d[5] > 3.0:
                    d[4] = "touched"
                d[6].append(v.t0)
            last[v.kind] = (hit, v.t0)
            if v.kind == "generator":
                active = [hit, None]
        elif o == 0:
            assert isinstance(w, ro.Visit)
            if w.kind == "generator" and active is not None:
                i, drop = active
                if drop is not None and t - drop <= 3.0:
                    disc[i][4], disc[i][5] = "completed", drop
                letgo, active = (i, t), None
                last["generator"] = (i, t)
        else:
            prev, rem = rem, w
            if prev is not None and isinstance(w, int) and w < prev:
                if active is not None:
                    active[1] = t
                elif letgo is not None and 0 <= t - letgo[1] <= 3.0:
                    disc[letgo[0]][4], disc[letgo[0]][5] = "completed", t
                    letgo = None
    return [d[6] for d in disc]


# ----------------------------------------------------------------------------------- scoring
def score(groups: Sequence[Sequence[float]], truth: dict[float, int], piece: dict[float, int]) -> tuple[int, int, int]:
    """(wrong merges, missed merges in one piece, missed merges across pieces)."""
    wrong = 0
    owner: dict[int, set[int]] = {}
    for gi, g in enumerate(groups):
        gens = [truth[t] for t in g if t in truth]
        if not gens:
            continue
        top = max(set(gens), key=gens.count)
        wrong += sum(1 for x in gens if x != top)
        for t in g:
            if t in truth:
                owner.setdefault(truth[t], set()).add(gi)
    missed_in = missed_x = 0
    for gen, gis in owner.items():
        if len(gis) < 2:
            continue
        by_piece: dict[int, set[int]] = {}
        for gi in gis:
            for t in groups[gi]:
                if truth.get(t) == gen:
                    by_piece.setdefault(piece[t], set()).add(gi)
        inside = sum(len(s) - 1 for s in by_piece.values())
        missed_in += inside
        missed_x += len(gis) - 1 - min(inside, len(gis) - 1)
    return wrong, missed_in, missed_x


def rot(x: float, y: float, deg: float) -> tuple[float, float]:
    r = math.radians(deg)
    return math.cos(r) * x - math.sin(r) * y, math.sin(r) * x + math.cos(r) * y


def retether_errors(tr: VisitTrial, groups: Sequence[ro.ObjectGroup]) -> list[tuple[float, float, str]]:
    """Around-you error (metres) before / after the live spread at every applied same-piece revisit, for the trail
    between the visits ("trail"), the object's first place ("object") and earlier finds of the piece ("finds")."""
    inp = tr.inp
    vs = {round(v.t0, 2): v for v in ro.visits_of(inp)}
    out: list[tuple[float, float, str]] = []
    t = inp.t
    for g in groups:
        if g.kind != "generator" or g.sure < ro.APPLY_SURE:
            continue
        seq = [vs[round(x, 2)] for x in g.visits if round(x, 2) in vs]
        for a, b in pairwise(seq):
            if a.piece != b.piece:
                continue
            ib = int(np.searchsorted(t, b.t0))
            e_now = float(tr.rec_head[ib] - tr.truth_head[ib])
            share = ro.drift_share(b.walked - a.walked)
            sx, sy = (b.x - a.x) * share, (b.y - a.y) * share

            def err(i: int, shift: tuple[float, float], ib: int = ib, e_now: float = e_now) -> float:
                rv = (inp.x[i] + shift[0] - inp.x[ib], inp.y[i] + shift[1] - inp.y[ib])
                tv = rot(float(tr.truth_x[i] - tr.truth_x[ib]), float(tr.truth_y[i] - tr.truth_y[ib]), e_now)
                return math.hypot(rv[0] - tv[0], rv[1] - tv[1])

            ia = int(np.searchsorted(t, a.t0))
            between = np.arange(ia, ib, 5)
            fx, fy = ro.spread(inp.length[between], a.walked, b.walked, sx, sy)
            for k, i in enumerate(between):
                out.append((err(int(i), (0.0, 0.0)), err(int(i), (float(fx[k]), float(fy[k]))), "trail"))
            out.append((err(ia, (0.0, 0.0)), err(ia, (sx, sy)), "object"))
            for v in vs.values():
                if v.piece == a.piece and v.t0 < a.t0:
                    i = int(np.searchsorted(t, v.t0))
                    out.append((err(i, (0.0, 0.0)), err(i, (sx, sy)), "finds"))
    return out


def closure_rate(tr: VisitTrial) -> list[float]:
    """Metres off per metre walked of every true revisit in one piece: what the drift row means."""
    vs = ro.visits_of(tr.inp)
    gen = dict(zip([round(v.t0, 2) for v in vs if v.kind == "generator"], tr.stop_gen, strict=False))
    out = []
    for i, a in enumerate(vs):
        for b in vs[i + 1 :]:
            if (
                a.kind == b.kind == "generator"
                and a.piece == b.piece
                and gen.get(round(a.t0, 2)) == gen.get(round(b.t0, 2))
            ):
                if b.walked - a.walked > 30:
                    out.append(math.hypot(b.x - a.x, b.y - a.y) / (b.walked - a.walked))
                break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--first-seed", type=int, default=1000)
    ap.add_argument("--drifts", default="0.02,0.05,0.10")
    ap.add_argument("--gates", type=int, default=3, help="gate visits at the end of every trial")
    args = ap.parse_args()
    print(f"seeds {args.first_seed}..{args.first_seed + args.seeds - 1}, 600 s trials, one carry + hook at 260 s")
    print(
        f"{'drift':>5} {'off/m':>6} {'stops':>6} {'gens':>5} | {'rule':9} {'objects':>7} {'wrong':>6} {'miss-in':>7} "
        f"{'miss-x':>6} {'>7':>4} {'prop ok/bad':>11} | {'gates':>5}"
    )
    for drift in (float(x) for x in args.drifts.split(",")):
        rows: dict[str, list[tuple[int, int, int, int, int]]] = {"reference": [], "live-old": [], "new": []}
        props = [0, 0]
        gates = []
        stops_n, gens_n, rates, ret, ms = [], [], [], [], []
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            tr = simulate(seed, drift, gate_visits=args.gates)
            inp: RouteInput = tr.inp
            vs = ro.visits_of(inp)
            gvs = [v for v in vs if v.kind == "generator"]
            truth = {v.t0: g for v, g in zip(gvs, tr.stop_gen, strict=False)}
            truth.update({a: 100 + gi for a, _b, gi in tr.gates})
            piece = {v.t0: v.piece for v in vs}
            t0 = time.perf_counter()
            new = ro.group(inp, counter=tr.counter)
            ms.append((time.perf_counter() - t0) * 1000)
            groups_by = {
                "reference": reference_rule(vs),
                "live-old": live_rule(vs, tr.counter),
                "new": [list(g.visits) for g in new],
            }
            for name, gs in groups_by.items():
                gen_groups = [g for g in gs if g and g[0] in truth and truth[g[0]] < 100]
                w, mi, mx = score(gen_groups, truth, piece)
                rows[name].append((len(gen_groups), w, mi, mx, int(len(gen_groups) > 7)))
            for g in new:
                if g.kind == "generator" and len(g.visits) > 1 and g.sure < ro.APPLY_SURE:
                    right = len({truth[t] for t in g.visits}) == 1
                    props[0 if right else 1] += 1
            gates.append(sum(1 for g in new if g.kind == "exit_gate"))
            stops_n.append(len(gvs))
            gens_n.append(len(set(tr.stop_gen)))
            rates += closure_rate(tr)
            ret += retether_errors(tr, new)
        for k, (name, r) in enumerate(rows.items()):
            a = np.array(r, dtype=float)
            rate = float(np.median(rates)) if rates else 0.0
            head = (
                f"{drift:>5.2f} {rate:>6.3f} {np.mean(stops_n):>6.2f} {np.mean(gens_n):>5.2f}" if k == 0 else " " * 26
            )
            prop = f"{props[0]:>5}/{props[1]:<5}" if name == "new" else " " * 11
            gate = f"{max(gates)!s:>5}" if name == "new" else ""
            print(
                f"{head} | {name:9} {a[:, 0].mean():>7.2f} {a[:, 1].sum():>6.0f} {a[:, 2].sum():>7.0f} "
                f"{a[:, 3].sum():>6.0f} {a[:, 4].sum():>4.0f} {prop} | {gate}"
            )
        for what in ("trail", "object", "finds"):
            e = np.array([(b, c) for b, c, w in ret if w == what])
            if len(e):
                print(
                    f"      re-tether {what:6}: n {len(e):5d}"
                    f"  median {np.median(e[:, 0]):5.1f} -> {np.median(e[:, 1]):5.1f} m"
                    f"  p90 {np.percentile(e[:, 0], 90):5.1f} -> {np.percentile(e[:, 1], 90):5.1f} m"
                    f"  worse in {np.mean(e[:, 1] > e[:, 0] + 0.5) * 100:4.1f} %"
                )
        print(f"      group(): {np.median(ms):.2f} ms median per trial, max {max(ms):.1f} ms")


if __name__ == "__main__":
    main()
