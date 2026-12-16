"""Synthetic trials for the object grouping (localization/route_objects.py): generators visited, left, revisited from
another side, finished by the player or by teammates, a carry and a hook - and the same trial dead-reckoned with a
turn-rate error, a speed error and a slow heading wander, so a revisit lands metres off.

``drift`` is the size of the dead-reckoning error: the turn-rate scale error and the speed error are drawn with that
relative sigma, the heading wander with ``drift`` x 0.5 deg per sqrt(metre). ``tools/bench_route_objects.py`` reports
what it does to real revisits (metres off per metre walked), so the rows can be read against the owner's trials.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ..localization.route_edit import CARRIED_MPS, Gap, RouteInput

F64 = NDArray[np.float64]

HZ = 10.0
WALK_MPS = 4.0
SIDE_M = (1.4, 2.6)  # where the player stands: this far from the generator's centre, on one of its four sides
REPAIR_S = 80.0  # one survivor alone (no toolbox)


@dataclass
class VisitTrial:
    truth_x: F64
    truth_y: F64
    truth_head: F64  # degrees, 0 = up, clockwise
    rec_head: F64
    inp: RouteInput  # dead-reckoned
    gens: F64  # (7, 2) true generator places
    stop_gen: list[int]  # the generator of every stop in inp.stops, in order
    counter: list[tuple[float, int]] = field(default_factory=list)
    gates: list[tuple[float, float, int]] = field(default_factory=list)  # (t0, t1, gate index) visits of exit gates


def _place_gens(rng: np.random.Generator, n: int, size: float, gap: float) -> F64:
    pts: list[tuple[float, float]] = []
    while len(pts) < n:
        p = (float(rng.uniform(8, size - 8)), float(rng.uniform(8, size - 8)))
        if all(math.dist(p, q) >= gap for q in pts):
            pts.append(p)
    return np.array(pts)


def simulate(
    seed: int, drift: float = 0.05, *, size: float = 96.0, gap_m: float = 12.0, duration_s: float = 600.0,
    interrupt_p: float = 0.4, return_p: float = 0.65, carry_at_s: float | None = 260.0, gate_visits: int = 0,
) -> VisitTrial:  # fmt: skip
    """One trial (truth and record). ``gate_visits``: after the generators, the player visits exit gates this often
    (two gates on the edge of the square; every visit to a random one of them)."""
    rng = np.random.default_rng(seed)
    gens = _place_gens(rng, 7, size, gap_m)
    progress = np.zeros(7)
    done = np.zeros(7, dtype=bool)
    xs: list[float] = []
    ys: list[float] = []
    status: list[int] = []  # 0 walking, 1 at a generator, 2 carried, 3 hooked
    stops: list[tuple[int, int, int]] = []  # (i0, i1, gen)
    counter = [(0.0, 5)]
    remaining = 5
    pos = np.array([rng.uniform(10, size - 10), rng.uniform(10, size - 10)])
    teammate_at = sorted(rng.uniform(60, duration_s, size=3))  # teammates finish other generators
    carried = False
    gate_pos = np.array([[0.0, size * 0.3], [size, size * 0.8]])

    def walk_to(target: F64) -> None:
        nonlocal pos
        via = (pos + target) / 2 + rng.normal(0, 0.25 * float(np.linalg.norm(target - pos)) + 1.0, 2)
        for leg in (via, target):
            n = max(int(np.linalg.norm(leg - pos) / WALK_MPS * HZ), 1)
            for k in range(1, n + 1):
                q = pos + (leg - pos) * k / n
                xs.append(float(q[0]) + float(rng.normal(0, 0.05)))
                ys.append(float(q[1]) + float(rng.normal(0, 0.05)))
                status.append(0)
            pos = np.array(leg, dtype=float)

    def hold(seconds: float, st: int) -> None:
        for _ in range(max(int(seconds * HZ), 1)):
            xs.append(float(pos[0]))
            ys.append(float(pos[1]))
            status.append(st)

    def t_now() -> float:
        return len(xs) / HZ

    target = int(rng.integers(7))
    while t_now() < duration_s:
        while teammate_at and teammate_at[0] <= t_now() and remaining > 0:
            teammate_at.pop(0)
            free = [i for i in range(7) if not done[i] and i != target]
            if free:
                done[int(rng.choice(free))] = True
                remaining -= 1
                counter.append((t_now(), remaining))
        if remaining == 0:
            break
        if carry_at_s is not None and not carried and t_now() >= carry_at_s:
            carried = True
            hold(2.0, 0)
            hold(float(rng.uniform(6, 12)), 2)
            pos = pos + rng.normal(0, 12.0, 2)
            pos = np.clip(pos, 4, size - 4)
            hold(30.0, 3)
            continue
        if done[target]:
            options = [i for i in range(7) if not done[i]]
            target = int(rng.choice(options))
        ang = math.radians(90.0 * int(rng.integers(4)) + float(rng.normal(0, 12)))
        r = float(rng.uniform(*SIDE_M))
        side = gens[target] + r * np.array([math.sin(ang), -math.cos(ang)])
        walk_to(side)
        i0 = len(xs)
        need = (REPAIR_S - progress[target]) * float(rng.uniform(1.0, 1.25))
        stay = float(rng.uniform(6, 40)) if rng.random() < interrupt_p else need
        stay = min(stay, need)
        hold(stay, 1)
        progress[target] += stay
        finished = progress[target] >= REPAIR_S - 1e-6
        if finished:
            done[target] = True
            remaining -= 1
            counter.append((t_now() - 0.3, remaining))
            hold(0.5, 1)
        stops.append((i0, len(xs), target))
        if not finished and rng.random() < interrupt_p:
            flee = pos + rng.normal(0, 25.0, 2)
            walk_to(np.clip(flee, 4, size - 4))
            if rng.random() > return_p:
                options = [i for i in range(7) if not done[i] and i != target]
                if options:
                    target = int(rng.choice(options))
    gates: list[tuple[float, float, int]] = []
    for _ in range(gate_visits):
        gi = int(rng.integers(2))
        walk_to(gate_pos[gi] + rng.normal(0, 2.0, 2))
        t0 = t_now()
        hold(3.0, 1)
        gates.append((t0, t_now(), gi))

    tx, ty = np.array(xs), np.array(ys)
    st = np.array(status)
    n = len(tx)
    t = np.arange(n) / HZ
    step = np.hypot(np.diff(tx, prepend=tx[0]), np.diff(ty, prepend=ty[0]))
    moving = (step > 1e-3) & (st == 0)
    head = np.zeros(n)
    hd = np.degrees(np.arctan2(np.diff(tx), -np.diff(ty)))
    head[1:] = hd
    for i in range(1, n):  # hold the heading while standing
        if not moving[i]:
            head[i] = head[i - 1]
    # dead reckoning: turn scale error, speed error, heading wander; a random turn after every carry / hook
    k = float(rng.normal(0.0, drift))
    sp = 1.0 + float(rng.normal(0.0, drift))
    dturn = np.diff(head, prepend=head[0])
    dturn = (dturn + 180.0) % 360.0 - 180.0
    wander = np.cumsum(rng.normal(0.0, drift * 0.5, n) * np.sqrt(np.where(moving, step, 0.0)))
    rec_head = head[0] + np.cumsum(dturn * (1.0 + k)) + wander
    breaks = np.flatnonzero(np.diff((st >= 2).astype(int)) == -1) + 1
    for b in breaks:
        rec_head[b:] += float(rng.uniform(-180, 180))
    rec_step = np.where(st == 0, step * sp, 0.0)
    r = np.radians(rec_head)
    rx = np.cumsum(rec_step * np.sin(r))
    ry = np.cumsum(-rec_step * np.cos(r))
    length = np.cumsum(rec_step)
    gaps = []
    for i0, i1 in _runs(st >= 2):
        carried_s = float((st[i0:i1] == 2).sum()) / HZ
        gaps.append(Gap(float(t[i0]), float(t[min(i1, n - 1)]), "carry", CARRIED_MPS * carried_s))
    stop_t = [(float(t[a]), float(t[b - 1]), "generator") for a, b, _g in stops]
    gate_t = [(a, b, "exit_gate") for a, b, _g in gates]
    inp = RouteInput(t, rx, ry, length, tuple(gaps), tuple(stop_t + gate_t), counter=tuple(counter))
    return VisitTrial(tx, ty, head, rec_head, inp, gens, [g for _a, _b, g in stops], counter, gates)


def _runs(mask: NDArray[np.bool_]) -> list[tuple[int, int]]:
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out
