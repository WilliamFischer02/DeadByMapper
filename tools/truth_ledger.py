"""The truth ledger on the owner's pinned trials (localization/truth_ledger.py; docs/research/2026-12-16/truth.md).

    uv run python tools/truth_ledger.py --knowledge <COPY of the knowledge folder> [--json <out>]

For each trial with player keyframes: leave-one-out error at the hidden point, keep-k-per-piece errors next to what the
simulator promised, the controls (random time, the other trial's route), the dead-reckoning scales the points imply,
the gate / outer-wall points' distance from the published outline, cross-trial corrections, and the automatic
placement scored against the pins. Read-only on the folder given; work on a copy.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from deadbymapper.learning.store import KnowledgeStore  # noqa: E402
from deadbymapper.localization import route_autoplace as ap  # noqa: E402
from deadbymapper.localization import truth_ledger as tl  # noqa: E402
from deadbymapper.localization.layout_learning import map_trials  # noqa: E402
from deadbymapper.localization.route_edit import Anchor, RouteEdit, RouteInput  # noqa: E402
from deadbymapper.localization.route_solve import route_input_from, solve_route  # noqa: E402
from deadbymapper.world.map_registry import MapRegistry  # noqa: E402

TRIALS = {"2026-12-16_130138": "ormond.mount_ormond_resort", "2026-12-16_164926": "forsaken_boneyard.dead_sands",
          "2026-12-15_221311": "macmillan_estate.coal_tower"}  # fmt: skip


def load(store: KnowledgeStore, session: str, map_id: str) -> tuple[Any, RouteInput, RouteEdit] | None:
    for td in map_trials(store, map_id):
        if td.key.startswith(session + "#") and td.manual is not None:
            r = td.route(td.aligned_dpc)
            anchors = td.edit_anchors(r, (*td.manual[:3], td.manual_scale))
            return td, route_input_from(td, td.aligned_dpc, r), RouteEdit(
                *td.manual[:3], td.manual_scale, anchors, td.joins, td.splits)  # fmt: skip
    return None


def fmt(s: dict[str, float]) -> str:
    return f"{s['median']:.1f} / {s['p90']:.1f} m (n={s['n']})" if s["n"] else "-"


def autoplace_rows(td: Any, inp: RouteInput, edit: RouteEdit, m: Any, section: dict[str, Any]) -> dict[str, Any]:
    groups = tl.player_groups(edit.anchors)
    pts = [g[0] for g in groups]
    spots = ap.learned_places(section.get(m.id, {}), exclude=td.key) or []
    props = ap.propose_placed(inp, m, spots, None, 5)
    if not props:
        return {"proposals": 0}

    def err(p: Any, only_first_piece: bool = False) -> float:
        ds = []
        for a in pts:
            if only_first_piece and tl.piece_of(inp, a.t) != 0:
                continue
            ds.append(math.hypot(float(np.interp(a.t, inp.t, p.x)) - a.x, float(np.interp(a.t, inp.t, p.y)) - a.y))
        return float(np.median(ds)) if ds else float("nan")

    errs = [err(p) for p in props]
    first = [err(p, True) for p in props]
    out: dict[str, Any] = {"proposals": len(props), "share": [round(p.proposal.share, 3) for p in props],
                           "best_err_m": errs[0], "best_of5_m": min(errs), "first_piece_best_m": first[0],
                           "first_piece_best_of5_m": float(np.nanmin(first))}  # fmt: skip
    # guided questions answered with the owner's word: the place the route solved through ALL their points has at the
    # asked moment (an answer the owner would have given if their points are right there)
    full = solve_route(inp, tl.edit_without(edit, groups, list(range(len(groups)))))
    for start_name, base in (("from_best_guess", replace(props[0].proposal.edit, anchors=(), joins=())),
                             ("from_owner_placement", replace(edit, anchors=(), joins=()))):  # fmt: skip
        asked: list[Anchor] = []
        reach = []
        for _ in range(3):
            q = ap.ask_next(inp, m, spots, replace(base, anchors=tuple(asked)))
            if q is None:
                break
            x, y = full.at(q.t, inp.t)
            asked.append(Anchor(q.t, "point", x, y, 2.0))
            sol = solve_route(inp, replace(base, anchors=tuple(sorted(asked, key=lambda a: a.t))))
            e = [tl._err(sol.x, sol.y, inp.t, gg) for gg in groups]
            near = min(abs(gg[0].t - q.t) for gg in groups)
            reach.append({"asked_t": round(q.t, 1), "nearest_point_s": round(near, 1),
                          "median_m": round(float(np.median(e)), 1),
                          "p90_m": round(float(np.percentile(e, 90)), 1)})  # fmt: skip
        out[f"ask_next_{start_name}"] = reach
    return out


def main() -> int:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--knowledge", required=True)
    ap_.add_argument("--json")
    ap_.add_argument("--no-autoplace", action="store_true")
    args = ap_.parse_args()
    store = KnowledgeStore(Path(args.knowledge))
    reg = MapRegistry.load()
    section = store.section("map_layout").get("by_map", {})
    loaded = {s: v for s, mid in TRIALS.items() if (v := load(store, s, mid)) is not None}
    report: dict[str, Any] = {}
    print("CAVEAT: the owner placed these points on a page that SHOWED the program's route; agreement may be partly "
          "the suggestion's (no point is 'blind').\n")  # fmt: skip
    for s, (td, inp, edit) in loaded.items():
        m = reg.get(TRIALS[s])
        groups = tl.player_groups(edit.anchors)
        n_player = sum(len(g) for g in groups)
        loo = tl.leave_one_out(inp, edit)
        rep: dict[str, Any] = {"map": m.id, "player_points": n_player, "groups": len(groups), "pieces": len(inp.pieces),
                               "dpc": td.aligned_dpc, "scale": edit.scale}  # fmt: skip
        rep["loo"] = [(round(h.t, 1), h.kind, h.piece, round(h.err_m, 2), h.left_in_piece) for h in loo]
        rep["loo_summary"] = tl.summary([h.err_m for h in loo])
        rep["loo_with_neighbours"] = tl.summary([h.err_m for h in loo if h.left_in_piece >= 1])
        for law in ("turn", "distance"):
            rep[f"loo_law_{law}"] = tl.summary([h.err_m for h in tl.leave_one_out(inp, edit, law=law)])
        rep["keep_k"] = {k: tl.summary(tl.keep_k(inp, edit, k)) for k in (1, 2, 3, 5)}
        rep["control_random_time"] = tl.summary(tl.random_time_errors(inp, edit))
        others = [v for o, v in loaded.items() if o != s]
        if others:
            rep["control_other_route"] = tl.summary(tl.swap_route(others[0][1], edit, float(inp.t[-1])))
        sc = tl.scales(inp, edit)
        rep["scales"] = asdict(sc)
        rep["chords"] = [(c.piece, round(c.t0), round(c.t1), round(c.route_m, 1), round(c.map_m, 1),
                          round(c.turn_deg, 1)) for c in tl.chords(inp, edit)]  # fmt: skip
        poly = np.asarray(m.bounds_polygon_m or [], float)
        rep["wall_points"] = [
            (round(a.t, 1), a.kind, a.wall, a.snapped, round(tl.distance_to_outline(a.x, a.y, poly), 2))
            for g in groups for a in g if a.kind == "exit_gate" or a.wall == "outer"
        ]  # fmt: skip
        rep["gap_jumps"] = [asdict(j) for j in tl.gap_jumps(inp, edit)]
        if not args.no_autoplace:
            try:
                rep["autoplace"] = autoplace_rows(td, inp, edit, m, section)
            except Exception as e:  # a research row: report it
                rep["autoplace"] = {"error": repr(e)}
        report[s] = rep
        print(f"== {s} {m.id}: {n_player} player points in {len(groups)} groups, {len(inp.pieces)} pieces")
        print(f"  leave-one-out: {fmt(rep['loo_summary'])}; with >=1 point left on its piece: "
              f"{fmt(rep['loo_with_neighbours'])}; law turn {fmt(rep['loo_law_turn'])}, distance "
              f"{fmt(rep['loo_law_distance'])}")  # fmt: skip
        for k, v in rep["keep_k"].items():
            print(f"  keep {k}/piece: {fmt(v)}   (simulator promised ~{tl.SIM_PROMISE_M[k]} m median)")
        print(f"  CONTROL random time: {fmt(rep['control_random_time'])}; other trial's route: "
              f"{fmt(rep.get('control_other_route', tl.summary([])))}")  # fmt: skip
        print(f"  scales: {rep['scales']}")
        for j in rep["gap_jumps"]:
            print(f"  gap {j['why']} {j['t0']:.0f}-{j['t1']:.0f} s: moved "
                  f"{j['move_m']:.1f} m (limit {j['limit_m']:.0f}), "
                  f"heading jump {j['turn_jump_deg']:.0f} deg, both pieces pinned: {j['pinned_both']}")  # fmt: skip
        print(f"  wall points (t, kind, wall, snapped, dist to outline m): {rep['wall_points']}")
        if "autoplace" in rep:
            print(f"  autoplace: {rep['autoplace']}")
    # cross-trial corrections: length scale / turn scale measured on A applied to B
    keys = [k for k in loaded if k in ("2026-12-16_130138", "2026-12-16_164926")]
    if len(keys) == 2:
        cross = {}
        for a_key, b_key in ((keys[0], keys[1]), (keys[1], keys[0])):
            sa = report[a_key]["scales"]
            td, inp, edit = loaded[b_key]
            base = tl.summary([h.err_m for h in tl.leave_one_out(inp, edit)])["median"]
            row = {"base": base}
            if math.isfinite(sa["length_scale"]) and sa["length_n"] >= 3:
                e2 = replace(edit, scale=edit.scale * sa["length_scale"])
                row["length_from_other"] = tl.summary([h.err_m for h in tl.leave_one_out(inp, e2)])["median"]
            if math.isfinite(sa["turn_scale_k"]):
                d2 = td.aligned_dpc * (1.0 + sa["turn_scale_k"])
                inp2 = route_input_from(td, d2, td.route(d2))
                row["turn_from_other"] = tl.summary([h.err_m for h in tl.leave_one_out(inp2, edit)])["median"]
            cross[f"{a_key} -> {b_key}"] = row
            print(f"  correction {a_key} -> {b_key}: {row}")
        report["cross"] = cross
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
