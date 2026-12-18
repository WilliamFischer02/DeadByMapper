# ruff: noqa
# Research script of lane m20/landmarks (2026-12-17). Not shipped, not wired; reads the lane's scratch copy only.
# Positions in map metres along every trial the owner placed (route_solve with the player's own keyframes), at the route's samples.
# Run with the repository's interpreter: uv run python <this> <knowledge copy> <out.json>
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "2"
import sys, json
from pathlib import Path
import numpy as np
from deadbymapper.learning.store import KnowledgeStore
from deadbymapper.localization.layout_learning import map_trials
from deadbymapper.localization.route_edit import RouteEdit
from deadbymapper.localization.route_solve import route_input_from, solve_route
from deadbymapper.localization import truth_ledger as tl
store = KnowledgeStore(Path(sys.argv[1]))
maps = sorted({e.get("map_id") for e in store.evidence("trial_tracks") if e.get("kind") == "track" and e.get("map_id")})
out = {}
for mid in maps:
    for td in map_trials(store, mid):
        if td.manual is None:
            continue
        r = td.route(td.aligned_dpc)
        anchors = td.edit_anchors(r, (*td.manual[:3], td.manual_scale))
        inp = route_input_from(td, td.aligned_dpc, r)
        sol = solve_route(inp, RouteEdit(*td.manual[:3], td.manual_scale, anchors, td.joins, td.splits))
        groups = tl.player_groups(anchors)
        out[td.key] = {"map": mid, "t": np.round(inp.t, 2).tolist(), "x": np.round(sol.x, 2).tolist(), "y": np.round(sol.y, 2).tolist(),
                       "player_groups": len(groups), "guess": bool(getattr(td, "guess", False)),
                       "player_t": [round(g[0].t, 1) for g in groups]}
        print(td.key, mid, len(inp.t), "player groups", len(groups), "guess", out[td.key]["guess"], flush=True)
Path(sys.argv[2]).write_text(json.dumps(out))
