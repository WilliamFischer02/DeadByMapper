"""Load every placed trial with the player's own keyframes (route solver truth), baseline numbers."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from common import KNOW

from deadbymapper.learning.store import KnowledgeStore
from deadbymapper.localization import truth_ledger as tl
from deadbymapper.localization.layout_learning import map_trials
from deadbymapper.localization.route_edit import RouteEdit, RouteInput
from deadbymapper.localization.route_solve import route_input_from

# time order of the trials with the player's own points; DEV = positions 1, 3, 5, 7, 9 (chosen before any result)
TRUTH = ["2026-12-15_212701", "2026-12-15_221311", "2026-12-16_103224", "2026-12-16_130138", "2026-12-16_164926",
         "2026-12-16_222953", "2026-12-16_225158", "2026-12-17_104951", "2026-12-17_112007", "2026-12-17_113232",
         "2026-12-17_115841"]  # fmt: skip
DEV = set(TRUTH[0::2][:5])
HELD = [s for s in TRUTH if s not in DEV]


def store() -> KnowledgeStore:
    return KnowledgeStore(KNOW)


def session_map(sess: str) -> str | None:
    p = KNOW / "evidence" / "trial_tracks" / f"{sess}.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    for it in d.get("items", []):
        if it.get("kind") == "track":
            return str(it.get("map_id"))
    return None


def load(st: KnowledgeStore, sess: str) -> tuple[Any, RouteInput, RouteEdit] | None:
    mid = session_map(sess)
    if not mid:
        return None
    for td in map_trials(st, mid):
        if td.key.startswith(sess + "#") and td.manual is not None:
            r = td.route(td.aligned_dpc)
            anchors = td.edit_anchors(r, (*td.manual[:3], td.manual_scale))
            return td, route_input_from(td, td.aligned_dpc, r), RouteEdit(
                *td.manual[:3], td.manual_scale, anchors, td.joins, td.splits)  # fmt: skip
    return None


if __name__ == "__main__":
    st = store()
    out = {}
    for s in TRUTH:
        t0 = time.time()
        v = load(st, s)
        if v is None:
            print(s, "not loadable")
            continue
        td, inp, edit = v
        groups = tl.player_groups(edit.anchors)
        loo = tl.leave_one_out(inp, edit)
        jumps = tl.gap_jumps(inp, edit)
        e = [h.err_m for h in loo]
        out[s] = {"key": td.key, "dpc": td.aligned_dpc, "groups": len(groups), "pieces": len(inp.pieces),
                  "loo": [(h.t, h.piece, h.err_m, h.left_in_piece) for h in loo], "summary": tl.summary(e),
                  "jumps": [(j.t0, j.t1, j.why, j.turn_jump_deg, j.pinned_both, j.move_m) for j in jumps]}  # fmt: skip
        print(s, "DEV" if s in DEV else "HELD", td.key, f"dpc {td.aligned_dpc:.4f}", "groups", len(groups),
              "pieces", len(inp.pieces), "loo", {k: round(v, 1) for k, v in tl.summary(e).items()},
              f"{time.time() - t0:.1f}s", flush=True)  # fmt: skip
        for j in jumps:
            print(
                "   gap", j.why, round(j.t0), round(j.t1), "turn jump", round(j.turn_jump_deg, 1), "both", j.pinned_both
            )
    Path(sys.argv[1] if len(sys.argv) > 1 else KNOW.parent.parent / "truth_base.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8"
    )
