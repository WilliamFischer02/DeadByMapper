# ruff: noqa
# Research script of lane m22/hud (2026-12-19). NOT app code.
"""C4, first look: the LIVE v6 portrait events of each fresh session (events.jsonl, ``h9_live.live_events``) scored
with the same rules as the replays (``h5_score.score_runs`` / ``score_deaths``; the reads for the safe windows come from
the v6 replay).

    uv run python h10_live_score.py
"""

import common
import h5_score as H
import h9_live as L

_orig = H.replay


def replay(variant, name):
    if variant != "live":
        return _orig(variant, name)
    meta = common.read_json(common.OUT / "crops" / f"{name}.json")
    base = _orig("legacy", name)
    return {"events": L.live_events(name.rsplit("_t", 1)[0], meta["start_ns"], meta["end_ns"]), "reads": base["reads"]}


H.replay = replay
H.score_runs("new", ["live"])
H.score_deaths("new", ["live"])
