"""Timeline items and manual labels.

The ``trial_timeline`` learner (vision lane) turns a recorded session into timeline items; every other
learner reads them through ``ctx.evidence_of("trial_timeline")``. Item kinds (all times are session
``ts_ns``; unknown fields are simply absent):

    {"kind": "state", "t_ns", "state": "menu"|"lobby"|"loading"|"intro"|"in_match"|"post_match", "conf"}
    {"kind": "trial", "index", "start_ns", "end_ns", "role": "survivor"|"killer", "map_id", "map_text",
     "map_score", "outcome": ""|"escaped"|"dead"}
    {"kind": "gen_counter", "t_ns", "remaining", "conf"}        first frame showing the new HUD value
    {"kind": "interaction", "t0_ns", "t1_ns", "what": "generator"|"exit_gate"|"heal"|..., "conf"}
    {"kind": "status", "t_ns", "status": <PlayerStatus value>, "conf"}
    {"kind": "cue", "t_ns", "cue": <TrialCue value>, "conf"}    trial-wide moment seen on the HUD
    {"kind": "terror", "t_ns", "present": true|false|null, "bpm", "level", "conf"}
        the game's Visual Terror Radius heart on the character, on change. ``present: null`` = the
        heart cannot be judged from here on (carried, hooked, sacrifice camera) - neither label.
    {"kind": "alignment", "trial", "x0", "y0", "psi_deg", "dpc"?, "placed_unix"?}
        where a trial's dead-reckoned route sits on the map (the player placed it after the trial):
        the route's origin (the spawn) is at (x0, y0) metres and the route is turned clockwise by
        psi_deg. Optional ``dpc`` = the mouse turn rate the route was drawn with (keeps a placement
        reproducible when the learned rate changes later), ``placed_unix`` = when. Consumed by the
        ``map_layout`` learner (localization/layout_learning.py); the review owner's label wins.

Manual labels use the same shape with ``"source": "manual"`` and live in ``knowledge/labels/`` as JSON
lists: ``<session id>.json`` (shared) and ``<session id>.<owner>.json`` (one file per author - a lane,
the post-match review screen - so authors never overwrite each other). They are ground truth from a
person looking at a recording: learners prefer them over detected items and use them to score detectors.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .store import KnowledgeStore

TIMELINE_KINDS = ("state", "trial", "gen_counter", "interaction", "status", "cue", "terror", "alignment")


def _labels_dir(store: KnowledgeStore) -> Path:
    return store.root / "labels"


def manual_labels(store: KnowledgeStore, session_id: str) -> list[dict[str, Any]]:
    """Every manual label of a session, from the shared file and all per-owner files."""
    root = _labels_dir(store)
    out: list[dict[str, Any]] = []
    for path in sorted([root / f"{session_id}.json", *root.glob(f"{session_id}.*.json")]):
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, list):
            out.extend({**item, "source": "manual"} for item in data if isinstance(item, dict) and item.get("kind"))
    return out


def write_manual_labels(store: KnowledgeStore, session_id: str, items: list[dict[str, Any]], owner: str = "") -> None:
    """Replace ONE author's labels for a session (``owner=""`` is the shared file)."""
    name = f"{session_id}.{owner}.json" if owner else f"{session_id}.json"
    path = _labels_dir(store) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(items, indent=1), encoding="utf-8")
    tmp.replace(path)


def items_of(timeline: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    """Items of one kind, time-ordered, manual labels first when two items share a timestamp."""
    key = "t0_ns" if kind == "interaction" else ("start_ns" if kind == "trial" else "t_ns")
    sel = [i for i in timeline if i.get("kind") == kind]
    return sorted(sel, key=lambda i: (int(i.get(key, 0)), 0 if i.get("source") == "manual" else 1))
