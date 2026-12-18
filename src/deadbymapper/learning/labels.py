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

from pathlib import Path
from typing import Any

from .store import KnowledgeStore, read_json, write_json

TIMELINE_KINDS = ("state", "trial", "gen_counter", "interaction", "status", "cue", "terror", "alignment")

# The player's placements change what ``map_layout`` builds. The app relearns the map at once, but a worker aggregate
# that read the labels BEFORE a placement and writes AFTER the app would drop it, and nothing would say so (review of
# M19). So every placement bumps a counter AFTER its label is written; a reader reads the counter BEFORE the labels and
# writes what it read into its section (``_meta.placed_rev``); a section whose number is not today's is owed a rebuild
# (``placed_owed``). The same order as the ledger's: what changes first, the note of it after.
PLACED_REV = "placed_rev.json"
PLACED_READERS = ("map_layout",)  # sections built from the player's placements


def placed_rev(store: KnowledgeStore, *, strict: bool = False) -> int:
    """``strict``: a counter file that stays locked raises (OSError) instead of reading as 0."""
    from .store import _read_json

    doc = _read_json(store.root / PLACED_REV, {}, strict=strict)
    rev = doc.get("rev") if isinstance(doc, dict) else None
    return int(rev) if isinstance(rev, int) else 0


def bump_placed_rev(store: KnowledgeStore) -> tuple[int, int]:
    """After a placement's label is written: (the number before, the number now). Strict: a counter that stays locked
    raises rather than starting again at 0 (a stale section would then look current)."""
    from .store import _read_json

    doc = _read_json(store.root / PLACED_REV, {}, strict=True)
    rev = doc.get("rev") if isinstance(doc, dict) else None
    before = int(rev) if isinstance(rev, int) else 0
    write_json(store.root / PLACED_REV, {"rev": before + 1})
    return before, before + 1


def section_placed_rev(section: dict[str, Any]) -> int:
    meta = section.get("_meta") if isinstance(section, dict) else None
    rev = meta.get("placed_rev") if isinstance(meta, dict) else None
    return int(rev) if isinstance(rev, int) else 0


def placed_owed(store: KnowledgeStore) -> list[str]:
    """Sections built from placements that miss one (their counter is not today's) - of a learner that has evidence at
    all (a folder whose learner never ran has nothing to rebuild; the app's one-map section alone is not one)."""
    now = placed_rev(store)
    out = []
    for name in PLACED_READERS:
        if not (store.root / "evidence" / name).is_dir():
            continue
        section = store.section(name)
        if section and section_placed_rev(section) != now:
            out.append(name)
    return out


def _labels_dir(store: KnowledgeStore) -> Path:
    return store.root / "labels"


def manual_labels(store: KnowledgeStore, session_id: str) -> list[dict[str, Any]]:
    """Every manual label of a session, from the shared file and all per-owner files."""
    root = _labels_dir(store)
    out: list[dict[str, Any]] = []
    for path in sorted([root / f"{session_id}.json", *root.glob(f"{session_id}.*.json")]):
        data = read_json(path, None)  # the app writes labels while the digest worker reads them
        if isinstance(data, list):
            out.extend({**item, "source": "manual"} for item in data if isinstance(item, dict) and item.get("kind"))
    return out


def write_manual_labels(store: KnowledgeStore, session_id: str, items: list[dict[str, Any]], owner: str = "") -> None:
    """Replace ONE author's labels for a session (``owner=""`` is the shared file)."""
    name = f"{session_id}.{owner}.json" if owner else f"{session_id}.json"
    path = _labels_dir(store) / name
    write_json(path, items)


def items_of(timeline: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    """Items of one kind, time-ordered, manual labels first when two items share a timestamp."""
    key = "t0_ns" if kind == "interaction" else ("start_ns" if kind == "trial" else "t_ns")
    sel = [i for i in timeline if i.get("kind") == kind]
    return sorted(sel, key=lambda i: (int(i.get(key, 0)), 0 if i.get("source") == "manual" else 1))
