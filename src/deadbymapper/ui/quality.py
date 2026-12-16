"""How good the current position and data are - in words, at all times (docs/UI_DESIGN.md "Data quality").

The pane and the Live page show it always, not only when uncertain: a level (0-3 cells: none / low /
medium / high), what it rests on (checkpoints this trial, how long since the last one, the map's training
stage, the turn rate) and what would improve it NOW. Pure (tested); the bridge calls it once a tick and
publishes it change-only.

No false precision: no percentages, no metres, ages in coarse words ("just now", "2 min ago"). The level
follows what the pane is ALLOWED to draw (the display governor), never the raw status: an "area" or
"none" is low / none whatever the localizer believes, and only a LOCKED dot is high.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

LEVEL_WORDS = ("none", "low", "medium", "high")
CHECKPOINT_KINDS = ("generator", "exit_gate")


def age_words(seconds: float) -> str:
    """Coarse, honest: "just now" under 30 s, then whole minutes."""
    if seconds < 30:
        return "just now"
    m = int(round(seconds / 60.0))
    return "1 min ago" if m <= 1 else f"{m} min ago"


def checkpoints_of(items: Iterable[Any]) -> tuple[int, int]:
    """(how many, last_ns) of this trial's checkpoints: generators and exit gates the player worked on or
    marked, with a place on the route (``located``). Merely seen or stood at does not count: the position
    does not rest on it. A mark made before the route had a position is not."""
    n, last = 0, 0
    for d in items:
        if getattr(d, "kind", "") not in CHECKPOINT_KINDS or not bool(getattr(d, "located", True)):
            continue
        if getattr(d, "state", "touched") not in ("touched", "completed"):
            continue
        n += 1
        last = max(last, int(getattr(d, "last_ns", 0) or 0))
    return n, last


def quality_view(
    *,
    mode: str,
    player: Mapping[str, Any],
    map_status: str,
    map_known: bool,
    multi_floor: bool,
    checkpoints: int,
    last_checkpoint_ns: int,
    now_ns: int,
    training_stage: str = "",
    turn_rough: bool = False,
) -> dict[str, Any]:
    st = str(player.get("status") or "no_map")
    disp = str(player.get("display") or "")
    in_trial = mode in ("match", "loading")
    since = (now_ns - last_checkpoint_ns) / 1e9 if checkpoints > 0 and last_checkpoint_ns > 0 else -1.0
    cp = f"{checkpoints} checkpoint{'' if checkpoints == 1 else 's'}" if checkpoints > 0 else "no checkpoint yet"
    if checkpoints > 0 and since >= 0:
        cp += f", last {age_words(since)}"
    basis = [cp]
    if training_stage:
        basis.append(f"map: {training_stage.lower()}")
    if turn_rough:
        basis.append("turn rate rough")

    # the level follows what the pane may DRAW
    if not in_trial or not map_known or st == "no_map":
        level, status = 0, "no position"
    elif map_status == "stub" or (bool(player.get("relative")) and disp not in ("area", "none")):
        level, status = 0, "route only"
    elif disp == "none" or st == "no_fix":
        level, status = 0, "no position yet"
    elif disp == "area":
        level, status = 1, "rough area"
    elif st == "locked" and disp in ("", "dot"):
        level, status = 3, "locked"
    elif st == "converging":
        level, status = 2, "narrowing down"
    elif st == "lost":
        level, status = 1, "uncertain again"
    else:  # searching: an estimate
        level, status = 1, "estimate"

    # what would improve it now - one short phrase, never an instruction to do something unusual
    if not in_trial:
        improve = ""
    elif not map_known:
        improve = "the map name at the intro"
    elif map_status == "stub":
        improve = "map data for this map (nothing to do in game)"
    elif multi_floor:
        improve = "nothing in game: two floors show an area at most"
    elif level == 3:
        improve = ""
    elif st == "lost":
        improve = "keep moving: the route re-locates it"
    elif checkpoints == 0:
        improve = "work on a generator: each one is a checkpoint"
    else:
        improve = "another generator or an exit gate"

    return {
        "level": level,
        "word": LEVEL_WORDS[level],
        "status": status,
        "checkpoints": int(checkpoints),
        "since": "" if since < 0 else age_words(since),
        "training": training_stage,
        "basis": " · ".join(basis) if in_trial else "",
        "improve": improve,
    }


__all__ = ["LEVEL_WORDS", "age_words", "checkpoints_of", "quality_view"]
