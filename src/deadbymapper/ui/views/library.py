"""The map lists: maps the player can pick by hand (dashboard map picker) and the Maps / Learning pages' library
with each map's training."""

from __future__ import annotations

from typing import Any

from ...app import TEST_MAP_ID
from ...world.map_model import MapData

TEST_GROUP = "TEST"


def _realm_key(realm: str) -> str:
    return realm.removeprefix("The ").casefold()


def pickable_maps(reg: Any) -> list[dict[str, str]]:
    """Maps the player can pick by hand: the Test Arena first (the only map with layout data
    today), then every live map sorted by realm and name."""
    out = []
    if TEST_MAP_ID in reg:
        t = reg.get(TEST_MAP_ID)
        out.append({"id": t.id, "name": t.name, "realm": t.realm, "status": t.status, "group": TEST_GROUP})
    for m in sorted(reg.available(), key=lambda m: (_realm_key(m.realm), m.name.casefold())):
        if m.id != TEST_MAP_ID:
            out.append({"id": m.id, "name": m.name, "realm": m.realm, "status": m.status, "group": m.realm})
    return out


def library_view(snap: Any, maps: list[MapData], train: dict[str, Any]) -> dict[str, Any]:
    """The Maps page's library and the Learning page's training list. ``maps``: every live map, sorted by realm and
    name; ``train``: per map id, its training (views.learning.map_training)."""
    trials = {p.map_id: p.trials for p in snap.learn.maps}
    played = sorted(
        (m for m in maps if trials.get(m.id, 0) > 0),
        key=lambda m: (-train[m.id]["score"], m.name),
    )
    return {
        "counts": snap.map_counts,
        "maps": [
            {"id": m.id, "name": m.name, "realm": m.realm, "status": m.status, "train": train[m.id]} for m in maps
        ],
        "learned": {p.map_id: p.line() for p in snap.learn.maps},
        # the Learning page's list: every map played in learn mode, best trained first
        "training": [{"id": m.id, "name": m.name, "trials": trials[m.id], **train[m.id]} for m in played],
    }
