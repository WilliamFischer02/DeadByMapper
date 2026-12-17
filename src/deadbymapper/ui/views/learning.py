"""The Learning page and the recorder card: learn mode, the digest, what was learned, how well each map is trained,
and the one-line "what the app is doing" (top right of every dashboard page)."""

from __future__ import annotations

import dataclasses
from typing import Any

from ...learning.forecast import forecast, forecast_dict
from ...learning.readiness import Readiness, ReadinessInput, readiness
from ...learning.view import LearnView, MapProgress, training_pace
from ...world.map_model import MapData

# Footage budget (settings.learn.keep_media_gb) offered on the Learning page. Older trials keep what was
# learned from them; only their video and sound go (learning/digest.prune_media, after the next digest).
FOOTAGE_GB = (10.0, 20.0, 30.0, 50.0)


def readiness_dict(r: Readiness) -> dict[str, Any]:
    return {
        "score": round(r.score, 3),
        "stage": r.stage,
        "level": r.level,
        "limit": r.limit,
        "left": r.left,
        "basis": r.basis,
    }


def training_inputs(maps: list[MapData], progress: tuple[MapProgress, ...], turn_rough: bool) -> list[ReadinessInput]:
    """Per map, the readiness input: what the knowledge base holds about it plus its map data (outline, floors,
    checked in game) and how settled the turn rate is."""
    by_id = {p.map_id: p for p in progress}
    out = []
    for m in maps:
        has_outline = m.status != "stub"
        verified = m.status == "verified" or (bool(m.floors) and all(f.verified for f in m.floors))
        p = by_id.get(m.id)
        base = p.basis if p is not None and p.basis is not None else ReadinessInput(map_id=m.id)
        out.append(
            dataclasses.replace(
                base,
                has_outline=has_outline and (base.has_outline or p is None),
                multi_floor=m.is_multi_floor or base.multi_floor,
                verified=verified,
                turn_rough=turn_rough,
            )
        )
    return out


def map_training(maps: list[MapData], progress: tuple[MapProgress, ...], turn_rough: bool) -> dict[str, Any]:
    """Per map id, how well trained it is (learning/readiness.py)."""
    pace = training_pace(progress)
    return {inp.map_id: readiness_dict(readiness(inp, pace)) for inp in training_inputs(maps, progress, turn_rough)}


def map_forecast(maps: list[MapData], progress: tuple[MapProgress, ...], turn_rough: bool) -> dict[str, Any]:
    """The "How close are you?" card (learning/forecast.py): the maps in play are the live maps without test arenas."""
    live = [m for m in maps if m.status != "synthetic"]
    f = forecast(
        training_inputs(live, progress, turn_rough),
        training_pace(progress),
        [m.id for m in live],
        names={m.id: m.name for m in live},
        unplaced={p.map_id: p.unplaced for p in progress},
    )
    return forecast_dict(f)


def learn_view_dict(lv: LearnView) -> dict[str, Any]:
    return {
        "enabled": lv.enabled,
        "recording": lv.recording,
        "paused": lv.paused,  # "" | "disk": learn mode is on and nothing is being kept
        "freeGb": round(lv.free_gb, 1),
        "needGb": round(lv.need_gb, 1),
        "session": lv.session,
        "recordedMin": round(lv.recorded_min, 1),
        "mediaGb": round(lv.media_gb, 2),
        "digested": lv.sessions_digested,
        "pending": lv.sessions_pending,
        "trials": lv.trials_learned,
        "digestState": lv.digest_state,
        "auto": lv.auto,  # False: recordings are not learned from by themselves
        "digestDetail": lv.digest_detail,
        "topics": [
            {
                "key": t.key,
                "title": t.title,
                "detail": t.detail,
                "level": round(min(max(t.level, 0.0), 1.0), 3),
                "trend": round(t.trend, 3),
            }
            for t in lv.topics
        ],
        "lastGain": list(lv.last_gain),
    }


def activity_view(mode: str, *, app_mode: str, game_running: bool, learn: LearnView, saving: bool) -> dict[str, Any]:
    """What the app is doing right now, in one title and one line (top right of every dashboard page).

    ``kind``: live_learning | live | learning | saving | problem | ready | idle | demo. ``busy`` = do not
    close the window now. Closing is never destructive (a stopped digest is picked up by the next
    start), but the recording in work is then begun again - the player should know before, not after."""
    n = learn.sessions_pending
    left = f"{n} recording{'' if n == 1 else 's'} to go" if n > 0 else ""

    def view(kind: str, title: str, detail: str, busy: bool) -> dict[str, Any]:
        return {"kind": kind, "title": title, "detail": detail, "busy": busy}

    if app_mode == "demo":
        return view("demo", "Demo", "A simulated trial, nothing is learned", False)
    if mode in ("loading", "match"):
        if learn.enabled and not learn.paused:
            return view("live_learning", "In a trial, recording", "It learns from this trial afterwards", True)
        why = "Learn mode is paused: the drive is too full" if learn.enabled else "Learn mode is off: not recorded"
        return view("live", "In a trial", why, True)
    if saving:
        return view("saving", "Saving your route", "Updating what is known of this map", True)
    if learn.digest_state == "digesting":
        return view(
            "learning", "Learning from your trials", f"{left or 'Putting it together'} · keep the app open", True
        )
    if learn.digest_state == "error":
        return view("problem", "Learning stopped", "See the Learning page", False)
    if n > 0 and not learn.auto:  # nothing will start by itself: never "keep the app open" for good
        return view("idle", "Idle", f"{left}, automatic learning is off", False)
    if n > 0:
        return view("learning", "About to learn", f"{left} · keep the app open", True)
    if game_running:
        return view("ready", "Ready", "The game is open, waiting for a trial", False)
    return view("idle", "Idle", "Nothing running, safe to close", False)
