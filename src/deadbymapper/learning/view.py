"""Immutable snapshot of learn mode for the UI (part of ``AppSnapshot``)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .readiness import Pace, ReadinessInput, input_from_entry, pace_of


@dataclass(frozen=True, slots=True)
class LearnTopic:
    """One thing the app has learned, in player-facing words."""

    key: str  # learner / knowledge section name
    title: str  # e.g. "Generator sounds"
    detail: str  # e.g. "14 examples from 4 trials"
    level: float = 0.0  # 0..1 how well-established this knowledge is (drives a meter, never shown as a number)
    trend: float = 0.0  # change of ``level`` contributed by the most recent digest (0 = unchanged)


@dataclass(frozen=True, slots=True)
class MapProgress:
    """What play has taught about one map - the numbers behind the Maps page and the Routes page."""

    map_id: str
    trials: int = 0  # trials recorded there
    placed: int = 0  # of them, routes that sit on the map (by the player, or a confident alignment)
    spots: int = 0  # generator spots from those routes
    confirmed: int = 0  # of them, found in two trials or more: only these steer the live map
    waiting_for: str = ""  # "" | "map outline" | "floors": why nothing can be learned there yet
    stale: bool = False  # the last rebuild failed: this is what was known before
    # what the training bar is computed from (learning/readiness.py): the same entry, in its terms
    basis: ReadinessInput | None = field(default=None, compare=False)
    # its trials NOT placed by hand ("<session>#<i>", oldest first): what the forecast may suggest placing
    unplaced: tuple[str, ...] = field(default=(), compare=False)
    placed_keys: tuple[str, ...] = field(default=(), compare=False)  # its trials placed by hand

    def line(self) -> str:
        """One plain sentence for the player."""
        return self._line() + (" (the last update failed, see logs/digest.log)" if self.stale else "")

    def _line(self) -> str:
        played = f"{self.trials} trial{'' if self.trials == 1 else 's'} recorded"
        if self.waiting_for in {"floors", "map outline"}:
            why = "two floors" if self.waiting_for == "floors" else "no layout yet"
            return f"{played}, {why}: nothing is learned from routes here yet"
        if self.placed == 0:
            return f"{played}, no route placed yet"
        head = f"{self.placed} of {self.trials} route{'' if self.trials == 1 else 's'} placed"
        if self.spots == 0:
            return f"{head}, no generator spots from them"
        spots = f"{self.spots} generator spot{'' if self.spots == 1 else 's'}"
        if self.confirmed == 0:
            return f"{head}, {spots} seen once (a spot counts once two trials agree)"
        return f"{head}, {spots}, {self.confirmed} confirmed by a second trial"


def map_progress(section: dict[str, Any], *, min_trials: int = 2) -> tuple[MapProgress, ...]:
    """Per map, from the ``map_layout`` knowledge section."""
    out = []
    for map_id, k in sorted((section.get("by_map") or {}).items()):
        gens = k.get("generators") or []
        out.append(
            MapProgress(
                map_id=str(map_id),
                trials=int(k.get("trials") or 0),
                placed=int(k.get("aligned") or 0),
                spots=len(gens),
                confirmed=sum(1 for c in gens if int(c.get("trials") or 0) >= min_trials),
                waiting_for=str(k.get("waiting_for") or ""),
                stale=bool(k.get("stale")),
                basis=input_from_entry(str(map_id), k, has_outline=True),
                unplaced=tuple(
                    sorted(
                        str(key)
                        for key, a in (k.get("alignments") or {}).items()
                        if str((a or {}).get("source") or "") != "manual"
                    )
                ),
                placed_keys=tuple(
                    sorted(
                        str(key)
                        for key, a in (k.get("alignments") or {}).items()
                        if str((a or {}).get("source") or "") == "manual"
                    )
                ),
            )
        )
    return tuple(out)


def training_pace(maps: tuple[MapProgress, ...]) -> Pace:
    """The player's own pace (confirmed spots per placed trial), from every map's entry."""
    return pace_of(m.basis for m in maps if m.basis is not None)


@dataclass(frozen=True, slots=True)
class LearnView:
    enabled: bool = False  # learn mode is on (sessions are recorded with picture + sound)
    recording: bool = False  # media is being written right now
    paused: str = ""  # why nothing is recorded although learn mode is on: "" | "disk" (too little free space)
    free_gb: float = 0.0  # with paused == "disk": what the drive has left ...
    need_gb: float = 0.0  # ... and the floor below which learn mode does not write
    session: str = ""  # current session folder name
    recorded_min: float = 0.0  # minutes of video in the current session
    media_gb: float = 0.0  # raw media currently on disk (pruned automatically after digestion)
    extracted_gb: float = 0.0  # what was extracted from all trials so far and stays (its own limit)
    sessions_digested: int = 0
    sessions_pending: int = 0
    auto: bool = True  # pending sessions are learned by themselves (False: replay, learn.auto_digest off)
    trials_learned: int = 0
    digest_state: str = "idle"  # "idle" | "waiting" (trial in progress) | "digesting" | "error"
    digest_detail: str = ""  # one line: what is being digested / what went wrong
    topics: tuple[LearnTopic, ...] = ()
    maps: tuple[MapProgress, ...] = ()  # what play has taught about each map played so far
    last_gain: tuple[str, ...] = ()  # player-facing lines from the most recent digest ("+2 generator spots ...")
