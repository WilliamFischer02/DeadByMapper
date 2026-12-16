"""Layered map identification - fuses every source into one decision.

Sources, strongest first:
    MANUAL      the player picked/confirmed a map in the UI (always wins)
    LOG         a VERIFIED rule in data/game/log_rules.json matched a token that a map lists in log_ids
    OCR_INTRO   the map title the game shows as the trial starts (needs 2 agreeing reads)
    OCR_MENU    the map name in the pause/TAB menu (player can open it if detection is unsure)
    VISUAL      future image classifier
Ambiguity (two maps within 5 points) -> MapAmbiguous for a one-tap confirm chip in the UI.

A map belongs to ONE trial. ``MapCleared`` is published when the map shown so far is the previous
trial's: the trial it came from was left at least ``NEW_TRIAL_GAP_NS`` ago, no map has come since, and
now a loading screen shows or a trial begins. A shorter spell outside IN_MATCH - one misread screen or
several in a row - is not a new trial, and a map that arrived AFTER the last trial (picked by hand in
the lobby, a title read early) is this trial's and stays.
"""

from __future__ import annotations

import logging
from collections import defaultdict

from ..core.bus import EventBus
from ..core.clock import Clock
from ..core.events import (
    LogEvent,
    MapAmbiguous,
    MapCandidate,
    MapCleared,
    MapIdentified,
    MapSource,
    MatchState,
    MatchStateChanged,
    UserMapOverride,
)
from ..world.map_registry import MapRegistry
from ..world.match_model import SCOREBOARD_MAX_S
from .map_title import title_consensus

log = logging.getLogger(__name__)

OCR_ACCEPT = 0.85
OCR_READS = 2
AMBIGUITY_MARGIN = 0.05
# Out of IN_MATCH for less than this and back in: the same trial (a misread screen), its map stays.
# Between two real trials lie the tally screen, the lobby and a loading screen: a minute at least.
NEW_TRIAL_GAP_NS = 20_000_000_000


def candidates_from_text(registry: MapRegistry, text: str, source: MapSource, ts_ns: int) -> list[MapCandidate]:
    # raw_text: the map's own name, never the text that was read (it may be more than a title)
    return [
        MapCandidate(ts_ns=ts_ns, map_id=m.map_id, confidence=m.score / 100.0, source=source, raw_text=m.matched_alias)
        for m in registry.match_text(text)
    ]


class MapIdentifier:
    def __init__(self, registry: MapRegistry, clock: Clock) -> None:
        self.registry = registry
        self.clock = clock
        self.bus: EventBus | None = None
        self.current: str | None = None
        self.current_source: MapSource | None = None
        self._ocr_votes: dict[str, list[float]] = defaultdict(list)
        self._tops: dict[int, tuple[str | None, float]] = {}  # per title read (ts): its sole candidate
        self.shown: str | None = None  # the map the rest of the app holds (whoever published it)
        self._state = MatchState.OFFLINE
        self._left_trial_ns: int | None = None  # IN_MATCH was left then and no map has come since
        self._only_scoreboard = False  # nothing but the scoreboard has been seen since then

    def attach(self, bus: EventBus) -> None:
        self.bus = bus
        bus.subscribe(MapCandidate, self.on_candidate)
        bus.subscribe(UserMapOverride, self._on_override)
        bus.subscribe(LogEvent, self._on_log)
        bus.subscribe(MatchStateChanged, self._on_state)
        # also the maps we did not publish ourselves (demo driver, a replayed session's context)
        bus.subscribe(MapIdentified, self._on_identified)

    def _on_override(self, e: UserMapOverride) -> None:
        self._identify(e.map_id, 1.0, MapSource.MANUAL, e.ts_ns)
        self._fresh(e.map_id)  # the model and the localizer take the player's pick directly

    def _on_identified(self, e: MapIdentified) -> None:
        self._fresh(e.map_id)

    def _fresh(self, map_id: str) -> None:
        if map_id in self.registry:
            self.shown = map_id
            self._left_trial_ns = None

    def _on_state(self, e: MatchStateChanged) -> None:
        prev, self._state = self._state, e.state
        if e.state in (MatchState.LOBBY, MatchState.MENU, MatchState.OFFLINE):
            self.current = None
            self.current_source = None
            self._ocr_votes.clear()
            self._tops.clear()
        # ``_left_trial_ns``: the trial the shown map belongs to was left then, and no map has come since.
        away_ns = e.ts_ns - self._left_trial_ns if self._left_trial_ns is not None else 0
        stale = self._left_trial_ns is not None and away_ns >= NEW_TRIAL_GAP_NS
        if e.state != MatchState.IN_MATCH:
            self._only_scoreboard = e.state == MatchState.POST_MATCH and (
                prev == MatchState.IN_MATCH or self._only_scoreboard
            )
        if e.state == MatchState.IN_MATCH:
            if prev != MatchState.IN_MATCH and self._left_trial_ns is not None:
                # straight from the scoreboard: SPECTATE or a misread one, the same trial either way (its map and its
                # finds are the player's review) - the rule of match_model.reentry
                if stale and not (self._only_scoreboard and away_ns <= SCOREBOARD_MAX_S * 1e9):
                    self._clear(e.ts_ns, "a trial began and its map is not known")
                self._left_trial_ns = None  # a short gap: the same trial goes on with its map
        elif prev == MatchState.IN_MATCH:
            self._left_trial_ns = e.ts_ns
        elif e.state == MatchState.LOADING and prev != MatchState.LOADING:
            self._ocr_votes.clear()  # whatever was read before the loading screen was not this trial's title
            self._tops.clear()
            if stale:
                self._clear(e.ts_ns, "the next trial is loading")

    def _clear(self, ts_ns: int, reason: str) -> None:
        self.current = None
        self.current_source = None
        self._ocr_votes.clear()
        self._tops.clear()
        if self.shown is None:
            return
        log.info("map cleared (%s): %s", self.shown, reason)
        self.shown = None
        if self.bus:
            self.bus.publish(MapCleared(ts_ns=ts_ns, reason=reason))

    def _on_log(self, e: LogEvent) -> None:
        if e.kind != "map_hint":
            return
        token = str(e.data.get("token") or e.data.get("map") or e.data.get("path") or "")
        map_id = self.registry.by_log_token(token.rsplit("/", 1)[-1]) or self.registry.by_log_token(token)
        if map_id:
            self.on_candidate(
                MapCandidate(
                    ts_ns=e.ts_ns,
                    map_id=map_id,
                    confidence=0.97 if e.verified else 0.6,
                    source=MapSource.LOG,
                    raw_text=token,
                )
            )

    def on_candidate(self, e: MapCandidate) -> None:
        if e.map_id not in self.registry:
            return
        if self.current_source == MapSource.MANUAL and e.source != MapSource.MANUAL:
            return  # never override the player's choice
        if e.source in (MapSource.MANUAL, MapSource.DEMO, MapSource.REPLAY):
            self._identify(e.map_id, e.confidence, e.source, e.ts_ns)
        elif e.source == MapSource.LOG:
            if e.confidence >= 0.9:
                self._identify(e.map_id, e.confidence, e.source, e.ts_ns)
        elif e.source in (MapSource.OCR_INTRO, MapSource.OCR_MENU, MapSource.VISUAL):
            self._ocr_votes[e.map_id].append(e.confidence)
            # one title read = the candidates of one ts; a read with a runner-up within the ambiguity margin
            # (the reader passes only those) names no map for the weak rule (RPD / East Wing / West Wing)
            top = self._tops.get(e.ts_ns)
            self._tops[e.ts_ns] = (e.map_id, e.confidence) if top is None else (None, max(top[1], e.confidence))
            ranked = sorted(((max(v), len(v), mid) for mid, v in self._ocr_votes.items()), reverse=True)
            best_score, best_n, best_id = ranked[0]
            if len(ranked) > 1 and best_score - ranked[1][0] < AMBIGUITY_MARGIN and best_score >= OCR_ACCEPT:
                if self.bus:
                    self.bus.publish(MapAmbiguous(ts_ns=e.ts_ns, candidates=(best_id, ranked[1][2])))
                return
            if best_score >= OCR_ACCEPT and (best_n >= OCR_READS or best_score >= 0.97):
                self._identify(best_id, best_score, e.source, e.ts_ns)
                return
            # weak consensus: the same map on top of many fragmentary reads (map_title.title_consensus)
            got = title_consensus([(m, c * 100.0) for m, c in self._tops.values()])
            if got is not None and got[2] == "weak" and self.current is None:
                self._identify(got[0], got[1], e.source, e.ts_ns)

    def _identify(self, map_id: str, confidence: float, source: MapSource, ts_ns: int) -> None:
        if map_id not in self.registry:
            return
        if map_id == self.current and source != MapSource.MANUAL:
            return
        self.current = map_id
        self.current_source = source
        log.info("map identified: %s (%s, %.2f)", map_id, source, confidence)
        if self.bus:
            self.bus.publish(MapIdentified(ts_ns=ts_ns, map_id=map_id, confidence=confidence, source=source))
