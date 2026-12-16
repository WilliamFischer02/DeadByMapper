"""Match-state machine with hysteresis.

Inputs: GameProcessChanged, ScreenObserved (classifier), LogEvent (verified kinds only),
UserTrialControl (the player's manual start/stop from the dashboard).
Output: MatchStateChanged (+ InputFocusChanged when a menu overlay opens/closes mid-match).
A single noisy frame must never flip the state: N agreeing observations are required, except
for OFFLINE (process gone) which is immediate.

Manual trials: ``UserTrialControl(action="start")`` enters IN_MATCH with ``manual=True`` and makes
the machine ignore screen observations (they do not exist before M3 and must not fight the player
afterwards). A manual trial ends on ``stop``, on a verified log ``match_end``, or when the game
process exits.

The machine also *adopts* any ``MatchStateChanged`` it did not publish itself (demo driver,
replayed sessions), so a manual stop/start always acts on the state the rest of the app is in.
"""

from __future__ import annotations

from collections import deque

from ..core.bus import EventBus
from ..core.clock import Clock
from ..core.events import (
    GameProcessChanged,
    InputFocusChanged,
    LogEvent,
    MatchState,
    MatchStateChanged,
    Role,
    ScreenObserved,
    UserTrialControl,
)

_SCREEN_TO_STATE = {
    "menu": (MatchState.MENU, Role.UNKNOWN),
    "lobby": (MatchState.LOBBY, Role.UNKNOWN),
    "loading": (MatchState.LOADING, Role.UNKNOWN),
    "in_match_survivor": (MatchState.IN_MATCH, Role.SURVIVOR),
    "in_match_killer": (MatchState.IN_MATCH, Role.KILLER),
    "tally": (MatchState.POST_MATCH, Role.UNKNOWN),
}
# A trial never ends in a menu: the way out leads through the tally screen (or the game closing, or the
# player's own Stop). A "menu" screen during a trial is the game's Esc menu (settings) drawn over it -
# seen live on 2026-11-10, when six seconds of settings right after the intro ended the trial, split the
# recording in two and reset the pane. Only a menu that stays this long is believed: the tally screen was
# missed and the player really is back in the main menu.
MENU_ENDS_TRIAL_NS = 60_000_000_000
# A screen changes the state after this many agreeing reads in a row (reads of no known screen and reads below
# MIN_CONF do not count and do not break the row; an Esc menu during a trial breaks it). The offline pipeline
# ends a trial on a loading screen by the same rule (perception/pipeline.py).
AGREE = 3
MIN_CONF = 0.6

_LOG_TO_STATE = {
    "lobby": MatchState.LOBBY,
    "loading": MatchState.LOADING,
    "match_start": MatchState.IN_MATCH,
    "match_end": MatchState.POST_MATCH,
}


class MatchStateMachine:
    def __init__(self, clock: Clock, *, agree: int = AGREE, min_conf: float = MIN_CONF) -> None:
        self.clock = clock
        self.agree = agree
        self.min_conf = min_conf
        self.state = MatchState.OFFLINE
        self.role = Role.UNKNOWN
        self.manual = False  # current IN_MATCH was started by the player, not detected
        self.game_running = False
        self._recent: deque[tuple[MatchState, Role]] = deque(maxlen=agree)
        self._menu_overlay = False
        self._menu_since_ns: int | None = None  # a menu screen has been showing during the trial since then
        self._menu_run = 0  # consecutive menu reads during the trial (one stray read is noise)
        self._own: dict[int, MatchStateChanged] = {}  # events we published, until they come back to us
        self.bus: EventBus | None = None

    def attach(self, bus: EventBus) -> None:
        self.bus = bus
        bus.subscribe(GameProcessChanged, self._on_proc)
        bus.subscribe(ScreenObserved, self._on_screen)
        bus.subscribe(LogEvent, self._on_log)
        bus.subscribe(UserTrialControl, self._on_trial_control)
        bus.subscribe(MatchStateChanged, self._on_foreign_state)

    def _set(self, state: MatchState, role: Role, ts_ns: int, *, manual: bool = False) -> None:
        if state == self.state and role in (self.role, Role.UNKNOWN) and manual == self.manual:
            return
        if state == MatchState.IN_MATCH and role == Role.UNKNOWN:
            role = self.role
        if state != MatchState.IN_MATCH:
            self._menu_since_ns, self._menu_run = None, 0
            if self._menu_overlay:  # the trial is over: nothing is drawn over it any more
                self._menu_overlay = False
                if self.bus:
                    self.bus.publish(InputFocusChanged(ts_ns=ts_ns, camera_control=True, reason="menu overlay"))
        self.state, self.role = state, (role if state == MatchState.IN_MATCH else Role.UNKNOWN)
        self.manual = manual and state == MatchState.IN_MATCH
        if self.bus:
            evt = MatchStateChanged(ts_ns=ts_ns, state=self.state, role=self.role, manual=self.manual)
            self._own[id(evt)] = evt  # keeps it alive, so the id cannot be reused before it is dispatched
            self.bus.publish(evt)

    def _on_foreign_state(self, e: MatchStateChanged) -> None:
        if self._own.pop(id(e), None) is not None:
            return  # our own event coming back through the (possibly queued) bus
        self._recent.clear()
        self.state, self.role, self.manual = e.state, e.role, e.manual and e.state == MatchState.IN_MATCH

    def _on_proc(self, e: GameProcessChanged) -> None:
        self.game_running = e.running
        self._recent.clear()
        if e.running and self.state != MatchState.OFFLINE:
            return  # already linked (e.g. a manual trial started before the watcher saw the game)
        self._set(MatchState.MENU if e.running else MatchState.OFFLINE, Role.UNKNOWN, e.ts_ns)

    def _on_trial_control(self, e: UserTrialControl) -> None:
        if e.action == "start":
            self._recent.clear()
            self._set(MatchState.IN_MATCH, e.role, e.ts_ns, manual=True)
        elif e.action == "stop":
            self._recent.clear()
            self._set(MatchState.MENU if self.game_running else MatchState.OFFLINE, Role.UNKNOWN, e.ts_ns)

    def _on_screen(self, e: ScreenObserved) -> None:
        if self.state == MatchState.OFFLINE or e.confidence < self.min_conf:
            return
        target = _SCREEN_TO_STATE.get(e.screen)
        esc_menu = False
        if self.state == MatchState.IN_MATCH:
            overlay = e.menu_overlay
            if target is not None and target[0] == MatchState.MENU:
                if self._menu_since_ns is None:
                    self._menu_since_ns = e.ts_ns
                self._menu_run += 1
                esc_menu = e.ts_ns - self._menu_since_ns < MENU_ENDS_TRIAL_NS
                # the mouse moves a cursor now, not the camera - once the menu is more than a stray read
                overlay = overlay or (esc_menu and self._menu_run >= self.agree) or (esc_menu and self._menu_overlay)
            elif target is not None:
                self._menu_since_ns, self._menu_run = None, 0
            if overlay != self._menu_overlay:
                self._menu_overlay = overlay
                if self.bus:
                    self.bus.publish(
                        InputFocusChanged(ts_ns=e.ts_ns, camera_control=not overlay, reason="menu overlay")
                    )
        if self.manual:
            return  # the player said they are in a trial; only they or a verified log end it
        if target is None:
            return
        if esc_menu:
            self._recent.clear()  # the trial goes on underneath the game's own menu
            return
        self._recent.append(target)
        if len(self._recent) == self.agree and all(t == target for t in self._recent):
            self._set(target[0], target[1], e.ts_ns)

    def _on_log(self, e: LogEvent) -> None:
        if not e.verified or e.kind not in _LOG_TO_STATE or self.state == MatchState.OFFLINE:
            return
        self._recent.clear()
        self._set(_LOG_TO_STATE[e.kind], Role.UNKNOWN, e.ts_ns)
