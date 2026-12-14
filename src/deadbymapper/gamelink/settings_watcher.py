"""Watches the game's config files and publishes ``GameSettingsObserved`` (whitelisted keys only).

Polls the (mtime, size) of GameUserSettings.ini, Input.ini and Engine.ini every few seconds on its own
thread - a stat is all it costs while nothing changes. When a stamp changes, the file is read once the
stamp has held still for one poll (the game rewrites the whole file when settings are applied: a
half-written file is never published). Shared read only (``game_config.read_game_settings``): the game's
files are never written, locked or renamed (docs/FAIR_PLAY.md).

Failure policy: a missing folder, a locked or undecodable file, a file that suddenly holds none of the
keys it held before (half-written / truncated) - the last good values stay, the service says
``degraded`` with a human detail, and the next poll tries again. It never raises out of its loop.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from ..core.bus import EventBus
from ..core.clock import Clock
from ..core.events import GameSettingsObserved
from ..core.lifecycle import ThreadedService
from .game_config import (
    GUS_KEYS,
    WATCHED_FILES,
    GameSettingsRead,
    file_stamp,
    pick_config_dir,
    read_game_settings,
)

log = logging.getLogger(__name__)

POLL_S = 3.0
PARTIAL_RETRIES = 3  # polls a suspicious (empty / truncated) read is retried before it is reported


def changed_keys(old: dict[str, str] | None, new: dict[str, str]) -> tuple[str, ...]:
    """Keys whose value differs (added, removed or changed), sorted. Everything when there is no old."""
    if old is None:
        return tuple(sorted(new))
    return tuple(sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k)))


def looks_partial(read: GameSettingsRead) -> bool:
    """A GameUserSettings.ini that exists but yields none of the whitelisted keys (empty, caught
    mid-write, truncated): probably not what the game means - retried before it is believed."""
    if read.values.get("ini.GameUserSettings") != "present":
        return False
    return not any(k in read.values for k in GUS_KEYS)


class GameSettingsWatcher(ThreadedService):
    name = "gamelink.settings"
    interval_s = POLL_S

    def __init__(
        self,
        bus: EventBus,
        clock: Clock,
        *,
        config_dir: Path | None = None,
        read: Callable[[Path | None], GameSettingsRead] = read_game_settings,
        locate: Callable[[Path | None], Path | None] = pick_config_dir,
        interval_s: float = POLL_S,
    ) -> None:
        super().__init__(bus, clock)
        self.interval_s = interval_s
        self._config_dir = config_dir
        self._read = read
        self._locate = locate
        self._values: dict[str, str] | None = None  # last PUBLISHED values
        self._stamps: dict[str, tuple[int, int] | None] | None = None  # stamps of the published read
        self._pending: dict[str, tuple[int, int] | None] | None = None  # a change waiting to settle
        self._dir: Path | None = None
        self._suspect = 0
        self.published = 0  # GameSettingsObserved events so far (diagnostics / tests)
        self.last: GameSettingsObserved | None = None

    def start(self) -> None:
        super().start()
        self.set_health("ok", "starting")

    # ------------------------------------------------------------------ one poll
    def loop_once(self) -> None:
        try:
            self._poll()
        except Exception as exc:  # degrade, never crash (the base class would too - be explicit)
            log.exception("game settings poll failed")
            self.set_health("degraded", f"settings poll failed ({type(exc).__name__}) - keeping the last values")

    def _poll(self) -> None:
        d = self._locate(self._config_dir)
        if d is None:
            if self._values is None:
                self._publish({}, "", ())
                self._stamps = {}
            self.set_health("degraded", "no Dead by Daylight config folder found - game settings unknown")
            return
        stamps = {name: file_stamp(d / name) for name in WATCHED_FILES}
        if d == self._dir and stamps == self._stamps:
            self._pending = None
            return  # nothing changed: a stat per file is the whole cost
        first = self._values is None
        if not first and stamps != self._pending:
            self._pending = stamps  # changed since the last poll: read once it holds still
            return
        got = self._read(d)
        partial = looks_partial(got)
        if got.errors or partial:
            # Locked by the game mid-save, not decodable, or caught half-written: the next polls read it
            # again (pending cleared on purpose). An unreadable file never replaces good values; before
            # the first publish, and for a readable file that STAYS empty, the read is believed after
            # PARTIAL_RETRIES so a session still records what could be read.
            self._pending = None
            self._suspect += 1
            if got.errors:
                self.set_health("degraded", f"{', '.join(got.errors)} unreadable just now - keeping the last values")
            if self._suspect <= PARTIAL_RETRIES or (got.errors and not first):
                return
        self._suspect = 0
        self._dir, self._stamps, self._pending = d, got.stamps, None
        if got.errors:
            self._stamps = {}  # read it again although its stamp did not change: the lock may clear
        changed = changed_keys(self._values, got.values)
        if first or changed:
            self._publish(got.values, got.source, changed)
        if got.errors:
            self.set_health("degraded", f"{', '.join(got.errors)} unreadable - those settings are unknown")
        elif partial:  # it stayed that way: believed, but said
            self.set_health("degraded", "GameUserSettings.ini holds no known setting - game settings unknown")
        else:
            self.set_health("ok", self._detail(d, got.values))

    def _publish(self, values: dict[str, str], source: str, changed: tuple[str, ...]) -> None:
        self._values = dict(values)
        evt = GameSettingsObserved(ts_ns=self.clock.now_ns(), values=dict(values), source=source, changed=changed)
        self.last = evt
        self.published += 1
        self.bus.publish(evt)
        if changed and self.published > 1:
            log.info("game settings changed: %s", ", ".join(changed))  # key NAMES only (whitelisted)

    @staticmethod
    def _detail(d: Path, values: dict[str, str]) -> str:
        n = sum(1 for k in values if not k.startswith("ini."))
        parts = [f"watching {d.name} ({n} settings)"]
        if values.get("ini.Input") == "absent":
            parts.append("no Input.ini: the game's default mouse smoothing / FOV scaling (unknown)")
        return " - ".join(parts)
