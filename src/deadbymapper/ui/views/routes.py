"""The Routes page's list: one line per recorded trial, where its route starts on the map, what the digest found
out about it - and the background job that reads them (file I/O and re-learning, never on the Qt thread)."""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Any

from ...learning.view import map_progress
from ...world.map_model import MapData
from .common import _f, _i

log = logging.getLogger("deadbymapper.ui.bridge")  # the bridge's log name: its lines read as before


STATE_LABEL = {
    "placed": "Placed by you",
    "auto": "Placed automatically",
    "waiting": "Waiting",
    "rejected": "Rejected",
}
# The list is read again by itself while the app idles in the menus - but only when something it is read from has
# changed (``RoutesJob.stamp``), and without that at most this often (the "today / yesterday" words, and anything the
# stamp does not see). Reading it costs seconds of CPU (every route is solved again): done every 30 s whatever
# happened, it was three quarters of the idle app's load (9 % of a core next to 3 %, measured 2026-12-18).
ROUTES_REREAD_S = 600.0
ROUTES_LIMIT = 60  # every trial so far (24 on 2026-12-15, 1.4 s on a worker); 20 hid the oldest ones


def confidence_word(c: float) -> str:
    """How much to trust an automatic route placement, in words (never a percentage)."""
    c = _f(c)
    return "a guess" if c >= 0.4 else "a wild guess"  # never "sure" nor "likely" (M16: shares do not say that)


def when_label(unix: float | None, now: float | None = None) -> str:
    if unix is None or not math.isfinite(_f(unix, float("nan"))):
        return "Earlier"
    from datetime import datetime, timedelta

    t = datetime.fromtimestamp(float(unix))
    n = datetime.fromtimestamp(now) if now is not None else datetime.now()
    hm = f"{t.hour:02d}:{t.minute:02d}"
    if t.date() == n.date():
        return f"Today {hm}"
    if t.date() == (n - timedelta(days=1)).date():
        return f"Yesterday {hm}"
    return f"{t.strftime('%b')} {t.day}, {hm}"


class RoutesJob:
    """Background work for the Routes page (file I/O, re-learning) and its hand-over to the Qt thread.

    Deliberately NOT part of the bridge: a worker thread must never hold a reference to a QObject. If
    it held the last one, the bridge and its QTimers would be destroyed on the worker thread when the
    job ends - an access violation in the next event-loop pass. Workers hold this plain object; the
    bridge polls ``take()`` from its refresh timer."""

    def __init__(self, knowledge: Any, registry: Any) -> None:
        self.knowledge = knowledge
        self.registry = registry
        self._lock = threading.Lock()
        self._result: dict[str, Any] | None = None
        self._busy = False
        self._one_at_a_time = threading.Lock()
        self._acting = 0  # placements being saved (and their map re-learned) right now
        self._saves: list[tuple[str, bool]] = []  # (route key, written) of finished saves, for the bridge to take
        self._seq = 0  # saves in the order they were asked for ...
        self._written: dict[str, int] = {}  # ... and the newest written per route: an older one never lands after it
        self._reads = 0  # every reading of the list takes a number ...
        self._shown = 0  # ... and an older reading never replaces a newer one (see ``run``)
        self._stamp: Any = None  # what the knowledge folder looked like when the list was last read ...
        self._read_at = 0.0  # ... and when (monotonic seconds)

    def stamp(self) -> Any:
        """A cheap fingerprint of everything the list is read from: names, sizes and change times of what lies directly
        in the knowledge folder, in its labels and in each learner's evidence folder (documents are replaced whole, so
        every change shows). None = it cannot be told (no folder, a listing failed): then the list is read."""
        root = getattr(self.knowledge, "root", None)
        if root is None:
            return None
        root = Path(root)
        seen: list[tuple[str, str, int, int]] = []
        try:
            folders = [root, root / "labels"]
            if (root / "evidence").is_dir():  # (a fresh folder has none yet: that is "nothing there", not "unknown")
                with os.scandir(root / "evidence") as it:
                    folders += [Path(e.path) for e in it if e.is_dir()]
            for folder in folders:
                if not folder.is_dir():
                    continue
                with os.scandir(folder) as it:
                    for e in it:
                        st = e.stat()
                        seen.append((folder.name, e.name, st.st_mtime_ns, st.st_size))
        except OSError:
            return None
        return hash(tuple(sorted(seen)))

    def unchanged(self, *, now: float | None = None) -> bool:
        """True when a plain re-read would show the same list: nothing it is read from has changed since the last
        reading began, and that reading is not older than ``ROUTES_REREAD_S``."""
        now = time.monotonic() if now is None else now
        with self._lock:
            last, at = self._stamp, self._read_at
        if last is None or now - at >= ROUTES_REREAD_S:
            return False
        return self.stamp() == last

    def next_seq(self) -> int:
        self._seq += 1
        return self._seq

    @property
    def saving(self) -> bool:
        with self._lock:
            return self._acting > 0

    def begin(self, *, is_action: bool) -> bool:
        """Claim the job. False = a plain refresh is already on its way (nothing to start)."""
        with self._lock:
            if self._busy and not is_action:
                return False
            self._busy = True
            if is_action:
                self._acting += 1
            return True

    def take_saves(self) -> list[tuple[str, bool]]:
        """Finished saves: (route key, True when ``place_trial`` returned). A draft is deleted only after True."""
        with self._lock:
            got, self._saves = self._saves, []
            return got

    def take(self) -> dict[str, Any] | None:
        with self._lock:
            result, self._result = self._result, None
            return result

    def _map(self, map_id: str) -> MapData | None:
        try:
            return self.registry.get(map_id) if map_id and map_id in self.registry else None
        except Exception:
            return None

    def _reviews(self, r: Any) -> dict[str, Any]:
        """What the digest found out about the stretches between the generators the player moved."""
        out: dict[str, Any] = {"reviews": [], "reviewPending": False}
        if len(getattr(r, "pins", ()) or ()) < 2:
            return out
        try:
            from ...learning.learners.leg_footage import footage_pending
            from ...learning.learners.leg_review import leg_reviews, leg_reviews_pending

            looking = footage_pending(self.knowledge, r.session, r.trial)
            out["reviews"] = review_lines(leg_reviews(self.knowledge, r.session, r.trial), footage_pending=looking)
            out["reviewPending"] = leg_reviews_pending(self.knowledge, r.session, r.trial)
        except Exception:  # never the route list's problem
            log.exception("could not read why %s#%s was off", r.session, r.trial)
        return out

    def run(self, action: Any, key: str = "", seq: int = 0, failed: str = "", *, if_changed: bool = False) -> None:
        """``if_changed``: the periodic re-read of an idle app - it ends at once when nothing has changed (a click,
        an opened page and a finished digest always read)."""
        if if_changed and action is None and self.unchanged():
            with self._lock:
                self._busy = False
            return
        detail, written = "", False
        if action is not None:
            try:
                with self._one_at_a_time:  # two saves at once: the later re-learn must see both placements
                    if not (key and 0 < seq < self._written.get(key, 0)):
                        action()
                        if key:
                            self._written[key] = seq
                written = True
            except (ImportError, AttributeError, NotImplementedError):
                detail = "Placing routes arrives with the next update."
            except Exception:
                log.exception("could not save the route placement")
                detail = failed or "Could not save that placement - it is kept as unsaved work; try again."
            if key:
                with self._lock:
                    self._saves.append((key, written))
        # A plain refresh that began BEFORE an action wrote can finish AFTER the action's own reading: it would put the
        # old list back ("Reject" clicked, saved, and the page says it is not rejected). Readings are numbered when
        # they begin - after this job's own write - and only a newer one is handed to the page.
        stamp = self.stamp()  # BEFORE the reading: what changes while it reads is read again next time
        with self._lock:
            self._reads += 1
            reading = self._reads
            self._stamp, self._read_at = stamp, time.monotonic()
        try:
            from ...learning import placement

            routes = placement.trial_routes(self.knowledge, self.registry, limit=ROUTES_LIMIT)
            items = [{**route_view(r, self._map(r.map_id)), **self._reviews(r)} for r in routes]
            result: dict[str, Any] = {
                "state": "ready",
                "items": items,
                "waiting": sum(1 for r in items if r["state"] == "waiting"),
                "detail": detail,
                # what the routes have taught per map, read after the action: the answer to "did saving help?"
                "progress": {p.map_id: p.line() for p in map_progress(self.knowledge.section("map_layout"))},
            }
        except (ImportError, AttributeError, NotImplementedError):
            # the map-learning backend is not in this build: an honest empty page, not an error
            result = {"state": "unavailable", "items": [], "waiting": 0, "detail": detail}
        except Exception:
            log.exception("could not list the trial routes")
            result = {"state": "error", "items": [], "waiting": 0, "detail": "Could not read the recorded trials."}
        with self._lock:
            if reading > self._shown:
                self._result, self._shown = result, reading
            self._busy = False
            if action is not None:
                self._acting = max(0, self._acting - 1)


def review_lines(legs: list[dict[str, Any]], *, footage_pending: bool = False) -> list[dict[str, Any]]:
    """The checked stretches for the page: trial seconds of both ends, cause, one sentence - and what the footage of
    the stretch added to it (``footage``), or that it is still to be looked at (``look``)."""
    from ...learning.learners.leg_footage import wants_picture

    return [
        {
            "t0": _f(g.get("t0")),
            "t1": _f(g.get("t1")),
            "cause": str(g.get("cause", "")),
            "text": str(g.get("text", "")),
            "footage": str(g.get("picture_text") or ""),
            "look": footage_pending and wants_picture(g),
        }
        for g in legs
    ]


def _json(a: Any) -> Any:
    return a.to_json() if hasattr(a, "to_json") else a


def route_view(r: Any, mp: MapData | None, *, now: float | None = None) -> dict[str, Any]:
    """One TrialRoute for the Routes page: words for the list, points for the placer, and where the
    route starts: the player's placement, else the automatic suggestion, else centred on the map."""
    pts = [(_f(x), _f(y)) for x, y in (r.route or ())]
    cx = sum(p[0] for p in pts) / len(pts) if pts else 0.0
    cy = sum(p[1] for p in pts) / len(pts) if pts else 0.0
    w, h = (_f(mp.width_m), _f(mp.height_m)) if mp is not None else (0.0, 0.0)
    if r.placed is not None:
        start, origin = tuple(_f(v) for v in r.placed), "placed"
    elif r.suggestion is not None:
        start, origin = tuple(_f(v) for v in r.suggestion), "suggestion"
    else:
        start, origin = (w / 2 - cx, h / 2 - cy, 0.0), "centre"
    rejected = bool(getattr(r, "rejected", False))
    state = "rejected" if rejected else "placed" if r.placed is not None else "auto" if r.auto_placed else "waiting"
    dur = max(0, _i(round(_f(r.duration_s))))
    return {
        "key": f"{r.session}#{_i(r.trial)}",
        "session": str(r.session),
        "trial": _i(r.trial),
        "mapId": str(r.map_id),
        "mapName": mp.name if mp is not None else "Unknown map",
        "when": when_label(r.started_unix, now),
        "length": f"{_i(round(_f(r.length_m)))} m",
        "duration": f"{dur // 60}:{dur % 60:02d}",
        "state": state,
        "guess": r.placed is not None and bool(getattr(r, "guess", False)),  # our own guess, accepted as it was
        "stateLabel": STATE_LABEL[state],
        "rejected": rejected,
        "route": [{"x": round(x, 2), "y": round(y, 2)} for x, y in pts],
        "centroid": {"x": round(cx, 2), "y": round(cy, 2)},
        "stops": [
            {"x": round(_f(s.x), 2), "y": round(_f(s.y), 2), "what": str(s.what), "seconds": round(_f(s.seconds), 1)}
            for s in (r.stops or ())
        ],
        "start": {
            "x0": round(start[0], 2),
            "y0": round(start[1], 2),
            "psi": round(start[2] % 360.0, 1),
            "scale": round(_f(r.scale, 1.0), 3) if r.placed is not None else 1.0,
            "pins": [p.to_json() for p in r.pins] if r.placed is not None else [],  # stops moved one by one
            # what the player said on the editor (M16): keyframes, generators that are one, visits that are not
            "anchors": [_json(a) for a in (getattr(r, "anchors", ()) or ())] if r.placed is not None else [],
            "joins": [list(j) for j in (getattr(r, "joins", ()) or ())] if r.placed is not None else [],
            "splits": list(getattr(r, "splits", ()) or ()) if r.placed is not None else [],
        },
        # the bent line on the map, drawn until the timed route is loaded (the bend needs its times)
        "onMap": [{"x": x, "y": y} for x, y in (r.on_map or ())],
        "lostPins": _i(r.lost_pins),  # moved stops the route has no stop for any more
        "dpc": _f(r.dpc) if r.dpc else 0.0,
        "origin": origin,
        "confidence": round(min(max(_f(r.suggestion_confidence), 0.0), 1.0), 2),
        "confidenceWord": confidence_word(r.suggestion_confidence) if r.suggestion is not None else "",
    }
