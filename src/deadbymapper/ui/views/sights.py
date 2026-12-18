"""'What is this?' on the Routes page (``learning/sights.py``): the background job that picks a trial's pictures and
writes the player's answers, and the image provider that shows the kept pictures.

Plain objects only. A worker thread never holds the bridge (CLAUDE.md: a QObject destroyed on a worker thread crashes
the next event-loop pass): the job owns its thread and a queue, the bridge submits and polls ``take()`` from its
refresh timer. The image provider holds a ``SightPictures``, never the bridge, not even in a lambda.

PRIVACY: the provider serves only the pictures the job offered for the selected trial, read as stored from that
trial's kept-picture zip (``trial_pictures``: the player's own trial picture, names blacked out before it was made).
No video is read for this feature, ever.
"""

from __future__ import annotations

import logging
import queue
import threading
from pathlib import Path
from typing import Any

log = logging.getLogger("deadbymapper.ui.bridge")

WHAT_WORDS = {"main_building": "Main building", "shack": "Shack", "neither": "Neither", "unsure": "Can't tell"}


class SightsJob:
    """Picks a trial's pictures and writes answers, one request after the other on ONE thread (two answers given
    quickly are written in the order they were given)."""

    def __init__(self, knowledge: Any, registry: Any) -> None:
        self.knowledge = knowledge
        self.registry = registry
        self._q: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._lock = threading.Lock()
        self._results: list[dict[str, Any]] = []
        self._thread: threading.Thread | None = None

    def submit(self, **req: Any) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, name="ui.sights", daemon=True)
                self._thread.start()
        self._q.put(req)

    def take(self) -> list[dict[str, Any]]:
        with self._lock:
            got, self._results = self._results, []
            return got

    def stop(self) -> None:
        self._q.put(None)

    def _loop(self) -> None:
        while True:
            req = self._q.get()
            if req is None:
                return
            try:
                out = self._run(req)
            except Exception:
                log.exception("sights: %s failed", req.get("kind"))
                out = {**req, "ok": False}
            with self._lock:
                self._results.append(out)

    def _run(self, req: dict[str, Any]) -> dict[str, Any]:
        from ...learning import rejected, sights

        kind = req.get("kind")
        store = self.knowledge
        if kind == "open":
            session, trial = str(req["session"]), int(req["trial"])
            if rejected.trial_key(session, trial) in rejected.keys(store):
                return {**req, "ok": True, "rows": [], "zip": "", "map_id": "", "why": "rejected"}
            kept = sights.kept_pictures(store, session, trial)
            rows = sights.pick(store, self.registry, session, trial) if kept is not None else []
            return {
                **req,
                "ok": True,
                "rows": rows,
                "zip": str(kept.zip_path) if kept is not None else "",
                "map_id": kept.map_id if kept is not None else "",
                "aspect": _aspect(kept.zip_path, kept.names[0]) if kept is not None else 0.0,
                "totals": sights.totals(store),
            }
        if kind == "answer":
            sights.set_answer(
                store, str(req["session"]), int(req["trial"]), str(req["picture"]), t_ns=int(req["t_ns"]),
                what=str(req["what"]), picked=str(req["picked"]), map_id=str(req.get("map_id", "")),
            )  # fmt: skip
            return {**req, "ok": True, "totals": sights.totals(store)}
        if kind == "take_back":
            sights.take_back(store, str(req["session"]), int(req["trial"]), str(req["picture"]))
            return {**req, "ok": True, "totals": sights.totals(store)}
        if kind == "totals":
            return {**req, "ok": True, "totals": sights.totals(store)}
        return {**req, "ok": False}


def _aspect(path: Path, name: str) -> float:
    """Height / width of a trial's kept pictures (they all have the frame's shape): the page sizes the box before the
    picture arrives. 0 = unknown."""
    import cv2
    import numpy as np

    from ...learning.sights import read_picture

    data = read_picture(path, name)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    return round(img.shape[0] / img.shape[1], 4) if img is not None and img.size else 0.0


class SightPictures:
    """The pictures the page may show right now: one trial's kept-picture zip and the names offered from it. Set on the
    Qt thread, read by the image provider."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.seq = 0
        self._zip: Path | None = None
        self._names: tuple[str, ...] = ()

    def offer(self, zip_path: str, names: list[str]) -> int:
        with self._lock:
            self.seq += 1
            self._zip = Path(zip_path) if zip_path else None
            self._names = tuple(names)
            return self.seq

    def clear(self) -> None:
        self.offer("", [])

    def picture(self, ident: str) -> Any:
        """The BGR picture for ``<seq>/<index>``, or None (not offered now, or unreadable)."""
        import cv2
        import numpy as np

        from ...learning.sights import read_picture

        seq, _, i = ident.partition("?")[0].partition("/")
        with self._lock:
            if not (seq.isdigit() and i.isdigit()) or int(seq) != self.seq or self._zip is None:
                return None
            if int(i) >= len(self._names):
                return None
            path, name = self._zip, self._names[int(i)]
        data = read_picture(path, name)
        if data is None:
            return None
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        return img if img is not None and img.size else None


def make_sight_provider(pictures: SightPictures) -> Any:
    """``image://sights/<seq>/<index>``: a kept picture as stored. The engine owns the provider; it reads only
    ``pictures``."""
    from PySide6.QtCore import QSize
    from PySide6.QtGui import QImage
    from PySide6.QtQuick import QQuickImageProvider

    from ..playback import _qimage

    class SightProvider(QQuickImageProvider):
        def __init__(self) -> None:
            super().__init__(QQuickImageProvider.ImageType.Image)

        def requestImage(self, ident: str, size: QSize, _requested: QSize) -> QImage:
            bgr = pictures.picture(ident)
            if bgr is None:
                img = QImage(2, 2, QImage.Format.Format_RGB888)
                img.fill(0)
            else:
                img = _qimage(bgr)
            if size is not None:
                size.setWidth(img.width())
                size.setHeight(img.height())
            return img

    return SightProvider()


def sights_view(
    key: str, state: str, rows: list[dict[str, Any]], seq: int, *, detail: str = "", aspect: float = 0.5625
) -> dict[str, Any]:
    """The QML side (plain types). How a picture was chosen is NOT handed over: the page must not show it (telling the
    player "you were near the main building here" would sway the answer)."""
    items = [
        {
            "picture": str(r["picture"]),
            "t": float(r.get("t", 0.0)),
            "what": str(r.get("what", "")),
            "word": WHAT_WORDS.get(str(r.get("what", "")), ""),
            "url": f"image://sights/{seq}/{i}" if r.get("kept", True) else "",
        }
        for i, r in enumerate(rows)
    ]
    answered = sum(1 for i in items if i["what"])
    return {
        "key": key,
        "state": state,
        "items": items,
        "count": len(items),
        "answered": answered,
        "detail": detail,
        "aspect": aspect,
    }
