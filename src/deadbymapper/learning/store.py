"""The knowledge base on disk (``knowledge_dir()``): small JSON documents plus optional binary sidecars.

    knowledge/
        ledger.json                      which sessions were digested, by which learner versions
        rejected.json                    trials the player rejected: left out of everything learned (rejected.py)
        metrics.json                     quality metrics after every digest (shows learning over time)
        <section>.json                   aggregated knowledge of one learner - what the live app loads
        <section>/...                    binary sidecars of that section (e.g. audio templates .npz)
        evidence/<learner>/<session>.json    per-session evidence items (kept after the media is pruned)
        evidence/<learner>/<session>/...     binary evidence sidecars (e.g. 2 s audio snippets)

Nothing here contains raw screen recordings, other players' names, or anything that is not derived
from what the player saw and heard (docs/FAIR_PLAY.md). Writes are atomic (temp file + replace).
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from ..config.paths import knowledge_dir

STORE_SCHEMA = 1


# The app and its digest worker PROCESS share this folder (learning/worker.py). A document is replaced
# as a whole, so a reader sees the old or the new one - but on Windows the replace itself is refused
# for the instant another process has the file open, and so is a read during the replace. Both retry.
_RETRIES = 8
_RETRY_S = 0.03


def _read_json(path: Path, default: Any, *, strict: bool = False) -> Any:
    """``strict``: a file that exists but stays locked raises instead of reading as "nothing" - for the
    ledger, "nothing" would be written back and wipe the record of every digested session."""
    tries = _RETRIES * 5 if strict else _RETRIES  # the ledger waits more than a second before it gives up
    for attempt in range(tries):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return default
        except PermissionError:
            if attempt == tries - 1:
                if strict:
                    raise
                return default
            time.sleep(_RETRY_S)
        except (OSError, ValueError):
            return default
    return default


def replace_file(tmp: Path, path: Path) -> None:
    """Put a finished temp file in the place of a document that both processes read: retried while the
    other side has it open; on failure the temp file is removed and the old document stays."""
    for attempt in range(_RETRIES):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == _RETRIES - 1:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(_RETRY_S)


def read_json(path: Path, default: Any) -> Any:
    """A JSON document in the shared knowledge folder (retries while the other process has it open)."""
    return _read_json(path, default)


def write_json(path: Path, data: Any) -> None:
    """Replace a JSON document in the shared knowledge folder as a whole."""
    _write_json(path, data)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")  # one per process: never each other's
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
    replace_file(tmp, path)


class KnowledgeStore:
    def __init__(self, root: Path | None = None) -> None:
        self.root = root or knowledge_dir()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ knowledge sections
    def section(self, name: str) -> dict[str, Any]:
        """Aggregated knowledge of one learner ({} when nothing has been learned yet)."""
        with self._lock:
            data = _read_json(self.root / f"{name}.json", {})
        return data if isinstance(data, dict) else {}

    def write_section(self, name: str, data: dict[str, Any]) -> None:
        with self._lock:
            _write_json(self.root / f"{name}.json", data)

    def section_dir(self, name: str) -> Path:
        p = self.root / name
        p.mkdir(parents=True, exist_ok=True)
        return p

    # ------------------------------------------------------------------ evidence
    def _evidence_root(self, learner: str) -> Path:
        return self.root / "evidence" / learner

    def evidence_dir(self, learner: str, session_id: str) -> Path:
        """Directory for binary evidence sidecars of one session (created on demand)."""
        p = self._evidence_root(learner) / session_id
        p.mkdir(parents=True, exist_ok=True)
        return p

    def write_evidence(self, learner: str, session_id: str, version: int, items: list[dict[str, Any]]) -> None:
        doc = {"learner": learner, "session": session_id, "version": version, "items": items}
        with self._lock:
            _write_json(self._evidence_root(learner) / f"{session_id}.json", doc)

    def clear_evidence(self, learner: str, session_id: str) -> None:
        """Forget one session's evidence (before re-extracting it)."""
        with self._lock:
            (self._evidence_root(learner) / f"{session_id}.json").unlink(missing_ok=True)
            shutil.rmtree(self._evidence_root(learner) / session_id, ignore_errors=True)

    def has_evidence(self, learner: str, session_id: str) -> bool:
        """Is there an evidence document at all (cheap: no read)?"""
        return (self._evidence_root(learner) / f"{session_id}.json").exists()

    def evidence_doc(self, learner: str, session_id: str) -> dict[str, Any] | None:
        doc = _read_json(self._evidence_root(learner) / f"{session_id}.json", None)
        return doc if isinstance(doc, dict) else None

    def evidence(
        self, learner: str, *, rejected: bool = False, gone: frozenset[str] | None = None
    ) -> list[dict[str, Any]]:
        """Every evidence item of a learner across all sessions, oldest session first. Each item gets
        ``_session`` (its session id) so aggregation can weigh or hold out whole sessions. Trials the player
        rejected are left out unless ``rejected`` (the list of routes shows them, learning never sees them).
        ``gone``: the rejected trials as already read, so that a note about them and this agree."""
        from .rejected import Sieve

        root = self._evidence_root(learner)
        out: list[dict[str, Any]] = []
        if not root.exists():
            return out
        sieve = None if rejected else Sieve(self, gone)
        with self._lock:
            for path in sorted(root.glob("*.json")):
                doc = _read_json(path, None)
                if not isinstance(doc, dict):
                    continue
                sess = str(doc.get("session", path.stem))
                for item in doc.get("items", []):
                    if sieve is None or not sieve.drops(sess, item):
                        out.append({**item, "_session": sess})
        return out

    # ------------------------------------------------------------------ ledger + metrics
    def ledger(self) -> dict[str, Any]:
        with self._lock:
            data = _read_json(self.root / "ledger.json", {}, strict=True)
        if not isinstance(data, dict):
            data = {}
        data.setdefault("schema", STORE_SCHEMA)
        data.setdefault("sessions", {})
        return data

    def write_ledger(self, ledger: dict[str, Any]) -> None:
        with self._lock:
            _write_json(self.root / "ledger.json", ledger)

    def metrics(self) -> list[dict[str, Any]]:
        with self._lock:
            data = _read_json(self.root / "metrics.json", [])
        return data if isinstance(data, list) else []

    def append_metrics(self, entry: dict[str, Any], keep: int = 500) -> None:
        with self._lock:
            history = self.metrics()
            history.append({"unix": time.time(), **entry})
            _write_json(self.root / "metrics.json", history[-keep:])
