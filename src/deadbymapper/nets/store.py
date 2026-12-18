"""See the package docstring: cards, the licence and hash gate, and the one place that imports ``onnxruntime``."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config.paths import user_dir

log = logging.getLogger(__name__)

CARD = "card.json"
# What may be loaded (and so shipped to a user). GPL / AGPL / non-commercial terms are studied, never run by the app.
ALLOWED_LICENCES = frozenset({"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC"})
_hashed: dict[tuple[str, int, int], str] = {}
# A model's name is a FOLDER name under the user's models folder and nothing else: "..", a path or a drive would make
# ``install`` clear a folder that is not a model's (review of M20: a card named ".." = the whole user folder).
_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
# An ONNX file that keeps its weights in a second file names it under the key "location" (TensorProto.external_data):
# that second file is in no card and no hash, so such a model is refused.
_EXTERNAL_DATA = b"\x0a\x08location"


def nets_dir() -> Path:
    return user_dir() / "models"


@dataclass(frozen=True)
class NetCard:
    """What is known about one model file. ``inputs`` is free for the lane (size, mean, classes ...)."""

    name: str
    version: str
    file: str
    sha256: str
    licence: str
    source: str  # where the weights came from (a URL or "trained here on <date>"), for THIRD_PARTY_NOTICES
    inputs: dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> NetCard:
        return cls(
            name=str(d["name"]),
            version=str(d["version"]),
            file=str(d["file"]),
            sha256=str(d["sha256"]).lower(),
            licence=str(d["licence"]),
            source=str(d["source"]),
            inputs=dict(d.get("inputs") or {}),
            notes=str(d.get("notes") or ""),
        )


def sha256_of(path: Path) -> str:
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _hashed:
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        _hashed[key] = h.hexdigest()
    return _hashed[key]


def _card(folder: Path) -> tuple[NetCard | None, str]:
    try:
        card = NetCard.from_dict(json.loads((folder / CARD).read_text(encoding="utf-8")))
    except FileNotFoundError:
        return None, "not installed"
    except (OSError, ValueError, KeyError, TypeError) as e:
        return None, f"its card cannot be read ({type(e).__name__})"
    if _NAME.fullmatch(card.name) is None:
        return None, "its name is not a plain model name"
    if card.name != folder.name or Path(card.file).name != card.file or not card.file.endswith(".onnx"):
        return None, "its card does not fit its folder"
    if card.licence not in ALLOWED_LICENCES:
        return None, f"licence {card.licence!r} may not be run by the app"
    return card, ""


def find(name: str, root: Path | None = None) -> tuple[NetCard | None, str]:
    """The model ``name`` if it may be used, else ``(None, why not)`` in words a status line can show."""
    folder = (root or nets_dir()) / name
    card, why = _card(folder)
    if card is None:
        return None, why
    try:
        if sha256_of(folder / card.file) != card.sha256:
            return None, "the file is not the one its card describes"
    except OSError:
        return None, "the model file is missing or cannot be read"
    return card, ""


class Net:
    """One loaded model. ``run`` takes and returns numpy arrays, in the order of the model's own inputs / outputs."""

    def __init__(self, card: NetCard, session: Any, provider: str) -> None:
        self.card, self._session, self.provider = card, session, provider
        self.input_names = [i.name for i in session.get_inputs()]

    def run(self, *arrays: Any) -> list[Any]:
        return list(self._session.run(None, dict(zip(self.input_names, arrays, strict=True))))


def open_net(name: str, *, threads: int = 2, gpu: bool = False, root: Path | None = None) -> Net | None:
    """Load ``name``, or ``None`` (not installed, not allowed, no runtime, will not load): never raises.

    ``threads`` caps the CPU work (the worker runs beside other programs); ``gpu`` asks for DirectML.
    """
    card, why = find(name, root)
    if card is None:
        log.info("model %s is not used: %s", name, why)
        return None
    try:
        import onnxruntime as ort
    except ImportError:
        log.info("model %s is not used: onnxruntime is not part of this build", name)
        return None
    try:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads, opts.inter_op_num_threads = max(1, int(threads)), 1
        providers = ["CPUExecutionProvider"]
        if gpu and "DmlExecutionProvider" in ort.get_available_providers():
            opts.enable_mem_pattern = False  # DirectML's own rule
            providers.insert(0, "DmlExecutionProvider")
        # The bytes that were checked are the bytes that run: read once, hashed, handed over (a path would be opened a
        # second time). This guards against a damaged or swapped file, not against someone who rewrites file AND card.
        data = ((root or nets_dir()) / name / card.file).read_bytes()
        if hashlib.sha256(data).hexdigest() != card.sha256:
            log.warning("model %s is not used: the file is not the one its card describes", name)
            return None
        if _EXTERNAL_DATA in data:
            log.warning("model %s is not used: it keeps weights in a second file, which no card describes", name)
            return None
        session = ort.InferenceSession(data, opts, providers=providers)
        del data
        return Net(card, session, str(session.get_providers()[0]))
    except Exception:  # a model that will not load must never take the worker down
        log.warning("model %s could not be loaded", name, exc_info=True)
        return None


def installed(root: Path | None = None) -> list[dict[str, Any]]:
    """Every model folder, usable or not, for a status page: name, version, licence, size, ``ok`` and ``why``."""
    base, out = root or nets_dir(), []
    for folder in sorted(p for p in base.iterdir() if p.is_dir()) if base.is_dir() else []:
        card, why = find(folder.name, base)
        shown = card or _card(folder)[0]
        size = sum(f.stat().st_size for f in folder.iterdir() if f.is_file())
        out.append(
            {
                "name": folder.name,
                "version": shown.version if shown else "",
                "licence": shown.licence if shown else "",
                "mb": round(size / 1e6, 1),
                "ok": card is not None,
                "why": why,
            }
        )
    return out


def install(source: Path, root: Path | None = None) -> NetCard:
    """Copy the model in ``source`` (its ``card.json`` and the file the card names) into the user's folder. The copy
    is checked against the card before it replaces what was there. ``ValueError`` with the reason if not usable."""
    card, why = _card(source) if source.name == _name_in(source) else (None, "its folder is not named like the model")
    if card is None:
        raise ValueError(why)
    if sha256_of(source / card.file) != card.sha256:
        raise ValueError("the file is not the one its card describes")
    base = root or nets_dir()
    fresh, final = base / (card.name + ".new"), base / card.name
    if final.resolve().parent != base.resolve() or fresh.resolve().parent != base.resolve():
        raise ValueError("its name is not a plain model name")  # (nothing outside the models folder is ever cleared)
    shutil.rmtree(fresh, ignore_errors=True)
    fresh.mkdir(parents=True)
    shutil.copy2(source / card.file, fresh / card.file)
    shutil.copy2(source / CARD, fresh / CARD)
    if sha256_of(fresh / card.file) != card.sha256:
        shutil.rmtree(fresh, ignore_errors=True)
        raise ValueError("the copy differs from the file")
    shutil.rmtree(final, ignore_errors=True)
    os.replace(fresh, final)
    return card


def _name_in(folder: Path) -> str:
    try:
        return str(json.loads((folder / CARD).read_text(encoding="utf-8")).get("name"))
    except (OSError, ValueError, AttributeError):
        return ""
