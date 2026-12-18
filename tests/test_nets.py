"""The model contract: what may be loaded, and that a missing or wrong model only ever means "not used"."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from deadbymapper import nets
from deadbymapper.nets import store


def _model(
    root: Path,
    name: str = "spots",
    *,
    licence: str = "Apache-2.0",
    data: bytes = b"onnx-bytes",
    over: dict[str, Any] | None = None,
) -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "m.onnx").write_bytes(data)
    card = {
        "name": name,
        "version": "1",
        "file": "m.onnx",
        "sha256": hashlib.sha256(data).hexdigest(),
        "licence": licence,
        "source": "trained here",
        "inputs": {"size": 384},
    }
    (folder / "card.json").write_text(json.dumps({**card, **(over or {})}), encoding="utf-8")
    return folder


def _fake_runtime(monkeypatch: pytest.MonkeyPatch, providers: list[str], fail: bool = False) -> list[Any]:
    made: list[Any] = []

    class Session:
        def __init__(self, path: str, opts: Any, providers: list[str]) -> None:
            if fail:
                raise RuntimeError("bad model")
            self.path, self.opts, self.providers = path, opts, providers
            made.append(self)

        def get_inputs(self) -> list[Any]:
            return [types.SimpleNamespace(name="image")]

        def get_providers(self) -> list[str]:
            return self.providers

        def run(self, _names: Any, feeds: dict[str, Any]) -> list[Any]:
            return [feeds["image"] * 2]

    ort = types.ModuleType("onnxruntime")
    ort.SessionOptions = types.SimpleNamespace  # type: ignore[attr-defined]
    ort.InferenceSession = Session  # type: ignore[attr-defined]
    ort.get_available_providers = lambda: providers  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    return made


def test_a_model_is_found_only_with_its_card_an_allowed_licence_and_its_own_bytes(tmp_path):
    assert nets.find("spots", tmp_path) == (None, "not installed")
    _model(tmp_path)
    card, why = nets.find("spots", tmp_path)
    assert card is not None and why == "" and card.inputs == {"size": 384}
    for licence in ("GPL-3.0", "AGPL-3.0", "CC-BY-NC-4.0", ""):
        _model(tmp_path / licence.replace(".", "_") / "x", licence=licence)
        assert nets.find("spots", tmp_path / licence.replace(".", "_") / "x")[1].endswith("may not be run by the app")
    (tmp_path / "spots" / "m.onnx").write_bytes(b"other bytes")
    assert nets.find("spots", tmp_path) == (None, "the file is not the one its card describes")
    (tmp_path / "spots" / "m.onnx").unlink()
    assert nets.find("spots", tmp_path)[0] is None
    # a card may not point out of its folder, at another kind of file, or sit in a folder of another name
    for i, over in enumerate(({"file": "../m.onnx"}, {"file": "m.bin"}, {"name": "other"})):
        _model(tmp_path / f"p{i}", over=over)
        assert nets.find("spots", tmp_path / f"p{i}") == (None, "its card does not fit its folder")
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "card.json").write_text("{", encoding="utf-8")
    assert nets.find("broken", tmp_path)[0] is None


def test_opening_never_raises_and_caps_its_threads(tmp_path, monkeypatch):
    _model(tmp_path)
    monkeypatch.setitem(sys.modules, "onnxruntime", None)  # this build has no runtime
    assert nets.open_net("spots", root=tmp_path) is None
    made = _fake_runtime(monkeypatch, ["CPUExecutionProvider"])
    assert nets.open_net("nothing", root=tmp_path) is None and made == []
    net = nets.open_net("spots", root=tmp_path, gpu=True)  # asked for, not there: the CPU, quietly
    assert net is not None and net.provider == "CPUExecutionProvider" and net.run(21) == [42]
    assert (made[0].opts.intra_op_num_threads, made[0].opts.inter_op_num_threads) == (2, 1)
    made = _fake_runtime(monkeypatch, ["DmlExecutionProvider", "CPUExecutionProvider"])
    assert nets.open_net("spots", root=tmp_path).provider == "CPUExecutionProvider"  # only when asked for
    assert nets.open_net("spots", root=tmp_path, gpu=True, threads=1).provider == "DmlExecutionProvider"
    assert made[1].opts.enable_mem_pattern is False and made[1].opts.intra_op_num_threads == 1
    _fake_runtime(monkeypatch, [], fail=True)
    assert nets.open_net("spots", root=tmp_path) is None


def test_installing_checks_before_it_replaces_and_the_list_says_why(tmp_path):
    src, root = tmp_path / "src", tmp_path / "user"
    _model(src)
    assert nets.install(src / "spots", root).name == "spots"
    assert [(r["name"], r["ok"], r["licence"]) for r in nets.installed(root)] == [("spots", True, "Apache-2.0")]
    (src / "spots" / "m.onnx").write_bytes(b"tampered")
    store._hashed.clear()
    with pytest.raises(ValueError, match="not the one its card describes"):
        nets.install(src / "spots", root)
    assert nets.find("spots", root)[0] is not None  # the good copy is still there
    _model(src, "nc", licence="CC-BY-NC-4.0")
    with pytest.raises(ValueError, match="may not be run"):
        nets.install(src / "nc", root)
    _model(root, "old", licence="GPL-3.0")
    rows = {r["name"]: r for r in nets.installed(root)}
    assert (
        rows["old"]["ok"] is False and "may not be run" in rows["old"]["why"] and nets.installed(tmp_path / "no") == []
    )
