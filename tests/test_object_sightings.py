"""Static map objects seen in the kept pictures (learners/object_sightings.py): held back, never a person or the HUD,
nothing without a model. Pictures are drawn in code; the model is a fake with the ONNX model's outputs."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from deadbymapper.learning.learner import DigestInterrupted, LearnerContext
from deadbymapper.learning.learners import all_learners
from deadbymapper.learning.learners import object_sightings as osl
from deadbymapper.learning.store import KnowledgeStore
from deadbymapper.nets import NetCard

CLASSES = ["generator", "hook", "pallet", "window", "locker", "exit_gate", "chest", "totem"]


def test_the_object_sightings_learner_stays_held_back():
    """Registering it is a decision (CPU per trial in the owner's digest, no consumer yet), not a side effect."""
    assert osl.LEARNERS == []
    assert all(ln.name != osl.NAME for ln in all_learners())


# --------------------------------------------------------------------------- pure parts
def _logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


def test_decode_keeps_each_query_s_best_class_above_its_threshold():
    boxes = np.array([[0.5, 0.5, 0.2, 0.4], [0.1, 0.1, 0.1, 0.1], [0.8, 0.2, 0.1, 0.1]])
    logits = np.full((3, 3), -9.0)
    logits[0, 0] = _logit(0.9)  # generator, sure
    logits[1, 1] = _logit(0.4)  # hook, under its threshold
    logits[2, 2] = _logit(0.99)  # a third class the thresholds do not list: never emitted
    got = osl.decode(boxes, logits, 640, 360, [0.5, 0.5])
    assert len(got) == 1
    c, s, (x0, y0, x1, y1) = got[0]
    assert c == 0 and s == pytest.approx(0.9)
    assert (x0, y0, x1, y1) == pytest.approx((256.0, 108.0, 384.0, 252.0))


def test_the_own_character_and_the_hud_are_never_objects():
    w, h = 640, 360
    assert osl.screen_furniture([270, 140, 370, 360], w, h)  # she stands in the middle of the lower picture
    assert osl.screen_furniture([10, 200, 120, 340], w, h)  # portraits
    assert osl.screen_furniture([540, 300, 630, 355], w, h)  # perks
    assert not osl.screen_furniture([200, 120, 450, 330], w, h)  # a generator behind her is wider than she is
    assert not osl.screen_furniture([420, 40, 520, 200], w, h)  # a hook to the right
    # 16:10: the game's own bars move the picture down by 20 rows; the same character is still found
    assert osl.screen_furniture([270, 160, 370, 380], 640, 400)
    assert osl.content_box(640, 400) == (0.0, 20.0, 640.0, 380.0)


# --------------------------------------------------------------------------- the learner with a fake model
class FakeNet:
    """Answers like the exported model: (1, Q, 4) boxes and (1, Q, C) logits. Each picture holds a drawn generator to
    the left, the 'own character' in the middle (the model is wrong there, on purpose) and a locker the card does not
    ship."""

    def __init__(self, card: NetCard) -> None:
        self.card = card
        self.calls = 0

    def run(self, x: np.ndarray) -> list[np.ndarray]:
        assert x.shape == (1, 3, 192, 320) and x.dtype == np.float32
        self.calls += 1
        boxes = np.array([[[0.3, 0.5, 0.2, 0.4], [0.5, 0.75, 0.15, 0.5], [0.85, 0.3, 0.1, 0.3]]], np.float32)
        logits = np.full((1, 3, len(CLASSES)), -9.0, np.float32)
        logits[0, 0, 0] = _logit(0.8)  # generator
        logits[0, 1, 0] = _logit(0.95)  # "generator" on the own character
        logits[0, 2, 4] = _logit(0.9)  # locker: not shipped
        return [boxes, logits]


def _card(**inputs: Any) -> NetCard:
    base = {"classes": CLASSES, "ship": ["generator"], "threshold": 0.5, "size": [320, 192]}
    base.update(inputs)
    return NetCard("object_detector", "t1", "m.onnx", "0" * 64, "Apache-2.0", "drawn", base)


def _pictures(store: KnowledgeStore, session_id: str, n: int) -> dict[str, Any]:
    folder = store.evidence_dir("trial_pictures", session_id)
    path = folder / "trial_00.zip"
    with zipfile.ZipFile(path, "w") as z:
        for i in range(n):
            img = np.full((360, 640, 3), 40, np.uint8)
            cv2.rectangle(img, (128, 108), (256, 252), (30, 60, 160), -1)
            ok, buf = cv2.imencode(".webp", img)
            assert ok
            z.writestr(f"{i * 1000:08d}.webp", buf.tobytes())
    return {"kind": "pictures", "trial": 0, "map_id": "test_realm.test_arena", "n": n, "file": path.name, "start_ns": 0}


def _ctx(store: KnowledgeStore, pics: list[dict[str, Any]], **kw: Any) -> LearnerContext:
    return LearnerContext(store=store, session_evidence={"trial_pictures": pics}, **kw)


def test_one_item_per_sighting_and_one_per_trial(tmp_path, monkeypatch):
    store = KnowledgeStore(tmp_path / "k")
    pics = _pictures(store, "s1", 20)
    net = FakeNet(_card())
    monkeypatch.setattr(osl, "load_detector", lambda root=None, gpu=False: osl.Detector(net))
    checks: list[int] = []
    ctx = _ctx(store, [pics], wait=lambda: checks.append(1))
    items = osl.ObjectSightingsLearner().extract(SimpleNamespace(id="s1"), ctx)
    seen = [i for i in items if i["kind"] == "sighting"]
    (scan,) = [i for i in items if i["kind"] == "scan"]
    assert net.calls == 20 and scan["pictures"] == 20 and scan["sightings"] == 20
    assert len(seen) == 20 and {i["cls"] for i in seen} == {"generator"}  # no locker, nothing on her
    assert seen[3]["t_s"] == 3.0 and seen[0]["box"] == pytest.approx([0.2, 0.3, 0.4, 0.7])
    assert seen[0]["model"] == "object_detector t1" and seen[0]["map_id"] == "test_realm.test_arena"
    assert len(checks) >= 20 // osl.CHECK_EVERY
    json.dumps(items)  # evidence is JSON


def test_it_yields_to_a_trial(tmp_path, monkeypatch):
    store = KnowledgeStore(tmp_path / "k")
    pics = _pictures(store, "s1", 20)
    monkeypatch.setattr(osl, "load_detector", lambda root=None, gpu=False: osl.Detector(FakeNet(_card())))
    calls = {"n": 0}

    def stop() -> bool:
        calls["n"] += 1
        return calls["n"] > 1

    with pytest.raises(DigestInterrupted):
        osl.ObjectSightingsLearner().extract(SimpleNamespace(id="s1"), _ctx(store, [pics], should_stop=stop))


def test_a_person_is_never_a_class_whatever_the_card_ships():
    """Review of M20: the class list came from the model's card alone. Only fixed things of the map are ever emitted."""
    classes = [*CLASSES, "killer", "survivor"]
    det = osl.Detector(FakeNet(_card(classes=classes, ship=classes, thresholds={"killer": 0.01})))
    assert det.ships_anything
    assert [t <= 1.0 for t in det.thresholds] == [True] * len(CLASSES) + [False, False]
    assert osl.Detector(FakeNet(_card(classes=["killer"], ship=["killer"]))).ships_anything is False


def test_a_model_that_ships_nothing_is_no_model():
    det = osl.Detector(FakeNet(_card(ship=[])))
    assert not det.ships_anything


def _install(root: Path, payload: bytes, licence: str = "Apache-2.0") -> None:
    folder = root / "object_detector"
    folder.mkdir(parents=True)
    (folder / "m.onnx").write_bytes(payload)
    card = {
        "name": "object_detector",
        "version": "t1",
        "file": "m.onnx",
        "sha256": hashlib.sha256(payload).hexdigest(),
        "licence": licence,
        "source": "drawn",
        "inputs": {"classes": CLASSES, "ship": ["generator"]},
    }
    (folder / "card.json").write_text(json.dumps(card), encoding="utf-8")


def test_without_a_usable_model_nothing_is_due_and_nothing_breaks(tmp_path):
    store = KnowledgeStore(tmp_path / "k")
    pics = _pictures(store, "s1", 3)
    ln = osl.ObjectSightingsLearner()
    ln.models_root = tmp_path / "models"
    assert ln.input_stamp(store, "s1") == ""  # nothing installed: no session is pending for it
    assert ln.extract(SimpleNamespace(id="s1"), _ctx(store, [pics])) == []
    # a file that is not a model: the stamp names it (it is installed), the extraction degrades to nothing
    _install(ln.models_root, b"not an onnx file")
    stamp = ln.input_stamp(store, "s1")
    assert stamp.startswith("object_detector:t1:")
    assert ln.extract(SimpleNamespace(id="s1"), _ctx(store, [pics])) == []
    # no pictures kept for the session: nothing to look at
    assert ln.extract(SimpleNamespace(id="s1"), _ctx(store, [])) == []


def test_a_licence_the_app_may_not_run_is_not_installed(tmp_path):
    ln = osl.ObjectSightingsLearner()
    ln.models_root = tmp_path / "models"
    _install(ln.models_root, b"x", licence="AGPL-3.0")
    assert ln.input_stamp(KnowledgeStore(tmp_path / "k"), "s1") == ""


def test_the_section_counts_what_was_seen():
    ev = [
        {"kind": "sighting", "cls": "generator", "map_id": "a.b"},
        {"kind": "sighting", "cls": "generator", "map_id": "a.c"},
        {"kind": "sighting", "cls": "hook", "map_id": "a.b"},
        {"kind": "scan", "pictures": 10, "model": "object_detector t1"},
    ]
    ln = osl.ObjectSightingsLearner()
    k = ln.aggregate(ev, None)  # type: ignore[arg-type]
    assert k["sightings_by_class"] == {"generator": 2, "hook": 1} and k["maps"] == 2 and k["trials"] == 1
    assert ln.describe(k) == ["Objects seen in 1 trial: 2 generator, 1 hook"]
    assert ln.describe({}) == []


def test_one_box_per_generator():
    """The detector boxes a generator and its row of pistons; a second generator beside it stays."""
    whole = (0, 0.9, [100.0, 100.0, 300.0, 300.0])
    pistons = (0, 0.6, [120.0, 110.0, 280.0, 170.0])  # inside the whole one
    twin = (0, 0.5, [105.0, 102.0, 298.0, 305.0])  # the same box again
    other = (0, 0.4, [400.0, 100.0, 560.0, 300.0])
    hook = (1, 0.7, [120.0, 110.0, 280.0, 170.0])  # another class may overlap
    got = osl.suppress_overlaps([pistons, whole, twin, other, hook])
    assert got == [whole, hook, other]


def test_columns_past_the_classes_are_never_a_class(tmp_path, monkeypatch):
    class Spare(FakeNet):
        def run(self, x):
            boxes, logits = super().run(x)
            spare = np.full((1, 3, 2), 9.0, np.float32)  # "ignore" and the spare column: always high
            return [boxes, np.concatenate([logits, spare], -1)]

    store = KnowledgeStore(tmp_path / "k")
    pics = _pictures(store, "s1", 2)
    monkeypatch.setattr(osl, "load_detector", lambda root=None, gpu=False: osl.Detector(Spare(_card())))
    items = osl.ObjectSightingsLearner().extract(SimpleNamespace(id="s1"), _ctx(store, [pics]))
    assert [i["cls"] for i in items if i["kind"] == "sighting"] == ["generator", "generator"]


# --------------------------------------------------------------------------- the graphics card and the pause
def test_a_short_wait_keeps_the_model_and_a_long_one_lets_go_of_it(tmp_path, monkeypatch):
    """The worker pauses while a trial loads or runs: the model (its video memory) must not be held through that."""
    import gc
    import time
    import weakref

    store = KnowledgeStore(tmp_path / "k")
    pics = _pictures(store, "s1", 24)
    loaded: list[weakref.ref] = []

    def load(root=None, gpu=False):
        det = osl.Detector(FakeNet(_card()))
        loaded.append(weakref.ref(det))
        return det

    monkeypatch.setattr(osl, "load_detector", load)
    alive_in_pause: list[bool] = []
    calls = {"n": 0}

    def wait() -> None:
        calls["n"] += 1
        if calls["n"] == 3:  # the game needs the machine: a long pause
            time.sleep(osl.PAUSE_GRACE_S + 0.4)
            gc.collect()
            alive_in_pause.append(loaded[0]() is not None)

    items = osl.ObjectSightingsLearner().extract(SimpleNamespace(id="s1"), _ctx(store, [pics], wait=wait))
    (scan,) = [i for i in items if i["kind"] == "scan"]
    assert scan["pictures"] == 24 and scan["sightings"] == 24
    assert alive_in_pause == [False]  # let go before the pause ended
    assert len(loaded) == 2  # opened again afterwards, once
    gc.collect()
    assert all(r() is None for r in loaded)  # and nothing is held after the session


def test_without_a_pause_the_model_is_opened_once(tmp_path, monkeypatch):
    store = KnowledgeStore(tmp_path / "k")
    pics = _pictures(store, "s1", 24)
    opened: list[bool] = []

    def load(root=None, gpu=False):
        opened.append(gpu)
        return osl.Detector(FakeNet(_card()))

    monkeypatch.setattr(osl, "load_detector", load)
    osl.ObjectSightingsLearner().extract(SimpleNamespace(id="s1"), _ctx(store, [pics]))
    assert opened == [True]  # it asks for the graphics card


def test_the_cpu_is_the_fallback(monkeypatch):
    from deadbymapper import nets

    asked: list[bool] = []

    def open_net(name, *, threads=2, gpu=False, root=None):
        asked.append(gpu)
        return None if gpu else SimpleNamespace(card=_card(), provider="CPUExecutionProvider")

    monkeypatch.setattr(nets, "open_net", open_net)
    det = osl.load_detector(None, gpu=True)
    assert det is not None and asked == [True, False] and det.net.provider == "CPUExecutionProvider"
    asked.clear()
    assert osl.load_detector(None) is not None and asked == [False]
