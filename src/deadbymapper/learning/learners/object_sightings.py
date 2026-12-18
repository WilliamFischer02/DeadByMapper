"""object_sightings (vision lane, UNREGISTERED): where the player SAW a static map object, from the kept pictures.

For every trial's small pictures (``trial_pictures``: the player's own trial picture only, names already blacked out) an
object detector (an ONNX file the owner installed, ``deadbymapper.nets``) is run after the trial, in the digest worker.
Each detection becomes one ``sighting`` item: the picture's time, the class, the box (fractions of the picture), score
and the model's name and version; each trial one ``scan`` item (pictures, sightings, milliseconds per picture).

Classes are STATIC map objects only (generator, hook, pallet, window, locker, exit gate, chest, totem). Never a person:
the killer, another survivor and the player's own character are not classes, and a box that lies on the own character
(she stands in the middle of every picture) or on the HUD is dropped here as well (``screen_furniture``), whatever the
model says. A class is emitted only if the model's card lists it under ``ship`` (the lane's held-out bar: precision
>= 80 % at recall >= 50 % on maps the model never saw).

The model runs on the graphics card when DirectML can load it (about 16 ms a picture against 550 ms on two cores),
otherwise on two CPU cores. The worker PAUSES while a trial loads or runs, and a paused session must not sit on video
memory: the model is opened per session, and whenever a checkpoint waits longer than ``PAUSE_GRACE_S`` (the game needs
the machine) it is let go before the wait and opened again after it (``_GpuHold``).

No model installed (or not allowed, or no ``onnxruntime``): nothing to do. ``input_stamp`` is the installed model's
name, version and hash, so installing a model (or a better one) makes exactly this learner due again, for the sessions
whose pictures are still there; without one no session is pending for it.

Status: research (docs/research/2026-12-17/detector.md). ``LEARNERS = []``: registering it is a decision (CPU per trial
in the owner's digest), pinned by a test. Nothing reads these items yet; nothing here may steer the live localizer.
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..learner import DigestInterrupted, LearnerContext
from ..session import SessionData
from ..store import KnowledgeStore

log = logging.getLogger(__name__)

NAME = "object_sightings"
MODEL = "object_detector"  # the folder name under <user folder>/models/
CHECK_EVERY = 8  # pictures between two checkpoints
MAX_PER_PICTURE = 30
# Where a box is never a map object: the own character (third-person camera: the middle of the lower picture) and the
# HUD corners, in fractions of the game's 16:9 picture (a 16:10 frame carries the game's own black bars). A box that
# lies mostly (``INSIDE``) within one of them is dropped.
OWN_CHARACTER = (0.40, 0.35, 0.60, 1.00)
HUD = (
    (0.00, 0.28, 0.26, 1.00),  # portraits, status; the blacked-out name column
    (0.80, 0.78, 1.00, 1.00),  # perks, item
    (0.00, 0.00, 0.30, 0.12),  # objective, generator counter
)
INSIDE = 0.7
PAUSE_GRACE_S = 0.25  # a checkpoint that waits longer than this lets go of the model (and of the video memory)
SAME_IOU, NESTED = 0.5, 0.8


def content_box(w: int, h: int) -> tuple[float, float, float, float]:
    """The game's 16:9 picture inside a frame of ``w`` x ``h`` (letterboxed at 16:10, pillarboxed when wider)."""
    if w * 9 >= h * 16:  # wider than 16:9 (or exactly): full height
        cw = h * 16 / 9
        return (w - cw) / 2, 0.0, (w + cw) / 2, float(h)
    ch = w * 9 / 16
    return 0.0, (h - ch) / 2, float(w), (h + ch) / 2


def screen_furniture(box: Sequence[float], w: int, h: int) -> bool:
    """True if the box (pixels x0, y0, x1, y1) lies mostly on the own character or on the HUD."""
    x0, y0, x1, y1 = (float(v) for v in box[:4])
    area = max(1e-6, (x1 - x0) * (y1 - y0))
    cx0, cy0, cx1, cy1 = content_box(w, h)
    cw, ch = cx1 - cx0, cy1 - cy0
    for a, b, c, d in (OWN_CHARACTER, *HUD):
        rx0, ry0, rx1, ry1 = cx0 + a * cw, cy0 + b * ch, cx0 + c * cw, cy0 + d * ch
        ix = max(0.0, min(x1, rx1) - max(x0, rx0))
        iy = max(0.0, min(y1, ry1) - max(y0, ry0))
        if ix * iy / area >= INSIDE:
            return True
    return False


def preprocess(img_bgr: np.ndarray, size: Sequence[int], mean: Sequence[float], std: Sequence[float]) -> np.ndarray:
    """BGR picture -> 1 x 3 x H x W float32, RGB, squashed to ``size`` (W, H), normalised."""
    import cv2

    w, h = int(size[0]), int(size[1])
    x = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, ::-1].astype(np.float32) / 255.0
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def decode(
    boxes: np.ndarray, logits: np.ndarray, w: int, h: int, thresholds: Sequence[float]
) -> list[tuple[int, float, list[float]]]:
    """DETR-style outputs of ONE picture -> ``(class, score, [x0, y0, x1, y1] pixels)``, best first.

    ``boxes``: Q x 4, centre x / y, width, height as fractions; ``logits``: Q x C (sigmoid scores). Each query gives its
    best class if the score reaches that class's threshold (a class beyond ``thresholds`` is never emitted)."""
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    lg = np.asarray(logits, np.float64).reshape(len(b), -1)
    prob = 1.0 / (1.0 + np.exp(-lg))
    cls = prob.argmax(1)
    score = prob[np.arange(len(b)), cls]
    out: list[tuple[int, float, list[float]]] = []
    for q in np.argsort(-score):
        c = int(cls[q])
        if c >= len(thresholds) or score[q] < thresholds[c]:
            continue
        cx, cy, bw, bh = b[q]
        x0, y0 = max(0.0, (cx - bw / 2) * w), max(0.0, (cy - bh / 2) * h)
        x1, y1 = min(float(w), (cx + bw / 2) * w), min(float(h), (cy + bh / 2) * h)
        if x1 > x0 and y1 > y0:
            out.append((c, float(score[q]), [x0, y0, x1, y1]))
    return out


def _overlap(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """(IoU, intersection / the smaller box's area) of two pixel boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa, ab = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(1e-9, aa + ab - inter), inter / max(1e-9, min(aa, ab))


def _distinct(a: Sequence[float], b: Sequence[float]) -> bool:
    iou, nested = _overlap(a, b)
    return iou <= SAME_IOU and nested <= NESTED


def suppress_overlaps(found: list[tuple[int, float, list[float]]]) -> list[tuple[int, float, list[float]]]:
    """One box per object: a box of the same class that overlaps a better one (IoU > ``SAME_IOU``) or lies inside it /
    holds it (``NESTED`` of the smaller one) goes. The detector boxes a generator AND its row of pistons: on the
    held-out maps 615 of 1 142 boxes were such second boxes."""
    kept: list[tuple[int, float, list[float]]] = []
    for c, s, b in sorted(found, key=lambda f: -f[1]):
        if all(k[0] != c or _distinct(k[2], b) for k in kept):
            kept.append((c, s, b))
    return kept


# What a sighting may ever be: fixed things of the map. A model with a class for a survivor or the killer would turn
# this learner into a record of where people were seen (hard rule 1 of the lane, FAIR_PLAY): such a class is never
# emitted, however the model's card is written (review of M20).
STATIC_CLASSES = frozenset({"generator", "hook", "pallet", "window", "locker", "exit_gate", "chest", "totem"})


class Detector:
    """A loaded detector and what its card says about it."""

    def __init__(self, net: Any) -> None:
        card = net.card
        self.net, self.tag = net, f"{card.name} {card.version}"
        inp = card.inputs
        self.classes = [str(c) for c in inp.get("classes", [])]
        ship = set(inp.get("ship", []))
        thr = inp.get("thresholds", {})
        default = float(inp.get("threshold", 0.5))
        # a class is stored only if the card ships it AND it is a thing of the map: never a person, whatever a card says
        self.thresholds = [
            float(thr.get(c, default)) if c in ship and c in STATIC_CLASSES else 2.0 for c in self.classes
        ]
        self.size = list(inp.get("size", [384, 384]))
        self.mean = list(inp.get("mean", [0.485, 0.456, 0.406]))
        self.std = list(inp.get("std", [0.229, 0.224, 0.225]))

    @property
    def ships_anything(self) -> bool:
        return any(t <= 1.0 for t in self.thresholds)

    def detect(self, img_bgr: np.ndarray) -> list[tuple[str, float, list[float]]]:
        h, w = img_bgr.shape[:2]
        boxes, logits = self.net.run(preprocess(img_bgr, self.size, self.mean, self.std))[:2]
        # (columns past the card's classes - the training's "ignore" and the model's spare - are never a class)
        found = decode(boxes[0], np.asarray(logits[0])[:, : len(self.classes)], w, h, self.thresholds)
        found = suppress_overlaps([f for f in found if not screen_furniture(f[2], w, h)])
        return [(self.classes[c], s, b) for c, s, b in found][:MAX_PER_PICTURE]


def load_detector(root: Path | None = None, gpu: bool = False) -> Detector | None:
    """The installed detector, or None. ``gpu`` asks for DirectML; a model DirectML will not load runs on the CPU."""
    from ...nets import open_net

    net = open_net(MODEL, threads=2, gpu=True, root=root) if gpu else None
    if net is None:
        net = open_net(MODEL, threads=2, root=root)
    if net is None:
        return None
    det = Detector(net)
    return det if det.classes and det.ships_anything else None


class _GpuHold:
    """The detector of one session, held only while work goes on.

    ``checkpoint`` runs the context's wait on a helper thread: a wait that returns within ``PAUSE_GRACE_S`` changes
    nothing; a longer one means the game needs the machine, and the model is dropped BEFORE the wait goes on (the
    pause can last a whole trial), then opened again when work resumes. ``close`` drops it for good."""

    def __init__(self, root: Path | None, gpu: bool) -> None:
        self.root, self.gpu = root, gpu
        self.det: Detector | None = None  # the only reference: nothing else may keep the model alive over a pause
        self.releases = 0
        self.provider = self.tag = ""

    def ready(self) -> bool:
        if self.det is None:
            self.det = load_detector(self.root, self.gpu)
            if self.det is not None:
                self.provider = str(getattr(self.det.net, "provider", ""))
                self.tag = self.det.tag
        return self.det is not None

    def detect(self, img_bgr: np.ndarray) -> list[tuple[str, float, list[float]]]:
        if not self.ready():  # it loaded before a pause and will not now: the session stays pending
            raise DigestInterrupted
        assert self.det is not None
        return self.det.detect(img_bgr)

    def close(self) -> None:
        if self.det is not None:
            self.det = None
            gc.collect()  # the session's device memory goes with its last reference

    def checkpoint(self, ctx: LearnerContext) -> None:
        if self.det is not None:
            done = threading.Event()

            def waiting() -> None:
                try:
                    ctx.wait()
                finally:
                    done.set()

            threading.Thread(target=waiting, name="sightings-wait", daemon=True).start()
            if not done.wait(PAUSE_GRACE_S):
                self.close()
                self.releases += 1
                done.wait()
        ctx.checkpoint()  # (waits again only if the pause came back; raises when the digest must stop)


class ObjectSightingsLearner:
    name = NAME
    title = "Objects seen"
    version = 2  # 2: the graphics card when it can; ``provider`` in the scan item
    requires: tuple[str, ...] = ("trial_pictures",)
    needs_media = False  # it reads the kept pictures, not the video
    models_root: Path | None = None  # tests point it elsewhere; None = the user's folder
    use_gpu = True  # DirectML when it loads the model, else two CPU cores

    def input_stamp(self, store: KnowledgeStore, session_id: str) -> str:
        from ...nets import find

        card, _why = find(MODEL, self.models_root)
        return f"{card.name}:{card.version}:{card.sha256[:12]}" if card is not None else ""

    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        from .trial_pictures import NAME as PICTURES

        kept = [e for e in ctx.evidence_of(PICTURES) if e.get("kind") == "pictures" and e.get("n") and e.get("file")]
        if not kept:
            return []
        hold = _GpuHold(self.models_root, self.use_gpu)
        try:
            return self._scan(session, ctx, kept, hold)
        finally:
            hold.close()

    def _scan(
        self, session: SessionData, ctx: LearnerContext, kept: list[dict[str, Any]], hold: _GpuHold
    ) -> list[dict[str, Any]]:
        from .trial_pictures import NAME as PICTURES
        from .trial_pictures import iter_pictures

        if not hold.ready():
            log.info("object sightings: no usable detector, nothing done for %s", session.id)
            return []
        folder = ctx.store.evidence_dir(PICTURES, session.id)
        items: list[dict[str, Any]] = []
        for e in kept:
            path = folder / str(e["file"])
            if not path.exists():
                continue
            trial, map_id = int(e.get("trial", 0)), str(e.get("map_id") or "")
            n, found, spent = 0, 0, 0.0
            hold.checkpoint(ctx)
            for t_s, img in iter_pictures(path):
                t0 = time.perf_counter()
                hits = hold.detect(img)
                spent += time.perf_counter() - t0
                h, w = img.shape[:2]
                for cls, score, (x0, y0, x1, y1) in hits:
                    items.append(
                        {
                            "kind": "sighting",
                            "trial": trial,
                            "map_id": map_id,
                            "t_s": round(float(t_s), 3),
                            "cls": cls,
                            "box": [round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)],
                            "score": round(score, 3),
                            "model": hold.tag,
                        }
                    )
                found += len(hits)
                n += 1
                if n % CHECK_EVERY == 0:
                    hold.checkpoint(ctx)
            items.append(
                {
                    "kind": "scan",
                    "trial": trial,
                    "map_id": map_id,
                    "pictures": n,
                    "sightings": found,
                    "model": hold.tag,
                    "provider": hold.provider,
                    "ms_per_picture": round(1000.0 * spent / max(1, n), 1),
                }
            )
        return items

    def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
        by_class: dict[str, int] = {}
        maps: set[str] = set()
        for e in evidence:
            if e.get("kind") == "sighting":
                by_class[str(e["cls"])] = by_class.get(str(e["cls"]), 0) + 1
                if e.get("map_id"):
                    maps.add(str(e["map_id"]))
        scans = [e for e in evidence if e.get("kind") == "scan"]
        return {
            "trials": len(scans),
            "pictures": sum(int(e.get("pictures", 0)) for e in scans),
            "sightings_by_class": dict(sorted(by_class.items())),
            "maps": len(maps),
            "models": sorted({str(e.get("model", "")) for e in scans}),
        }

    def evaluate(self, evidence: list[dict[str, Any]], knowledge: dict[str, Any]) -> dict[str, float]:
        return {
            "trials": float(knowledge.get("trials", 0)),
            "sightings": float(sum(knowledge.get("sightings_by_class", {}).values())),
        }

    def describe(self, knowledge: dict[str, Any]) -> list[str]:
        n = int(knowledge.get("trials", 0))
        if not n:
            return []
        seen = ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in knowledge.get("sightings_by_class", {}).items())
        return [f"Objects seen in {n} trial{'s' if n != 1 else ''}: {seen or 'none'}"]

    def level(self, knowledge: dict[str, Any]) -> float:
        return float(min(1.0, int(knowledge.get("trials", 0)) / 100.0))


# Held back on purpose (a test pins it): CPU per trial in the owner's digest, and no consumer yet.
LEARNERS: list[Any] = []
