"""A learned depth source for the live scan (M17): a small ONNX network that gives METRES per pixel.

Contract: ``perception/view_scan.py`` (``DepthSource``). Nothing here is wired on: the model is trained on the owner's
own recordings (docs/research/2026-12-16/depth_training.md), its weights live outside git, and whether it may be
shipped is the owner's decision. The caller hands the path; without a file (or without onnxruntime) ``depth`` returns
None and the scan keeps its "ground" source.

Model file: ``<name>.onnx`` with one input (N, 3, H, W) float32, ImageNet-normalised RGB, and one output (N, H, W) or
(N, 1, H, W) of metres along the optical axis FOR A CANONICAL CAMERA (``canonical_hfov_deg``). A sidecar ``<name>.json``
gives ``input_w``, ``input_h``, ``canonical_hfov_deg``, ``max_depth_m`` and ``metric_verified`` (True only when the
scale was measured on held-out maps against something that is not the teacher). With another field of view the output
is rescaled by the focal ratio (the canonical-camera trick): at the same pixel, a longer focal length means farther.

Binding rules kept here (view_scan.py): the HUD, the name column and the own character are blacked out of the INPUT
before the network sees the frame, and come back as NaN; nothing is stored, logged or published.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from deadbymapper.perception import body_motion as bm
from deadbymapper.perception.view_scan import ViewCamera, ViewDepth

log = logging.getLogger(__name__)

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
DEFAULTS: dict[str, Any] = {
    "input_w": 350,
    "input_h": 196,
    "canonical_hfov_deg": 87.0,
    "max_depth_m": 40.0,
    "metric_verified": False,
}
# The parts of the 16:9 trial picture that are never depth: HUD and the own character (+ the name column, which
# lies inside the portrait column at every HUD scale the 16:9 boxes were measured for).
MASK_BOXES: tuple[tuple[float, float, float, float], ...] = (*bm.HUD_BOXES, bm.CHARACTER_BOX)


def _default_session(path: Path, threads: int) -> Any:
    import onnxruntime as ort  # the runtime the app already ships (rapidocr_onnxruntime)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def box_mask(h: int, w: int, boxes: tuple[tuple[float, float, float, float], ...] = MASK_BOXES) -> np.ndarray:
    """True where a pixel of an (h, w) grid lies in one of the boxes (fractions of the picture)."""
    m = np.zeros((h, w), bool)
    for x0, y0, x1, y1 in boxes:
        m[int(y0 * h) : int(math.ceil(y1 * h)), int(x0 * w) : int(math.ceil(x1 * w))] = True
    return m


def focal_scale(hfov_deg: float, canonical_hfov_deg: float) -> float:
    """Depth factor for a camera of ``hfov_deg`` against the canonical one, at the same image width."""
    return math.tan(math.radians(canonical_hfov_deg) / 2) / math.tan(math.radians(hfov_deg) / 2)


class ScanDepthModel:
    """``DepthSource`` "model". Loads lazily, once; any failure leaves it returning None (the app degrades)."""

    name = "model"

    def __init__(
        self,
        model_path: Path | str | None,
        *,
        threads: int = 2,
        session_factory: Callable[[Path, int], Any] | None = None,
    ) -> None:
        self.path = Path(model_path) if model_path else None
        self.threads = threads
        self._factory = session_factory or _default_session
        self._session: Any = None
        self._failed = False
        self.cfg: dict[str, Any] = dict(DEFAULTS)

    @property
    def available(self) -> bool:
        return self._load() is not None

    def _load(self) -> Any:
        if self._session is not None or self._failed:
            return self._session
        if self.path is None or not self.path.is_file():
            self._failed = True
            return None
        try:
            side = self.path.with_suffix(".json")
            if side.is_file():
                self.cfg.update(json.loads(side.read_text(encoding="utf-8")))
            self._session = self._factory(self.path, self.threads)
        except Exception as e:  # an optional source never takes the app down
            log.warning("scan depth model not loaded (%s): %s", self.path, e)
            self._failed = True
            self._session = None
        return self._session

    def _input(self, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import cv2

        h0, w0 = bgr.shape[:2]
        r0, r1 = bm.trial_box(h0, w0)
        img = bgr[r0:r1]
        iw, ih = int(self.cfg["input_w"]), int(self.cfg["input_h"])
        small = cv2.resize(img, (iw, ih), interpolation=cv2.INTER_AREA)
        mask = box_mask(ih, iw)
        small = small.copy()
        small[mask] = 0  # rule 4: masked before anything else sees the picture
        rgb = small[:, :, ::-1].astype(np.float32) / 255.0
        x = ((rgb - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
        return x, mask

    def depth(self, bgr: np.ndarray, ts_ns: int, camera: ViewCamera) -> ViewDepth | None:
        sess = self._load()
        if sess is None or bgr is None or bgr.ndim != 3 or bgr.shape[0] < 8 or bgr.shape[1] < 8:
            return None
        try:
            x, mask = self._input(bgr)
            name = sess.get_inputs()[0].name
            out = np.asarray(sess.run(None, {name: x})[0], np.float32)
        except Exception as e:
            log.warning("scan depth model failed: %s", e)
            return None
        d = out.reshape(out.shape[-2], out.shape[-1]).copy()
        if d.shape != mask.shape:
            return None
        d *= focal_scale(camera.hfov_deg, float(self.cfg["canonical_hfov_deg"]))
        bad = mask | ~np.isfinite(d) | (d <= 0.05) | (d > float(self.cfg["max_depth_m"]))
        d[bad] = np.nan
        return ViewDepth(
            ts_ns=ts_ns,
            depth_m=d.astype(np.float32),
            camera=camera,
            source="model",
            metric=bool(self.cfg.get("metric_verified", False)),
        )
