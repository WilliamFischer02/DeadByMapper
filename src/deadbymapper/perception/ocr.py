"""OCR backends behind one protocol.

Default on Windows: Windows.Media.Ocr (built into Windows 10/11, fast, uses installed language
packs, no model download). Optional: RapidOCR (ONNX, offline, multilingual) via ``--extra ocr``.
OCR is only run on small, calibrated regions and only when the state machine expects text
(loading -> intro title, menu overlay -> map name, interaction prompts at <= 5 Hz).
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class OcrResult:
    text: str
    confidence: float  # 0..1 (backends without confidences report 1.0)
    bbox: tuple[int, int, int, int] | None = None


class OcrBackend(Protocol):
    name: str

    def read(self, image_bgr: np.ndarray) -> list[OcrResult]: ...


class NullOcr:
    name = "null"

    def read(self, image_bgr: np.ndarray) -> list[OcrResult]:
        return []


def preprocess(image_bgr: np.ndarray, *, upscale: float = 2.0, invert_if_light_text: bool = True) -> np.ndarray:
    """Grayscale + contrast stretch + crisp upscale (INTER_CUBIC) for small UI text."""
    import cv2

    g = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    lo, hi = np.percentile(g, (2, 98))
    g = np.clip((g.astype(np.float32) - lo) * (255.0 / max(hi - lo, 1.0)), 0, 255).astype(np.uint8)
    if invert_if_light_text and float(np.mean(g)) < 110:  # light text on dark -> dark on light
        g = 255 - g
    if upscale != 1.0:
        g = cv2.resize(g, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    return g


class WinRtOcr:  # pragma: no cover - Windows only
    """Windows.Media.Ocr via pywinrt (``winrt-windows-media-ocr`` 3.x/4.x).

    VERIFIED (2026-11-09, Windows 11, en-US pack) on crops of a 1280x720 learn recording (see
    docs/MAP_DETECTION.md for the numbers). Notes from that verification:
      * ``recognize_async`` returns an ``IAsyncOperation``, not a coroutine (``asyncio.run`` on it
        raises); the blocking ``.get()`` is used instead - call from a worker thread, never Qt's;
      * the engine reads dark text on a light background best, so ``preprocess`` inverts light-on-dark
        UI text and upscales small crops;
      * isolated single characters (the generator counter digit) are not read reliably - the
        :mod:`perception.digits` reader handles those.
    """

    name = "winrt"

    def __init__(self, language_tag: str | None = None) -> None:
        if sys.platform != "win32":
            raise RuntimeError("Windows only")
        from winrt.windows.globalization import Language  # type: ignore[import-not-found]
        from winrt.windows.media.ocr import OcrEngine  # type: ignore[import-not-found]

        self._engine = (
            OcrEngine.try_create_from_language(Language(language_tag))
            if language_tag
            else OcrEngine.try_create_from_user_profile_languages()
        )
        if self._engine is None:
            raise RuntimeError("no OCR language pack available")
        self.language = str(self._engine.recognizer_language.language_tag)

    def read(self, image_bgr: np.ndarray, *, upscale: float = 2.0) -> list[OcrResult]:
        from winrt.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap  # type: ignore[import-not-found]
        from winrt.windows.storage.streams import DataWriter  # type: ignore[import-not-found]

        g = preprocess(image_bgr, upscale=upscale)
        h, w = g.shape
        if h < 8 or w < 8:
            return []
        rgba = np.dstack([g, g, g, np.full_like(g, 255)]).astype(np.uint8)
        writer = DataWriter()
        writer.write_bytes(rgba.tobytes())
        bmp = SoftwareBitmap.create_copy_from_buffer(writer.detach_buffer(), BitmapPixelFormat.RGBA8, w, h)
        result = self._engine.recognize_async(bmp).get()
        out: list[OcrResult] = []
        for line in result.lines:
            rects = [wd.bounding_rect for wd in line.words]
            bbox = None
            if rects:
                x0 = min(r.x for r in rects) / upscale
                y0 = min(r.y for r in rects) / upscale
                x1 = max(r.x + r.width for r in rects) / upscale
                y1 = max(r.y + r.height for r in rects) / upscale
                bbox = (int(x0), int(y0), round(x1 - x0), round(y1 - y0))
            out.append(OcrResult(line.text, 1.0, bbox))
        return out


class RapidOcrBackend:  # pragma: no cover - optional dependency
    name = "rapidocr"

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

        self._ocr = RapidOCR()

    def read(self, image_bgr: np.ndarray) -> list[OcrResult]:
        res, _ = self._ocr(preprocess(image_bgr, invert_if_light_text=False))
        return [OcrResult(text, float(conf)) for _box, text, conf in (res or [])]


def best_backend(language_tag: str | None = None) -> OcrBackend:
    for factory in (lambda: WinRtOcr(language_tag), RapidOcrBackend):
        try:
            return factory()
        except Exception as exc:
            log.info("OCR backend unavailable: %s", exc)
    return NullOcr()
