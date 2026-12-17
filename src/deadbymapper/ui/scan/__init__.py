"""The Live page's scan view (M17): worker (``engine``) and the image provider that serves its drawing to QML."""

from __future__ import annotations

from typing import Any

from .engine import ScanEngine, ScanInputs, scan_view_dict

__all__ = ["ScanEngine", "ScanInputs", "make_scan_provider", "scan_view_dict"]


def make_scan_provider(control: Any) -> Any:
    """A QQuickImageProvider for ``image://scan/<seq>``: the newest drawing of ``control.engine`` (a plain
    ``ScanControl``, never the bridge: the QML engine owns the provider, and a QObject held from there was the
    pattern CLAUDE.md forbids). Memory only: the pixels go to the screen and nowhere else. The QImage returned is a
    deep copy (it owns its pixels)."""
    import numpy as np
    from PySide6.QtCore import QSize
    from PySide6.QtGui import QImage
    from PySide6.QtQuick import QQuickImageProvider

    class ScanProvider(QQuickImageProvider):
        def __init__(self) -> None:
            super().__init__(QQuickImageProvider.ImageType.Image)

        def requestImage(self, _id: str, size: QSize, _requested: QSize) -> QImage:
            eng = control.engine
            frame = eng.latest()[1] if eng is not None else None
            if frame is None:
                img = QImage(2, 2, QImage.Format.Format_RGB888)
                img.fill(0)
            else:
                a = np.ascontiguousarray(frame.rgb)
                h, w = a.shape[:2]
                img = QImage(a.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
            if size is not None:
                size.setWidth(img.width())
                size.setHeight(img.height())
            return img

    return ScanProvider()
