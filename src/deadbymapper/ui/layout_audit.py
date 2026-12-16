"""Layout audit of a rendered QML window (docs/UI_DESIGN.md "Small windows"): walks the item tree and
reports what a person would see as broken - text cut off or spilling out of its box, two texts on top of
each other, a control under another control or a card on a card, and anything that cannot be reached
(outside the window and not inside something that scrolls).

Used by the GUI tests (tests/test_ui_small_windows.py) and by ``ui/qa_sizes.py`` for every page at every
size. Qt thread only; pure reading - it never changes an item.

Rules
    * Only what is shown counts: an invisible item or one at (effective) opacity under 5 % is skipped with
      its children.
    * "Reachable": inside the window, or inside the content of a Flickable (a ListView, a page that scrolls)
      that is itself reachable. A clipping item that does not scroll cuts the area its children may use.
    * An elided text is NOT a fault (it is designed to shorten); it is listed in ``Audit.elided`` so a render
      review can look at it. A text without elide that is wider than its box, or taller (wrapped text in a
      fixed height), is a fault.
    * Overlap is checked between texts, between controls, between cards, and between a text and a control it
      does not belong to - not inside the map views (MapCanvas, RoutePlacer, Map3DView), whose labels follow
      their own declutter rules (they dim under markers on purpose).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# QML component types that are one control each (a hit target): their insides are not checked against
# each other, but two of them must never overlap and each must be reachable.
CONTROL_TYPES = (
    "ActionButton",
    "IconButton",
    "SegmentedSwitch",
    "RailButton",
    "TrialControl",
    "MapPicker",
    "StatusChip",
    "PlacementTag",
)
QT_CONTROL_CLASSES = ("QQuickSlider", "QQuickTextInput")
MAP_VIEWS = ("MapCanvas", "RoutePlacer", "Map3DView", "PlayScrubber")
TOL = 1.0  # px: anti-aliasing and rounding


@dataclass
class Rect:
    x: float
    y: float
    w: float
    h: float

    @property
    def r(self) -> float:
        return self.x + self.w

    @property
    def b(self) -> float:
        return self.y + self.h

    def inside(self, o: Rect, tol: float = TOL) -> bool:
        return self.x >= o.x - tol and self.y >= o.y - tol and self.r <= o.r + tol and self.b <= o.b + tol

    def overlap(self, o: Rect, tol: float = TOL) -> bool:
        return min(self.r, o.r) - max(self.x, o.x) > tol and min(self.b, o.b) - max(self.y, o.y) > tol

    def clip(self, o: Rect) -> Rect:
        x, y = max(self.x, o.x), max(self.y, o.y)
        return Rect(x, y, max(0.0, min(self.r, o.r) - x), max(0.0, min(self.b, o.b) - y))

    def __str__(self) -> str:
        return f"({self.x:.0f},{self.y:.0f} {self.w:.0f}x{self.h:.0f})"


@dataclass
class Node:
    item: Any
    rect: Rect
    path: str
    kind: str  # "text" | "control" | "card"
    in_map: bool
    ancestors: tuple[int, ...]
    parent: int = 0


@dataclass
class Audit:
    problems: list[str] = field(default_factory=list)
    elided: list[str] = field(default_factory=list)
    nodes: int = 0

    def ok(self) -> bool:
        return not self.problems


def _type(item: Any) -> str:
    name = item.metaObject().className()
    return name.split("_QMLTYPE_")[0].split("_QML_")[0]


def _label(item: Any) -> str:
    on = item.objectName()
    t = _type(item)
    txt = ""
    if item.inherits("QQuickText"):
        txt = str(item.property("text") or "")[:40]
    return f"{t}{'#' + on if on else ''}{' ' + repr(txt) if txt else ''}"


def _scene_rect(item: Any) -> Rect:
    from PySide6.QtCore import QRectF

    r = item.mapRectToScene(QRectF(0, 0, item.width(), item.height()))
    return Rect(r.x(), r.y(), r.width(), r.height())


_ENGINE: list[Any] = []


def _enum(item: Any, name: str) -> int:
    """An enum property as an int (PySide6 has no converter for QQuickText's enums)."""
    from PySide6.QtQml import QQmlEngine, QQmlExpression

    ctx = QQmlEngine.contextForObject(item)
    if ctx is None and _ENGINE:
        ctx = _ENGINE[0].rootContext()
    if ctx is None:
        return 0
    expr = QQmlExpression(ctx, item, f"{name} + 0")
    v, _undefined = expr.evaluate()
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def _int(item: Any, name: str) -> int:
    return _enum(item, name)


ELIDE_NONE = 3  # Qt: ElideLeft 0, ElideRight 1, ElideMiddle 2, ElideNone 3


def _elides(item: Any) -> bool:
    return _int(item, "elide") != ELIDE_NONE


def _text_painted(item: Any, box: Rect) -> Rect:
    """Where a Text's glyphs are (alignment inside its box)."""
    cw = float(item.property("contentWidth") or 0.0)
    ch = float(item.property("contentHeight") or 0.0)
    ha = _int(item, "horizontalAlignment")
    va = _int(item, "verticalAlignment")
    sx = box.w / item.width() if item.width() > 0 else 1.0
    cw, ch = cw * sx, ch * sx
    x = box.x + (box.w - cw if ha == 2 else (box.w - cw) / 2 if ha == 4 else 0.0)  # AlignRight 2, HCenter 4
    y = box.y + (box.h - ch if va == 64 else (box.h - ch) / 2 if va == 128 else 0.0)  # Bottom 64, VCenter 128
    lp = float(item.property("leftPadding") or 0.0)
    return Rect(x + (lp if ha == 1 else 0.0), y, min(cw, box.w) if _elides(item) else cw, ch)


def audit_window(window: Any) -> Audit:
    """Audit everything shown in ``window`` (a QQuickWindow)."""
    out = Audit()
    root = window.contentItem()
    win = Rect(0.0, 0.0, float(window.width()), float(window.height()))
    nodes: list[Node] = []

    def walk(
        item: Any, allowed: Rect, vis: Rect, opacity: float, path: str, in_map: bool, anc: tuple[int, ...]
    ) -> None:
        if not item.isVisible():
            return
        opacity *= float(item.opacity())
        if opacity < 0.05:
            return
        out.nodes += 1
        t = _type(item)
        here = f"{path}/{_label(item)}"
        rect = _scene_rect(item)
        in_map = in_map or t in MAP_VIEWS
        kind = ""
        if item.inherits("QQuickText") and str(item.property("text") or "").strip():
            kind = "text"
        elif t in CONTROL_TYPES or any(item.inherits(c) for c in QT_CONTROL_CLASSES):
            kind = "control"
        elif item.property("dbmCard") is True:
            kind = "card"
        if kind:
            check = _text_painted(item, rect) if kind == "text" else rect
            if check.w > 0 and check.h > 0 and not check.inside(allowed):
                out.problems.append(f"out of reach: {here} {check} not inside {allowed}")
            if kind == "text":
                _check_text(item, here, out)
            seen = check.clip(vis)  # overlap is judged on what is on screen (a list row scrolled away is not)
            if seen.w > 0 and seen.h > 0:
                nodes.append(Node(item, seen, here, kind, in_map, anc, anc[-1] if anc else 0))
        if kind == "control" and t != "MapPicker":
            return  # a control's insides belong to it (MapPicker: its popup is checked when it is open)
        child_allowed = allowed
        child_vis = vis.clip(rect) if item.clip() else vis
        if item.inherits("QQuickFlickable"):
            content = item.property("contentItem")
            cw = max(float(item.property("contentWidth") or 0.0), item.width())
            ch = max(float(item.property("contentHeight") or 0.0), item.height())
            if content is not None:
                origin = _scene_rect(content)
                # the content scrolls: all of it is reachable, but never wider than the viewport unless it
                # flicks sideways
                horiz = cw > item.width() + 0.5 and bool(item.property("interactive"))
                if horiz:
                    child_allowed = Rect(origin.x, origin.y, cw, ch)
                else:
                    x0 = max(rect.x, allowed.x)
                    child_allowed = Rect(x0, origin.y, max(0.0, min(rect.r, allowed.r) - x0), ch)
        elif item.clip():
            child_allowed = allowed.clip(rect)
        me = (id(item),)
        for c in item.childItems():
            walk(c, child_allowed, child_vis, opacity, here, in_map, anc + me)

    walk(root, win, win, 1.0, "", False, ())
    _overlaps(nodes, out)
    return out


def _check_text(item: Any, here: str, out: Audit) -> None:
    w, h = item.width(), item.height()
    implicit_w = float(item.property("implicitWidth") or 0.0)
    content_h = float(item.property("contentHeight") or 0.0)
    elide = _elides(item)
    wrap = _int(item, "wrapMode")
    if item.property("truncated") is True:
        out.elided.append(here)
    font = item.property("font")
    px = int(font.pixelSize()) if font is not None else 0
    if 0 < px < 10:
        out.problems.append(f"text below 10 px: {here} ({px} px)")
    if not elide and wrap == 0 and w > 0 and implicit_w > w + TOL:
        out.problems.append(f"text wider than its box: {here} needs {implicit_w:.0f} px, has {w:.0f}")
    if wrap != 0 and h > 0 and content_h > h + 2 and not item.clip() and not elide:
        out.problems.append(f"wrapped text taller than its box: {here} needs {content_h:.0f} px, has {h:.0f}")


def _overlaps(nodes: list[Node], out: Audit) -> None:
    pairs = {("text", "text"), ("control", "control"), ("card", "card"), ("text", "control"), ("control", "text")}
    n = len(nodes)
    for i in range(n):
        a = nodes[i]
        if a.in_map:
            continue
        for j in range(i + 1, n):
            b = nodes[j]
            if b.in_map or (a.kind, b.kind) not in pairs:
                continue
            if id(a.item) in b.ancestors or id(b.item) in a.ancestors:
                continue
            # a placeholder: a text in the same box as a text field, shown while the field is empty
            if a.parent == b.parent and {a.kind, b.kind} == {"text", "control"}:
                field = a.item if a.kind == "control" else b.item
                if field.inherits("QQuickTextInput") and not str(field.property("text") or ""):
                    continue
            if a.rect.overlap(b.rect, 1.5):
                out.problems.append(f"overlap: {a.path} {a.rect} and {b.path} {b.rect}")


__all__ = ["Audit", "Rect", "audit_window"]
