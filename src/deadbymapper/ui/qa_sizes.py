"""Small-window QA (docs/UI_DESIGN.md "Small windows"): every dashboard page at every target size, and the
pane at its smallest step - rendered offscreen, each image audited (``ui/layout_audit.py``).

    uv run python -m deadbymapper.ui.qa_sizes --out <dir> [--knowledge <a COPY of a knowledge folder>]

``--knowledge`` is copied again into the throw-away user folder (never used in place): the pages then show
real maps, routes and training levels. ``--settings`` copies a settings.json there too (the player's configuration:
pane size, opacity, 2-D / 3-D, centre ...; the original is only read). ``--pane-states`` renders the minimap in a
few trial states (loading, a trial on a map without a layout - centred on the player and as the map view - and an
area on an outline-only map) at every size step S - XXL. Nothing is digested (automatic learning is off), nothing is
recorded, no window opens on the desktop. Set ``QT_SCALE_FACTOR`` (1 / 1.5 / 2) for the DPI renders - the
sizes are logical px, so 640 x 400 at 200 % is a 1280 x 800 image.

Writes ``<page>_<w>x<h>.png`` (+ ``pane_<state>_<size>.png``) and ``audit.txt``; exit code 2 when the audit
found a problem or QML warned.
"""

from __future__ import annotations

import argparse
import atexit
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

SIZES = (
    (480, 400),
    (640, 400),
    (480, 800),
    (800, 600),
    (960, 680),
    (1024, 697),  # the owner's side screen: a 1024 x 768 monitor, the window as they keep it
    (1024, 768),
    (1080, 720),
    (1280, 720),
    (1366, 768),
    (1600, 1000),
)
PANE_STATES = ("loading", "stub_you", "stub_map", "area")
STUB_MAP = "subdivisions.hartshorne_mall"  # no outline (status stub); the RPD west wing has one since m22/maps
OUTLINE_MAP = "coldwind_farm.thompson_house"  # outline only: an area at most
PAGES = ("live", "routes", "learning", "calibrate", "maps")
PAGE_OBJECTS = {p: f"{p}Page" for p in PAGES}
DASH_TITLE = "DeadByMapper"
PANE_TITLE = "DeadByMapper - Minimap"


def _env(knowledge: Path | None, settings: Path | None = None) -> Path:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"  # never a real window on the player's desktop
    os.environ.setdefault("QT_QUICK_BACKEND", "software")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "2")
    if sys.platform == "win32":
        os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("SYSTEMROOT", r"C:\Windows"), "Fonts"))
    scratch = Path(tempfile.mkdtemp(prefix="dbm_qa_sizes_"))
    atexit.register(shutil.rmtree, scratch, ignore_errors=True)
    os.environ["DBM_USER_DIR"] = str(scratch)  # always throw-away, whatever was set before
    if knowledge is not None:
        shutil.copytree(knowledge, scratch / "knowledge", ignore=shutil.ignore_patterns("*.lock", "trial_pictures"))
    if settings is not None:
        shutil.copyfile(settings, scratch / "settings.json")
    return scratch


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--knowledge", type=Path, default=None, help="a knowledge folder to COPY into the throw-away user dir"
    )
    ap.add_argument("--pages", nargs="*", default=list(PAGES), choices=PAGES)
    ap.add_argument("--sizes", nargs="*", default=[f"{w}x{h}" for w, h in SIZES])
    ap.add_argument("--map", default="coldwind_farm.thompson_house", help="the map shown on the Maps page")
    ap.add_argument("--settings", type=Path, default=None, help="a settings.json to COPY into the throw-away user dir")
    ap.add_argument(
        "--pane-states", nargs="*", default=None, choices=PANE_STATES, help="the pane in these trial states at S - XXL"
    )
    args = ap.parse_args(argv)
    _env(args.knowledge, args.settings)

    from PySide6.QtCore import QObject, Qt, QUrl
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtQml import QQmlApplicationEngine
    from PySide6.QtQuick import QQuickWindow

    import deadbymapper.app as app_mod
    from deadbymapper.config.paths import qml_dir
    from deadbymapper.config.settings import load_settings
    from deadbymapper.ui.bridge import AppBridge
    from deadbymapper.ui.layout_audit import audit_window
    from deadbymapper.ui.theme import theme

    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    QQuickWindow.setTextRenderType(QQuickWindow.TextRenderType.NativeTextRendering)
    qapp = QGuiApplication.instance() or QGuiApplication(sys.argv)

    app_mod.App._build_live = lambda self: None  # type: ignore[method-assign]  # no sensors
    settings = load_settings()  # the copied settings.json, else the defaults
    settings.learn.auto_digest = False  # a copy is shown, never learned from here
    app = app_mod.App("live", settings)
    app.start()
    bridge = AppBridge(app)
    engine = QQmlApplicationEngine()
    warnings: list[str] = []
    engine.warnings.connect(lambda ws: warnings.extend(w.toString() for w in ws))
    engine.rootContext().setContextProperty("bridge", bridge)
    engine.rootContext().setContextProperty("theme", theme())
    engine.load(QUrl.fromLocalFile(str(qml_dir() / "Main.qml")))
    if not engine.rootObjects():
        print("\n".join(warnings), file=sys.stderr)
        return 1
    from deadbymapper.ui.pane_window import install_pane_window

    pane_ctl = install_pane_window(qapp, bridge, app.settings.ui)

    def pump(seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            qapp.processEvents()
            bridge.refresh()
            time.sleep(1 / 60)

    def window(title: str) -> Any:
        return next(w for w in qapp.topLevelWindows() if w.title() == title)

    args.out.mkdir(parents=True, exist_ok=True)
    dash = window(DASH_TITLE)
    report: list[str] = []
    bad = 0
    try:
        bridge.refreshRoutes()
        end = time.monotonic() + 20.0  # the routes are read off the Qt thread
        while time.monotonic() < end and not (bridge.routes or {}).get("items"):
            pump(0.2)
        pump(0.5)
        dash.setProperty("mapSel", args.map)
        for size in args.sizes:
            w, h = (int(v) for v in size.lower().split("x"))
            dash.resize(w, h)
            for page in args.pages:
                dash.setProperty("page", page)
                if page == "routes":
                    rp = dash.findChild(QObject, "routesPage")
                    items = (bridge.routes or {}).get("items") or []
                    if rp is not None and items:
                        rp.setProperty("selKey", items[0]["key"])
                pump(0.6)
                # every screenful of a page that scrolls: rendered and audited (overlap is judged on screen)
                pg = dash.findChild(QObject, PAGE_OBJECTS[page])
                ps = pg.findChild(QObject, "pageScroll") if pg is not None else None
                full = float(ps.property("contentHeight")) if ps is not None else 0.0
                view = float(ps.property("height")) if ps is not None else 0.0
                stops = [0.0]
                while ps is not None and stops[-1] + view < full - 1 and len(stops) < 8:
                    stops.append(min(full - view, stops[-1] + view * 0.9))
                for n, cy in enumerate(stops):
                    if ps is not None:
                        ps.setProperty("contentY", cy)
                        pump(0.25)
                    img = dash.grabWindow()
                    path = args.out / (f"{page}_{w}x{h}.png" if n == 0 else f"{page}_{w}x{h}_s{n}.png")
                    img.save(str(path))
                    res = audit_window(dash)
                    bad += len(res.problems)
                    report.append(
                        f"== {path.name}: {len(res.problems)} problem(s), {len(res.elided)} elided, {res.nodes} items"
                    )
                    report += ["   " + p for p in res.problems]
                    report += ["   (elided) " + e for e in res.elided]
                    print(path, len(res.problems))
                if ps is not None:
                    ps.setProperty("contentY", 0.0)
        # the pane at its smallest step and the default, out of a trial and in one (demo-free: by hand)
        bridge.setPaneMode("on")
        for step in (270, 360):
            bridge.setPaneSize(step)
            pump(0.6)
            pane = window(PANE_TITLE)
            img = pane.grabWindow()
            path = args.out / f"pane_{step}.png"
            img.save(str(path))
            res = audit_window(pane)
            bad += len(res.problems)
            report.append(f"== pane {step}: {len(res.problems)} problem(s), {len(res.elided)} elided")
            report += ["   " + p for p in res.problems]
            report += ["   (elided) " + e for e in res.elided]
            print(path, len(res.problems))
        if args.pane_states:
            bad += _pane_states(app, bridge, pump, window, args.pane_states, args.out, report, audit_window)
    finally:
        pane_ctl = None  # noqa: F841 - release the controller before the engine
        del engine
        bridge.deleteLater()
        app.stop()
    if warnings:
        report.append("QML warnings:")
        report += ["   " + w for w in warnings]
    (args.out / "audit.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"{bad} problem(s), {len(warnings)} QML warning(s) - {args.out / 'audit.txt'}")
    return 2 if bad or warnings else 0


def _stub_walk(director: Any) -> None:
    """A fresh trial on a map without a layout, as the live localizer reports it (NO_MAP, route-frame poses): a 60 m
    walk with a generator worked on half way."""
    import math

    from deadbymapper.core.events import CheckpointObserved, PoseEstimate, PoseStatus

    director.around(STUB_MAP, walk=False)
    x = y = hd = 0.0
    for i in range(120):
        hd += 1.5
        x += 0.5 * math.sin(math.radians(hd))
        y -= 0.5 * math.cos(math.radians(hd))
        ts = director.now() + 120_000_000
        director.t = ts
        director.app.bus.publish(
            PoseEstimate(ts_ns=ts, status=PoseStatus.NO_MAP, x=x, y=y, heading_deg=hd, relative=True)
        )
        if i == 60:
            director.app.bus.publish(CheckpointObserved(ts_ns=ts + 1, kind="generator", source="label", confidence=0.9))
    time.sleep(0.3)


def _pane_states(
    app: Any, bridge: Any, pump: Any, window: Any, states: list[str], out: Path, report: list[str], audit: Any
) -> int:
    """The pane in a few trial states (scripted through the bus, as ``qa_scenes`` does) at every size step, plus the
    dashboard as it stands next to it. Returns the number of audit problems."""
    from deadbymapper.ui.pane_window import PANE_SIZE_STEPS
    from deadbymapper.ui.qa_scenes import Director

    director = Director(app)
    centre = app.settings.ui.pane_center
    bad = 0
    for state in states:
        bridge.setPaneCenter("map" if state == "stub_map" else centre)
        if state == "loading":
            from deadbymapper.core.events import MatchState, MatchStateChanged

            director.pub(MatchStateChanged(ts_ns=director.now(), state=MatchState.MENU))
            director.map_id = OUTLINE_MAP
            director.loading()
        elif state in ("stub_you", "stub_map"):
            _stub_walk(director)
        else:
            director.around(OUTLINE_MAP, area=True)
        pump(1.0)
        dash = window(DASH_TITLE)
        dash.resize(1024, 697)
        dash.setProperty("page", "live")
        for step in PANE_SIZE_STEPS:
            bridge.setPaneSize(step)
            pump(0.8)
            pane = window(PANE_TITLE)
            path = out / f"pane_{state}_{step}.png"
            pane.grabWindow().save(str(path))
            res = audit(pane)
            bad += len(res.problems)
            report.append(f"== {path.name}: {len(res.problems)} problem(s), {len(res.elided)} elided")
            report += ["   " + p for p in res.problems]
            report += ["   (elided) " + e for e in res.elided]
            if res.problems:  # a size change eases over 250 ms: say whether the fault outlives a longer wait
                pump(3.0)
                report.append(f"   (after 3 s more: {len(audit(pane).problems)} problem(s))")
                pane.grabWindow().save(str(path.with_name(path.stem + "_late.png")))
            print(path, len(res.problems))
        path = out / f"dash_live_{state}_1024x697.png"
        dash.grabWindow().save(str(path))
        print(path)
    bridge.setPaneCenter(centre)
    return bad


if __name__ == "__main__":
    raise SystemExit(main())
