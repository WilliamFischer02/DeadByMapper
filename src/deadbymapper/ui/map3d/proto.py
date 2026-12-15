"""Prototype PNGs of the 3-D map scaffold, rendered OFFSCREEN (never a window on the desktop).

    uv run python -m deadbymapper.ui.map3d.proto --out <dir> [--size 360x340]

Set ``QT_SCALE_FACTOR`` (1 / 1.5 / 2) before running, one process per scale. Writes one PNG per scene and
``timings.json`` (scene build, projection, face count, offscreen software render per scene). Run by hand;
nothing in the app reaches this module.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def _env() -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ.setdefault("QT_QUICK_BACKEND", "software")
    if sys.platform == "win32":
        os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("SYSTEMROOT", r"C:\Windows"), "Fonts"))


def scenes() -> list:
    """(name, Scene, Camera, heading or None) per prototype picture."""
    from deadbymapper.world.map_registry import MapRegistry

    from . import mesh
    from .project import Camera
    from .scene import PlacedPart, PlayerLevel, Scene, SceneObject, ViewLevel, build_scene

    reg = MapRegistry.load()
    th = reg.get("coldwind_farm.thompson_house")
    mw = reg.get("silent_hill.midwich_elementary_school")
    ar = reg.get("test_realm.test_arena")
    ortho, fish = Camera(), Camera(fisheye=0.12)
    axo = Camera(mode="axonometric", elevation_deg=50.0)
    out = []
    out.append(("thompson_outdoor", build_scene(th, PlayerLevel(0)), ortho, None))
    out.append(("thompson_fisheye", build_scene(th, PlayerLevel(0)), fish, None))
    out.append(("midwich_ground", build_scene(mw, PlayerLevel(0)), ortho, None))
    v = build_scene(mw, PlayerLevel(0, stair_progress=0.45), prev=None).view
    out.append(("midwich_stairs_045", build_scene(mw, PlayerLevel(0, stair_progress=0.45), prev=v), ortho, None))
    v2 = build_scene(mw, PlayerLevel(0, stair_progress=0.62), prev=v).view
    out.append(("midwich_stairs_062", build_scene(mw, PlayerLevel(0, stair_progress=0.62), prev=v2), ortho, None))
    out.append(("midwich_upper", build_scene(mw, PlayerLevel(1)), ortho, None))
    out.append(("midwich_unknown", build_scene(mw, PlayerLevel(None)), ortho, None))
    objs = [
        SceneObject("g01", "generator", (12.0, 10.0)),
        SceneObject("g05", "generator", (46.0, 40.0)),
        SceneObject("p1", "pallet_up", (24.0, 30.0), yaw_deg=90),
        SceneObject("p2", "pallet_down", (60.0, 60.0)),
        SceneObject("w1", "window", (30.0, 44.0), yaw_deg=90),
        SceneObject("b1", "basement", (40.0, 78.0)),
        SceneObject("x1", "exit_gate", (24.0, 0.8)),
    ]
    two = {"main": 2}
    out.append(
        (
            "arena_outdoor",
            build_scene(ar, PlayerLevel(0, pos_m=(40.0, 60.0)), objects=objs, levels_override=two),
            ortho,
            0.0,
        )
    )
    out.append(
        (
            "arena_inside_ground",
            build_scene(ar, PlayerLevel(0, pos_m=(40.0, 46.0)), objects=objs, levels_override=two),
            ortho,
            90.0,
        )
    )
    out.append(
        (
            "arena_inside_upper",
            build_scene(ar, PlayerLevel(1, pos_m=(40.0, 46.0)), objects=objs, levels_override=two),
            ortho,
            90.0,
        )
    )
    out.append(
        (
            "arena_axonometric",
            build_scene(ar, PlayerLevel(0, pos_m=(40.0, 60.0)), objects=objs, levels_override=two),
            axo,
            0.0,
        )
    )
    out.append(
        (
            "arena_heading_up",
            build_scene(ar, PlayerLevel(0, pos_m=(40.0, 60.0)), objects=objs, levels_override=two),
            Camera(azimuth_deg=35.0),
            35.0,
        )
    )

    # the model library on a 3 x 3 grid of 11 m cells, true scale (the house is 10 x 8 m, two storeys)
    lib = [
        ("generator", mesh.generator()),
        ("pallet_up", mesh.pallet(False)),
        ("pallet_down", mesh.pallet(True)),
        ("window", mesh.window_ledge()),
        ("exit_gate", mesh.exit_gate()),
        ("stairs", mesh.stair_flight()),
        ("basement", mesh.basement_stairs()),
        ("shack", mesh.shack(7, 7)),
        ("house", mesh.house(9, 8, 2)),
    ]
    parts = []
    for i, (name, m) in enumerate(lib):
        x, y = 5.5 + (i % 3) * 11.0, 5.5 + (i // 3) * 11.0
        placed = mesh.transform(m, x, y, 0.0, 0.0)
        for part in placed.parts:
            parts.append(PlacedPart(f"lib:{name}", m.kind, part, part.level, "shown", "solid"))
    lib_scene = Scene("library", 33.0, 33.0, tuple(parts), ViewLevel(0), (0.0,), PlayerLevel(0))
    out.append(("models", lib_scene, Camera(oblique_k=0.9, oblique_deg=35.0), None))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="360x340", help="map view size in logical px (the M pane's map: 360 x 340)")
    a = ap.parse_args(argv)
    _env()
    w, h = (int(v) for v in a.size.lower().split("x"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QGuiApplication, Qt
    from PySide6.QtQml import QQmlApplicationEngine

    from deadbymapper.config.paths import qml_dir
    from deadbymapper.ui.theme import theme

    from .project import project_scene

    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QGuiApplication.instance() or QGuiApplication([])
    th = theme()
    engine = QQmlApplicationEngine()
    warnings: list[str] = []
    engine.warnings.connect(lambda ws: warnings.extend(x.toString() for x in ws))
    engine.rootContext().setContextProperty("theme", th)
    comp = (qml_dir() / "components").as_uri()
    src = (
        "import QtQuick\nimport QtQuick.Window\n"
        f'import "{comp}"\n'
        f'Window {{ width: {w}; height: {h}; visible: true; color: theme.paneBase; title: "map3d proto"\n'
        '  Map3DView { objectName: "view"; anchors.fill: parent } }\n'
    )
    engine.loadData(src.encode("utf-8"), QUrl.fromLocalFile(str(qml_dir() / "map3d_proto.qml")))
    from PySide6.QtQuick import QQuickItem

    # the root Window's QML type is not readable from Python: find it by title (CLAUDE.md gotchas)
    win = next(x for x in QGuiApplication.topLevelWindows() if x.title() == "map3d proto")
    view = win.findChild(QQuickItem, "view")
    timings = []
    t0 = time.perf_counter()
    built = scenes()
    t_build_all = time.perf_counter() - t0
    built.insert(0, ("baseline_empty", None, None, None))
    for name, scene, cam, heading in built:
        t1 = time.perf_counter()
        if scene is None:  # the empty view: what grabbing costs without any face
            from .project import Projected

            pr = Projected([], None, 1.0, {})
        else:
            pr = project_scene(scene, cam, w, h, th)
        t2 = time.perf_counter()
        view.setProperty("faces", pr.faces)
        view.setProperty("playerPt", list(pr.player) if pr.player else None)
        view.setProperty("playerHeading", (heading - cam.azimuth_deg) % 360 if heading is not None and cam else -1)
        app.processEvents()  # bindings + one Shape per face are made here
        t3 = time.perf_counter()
        end = time.perf_counter() + 0.25  # let the heading cone's 90 ms turn finish
        while time.perf_counter() < end:
            app.processEvents()
        # steady state: the offscreen software window renders on grab and caches an unchanged picture, so each
        # grab first dirties the whole view (opacity 1 <-> 0.999): median of 10 full repaints + readback
        grabs = []
        for i in range(11):
            view.setProperty("opacity", 0.999 if i % 2 == 0 else 1.0)
            g0 = time.perf_counter()
            img = win.grabWindow()
            grabs.append(1000 * (time.perf_counter() - g0))
        img.save(str(out / f"{name}.png"))  # the last grab is at opacity 1.0
        timings.append(
            {
                "scene": name,
                "project_ms": round(1000 * (t2 - t1), 2),
                "qml_update_ms": round(1000 * (t3 - t2), 2),
                "render_grab_median_ms": round(sorted(grabs)[5], 2),
                **pr.counts,
                "view_top": None if scene is None else scene.view.top,
            }
        )
    result = {
        "build_all_scenes_ms": round(1000 * t_build_all, 1),
        "size": [w, h],
        "scale": os.environ.get("QT_SCALE_FACTOR", "1"),
        "scenes": timings,
        "qml_warnings": warnings,
    }
    (out / "timings.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    win.close()
    del engine
    return 1 if warnings else 0


if __name__ == "__main__":
    raise SystemExit(main())
