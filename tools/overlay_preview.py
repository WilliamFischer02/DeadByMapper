"""Render a map's overlay registration to a PNG so a person can check it at a glance.

Draws, in the metric map frame (north-up, +y down): the personal overlay image warped through
``overlay.px_to_m``, the ``bounds_polygon_m`` outline, an 8 m grid (one border-wall segment),
the bbox, structures/candidates if any, the ``tile_grid`` kinds (tinted cells: edge ring, M, S, maze
'm', landmark 'L'; a cross on '.' cells inside the bounds and a dot on '#' cells outside them), the
``callouts`` (clock numbers white, keypad zones yellow, words cyan; ``--no-callouts`` hides them) and a
scale bar.

Output goes to ``qa/screens/overlays/`` (git-ignored) unless ``--out`` says otherwise. The PNG
contains the third-party image: never commit it or paste it into docs.

    uv run python tools/overlay_preview.py macmillan_estate.coal_tower
    uv run python tools/overlay_preview.py --all                 # every map that has an overlay
    uv run python tools/overlay_preview.py --all --sheet         # plus one contact sheet
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from deadbymapper.world.map_model import MapData  # noqa: E402
from deadbymapper.world.map_registry import MapRegistry  # noqa: E402

DEFAULT_OUT = ROOT / "qa" / "screens" / "overlays"
GRID_M = 8.0
MARGIN_M = 12.0

BOUNDS_BGR = (40, 40, 240)
GRID_BGR = (90, 90, 90)
GRID_MAJOR_BGR = (150, 150, 150)
BBOX_BGR = (0, 200, 255)
TEXT_BGR = (240, 240, 240)
TILE_BGR = (230, 230, 60)  # cyan: tile slots
STRUCT_BGR = {"main_building": (40, 140, 255), "killer_shack": (255, 120, 255)}  # orange MB, pink shack
GATE_HINT_BGR = (60, 255, 60)  # green: exit-gate hints (not candidates)
CELL_BGR = {"e": (70, 70, 70), "M": (40, 40, 200), "S": (190, 50, 130), "m": (150, 150, 40), "L": (40, 150, 150)}
CLOCK_BGR = (255, 255, 255)
ZONE_BGR = (0, 230, 255)
WORD_BGR = (255, 220, 120)


def affine_px_to_m(px_to_m: tuple[float, float, float, float, float, float]) -> np.ndarray:
    a, b, c, d, e, f = px_to_m
    return np.array([[a, b, c], [d, e, f]], dtype=np.float64)


def canvas_transform(scale_px_per_m: float, margin_m: float) -> np.ndarray:
    """metres -> canvas pixels (3x3)."""
    return np.array(
        [[scale_px_per_m, 0, margin_m * scale_px_per_m], [0, scale_px_per_m, margin_m * scale_px_per_m], [0, 0, 1]],
        dtype=np.float64,
    )


def m_to_canvas(pts_m: list[tuple[float, float]], scale: float, margin: float) -> np.ndarray:
    arr = np.asarray(pts_m, dtype=np.float64)
    return np.round((arr + margin) * scale).astype(np.int32)


def render(
    m: MapData,
    overlays: Path | None,
    scale: float = 6.0,
    margin: float = MARGIN_M,
    background: tuple[np.ndarray, tuple[float, ...]] | None = None,
    callouts: bool = True,
) -> np.ndarray:
    """``background`` = (image, px_to_m) replaces the map's overlay (e.g. the wiki layout diagram with the
    registration tools/extract_layout.py fitted, to check an extraction against the picture it came from)."""
    if not m.has_geometry:
        raise ValueError(f"{m.id} has no geometry (status {m.status})")
    assert m.width_m is not None and m.height_m is not None and m.bounds_polygon_m is not None
    w_px = int(math.ceil((m.width_m + 2 * margin) * scale))
    h_px = int(math.ceil((m.height_m + 2 * margin) * scale)) + 40
    canvas = np.full((h_px, w_px, 3), 24, dtype=np.uint8)

    note = "no overlay"
    if background is not None:
        img, aff = background
        A = canvas_transform(scale, margin) @ np.vstack([affine_px_to_m(aff), [0, 0, 1]])  # type: ignore[arg-type]
        warped = cv2.warpAffine(img, A[:2], (w_px, h_px), flags=cv2.INTER_LINEAR, borderValue=(24, 24, 24))
        canvas = cv2.addWeighted(warped, 0.8, canvas, 0.2, 0)
        note = "background: layout diagram (fitted by extract_layout)"
    elif m.overlay is not None and overlays is not None:
        path = overlays / m.overlay.image
        img = cv2.imread(str(path), cv2.IMREAD_COLOR) if path.exists() else None
        if img is None:
            note = f"overlay image missing: {m.overlay.image}"
        else:
            A = canvas_transform(scale, margin) @ np.vstack([affine_px_to_m(m.overlay.px_to_m), [0, 0, 1]])
            warped = cv2.warpAffine(img, A[:2], (w_px, h_px), flags=cv2.INTER_AREA, borderValue=(24, 24, 24))
            canvas = cv2.addWeighted(warped, 0.8, canvas, 0.2, 0)
            note = f"{m.overlay.image} ({img.shape[1]}x{img.shape[0]}) calibrated={m.overlay.calibrated}"

    # 8 m grid (major every 32 m)
    for i in range(int(m.width_m // GRID_M) + 1):
        x = int(round((margin + i * GRID_M) * scale))
        col = GRID_MAJOR_BGR if i % 4 == 0 else GRID_BGR
        cv2.line(canvas, (x, int(margin * scale)), (x, int((margin + m.height_m) * scale)), col, 1)
    for j in range(int(m.height_m // GRID_M) + 1):
        y = int(round((margin + j * GRID_M) * scale))
        col = GRID_MAJOR_BGR if j % 4 == 0 else GRID_BGR
        cv2.line(canvas, (int(margin * scale), y), (int((margin + m.width_m) * scale), y), col, 1)

    if m.tile_grid is not None:
        _draw_tile_grid(canvas, m, scale, margin)

    bbox = [(0.0, 0.0), (m.width_m, 0.0), (m.width_m, m.height_m), (0.0, m.height_m)]
    cv2.polylines(canvas, [m_to_canvas(bbox, scale, margin)], True, BBOX_BGR, 1, cv2.LINE_AA)
    cv2.polylines(canvas, [m_to_canvas(m.bounds_polygon_m, scale, margin)], True, BOUNDS_BGR, 2, cv2.LINE_AA)
    for t in m.tile_slots:
        (x, y), (w, h) = t.origin_m, t.size_m
        p0, p1 = (tuple(p) for p in m_to_canvas([(x, y), (x + w, y + h)], scale, margin).tolist())
        cv2.rectangle(canvas, p0, p1, TILE_BGR, 2)
    for s in m.structures:
        col = STRUCT_BGR.get(s.type, (200, 160, 60))
        cv2.polylines(canvas, [m_to_canvas(s.polygon_m, scale, margin)], True, col, 2, cv2.LINE_AA)
        p = m_to_canvas([s.polygon_m[0]], scale, margin)[0]
        label = s.label or {"main_building": "MB", "killer_shack": "SHACK"}.get(s.type, s.type)
        cv2.putText(canvas, label, (int(p[0]) + 3, int(p[1]) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    for g in m.exit_gate_hints:
        # a 8 m bar along the wall plus a tick along the outward normal
        c = np.asarray(g.pos_m, float)
        f = math.radians(g.facing_deg or 0.0)
        n = np.array([math.sin(f), -math.cos(f)])
        u = np.array([-n[1], n[0]])
        a, b, tip = c - 4 * u, c + 4 * u, c + 4 * n
        pa, pb, pc, pt = (
            tuple(p) for p in m_to_canvas([tuple(a), tuple(b), tuple(c), tuple(tip)], scale, margin).tolist()
        )
        cv2.line(canvas, pa, pb, GATE_HINT_BGR, 3, cv2.LINE_AA)
        cv2.line(canvas, pc, pt, GATE_HINT_BGR, 2, cv2.LINE_AA)
    for group, col in ((m.generators, (60, 220, 60)), (m.exit_gates, (60, 200, 255)), (m.hatches, (220, 60, 220))):
        for c in group:
            p = m_to_canvas([c.pos_m], scale, margin)[0]
            cv2.circle(canvas, (int(p[0]), int(p[1])), max(3, int(c.sigma_m * scale)), col, 1, cv2.LINE_AA)

    if callouts and m.callouts is not None:
        for group, col, fs in ((m.callouts.zones, ZONE_BGR, 0.8), (m.callouts.clock, CLOCK_BGR, 0.6),
                               (m.callouts.words, WORD_BGR, 0.45)):  # fmt: skip
            for lab in group:
                _centred_text(canvas, lab.text, m_to_canvas([lab.pos_m], scale, margin)[0], col, fs)

    # scale bar: 32 m
    y0 = h_px - 22
    x0 = int(margin * scale)
    bar = int(32 * scale)
    cv2.line(canvas, (x0, y0), (x0 + bar, y0), TEXT_BGR, 2)
    for k in range(5):
        xx = x0 + int(k * 8 * scale)
        cv2.line(canvas, (xx, y0 - 4), (xx, y0 + 4), TEXT_BGR, 1)
    cv2.putText(canvas, "32 m", (x0 + bar + 6, y0 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_BGR, 1, cv2.LINE_AA)
    title = f"{m.name}  {m.width_m:g} x {m.height_m:g} m  [{m.status}]"
    cv2.putText(canvas, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_BGR, 1, cv2.LINE_AA)
    cv2.putText(canvas, note, (x0 + bar + 60, y0 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, TEXT_BGR, 1, cv2.LINE_AA)
    return canvas


def _centred_text(canvas: np.ndarray, text: str, p: np.ndarray, col: tuple[int, int, int], fs: float) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
    org = (int(p[0]) - tw // 2, int(p[1]) + th // 2)
    cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, fs, col, 1 if fs < 0.6 else 2, cv2.LINE_AA)


def _draw_tile_grid(canvas: np.ndarray, m: MapData, scale: float, margin: float) -> None:
    g = m.tile_grid
    assert g is not None and m.bounds_polygon_m is not None
    poly = np.asarray(m.bounds_polygon_m, np.float32).reshape(-1, 1, 2)
    tint = canvas.copy()
    for j, row in enumerate(g.rows):
        for i, ch in enumerate(row):
            x0, y0 = g.origin_m[0] + i * g.cell_m, g.origin_m[1] + j * g.cell_m
            p0, p1 = (
                tuple(int(v) for v in q) for q in m_to_canvas([(x0, y0), (x0 + g.cell_m, y0 + g.cell_m)], scale, margin)
            )
            centre = (x0 + g.cell_m / 2, y0 + g.cell_m / 2)
            inside = cv2.pointPolygonTest(poly, centre, False) >= 0
            if ch in CELL_BGR:
                cv2.rectangle(tint, (p0[0] + 2, p0[1] + 2), (p1[0] - 2, p1[1] - 2), CELL_BGR[ch], -1)
            if ch == "." and inside:  # the grid says outside, the bounds say inside
                cv2.line(canvas, p0, p1, (0, 0, 255), 1)
                cv2.line(canvas, (p0[0], p1[1]), (p1[0], p0[1]), (0, 0, 255), 1)
            elif ch != "." and not inside:
                c = m_to_canvas([centre], scale, margin)[0]
                cv2.circle(canvas, (int(c[0]), int(c[1])), 3, (0, 0, 255), -1)
    cv2.addWeighted(tint, 0.55, canvas, 0.45, 0, dst=canvas)


def contact_sheet(images: list[np.ndarray], cell: int = 420, cols: int = 4) -> np.ndarray:
    rows = max(1, math.ceil(len(images) / cols))
    sheet = np.full((rows * cell, cols * cell, 3), 12, dtype=np.uint8)
    for i, im in enumerate(images):
        f = cell / max(im.shape[:2])
        small = cv2.resize(im, (int(im.shape[1] * f), int(im.shape[0] * f)), interpolation=cv2.INTER_AREA)
        r, c = divmod(i, cols)
        sheet[r * cell : r * cell + small.shape[0], c * cell : c * cell + small.shape[1]] = small
    return sheet


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("map_ids", nargs="*")
    ap.add_argument("--all", action="store_true", help="every map with geometry")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--overlays", help="overlay folder (default: the app's overlays folder)")
    ap.add_argument("--scale", type=float, default=6.0, help="canvas pixels per metre")
    ap.add_argument("--sheet", action="store_true", help="also write a contact sheet of all rendered maps")
    ap.add_argument("--no-callouts", action="store_true", help="do not draw clock / zone / word labels")
    args = ap.parse_args(argv)

    if args.overlays:
        overlays: Path | None = Path(args.overlays)
    else:
        from deadbymapper.config.paths import overlays_dir

        overlays = overlays_dir()
    reg = MapRegistry.load()
    if args.all:
        maps = [m for m in sorted(reg.all(), key=lambda m: m.id) if m.has_geometry]
    else:
        unknown = [i for i in args.map_ids if i not in reg]
        if unknown or not args.map_ids:
            print(f"ERROR: give map ids or --all (unknown: {unknown})")
            return 2
        maps = [reg.get(i) for i in args.map_ids]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rendered = []
    for m in maps:
        try:
            img = render(m, overlays, scale=args.scale, callouts=not args.no_callouts)
        except ValueError as exc:
            print(f"skip {m.id}: {exc}")
            continue
        p = out / f"{m.id}.png"
        cv2.imwrite(str(p), img)
        rendered.append(img)
        print("wrote", p)
    if args.sheet and rendered:
        p = out / "_sheet.png"
        cv2.imwrite(str(p), contact_sheet(rendered))
        print("wrote", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
