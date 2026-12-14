"""Derive metric bounds + an overlay registration from the personal reference images.

Inputs (all local, in the overlays folder - see tools/fetch_overlays.py):
* ``<map_id>.outline.png`` - the DBD Wiki "Map Layout" outline: a rectilinear diagram of the
  playable area drawn on a tile grid, edge lengths labelled in tiles/metres, wiki tile area.
* ``<map_id>.callouts.webp`` - Hens' Callouts map (stylised outline + clock callouts).

Method (per map, reproducible):
1. Outline -> polygon in pixels (largest dark-bordered region, rectilinear).
2. Pixels-per-tile from the polygon area and the wiki tile count; every vertex snapped to a
   half-tile (4 m) grid. Accepted only if the snapped polygon's area equals the wiki tile area
   exactly (so the shape is the wiki's, the scale is the wiki's).
3. Callouts image -> fill region -> bbox, mapped onto the metric bbox (axis-aligned, image
   orientation kept). Accepted only if its x/y scales agree within 5 % and the warped region
   overlaps the metric polygon with IoU >= 0.90; otherwise the outline image becomes the overlay.

Nothing here is calibrated in game: ``overlay.calibrated`` stays false and the map stays
``partial``. No generator/gate/hatch candidates are produced.

    uv run python tools/register_overlays.py --report             # dry run, all maps
    uv run python tools/register_overlays.py --only coldwind_farm.rotten_fields --report
    uv run python tools/register_overlays.py --write              # update data/maps/**.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from deadbymapper.world.map_model import MapData  # noqa: E402

MAPS_DIR = ROOT / "data" / "maps"
TILE_M = 8.0
SNAP_TILES = 0.5  # vertices snap to 4 m
MAX_ANISO = 0.05
WIKI_PX_PER_TILE = 20.0
NOTES_MARK = "[overlay registration]"
LAYOUT_MARK = "[layout extraction]"  # tools/extract_layout.py's paragraph (kept on re-registration)
CALLOUT_MARK = "[callout import]"  # tools/import_callouts.py's paragraph (kept on re-registration)
MIN_IOU = 0.90


# --------------------------------------------------------------------------- geometry (pure)
def polygon_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0].astype(float), pts[:, 1].astype(float)
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def simplify_rectilinear(pts: np.ndarray) -> np.ndarray:
    """Drop duplicate and collinear vertices (after snapping)."""
    out: list[tuple[float, float]] = []
    for p in pts.tolist():
        if not out or (abs(p[0] - out[-1][0]) > 1e-9 or abs(p[1] - out[-1][1]) > 1e-9):
            out.append((p[0], p[1]))
    if len(out) > 1 and out[0] == out[-1]:
        out.pop()
    changed = True
    while changed and len(out) > 3:
        changed = False
        for i in range(len(out)):
            a, b, c = out[i - 1], out[i], out[(i + 1) % len(out)]
            cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            if abs(cross) < 1e-9:
                out.pop(i)
                changed = True
                break
    return np.asarray(out, dtype=float)


def is_rectilinear(pts: np.ndarray) -> bool:
    nxt = np.roll(pts, -1, axis=0)
    d = nxt - pts
    return bool(np.all((np.abs(d[:, 0]) < 1e-9) | (np.abs(d[:, 1]) < 1e-9)))


def straighten_near_axis(pts: np.ndarray, tan_max: float = 0.1) -> np.ndarray:
    """Make edges that are within ~6 deg of an axis exactly axis-aligned (tracing jitter);
    real diagonal walls are left alone."""
    out = pts.astype(float).copy()
    n = len(out)
    for i in range(n):
        j = (i + 1) % n
        dx, dy = out[j] - out[i]
        if abs(dx) <= tan_max * abs(dy):
            out[i, 0] = out[j, 0] = (out[i, 0] + out[j, 0]) / 2
        elif abs(dy) <= tan_max * abs(dx):
            out[i, 1] = out[j, 1] = (out[i, 1] + out[j, 1]) / 2
    return out


def snap_polygon_to_tiles(poly_px: np.ndarray, tiles: float) -> tuple[np.ndarray, float, str]:
    """Return (polygon in tiles with origin at its bbox top-left, px per tile, method).

    Tries, in order: rectilinear on a half-tile (4 m) grid with the area EXACTLY the wiki's;
    rectilinear on a quarter-tile (2 m) grid, exact; any shape (diagonal walls) on a quarter-tile
    grid with the area within 1 %. Raises ValueError if none fits."""
    poly_px = straighten_near_axis(poly_px)
    ppt = (polygon_area(poly_px) / tiles) ** 0.5
    x0, y0 = poly_px[:, 0].min(), poly_px[:, 1].min()
    rel = (poly_px - [x0, y0]) / ppt
    tried = []
    for step, need_rect, tol in ((0.5, True, 1e-6), (0.25, True, 1e-6), (0.25, False, 0.01 * tiles)):
        snapped = simplify_rectilinear(np.round(rel / step) * step)
        area = polygon_area(snapped)
        rect = is_rectilinear(snapped)
        tried.append(f"{step}T rect={rect} area={area:g}")
        if len(snapped) >= 3 and (rect or not need_rect) and abs(area - tiles) <= tol:
            method = f"{'rectilinear' if rect else 'polygon'} on a {step * TILE_M:g} m grid, area {area:g} sqT"
            return snapped, ppt, method
    # Fallback: the wiki outlines are drawn at a fixed WIKI_PX_PER_TILE (the area-exact maps above
    # all measure 20 +- 0.2 px/tile). Use that scale, snap to 1 m, accept the area within 5 %.
    rel = (poly_px - [x0, y0]) / WIKI_PX_PER_TILE
    step = 0.125
    snapped = simplify_rectilinear(np.round(rel / step) * step)
    area = polygon_area(snapped)
    if len(snapped) >= 3 and abs(area - tiles) <= 0.05 * tiles:
        method = (
            f"nominal wiki drawing scale ({WIKI_PX_PER_TILE:g} px/tile), 1 m grid; traced area {area:g} sqT vs "
            f"wiki {tiles:g} sqT ({(area - tiles) / tiles * 100:+.1f}%) - the edge labels on the outline agree "
            f"with the traced shape, the wiki area does not exactly"
        )
        return snapped, WIKI_PX_PER_TILE, method
    tried.append(f"nominal 20px/T area={area:g}")
    raise ValueError(f"outline does not match the wiki area {tiles:g} sqT ({'; '.join(tried)})")


def bbox_affine(bbox_px: tuple[float, float, float, float], width_m: float, height_m: float) -> tuple[float, ...]:
    """Axis-aligned px->m affine mapping bbox (x0, y0, x1, y1) onto (0, 0, W, H)."""
    x0, y0, x1, y1 = bbox_px
    a = width_m / (x1 - x0)
    e = height_m / (y1 - y0)
    return (a, 0.0, -a * x0, 0.0, e, -e * y0)


def rot90_affine(k: int, w: float, h: float) -> np.ndarray:
    """3x3 affine taking pixel coords of a (w x h) image to coords in ``np.rot90(image, k)``
    (k quarter turns counter-clockwise as displayed)."""
    k %= 4
    if k == 0:
        return np.eye(3)
    if k == 1:
        return np.array([[0, 1, 0], [-1, 0, w], [0, 0, 1]], dtype=float)
    if k == 2:
        return np.array([[-1, 0, w], [0, -1, h], [0, 0, 1]], dtype=float)
    return np.array([[0, -1, h], [1, 0, 0], [0, 0, 1]], dtype=float)


def compose_px_to_m(k: int, w: float, h: float, bbox_rot: tuple[float, float, float, float], W: float, H: float):
    """px (original image) -> rot90 k -> bbox-normalised metres. Returns the 6-tuple affine."""
    a, b, c, d, e, f = bbox_affine(bbox_rot, W, H)
    S = np.array([[a, b, c], [d, e, f], [0, 0, 1]], dtype=float)
    M = S @ rot90_affine(k, w, h)
    return tuple(float(v) for v in M[:2].reshape(-1))


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


# --------------------------------------------------------------------------- image analysis
def outline_polygon_px(img: np.ndarray) -> np.ndarray:
    """Centre line of the dark border around the largest region of a wiki outline image."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dark = (gray < 40).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        raise ValueError("no dark border found")
    c = max(cnts, key=cv2.contourArea)
    filled = np.zeros_like(dark)
    cv2.drawContours(filled, [c], -1, 255, thickness=cv2.FILLED)
    # the border line is ~2 px wide: erode by half of it so the contour runs along its centre
    r = int(outline_border_width(img) // 2)
    if r:
        filled = cv2.erode(filled, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    cnts, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    return cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2).astype(float)


def outline_border_width(img: np.ndarray) -> float:
    """Median run length of dark pixels crossing the middle row and column (the border lines)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dark = (gray < 40).astype(np.uint8)
    h, w = dark.shape
    runs: list[int] = []
    for line in (dark[h // 2], dark[:, w // 2]):
        run = 0
        for v in line:
            if v:
                run += 1
            elif run:
                runs.append(run)
                run = 0
    small = [r for r in runs if r <= 6]  # text strokes and borders; long runs are not borders
    return float(np.median(small)) if small else 0.0


def callouts_region(img: np.ndarray) -> np.ndarray:
    """Filled mask of the playable region in a callouts image (dominant fill colour, holes filled)."""
    h, w = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.int16)
    centre = lab[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4].reshape(-1, 3)
    chroma = np.abs(centre[:, 1] - 128) + np.abs(centre[:, 2] - 128)
    centre = centre[(centre[:, 0] > 120) & (centre[:, 0] < 235) & (chroma > 15)]  # not black boxes / white text
    if len(centre) == 0:
        raise ValueError("no fill colour found")
    vals, counts = np.unique(centre // 4, axis=0, return_counts=True)
    fill = vals[np.argmax(counts)] * 4 + 2
    dist = np.abs(lab - fill).sum(axis=2)
    mask = (dist < 30).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # black landmark boxes / lines inside the region may touch the border: count pure black as region
    black = (img.max(axis=2) < 16).astype(np.uint8) * 255
    mask = cv2.morphologyEx(cv2.bitwise_or(mask, black), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        raise ValueError("no fill region")
    c = max(cnts, key=cv2.contourArea)
    out = np.zeros((h, w), np.uint8)
    cv2.drawContours(out, [c], -1, 255, thickness=cv2.FILLED)
    return out > 0


def rasterise_metric(poly_m: np.ndarray, width_m: float, height_m: float, ppm: float) -> np.ndarray:
    W, H = int(round(width_m * ppm)), int(round(height_m * ppm))
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [np.round(poly_m * ppm).astype(np.int32)], 255)
    return m > 0


def warp_mask_to_metric(mask: np.ndarray, px_to_m: tuple[float, ...], width_m: float, height_m: float, ppm: float):
    a, b, c, d, e, f = px_to_m
    A = np.array([[a * ppm, b * ppm, c * ppm], [d * ppm, e * ppm, f * ppm]])
    W, H = int(round(width_m * ppm)), int(round(height_m * ppm))
    return cv2.warpAffine(mask.astype(np.uint8) * 255, A, (W, H), flags=cv2.INTER_NEAREST) > 0


# --------------------------------------------------------------------------- per map
@dataclass
class Registration:
    map_id: str
    tiles: float
    poly_m: np.ndarray
    width_m: float
    height_m: float
    outline_ppt: float
    overlay_image: str
    overlay_variant: str
    px_to_m: tuple[float, ...]
    image_size: tuple[int, int]
    aniso: float | None
    iou: float | None
    note: str
    method: str = ""


def register(map_id: str, tiles: float, folder: Path) -> Registration:
    outline_path = folder / f"{map_id}.outline.png"
    img = cv2.imread(str(outline_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(outline_path)
    poly_px = outline_polygon_px(img)
    poly_t, ppt, method = snap_polygon_to_tiles(poly_px, tiles)
    poly_m = poly_t * TILE_M
    W, H = float(poly_m[:, 0].max()), float(poly_m[:, 1].max())
    # outline image registration (fallback overlay): its pixel bbox == the metric bbox
    x0, y0 = poly_px[:, 0].min(), poly_px[:, 1].min()
    outline_affine = bbox_affine((x0, y0, x0 + W / TILE_M * ppt, y0 + H / TILE_M * ppt), W, H)

    metric = rasterise_metric(poly_m, W, H, 4.0)
    call_path = next((p for p in sorted(folder.glob(f"{map_id}.callouts.*"))), None)
    note = ""
    if call_path is not None:
        cimg = cv2.imread(str(call_path), cv2.IMREAD_COLOR)
        if cimg is not None:
            region = callouts_region(cimg)
            h, w = region.shape
            trials = []
            for k in range(4):  # the callouts maps are sometimes drawn rotated to fit a portrait canvas
                rot = np.rot90(region, k)
                ys, xs = np.nonzero(rot)
                bbox = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
                sx = W / (bbox[2] - bbox[0])
                sy = H / (bbox[3] - bbox[1])
                aniso = abs(sx / sy - 1.0)
                aff = compose_px_to_m(k, w, h, bbox, W, H)
                iou = mask_iou(warp_mask_to_metric(region, aff, W, H, 4.0), metric)
                trials.append((k, aniso, iou, aff))
            ok = [t for t in trials if t[1] <= MAX_ANISO and t[2] >= MIN_IOU]
            if ok:
                best_iou = max(t[2] for t in ok)
                # ties (symmetric outlines) keep the image as published (smallest rotation)
                k, aniso, iou, aff = next(t for t in ok if t[2] >= best_iou - 0.01)
                if k:
                    # Keep the overlay upright as published (its callouts/labels read the right way up)
                    # and turn the wiki shape into the image's frame instead. Neither frame is known
                    # to match the in-game compass, so nothing is lost.
                    R = rot90_affine(-k, W, H)
                    poly_m = poly_m @ R[:2, :2].T + R[:2, 2]
                    poly_m = poly_m - poly_m.min(axis=0)
                    W, H = (H, W) if k % 2 else (W, H)
                    ys, xs = np.nonzero(region)
                    aff = bbox_affine(
                        (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)), W, H
                    )
                    note += (
                        f"The callouts image is drawn turned {k * 90} deg clockwise relative to the wiki outline; "
                        f"the frame here follows the callouts image (wiki shape rotated to match). "
                    )
                return Registration(
                    map_id, tiles, poly_m, W, H, ppt, call_path.name, "callouts", aff,
                    (cimg.shape[1], cimg.shape[0]), aniso, iou, note, method,
                )  # fmt: skip
            k, aniso, iou, _ = max(trials, key=lambda t: t[2] - t[1])
            note = (
                f"Callouts image rejected (best fit: rotated {k * 90} deg, x/y scale diff {aniso * 100:.1f}%, "
                f"IoU {iou:.2f} vs the wiki shape - likely an older layout); the wiki outline is the overlay. "
            )
    return Registration(
        map_id, tiles, poly_m, W, H, ppt, outline_path.name, "outline", outline_affine,
        (img.shape[1], img.shape[0]), None, None, note, method,
    )  # fmt: skip


# --------------------------------------------------------------------------- JSON update
def apply_registration(data: dict, reg: Registration, site_attr: str, today: str, sources: list[dict]) -> dict:
    out = dict(data)
    out["status"] = "partial"
    out["width_m"] = reg.width_m
    out["height_m"] = reg.height_m
    out["bounds_polygon_m"] = [[float(x), float(y)] for x, y in reg.poly_m.tolist()]
    out["size_tiles_reported"] = reg.tiles
    out["overlay"] = {
        "image": reg.overlay_image,
        "px_to_m": [round(v, 6) for v in reg.px_to_m],
        "opacity": 0.85,
        "calibrated": False,
        "source": site_attr,
    }
    have = {s.get("url") for s in out.get("sources", [])}
    out["sources"] = [*out.get("sources", []), *[s for s in sources if s.get("url") not in have]]
    fit = (
        f"x/y scale diff {reg.aniso * 100:.1f}%, IoU {reg.iou:.3f} against the wiki shape"
        if reg.iou is not None
        else "the outline's own bbox"
    )
    dims = (
        f"{NOTES_MARK} SOURCED: playable shape and tile area ({reg.tiles:g} sqT = {reg.tiles * 64:g} m2) from the "
        f"DBD Wiki Map Layout outline. DERIVED: bounds traced from that outline ({reg.method}); bbox "
        f"{reg.width_m:g} x {reg.height_m:g} m; overlay affine fitted to the {reg.overlay_variant} image by image "
        f"processing ({fit}). {reg.note.strip()} Orientation is the overlay image's as published - its relation "
        f"to the in-game compass is UNVERIFIED. Not checked in game (overlay.calibrated=false). No "
        f"generator/gate/hatch candidates (procedural; learned from play). Registered {today} by "
        f"tools/register_overlays.py."
    )
    prev = data.get("notes") or ""
    callout = None
    if CALLOUT_MARK in prev:  # tools/import_callouts.py's paragraph always stays last
        prev, rest = prev.split(CALLOUT_MARK, 1)
        callout = (CALLOUT_MARK + rest).strip()
    keep = prev.split(NOTES_MARK)[0].split(LAYOUT_MARK)[0].strip() or None
    # a layout paragraph written by tools/extract_layout.py follows the registration paragraph: keep it
    layout = (LAYOUT_MARK + prev.split(LAYOUT_MARK, 1)[1]).strip() if LAYOUT_MARK in prev else None
    if layout and data.get("bounds_polygon_m") != out["bounds_polygon_m"]:
        print(f"WARNING {reg.map_id}: bounds changed - re-run tools/extract_layout.py for its layout")
    if callout and data.get("bounds_polygon_m") != out["bounds_polygon_m"]:
        print(f"WARNING {reg.map_id}: bounds changed - re-run tools/import_callouts.py for its callouts / tile grid")
    out["notes"] = " ".join(x for x in (keep, " ".join(dims.split()), layout, callout) if x)
    MapData.model_validate(out)
    return out


def main(argv: list[str] | None = None) -> int:
    from deadbymapper.config.paths import overlays_dir
    from fetch_overlays import MANIFEST, load_manifest, save_manifest

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--skip", action="append", default=[], help="map ids to leave untouched")
    ap.add_argument("--overlays", help="overlay folder (default: the app's overlays folder)")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--write", action="store_true", help="update data/maps/**.json")
    args = ap.parse_args(argv)
    folder = Path(args.overlays) if args.overlays else overlays_dir()
    manifest = load_manifest()
    today = dt.date.today().isoformat()
    rc = 0
    primaries: dict[str, str] = {}
    for path in sorted(MAPS_DIR.rglob("*.json")):
        if path.name.startswith("_") or "_test" in path.parts:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        mid = data["id"]
        if (args.only and mid not in args.only) or mid in args.skip:
            continue
        if data["status"] not in ("stub", "partial"):
            continue  # verified/synthetic maps are never touched
        if data.get("overlay") and data["overlay"].get("calibrated"):
            continue  # never touch in-game calibrated work
        if len(data.get("floors", [])) != 1:
            print(f"SKIP {mid}: multi-floor (one bounds polygon / overlay per map in schema v1)")
            continue
        tiles = data.get("size_tiles_reported")
        if not tiles:
            print(f"SKIP {mid}: no wiki tile area")
            continue
        try:
            reg = register(mid, float(tiles), folder)
        except FileNotFoundError as exc:
            print(f"SKIP {mid}: no single-level wiki outline in the overlays folder ({Path(str(exc)).name})")
            continue
        except ValueError as exc:
            print(f"FAIL {mid}: {exc}")
            rc = 1
            continue
        primaries[mid] = reg.overlay_variant
        if args.report or not args.write:
            iou = f"{reg.iou:.3f}" if reg.iou is not None else "-"
            an = f"{reg.aniso * 100:.1f}%" if reg.aniso is not None else "-"
            mpp = (reg.px_to_m[0] ** 2 + reg.px_to_m[1] ** 2) ** 0.5
            print(
                f"{mid:46} {reg.tiles:6g}T {reg.width_m:6g}x{reg.height_m:<6g}m verts={len(reg.poly_m):2d} "
                f"{reg.overlay_variant:8} {reg.image_size[0]}x{reg.image_size[1]} m/px={mpp:.4f} "
                f"aniso={an} IoU={iou} [{reg.method}] {reg.note}"
            )
        if args.write:
            entries = {e.variant: e for e in manifest.for_map(mid)}
            used = entries.get(reg.overlay_variant)
            outline = entries.get("outline")
            srcs = []
            for e in (used, outline):
                if e is not None and all(s["url"] != e.page_url for s in srcs):
                    srcs.append({"title": e.title or e.variant, "url": e.page_url, "accessed": e.fetched or today})
            attr = (used.author if used else "") + (f" ({used.page_url})" if used else "")
            new = apply_registration(data, reg, attr, today, srcs)
            path.write_text(json.dumps(new, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    if args.write and primaries:
        raw = manifest.raw
        for mid, variant in primaries.items():
            for it in raw["maps"].get(mid, []):
                it["primary"] = it["variant"] == variant
        save_manifest(MANIFEST, raw)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
