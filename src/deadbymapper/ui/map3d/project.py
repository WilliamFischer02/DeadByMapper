"""Parallel projection (or a slight fish-eye) of a ``Scene`` into a 2-D draw list. Pure: no Qt.

Two parallel projections, no perspective:
- ``oblique`` (default; a "planometric" drawing): the FLOOR PLAN is drawn exactly as the 2-D pane draws it
  (north up, metres, the same pixel for every ground point), and height is drawn along a fixed screen
  direction (``oblique_deg`` right of screen-up, ``oblique_k`` px per px of plan). The 2-D pane's markers,
  regions and labels keep their positions; a thing upstairs is shifted by its height. Seen from the
  south-west above: tops, south and west faces show - no wall is ever edge-on.
- ``axonometric``: a true orthographic camera from the south tilted down by ``elevation_deg`` (90 = top
  down). The plan is foreshortened (sin elevation) and every east / west facing wall is edge-on at
  azimuth 0 - measured in the first prototype: a pallet turned east-west vanished.
``azimuth_deg`` turns the map about its centre first (heading-up passes the player's heading). ``fisheye`` > 0
bends the picture radially (centre magnified by 1 + k, then the bent map box is fitted back into the view),
with every edge subdivided so straight edges curve; 0 = a true parallel projection.

Hidden-surface removal is the painter's algorithm in buckets: by level (lower floors first), then floors,
then everything else far-to-near by face centroid, then roofs; closed solids are back-face culled. Good
enough for boxes standing on floors; intersecting geometry would need a depth buffer (see the research
note). Colours come from theme tokens only (``PAINT``); shading multiplies a token's RGB by a fixed factor
per facing (top / lit side / dark side) - no new colour is invented.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from .mesh import Face, Vec3
from .scene import PlacedPart, Scene

# paint role -> (fill token, edge token)
PAINT: dict[str, tuple[str | None, str]] = {
    "struct": ("m3dStruct", "m3dEdge"),
    "slab": ("m3dSlab", "mapStroke"),
    "ground": ("mapFillGlass", "mapStroke"),
    "gen": ("gen", "onLight"),
    "gate": ("gate", "onLight"),
    "pallet": ("pallet", "onLight"),
    "line": (None, "textDim"),
}
REF_SLAB = "m3dSlabRef"  # a reference floor keeps a faint fill: it still reads as a floor
REF_EDGE = "refStroke"
GHOST_EDGE = "m3dGhost"
SHADE_TOP, SHADE_LIT, SHADE_DARK = 1.0, 0.8, 0.62
LIGHT = (-0.55, 0.45, 0.0)  # screen-fixed light from the lower left (south-west at azimuth 0)
FISHEYE_STEP_PX = 6.0


@dataclass(frozen=True)
class Camera:
    mode: str = "oblique"  # "oblique" | "axonometric"
    elevation_deg: float = 50.0  # axonometric only
    oblique_deg: float = 25.0  # oblique only: height goes up and this far to the right
    oblique_k: float = 0.7  # oblique only: screen length of 1 m of height, against 1 m of plan
    azimuth_deg: float = 0.0
    fisheye: float = 0.0
    pad_px: float = 10.0


@dataclass(frozen=True)
class Projected:
    faces: list[dict]
    player: tuple[float, float] | None
    scale: float  # screen px per metre on the ground plane (x axis)
    counts: dict[str, int]


def shade(hex_colour: str, k: float) -> str:
    """#AARRGGBB or #RRGGBB with RGB multiplied by ``k`` (alpha kept), upper-case #AARRGGBB."""
    h = hex_colour.lstrip("#")
    a, rgb = (h[:2], h[2:]) if len(h) == 8 else ("FF", h)
    r, g, b = (int(rgb[i : i + 2], 16) for i in (0, 2, 4))
    r, g, b = (max(0, min(255, round(c * k))) for c in (r, g, b))
    return f"#{a.upper()}{r:02X}{g:02X}{b:02X}"


class _View:
    def __init__(self, cam: Camera, cx: float, cy: float) -> None:
        self.cam = cam
        self.cx, self.cy = cx, cy
        a = math.radians(-cam.azimuth_deg)
        self.ca, self.sa = math.cos(a), math.sin(a)
        self.oblique = cam.mode == "oblique"
        if self.oblique:
            o = math.radians(cam.oblique_deg)
            self.ax, self.ay = cam.oblique_k * math.sin(o), cam.oblique_k * math.cos(o)
            # projection rays (moving along them keeps the screen point): toward +x, -y, down
            n = math.sqrt(self.ax * self.ax + self.ay * self.ay + 1.0)
            self.d = (self.ax / n, -self.ay / n, -1.0 / n)
        else:
            e = math.radians(cam.elevation_deg)
            self.se, self.ce = math.sin(e), math.cos(e)
            # into the scene, from the camera (south, above)
            self.d = (0.0, -self.ce, -self.se)

    def rot(self, p: Vec3) -> Vec3:
        x, y = p[0] - self.cx, p[1] - self.cy
        return (x * self.ca - y * self.sa, x * self.sa + y * self.ca, p[2])

    def rot_n(self, n: Vec3) -> Vec3:
        return (n[0] * self.ca - n[1] * self.sa, n[0] * self.sa + n[1] * self.ca, n[2])

    def screen(self, p: Vec3) -> tuple[float, float]:
        x, y, z = self.rot(p)
        if self.oblique:
            return x + self.ax * z, y - self.ay * z
        return x, y * self.se - z * self.ce

    def depth(self, p: Vec3) -> float:
        q = self.rot(p)
        return q[0] * self.d[0] + q[1] * self.d[1] + q[2] * self.d[2]  # larger = farther


def project_scene(
    scene: Scene,
    cam: Camera,
    width: float,
    height: float,
    theme: Mapping[str, object],
    player_heading: float | None = None,
) -> Projected:
    view = _View(cam, scene.width_m / 2, scene.height_m / 2)
    # fit on the map box and on every point of every part, hidden ones included (stable: a cut never
    # re-zooms; a gate standing on the outer wall or a roof above the top edge stays in view)
    zt = max(scene.z_top(), 1.0)
    pts3 = [(x, y, z) for x in (0.0, scene.width_m) for y in (0.0, scene.height_m) for z in (0.0, zt)]
    pts3 += [pt for pp in scene.parts for f in pp.part.faces for pt in f.pts]
    sc = [view.screen(c) for c in pts3]
    x0, x1 = min(p[0] for p in sc), max(p[0] for p in sc)
    y0, y1 = min(p[1] for p in sc), max(p[1] for p in sc)
    pad = cam.pad_px
    s = max(1e-6, min((width - 2 * pad) / max(1e-6, x1 - x0), (height - 2 * pad) / max(1e-6, y1 - y0)))
    ox = (width - (x1 - x0) * s) / 2 - x0 * s
    oy = (height - (y1 - y0) * s) / 2 - y0 * s
    ccx, ccy = width / 2, height / 2
    rmax = max(math.hypot(p[0] * s + ox - ccx, p[1] * s + oy - ccy) for p in sc) or 1.0
    k = max(0.0, cam.fisheye)

    def to_px(p: Vec3) -> tuple[float, float]:
        u, v = view.screen(p)
        return u * s + ox, v * s + oy

    def bend0(q: tuple[float, float]) -> tuple[float, float]:
        dx, dy = q[0] - ccx, q[1] - ccy
        r = math.hypot(dx, dy)
        if r < 1e-9:
            return q
        rn = r / rmax
        f = (1 + k) / (1 + k * rn * rn)
        return ccx + dx * f, ccy + dy * f

    # Magnifying the centre while the corners stay pushes the middle of every edge outwards: fit the BENT
    # picture (every point, edges subdivided like the faces) back into the view.
    fk, fx, fy = 1.0, 0.0, 0.0
    if k > 0:
        samples = []
        for pp in scene.parts:
            for f in pp.part.faces:
                flat = [to_px(p) for p in f.pts]
                for i in range(len(flat)):
                    a, b = flat[i], flat[(i + 1) % len(flat)]
                    steps = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / FISHEYE_STEP_PX))
                    samples += [
                        bend0((a[0] + (b[0] - a[0]) * j / steps, a[1] + (b[1] - a[1]) * j / steps))
                        for j in range(steps)
                    ]
        samples += [bend0((p[0] * s + ox, p[1] * s + oy)) for p in sc]
        bx0, bx1 = min(q[0] for q in samples), max(q[0] for q in samples)
        by0, by1 = min(q[1] for q in samples), max(q[1] for q in samples)
        fk = min((width - 2 * pad) / max(1e-6, bx1 - bx0), (height - 2 * pad) / max(1e-6, by1 - by0))
        fx = (width - (bx1 - bx0) * fk) / 2 - bx0 * fk
        fy = (height - (by1 - by0) * fk) / 2 - by0 * fk

    def bend(q: tuple[float, float]) -> tuple[float, float]:
        if k <= 0:
            return q
        b = bend0(q)
        return b[0] * fk + fx, b[1] * fk + fy

    def ring(pts: tuple[Vec3, ...], closed: bool) -> list[float]:
        flat = [to_px(p) for p in pts]
        if k > 0:
            dense: list[tuple[float, float]] = []
            n = len(flat) if closed else len(flat) - 1
            for i in range(n):
                a, b = flat[i], flat[(i + 1) % len(flat)]
                steps = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / FISHEYE_STEP_PX))
                dense += [(a[0] + (b[0] - a[0]) * t / steps, a[1] + (b[1] - a[1]) * t / steps) for t in range(steps)]
            if not closed:
                dense.append(flat[-1])
            flat = [bend(q) for q in dense]
        return [round(c, 2) for q in flat for c in q]

    items: list[tuple[tuple[int, int, float], dict]] = []
    counts = {"parts": 0, "faces": 0, "culled": 0, "hidden": 0}
    for pp in scene.parts:
        if pp.vis == "hidden":
            counts["hidden"] += 1
            continue
        counts["parts"] += 1
        style = _style(pp, theme)
        sub = 0 if pp.part.kind == "slab" else (2 if pp.part.kind == "roof" else 1)
        for f in pp.part.faces:
            n = view.rot_n(f.normal)
            toward = _dot(n, view.d) < 0
            if not f.is_line and not f.two_sided and not toward:
                counts["culled"] += 1
                continue
            if not toward:  # a two-sided face seen from its back: shade the side we see
                n = (-n[0], -n[1], -n[2])
            c = _centroid(f)
            fill = style["fill"]
            if fill is not None and not f.is_line:
                fill = shade(fill, _facing(n))
            item = {
                "p": ring(f.pts, not f.is_line),
                "h": [ring(h, True) for h in f.holes],
                "fill": fill if (fill is not None and not f.is_line) else "transparent",
                "stroke": style["stroke"],
                "dash": style["dash"],
                "line": f.is_line,
            }
            items.append(((pp.level, sub, -view.depth(c)), item))
            counts["faces"] += 1
    items.sort(key=lambda t: t[0])
    player_pt = None
    pl = scene.player
    if pl.pos_m is not None and scene.view.top is not None:
        lvl = min(scene.view.top, len(scene.level_z) - 1)
        player_pt = bend(to_px((pl.pos_m[0], pl.pos_m[1], scene.level_z[lvl])))
    return Projected([it for _, it in items], player_pt, s, counts)


def _style(pp: PlacedPart, theme: Mapping[str, object]) -> dict:
    fill_tok, edge_tok = PAINT.get(pp.part.paint, PAINT["struct"])
    if pp.vis == "ghost":
        return {"fill": None, "stroke": str(theme[GHOST_EDGE]), "dash": True}
    if pp.honesty == "reference":
        fill = str(theme[REF_SLAB]) if pp.part.kind == "slab" else None
        return {"fill": fill, "stroke": str(theme[REF_EDGE]), "dash": True}
    return {"fill": str(theme[fill_tok]) if fill_tok else None, "stroke": str(theme[edge_tok]), "dash": False}


def _facing(n: Vec3) -> float:
    if abs(n[2]) > 0.7:
        return SHADE_TOP
    return SHADE_LIT if n[0] * LIGHT[0] + n[1] * LIGHT[1] > -0.1 else SHADE_DARK


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _centroid(f: Face) -> Vec3:
    n = len(f.pts)
    return (sum(p[0] for p in f.pts) / n, sum(p[1] for p in f.pts) / n, sum(p[2] for p in f.pts) / n)
