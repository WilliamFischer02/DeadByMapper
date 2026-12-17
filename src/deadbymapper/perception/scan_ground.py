"""The live scan's producer and renderer (M17, contract: ``perception/view_scan.py``): the player's own picture laid
onto the ground around them, drawn from a virtual camera behind and above the player - a car's surround view.

Pure numpy / cv2, no Qt, no I/O, nothing on the bus. Everything lives in memory and is dropped with the object.

Geometry (the game's camera, MEASURED on recordings, docs/research/2026-12-16/depth.md): height 1.7 m, pitch 13 deg
down, 2.7 m behind the character; horizontal FOV = the game's ``FieldOfView``. With a flat floor ("ground" source) the
picture -> ground mapping is a FIXED remap per camera, so a view costs a few small warps:

1. ``trial_picture``: the 16:9 trial picture (the game's own letterbox at 16:10 cut off), names blacked out first.
2. ``GroundProjector.patch``: picture rows below the floor limit -> a heading-aligned ground patch around the player
   (``CELL_M`` cells; the own character, HUD and name column masked out - never drawn, never remembered).
3. ``FloorMemory``: floor colour in the ROUTE frame (the "Around you" frame), scrolling with the player. A cell is
   kept only when two views at least ``CONFIRM_S`` apart agree on its colour (contract rule 3: a person or a moving
   light seen once does not stay). Only floor colour is remembered; upright picture comes from the current frame.
4. ``ScanRenderer.render``: floor (memory under the current frame) by one perspective warp, then what stands above
   the floor limit on an upright screen at ``FLOOR_MAX_M`` (the bowl), from the current frame only.

It is a picture of what the camera sees on an ASSUMED flat floor, not a measured map (contract rule 5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .view_scan import ViewCamera, ViewDepth

WORK_W = 640  # the 16:9 picture is scaled to this width first (360 rows)
CELL_M = 0.15  # ground patch cell
PATCH_R_M = 12.0  # patch half-width (left / right of the player)
PATCH_F_M = (-6.0, 16.0)  # patch extent behind .. ahead of the player
FLOOR_MIN_M, FLOOR_MAX_M = 0.6, 12.0  # floor taken from the picture between these forward distances FROM THE CAMERA
MEM_CELL_M = 0.2
MEM_N = 160  # 32 m square memory
MEM_RECENTRE_M = 6.0
CONFIRM_S = 1.0  # rule 3: two views at least this far apart
AGREE_TOL = 24.0  # mean |dBGR| below which two views agree on a cell's colour
# 16:9 picture fractions (x0, y0, x1, y1) that never show the world: the own character with the progress label and
# skill check under / over it, portraits and name column, perks, the top bar, the right-hand column. Wider than the
# character itself on purpose: rule 4 masks the own character "before anything else".
HIDDEN_BOXES: tuple[tuple[float, float, float, float], ...] = (
    (0.37, 0.33, 0.63, 1.00),
    (0.00, 0.30, 0.13, 1.00),
    (0.00, 0.30, 0.26, 0.72),
    (0.80, 0.62, 1.00, 1.00),
    (0.00, 0.00, 1.00, 0.07),
    (0.88, 0.07, 1.00, 0.62),
)
# the virtual camera of the drawing (character-centred, heading up)
VIEW_BACK_M, VIEW_UP_M, VIEW_PITCH_DEG, VIEW_HFOV_DEG = 7.0, 5.5, 34.0, 74.0

U8 = np.ndarray


def trial_picture(bgr: U8, name_rects: tuple[tuple[float, float, float, float], ...] = ()) -> U8:
    """The 16:9 trial picture of a client frame: names blacked out (client fractions, x, y, w, h), then the game's
    own letterbox removed (taller than 16:9: centred rows; wider: centred columns), scaled to ``WORK_W``."""
    img = bgr.copy() if name_rects else bgr
    h, w = img.shape[:2]
    for x, y, rw, rh in name_rects:
        img[int(y * h) : int(math.ceil((y + rh) * h)), int(x * w) : int(math.ceil((x + rw) * w))] = 0
    th = int(round(w * 9 / 16))
    if th < h - 1:
        y0 = (h - th) // 2
        img = img[y0 : y0 + th]
    elif th > h + 1:
        tw = int(round(h * 16 / 9))
        x0 = (w - tw) // 2
        img = img[:, x0 : x0 + tw]
    wh = int(round(WORK_W * 9 / 16))
    if img.shape[1] != WORK_W:
        img = cv2.resize(img, (WORK_W, wh), interpolation=cv2.INTER_AREA)
    return img


def usable_mask(h: int, w: int, boxes: tuple[tuple[float, float, float, float], ...] = HIDDEN_BOXES) -> np.ndarray:
    m = np.ones((h, w), np.uint8)
    for x0, y0, x1, y1 in boxes:
        m[int(y0 * h) : int(math.ceil(y1 * h)), int(x0 * w) : int(math.ceil(x1 * w))] = 0
    return m


def _focal(cam: ViewCamera, w: int) -> float:
    return w / 2.0 / math.tan(math.radians(cam.hfov_deg) / 2.0)


def ground_depth(cam: ViewCamera, w: int, h: int, ts_ns: int = 0) -> ViewDepth:
    """The "ground" source: depth along the optical axis where a pixel's ray meets a flat floor within
    ``FLOOR_MAX_M`` (forward from the camera); NaN elsewhere and under ``HIDDEN_BOXES``. Not metric (assumed)."""
    f = _focal(cam, w)
    p = math.radians(cam.pitch_deg)
    v = (np.arange(h, dtype=np.float32) + 0.5 - h / 2.0) / f
    down = v * math.cos(p) + math.sin(p)  # downward component of the ray (z_c = 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(down > 1e-6, cam.height_m / down, np.nan).astype(np.float32)
    fwd = t * (math.cos(p) - v * math.sin(p))
    t = np.where((fwd >= FLOOR_MIN_M) & (fwd <= FLOOR_MAX_M), t, np.nan)
    d = np.repeat(t[:, None], w, axis=1)
    d[usable_mask(h, w) == 0] = np.nan
    return ViewDepth(ts_ns=ts_ns, depth_m=d.astype(np.float32), camera=cam, source="ground", metric=False)


class GroundSource:
    """``DepthSource`` without a model: a flat floor and the measured camera."""

    name = "ground"

    def depth(self, bgr: U8, ts_ns: int, camera: ViewCamera) -> ViewDepth | None:
        h, w = bgr.shape[:2]
        return ground_depth(camera, w, h, ts_ns)


def _patch_shape() -> tuple[int, int]:
    return int(round((PATCH_F_M[1] - PATCH_F_M[0]) / CELL_M)), int(round(2 * PATCH_R_M / CELL_M))


def patch_rf(rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Patch pixel CENTRES -> (right, forward) metres from the player. Row 0 is the far edge."""
    return -PATCH_R_M + (cols + 0.5) * CELL_M, PATCH_F_M[1] - (rows + 0.5) * CELL_M


class GroundProjector:
    """Picture -> heading-aligned ground patch around the player (fixed remap per camera and picture size)."""

    def __init__(self, cam: ViewCamera, w: int = WORK_W, h: int = int(round(WORK_W * 9 / 16))) -> None:
        self.cam, self.w, self.h = cam, w, h
        ph, pw = _patch_shape()
        rr, cc = np.mgrid[0:ph, 0:pw].astype(np.float32)
        r_m, f_m = patch_rf(rr, cc)
        fc = f_m + cam.arm_m  # forward from the camera's ground point
        f = _focal(cam, w)
        p = math.radians(cam.pitch_deg)
        zc = cam.height_m * math.sin(p) + fc * math.cos(p)
        yc = cam.height_m * math.cos(p) - fc * math.sin(p)
        ok = (fc >= FLOOR_MIN_M) & (fc <= FLOOR_MAX_M) & (zc > 0.1)
        with np.errstate(divide="ignore", invalid="ignore"):
            u = w / 2.0 + f * r_m / zc - 0.5
            v = h / 2.0 + f * yc / zc - 0.5
        ok &= (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
        self.map_x = np.where(ok, u, -10).astype(np.float32)
        self.map_y = np.where(ok, v, -10).astype(np.float32)
        um = usable_mask(h, w)
        self.valid = (cv2.remap(um, self.map_x, self.map_y, cv2.INTER_NEAREST, borderValue=0) > 0) & ok
        # the row of the floor limit (constant across columns for a pitch-only camera)
        self.v_far = h / 2.0 + f * (cam.height_m * math.cos(p) - FLOOR_MAX_M * math.sin(p)) / (
            cam.height_m * math.sin(p) + FLOOR_MAX_M * math.cos(p)
        )
        self.usable = um

    def patch(self, pic: U8) -> tuple[U8, np.ndarray]:
        col = cv2.remap(pic, self.map_x, self.map_y, cv2.INTER_LINEAR, borderValue=0)
        return col, self.valid


def _world_to_patch(px: float, py: float, heading_deg: float, ox: float, oy: float) -> np.ndarray:
    """2x3 affine: memory grid (j, i) -> patch (col, row), for warpAffine with WARP_INVERSE_MAP."""
    h = math.radians(heading_deg)
    ch, sh = math.cos(h), math.sin(h)
    g = MEM_CELL_M
    # world w = (ox + (j + .5) g, oy + (i + .5) g); R = dx ch + dy sh; F = dx sh - dy ch
    ax, bx = g, ox + 0.5 * g - px
    ay, by = g, oy + 0.5 * g - py
    # c = (R + PR) / cell - .5 ; r = (F1 - F) / cell - .5
    c_j, c_i, c0 = ch * ax / CELL_M, sh * ay / CELL_M, (ch * bx + sh * by + PATCH_R_M) / CELL_M - 0.5
    r_j, r_i, r0 = -sh * ax / CELL_M, ch * ay / CELL_M, (PATCH_F_M[1] - (sh * bx - ch * by)) / CELL_M - 0.5
    return np.array([[c_j, c_i, c0], [r_j, r_i, r0]], np.float64)


class FloorMemory:
    """Floor colour in the route frame (+x right, +y down, metres), ``MEM_N`` x ``MEM_N`` cells of ``MEM_CELL_M``,
    recentred on the player. A cell counts only after two views ``CONFIRM_S`` apart agreed (rule 3)."""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        n = MEM_N
        self.ox = self.oy = -n * MEM_CELL_M / 2.0
        self.conf = np.zeros((n, n, 3), np.uint8)
        self.conf_ok = np.zeros((n, n), bool)
        self.pend = np.zeros((n, n, 3), np.uint8)
        self.pend_t = np.full((n, n), -1e9, np.float64)
        self.pend_ok = np.zeros((n, n), bool)
        self.started = False

    def _shift(self, di: int, dj: int) -> None:
        def roll(a: np.ndarray, fill: object) -> np.ndarray:
            out = np.empty_like(a)
            out[...] = fill
            n = MEM_N
            si, sj = slice(max(0, di), n + min(0, di)), slice(max(0, dj), n + min(0, dj))
            ti, tj = slice(max(0, -di), n + min(0, -di)), slice(max(0, -dj), n + min(0, -dj))
            out[ti, tj] = a[si, sj]
            return out

        self.conf, self.conf_ok = roll(self.conf, 0), roll(self.conf_ok, False)
        self.pend, self.pend_ok, self.pend_t = roll(self.pend, 0), roll(self.pend_ok, False), roll(self.pend_t, -1e9)
        self.ox += dj * MEM_CELL_M
        self.oy += di * MEM_CELL_M

    def follow(self, px: float, py: float) -> None:
        half = MEM_N * MEM_CELL_M / 2.0
        cx, cy = self.ox + half, self.oy + half
        if not self.started:
            self._shift(0, 0)
            self.ox, self.oy = px - half, py - half
            self.started = True
            return
        if abs(px - cx) > MEM_RECENTRE_M or abs(py - cy) > MEM_RECENTRE_M:
            dj = int(round((px - cx) / MEM_CELL_M))
            di = int(round((py - cy) / MEM_CELL_M))
            if abs(di) >= MEM_N or abs(dj) >= MEM_N:
                self.clear()
                self.follow(px, py)
                return
            self._shift(di, dj)

    def update(self, col: U8, valid: np.ndarray, px: float, py: float, heading_deg: float, t_s: float) -> None:
        """One view's floor patch (heading-aligned, player-centred) into the memory."""
        self.follow(px, py)
        m = _world_to_patch(px, py, heading_deg, self.ox, self.oy)
        flags = cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
        obs = cv2.warpAffine(col, m, (MEM_N, MEM_N), flags=flags, borderValue=0)
        ok = cv2.warpAffine(valid.astype(np.uint8), m, (MEM_N, MEM_N), flags=flags, borderValue=0) > 0
        if not ok.any():
            return
        diff = np.abs(obs.astype(np.int16) - self.pend.astype(np.int16)).mean(axis=2)
        agree = ok & self.pend_ok & (diff <= AGREE_TOL)
        mature = agree & (t_s - self.pend_t >= CONFIRM_S)
        if mature.any():
            self.conf[mature] = ((obs[mature].astype(np.uint16) + self.pend[mature]) // 2).astype(np.uint8)
            self.conf_ok[mature] = True
            self.pend[mature] = obs[mature]
            self.pend_t[mature] = t_s
        fresh = ok & ~agree  # first sight, or a disagreement: the newer view waits for its own confirmation
        self.pend[fresh] = obs[fresh]
        self.pend_t[fresh] = t_s
        self.pend_ok[fresh] = True

    def patch(self, px: float, py: float, heading_deg: float) -> tuple[U8, np.ndarray]:
        """The confirmed floor as a heading-aligned patch around the player (same frame as the projector's)."""
        ph, pw = _patch_shape()
        m = cv2.invertAffineTransform(_world_to_patch(px, py, heading_deg, self.ox, self.oy))
        flags = cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
        col = cv2.warpAffine(self.conf, m, (pw, ph), flags=flags, borderValue=0)
        ok = cv2.warpAffine(self.conf_ok.astype(np.uint8), m, (pw, ph), flags=flags, borderValue=0) > 0
        return col, ok

    @property
    def cells(self) -> int:
        return int(self.conf_ok.sum())


@dataclass(frozen=True, slots=True)
class ScanFrame:
    """One drawn view: RGB pixels, where the player's feet are (fractions), and how much was drawn."""

    rgb: U8
    player_u: float
    player_v: float
    floor_cells: int
    live: bool  # the current picture was in it (False: memory only)


def _view_project(r_m: np.ndarray, f_m: np.ndarray, z_m: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    fv = w / 2.0 / math.tan(math.radians(VIEW_HFOV_DEG) / 2.0)
    p = math.radians(VIEW_PITCH_DEG)
    zf, yu = f_m + VIEW_BACK_M, z_m - VIEW_UP_M
    zc = -yu * math.sin(p) + zf * math.cos(p)
    yc = -yu * math.cos(p) - zf * math.sin(p)
    return w / 2.0 + fv * r_m / zc, h / 2.0 + fv * yc / zc


class ScanRenderer:
    """Floor memory + current picture -> the drawn view. Holds only memory (dropped by ``clear``)."""

    def __init__(self, cam: ViewCamera, bg_bgr: tuple[int, int, int] = (20, 18, 16)) -> None:
        self.cam = cam
        self.bg = bg_bgr
        self.proj = GroundProjector(cam)
        self.memory = FloorMemory()
        self._floor_h: tuple[tuple[int, int], np.ndarray] | None = None

    def clear(self) -> None:
        self.memory.clear()

    def set_camera(self, cam: ViewCamera) -> None:
        if cam != self.cam:
            self.cam = cam
            self.proj = GroundProjector(cam)
            self.memory.clear()

    def _floor_homography(self, w: int, h: int) -> np.ndarray:
        if self._floor_h is None or self._floor_h[0] != (w, h):
            ph, pw = _patch_shape()
            src = np.array([[0, 0], [pw, 0], [0, ph], [pw, ph]], np.float32)
            r = -PATCH_R_M + src[:, 0] * CELL_M
            f = PATCH_F_M[1] - src[:, 1] * CELL_M
            u, v = _view_project(r, f, np.zeros(4), w, h)
            self._floor_h = ((w, h), cv2.getPerspectiveTransform(src, np.stack([u, v], 1).astype(np.float32)))
        return self._floor_h[1]

    def _upright_homography(self, w: int, h: int) -> tuple[np.ndarray, int]:
        cam, pw, phh = self.cam, self.proj.w, self.proj.h
        f = _focal(cam, pw)
        p = math.radians(cam.pitch_deg)
        v_top, v_bot = 0.0, float(self.proj.v_far)
        src = np.array([[0, v_top], [pw, v_top], [0, v_bot], [pw, v_bot]], np.float32)
        xc = (src[:, 0] - pw / 2.0) / f
        yc = (src[:, 1] - phh / 2.0) / f
        zcomp = -yc * math.sin(p) + math.cos(p)  # forward (horizontal) component of the ray
        s = FLOOR_MAX_M / zcomp
        r = s * xc
        up = cam.height_m + s * (-yc * math.cos(p) - math.sin(p))
        fwd = FLOOR_MAX_M - cam.arm_m
        u, v = _view_project(r, np.full(4, fwd), up, w, h)
        return cv2.getPerspectiveTransform(src, np.stack([u, v], 1).astype(np.float32)), int(math.ceil(v_bot))

    def player_px(self, w: int, h: int) -> tuple[float, float]:
        u, v = _view_project(np.zeros(1), np.zeros(1), np.zeros(1), w, h)
        return float(u[0]), float(v[0])

    def render(
        self,
        pic: U8 | None,
        px: float,
        py: float,
        heading_deg: float,
        t_s: float,
        size: tuple[int, int] = (512, 320),
        remember: bool = True,
    ) -> ScanFrame:
        """``pic``: the current 16:9 trial picture at ``WORK_W`` (``trial_picture``), or None (memory only, e.g. a
        heading change between frames). ``(px, py, heading_deg)``: the player in the route frame."""
        w, h = size
        patch_col, patch_ok = self.memory.patch(px, py, heading_deg)
        if pic is not None:
            cur, ok = self.proj.patch(pic)
            if remember:
                self.memory.update(cur, ok, px, py, heading_deg, t_s)
            patch_col = patch_col.copy()
            patch_col[ok] = cur[ok]
            patch_ok = patch_ok | ok
        out = np.empty((h, w, 3), np.uint8)
        out[:] = self.bg
        hf = self._floor_homography(w, h)
        flags = cv2.INTER_LINEAR
        fcol = cv2.warpPerspective(patch_col, hf, (w, h), flags=flags, borderValue=0)
        fok = cv2.warpPerspective(patch_ok.astype(np.uint8) * 255, hf, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        sel = fok > 127
        out[sel] = fcol[sel]
        if pic is not None:
            hu, v_bot = self._upright_homography(w, h)
            up = pic.copy()
            um = self.proj.usable.copy()
            um[v_bot:] = 0
            ucol = cv2.warpPerspective(up, hu, (w, h), flags=flags, borderValue=0)
            uok = cv2.warpPerspective(um * 255, hu, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 127
            out[uok] = ucol[uok]
        u, v = self.player_px(w, h)
        rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        return ScanFrame(rgb, u / w, v / h, self.memory.cells, pic is not None)
