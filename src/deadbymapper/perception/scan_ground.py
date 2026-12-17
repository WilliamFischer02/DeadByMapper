"""The live scan's producer and renderer (M17, contract: ``perception/view_scan.py``): the player's own picture laid
onto the ground around them, drawn from a virtual camera behind and above the player - a car's surround view.

Pure numpy / cv2, no Qt, no I/O, nothing on the bus. Everything lives in memory and is dropped with the object.

Geometry (the game's camera, MEASURED on recordings, docs/research/2026-12-16/depth.md): height 1.7 m, pitch 13 deg
down, 2.7 m behind the character; horizontal FOV = the game's ``FieldOfView``. With a flat floor ("ground" source) the
picture -> ground mapping is a FIXED remap per camera, so a view costs a few small warps:

1. ``trial_picture``: the 16:9 trial picture (the game's own letterbox at 16:10 cut off), names blacked out first.
2. ``GroundProjector.patch``: picture rows below the floor limit -> a heading-aligned ground patch around the player
   (``CELL_M`` cells; the own character, HUD and name column masked out - never drawn, never remembered).
3. ``FloorMemory``: coarse floor TONE in the ROUTE frame (the "Around you" frame), 0.5 m cells: desaturated, the median
   of >= 3 views over >= 3 s with two camera positions >= 1 m and >= 12 deg apart as seen from the cell, pulled to
   within a few levels of its 4.5 m neighbourhood, dropped when unseen for 45 s (contract rule 3, review B1). Nothing a
   person, a stain or an aura looks like survives it; sharp detail and upright picture come from the current frame only.
4. ``ScanRenderer.render``: floor (memory under the current frame) by one perspective warp, then what stands above
   the floor limit on an upright screen at ``FLOOR_MAX_M`` (the bowl), from the current frame only.

It is a picture of what the camera sees on an ASSUMED flat floor, not a measured map (contract rule 5).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import cv2
import numpy as np

from .view_scan import ViewCamera, ViewDepth

WORK_W = 640  # the 16:9 picture is scaled to this width first (360 rows)
CELL_M = 0.08  # ground patch cell
PATCH_R_M = 12.0  # patch half-width (left / right of the player)
PATCH_F_M = (-6.0, 16.0)  # patch extent behind .. ahead of the player
FLOOR_MIN_M, FLOOR_MAX_M = 0.6, 9.0  # floor taken from the picture between these forward distances FROM THE CAMERA
# Floor TONE memory (contract rule 3, fair-play review B1): coarse cells, colour desaturated, the median of views
# from different places across the line of sight, pulled towards the surrounding ground, fading when not seen again.
# Nothing a person, a stain or an aura looks like can survive that; sharp detail comes from the current frame only.
MEM_CELL_M = 0.5
MEM_N = 64  # 32 m square
MEM_K = 8  # samples kept per cell
MEM_RECENTRE_M = 6.0
SAMPLE_GAP_S = 0.5  # at most one sample per cell per this
MIN_VIEWS = 3
MIN_SPAN_S = 3.0
CONFIRM_BASE_M = 1.0  # two of the views from camera positions this far apart ...
CONFIRM_ANGLE_DEG = 12.0  # ... and this far apart as seen from the cell (walking straight at it does not count)
FADE_S = 45.0
CARD = True  # the own-character box as an upright card from the current frame (rule 4 as changed 2026-12-17)
CARD_FEATHER_PX = 9
CARD_TOP = 0.25  # the card starts above the character box: it covers the strip the box hides between floor and screen
REBUILD_S = 1.0  # the tone is rebuilt at most this often (it changes slowly; the rebuild costs ~10 ms)
SAT_MAX = 8.0  # |channel - grey| kept: no hue survives
TONE_DEV_MAX = 4.0  # |cell - its neighbourhood| kept: nothing smaller than the neighbourhood stands out
NB_CELLS = 9  # 4.5 m
# 16:9 picture fractions (x0, y0, x1, y1) that never show the world: the own character with the progress label and
# skill check under / over it, portraits and name column, perks, the top bar, the right-hand column. Wider than the
# character itself on purpose: rule 4 masks the own character "before anything else".
HIDDEN_BOXES: tuple[tuple[float, float, float, float], ...] = (
    (0.36, 0.36, 0.66, 1.00),  # wide: the character leans and steps aside when vaulting, healing, crouching
    (0.00, 0.30, 0.13, 1.00),
    (0.00, 0.30, 0.26, 0.72),
    (0.80, 0.62, 1.00, 1.00),
    (0.00, 0.00, 1.00, 0.07),
    (0.88, 0.07, 1.00, 0.62),
)
# the virtual camera of the drawing (character-centred, heading up)
# the VERTICAL angle is fixed: a wide, short card shows more to the sides, not less of the upright screen
VIEW_BACK_M, VIEW_UP_M, VIEW_PITCH_DEG, VIEW_VFOV_DEG = 3.1, 2.2, 18.0, 62.0

U8 = np.ndarray


def trial_picture(bgr: U8, name_rects: tuple[tuple[float, float, float, float], ...] = ()) -> U8:
    """The 16:9 trial picture of a client frame: names blacked out (client fractions, x, y, w, h), then the game's
    own letterbox removed (taller than 16:9: centred rows; wider: centred columns), scaled to ``WORK_W``."""
    h, w = bgr.shape[:2]
    x0, y0, cw, ch = 0, 0, w, h
    th = int(round(w * 9 / 16))
    if th < h - 1:
        y0, ch = (h - th) // 2, th
    elif th > h + 1:
        cw = int(round(h * 16 / 9))
        x0 = (w - cw) // 2
    wh = int(round(WORK_W * 9 / 16))
    img = cv2.resize(bgr[y0 : y0 + ch, x0 : x0 + cw], (WORK_W, wh), interpolation=cv2.INTER_AREA)
    sx, sy = WORK_W / cw, wh / ch
    for x, y, rw, rh in name_rects:  # client fractions -> picture pixels, rounded OUTWARDS
        c0, c1 = math.floor((x * w - x0) * sx), math.ceil(((x + rw) * w - x0) * sx)
        r0, r1 = math.floor((y * h - y0) * sy), math.ceil(((y + rh) * h - y0) * sy)
        img[max(0, r0) : max(0, r1), max(0, c0) : max(0, c1)] = 0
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

    def patch(self, pic: U8, seen: np.ndarray | None = None) -> tuple[U8, np.ndarray]:
        """``seen``: uint8 picture mask (0 = blacked out, e.g. names) on top of the fixed one."""
        col = cv2.remap(pic, self.map_x, self.map_y, cv2.INTER_LINEAR, borderValue=0)
        if seen is None:
            return col, self.valid
        ok = cv2.remap(seen, self.map_x, self.map_y, cv2.INTER_NEAREST, borderValue=0) > 0
        return col, self.valid & ok


def _world_to_patch(
    px: float, py: float, heading_deg: float, ox: float, oy: float, g: float = MEM_CELL_M
) -> np.ndarray:
    """2x3 affine: memory grid (j, i) of cell ``g`` -> patch (col, row), for warpAffine with WARP_INVERSE_MAP."""
    h = math.radians(heading_deg)
    ch, sh = math.cos(h), math.sin(h)
    # world w = (ox + (j + .5) g, oy + (i + .5) g); R = dx ch + dy sh; F = dx sh - dy ch
    ax, bx = g, ox + 0.5 * g - px
    ay, by = g, oy + 0.5 * g - py
    # c = (R + PR) / cell - .5 ; r = (F1 - F) / cell - .5
    c_j, c_i, c0 = ch * ax / CELL_M, sh * ay / CELL_M, (ch * bx + sh * by + PATCH_R_M) / CELL_M - 0.5
    r_j, r_i, r0 = -sh * ax / CELL_M, ch * ay / CELL_M, (PATCH_F_M[1] - (sh * bx - ch * by)) / CELL_M - 0.5
    return np.array([[c_j, c_i, c0], [r_j, r_i, r0]], np.float64)


class FloorMemory:
    """Floor TONE in the route frame (+x right, +y down, metres): ``MEM_N`` x ``MEM_N`` cells of ``MEM_CELL_M``,
    recentred on the player. A cell is shown only as the desaturated median of >= ``MIN_VIEWS`` views spanning
    >= ``MIN_SPAN_S`` with two camera positions >= ``CONFIRM_BASE_M`` apart and >= ``CONFIRM_ANGLE_DEG`` apart across
    the line of sight, pulled to within ``TONE_DEV_MAX`` of its neighbourhood; unseen for ``FADE_S`` it is dropped."""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        n, k = MEM_N, MEM_K
        self.ox = self.oy = -n * MEM_CELL_M / 2.0
        self.samp = np.zeros((n, n, k, 3), np.float32)
        self.st = np.full((n, n, k), -np.inf, np.float64)
        self.scx = np.zeros((n, n, k), np.float64)
        self.scy = np.zeros((n, n, k), np.float64)
        self.ptr = np.zeros((n, n), np.int64)
        self.last = np.full((n, n), -np.inf, np.float64)
        self.conf = np.zeros((n, n, 3), np.uint8)
        self.conf_ok = np.zeros((n, n), bool)
        self.started = False
        self._built_t = -np.inf
        self._shown: tuple[U8, np.ndarray] | None = None

    def _shift(self, di: int, dj: int) -> None:
        n = MEM_N
        si, sj = slice(max(0, di), n + min(0, di)), slice(max(0, dj), n + min(0, dj))
        ti, tj = slice(max(0, -di), n + min(0, -di)), slice(max(0, -dj), n + min(0, -dj))

        def roll(a: np.ndarray, fill: object) -> np.ndarray:
            out = np.empty_like(a)
            out[...] = fill
            out[ti, tj] = a[si, sj]
            return out

        self.samp, self.st = roll(self.samp, 0), roll(self.st, -np.inf)
        self.scx, self.scy, self.ptr = roll(self.scx, 0.0), roll(self.scy, 0.0), roll(self.ptr, 0)
        self.last, self.conf, self.conf_ok = roll(self.last, -np.inf), roll(self.conf, 0), roll(self.conf_ok, False)
        self.ox += dj * MEM_CELL_M
        self.oy += di * MEM_CELL_M
        self._shown = None

    def follow(self, px: float, py: float) -> None:
        half = MEM_N * MEM_CELL_M / 2.0
        if not self.started:
            self.ox, self.oy = px - half, py - half
            self.started = True
            return
        cx, cy = self.ox + half, self.oy + half
        if abs(px - cx) > MEM_RECENTRE_M or abs(py - cy) > MEM_RECENTRE_M:
            dj = int(round((px - cx) / MEM_CELL_M))
            di = int(round((py - cy) / MEM_CELL_M))
            if abs(di) >= MEM_N or abs(dj) >= MEM_N:
                self.clear()
                self.follow(px, py)
                return
            self._shift(di, dj)

    def update(
        self, col: U8, valid: np.ndarray, px: float, py: float, heading_deg: float, t_s: float, arm_m: float = 2.7
    ) -> None:
        """One view's floor patch (heading-aligned, player-centred) into the memory."""
        self.follow(px, py)
        hr = math.radians(heading_deg)
        cx, cy = px - arm_m * math.sin(hr), py + arm_m * math.cos(hr)  # the camera stands behind the player
        fine = 4
        m = _world_to_patch(px, py, heading_deg, self.ox, self.oy, MEM_CELL_M / fine)
        n4 = MEM_N * fine
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        okf = cv2.warpAffine(valid.astype(np.float32), m, (n4, n4), flags=flags)
        okf = (okf > 0.99).astype(np.float32)
        obs = cv2.warpAffine(col, m, (n4, n4), flags=flags).astype(np.float32) * okf[..., None]
        frac = cv2.resize(okf, (MEM_N, MEM_N), interpolation=cv2.INTER_AREA)
        obs = cv2.resize(obs, (MEM_N, MEM_N), interpolation=cv2.INTER_AREA)
        ok = frac >= 0.9  # (nearly) the whole cell was seen
        if ok.any():
            obs = obs / np.maximum(frac, 1e-6)[..., None]
            grey = obs.mean(axis=2, keepdims=True)
            obs = grey + np.clip(obs - grey, -SAT_MAX, SAT_MAX)  # tone, not colour
            ii, jj = np.nonzero(ok)
            prev = self.st[ii, jj, (self.ptr[ii, jj] - 1) % MEM_K]
            due = t_s - prev >= SAMPLE_GAP_S
            ii, jj = ii[due], jj[due]
            k = self.ptr[ii, jj]
            self.samp[ii, jj, k] = obs[ii, jj]
            self.st[ii, jj, k] = t_s
            self.scx[ii, jj, k], self.scy[ii, jj, k] = cx, cy
            self.ptr[ii, jj] = (k + 1) % MEM_K
            self.last[ok] = t_s
        if t_s - self._built_t >= REBUILD_S:
            self._rebuild(t_s)

    def _rebuild(self, t_s: float) -> None:
        self._built_t = t_s
        stale = self.last < t_s - FADE_S
        self.st[stale] = -np.inf
        live = self.st > t_s - FADE_S
        count = live.sum(axis=2)
        cand = count >= MIN_VIEWS
        if not cand.any():
            if self.conf_ok.any():
                self.conf_ok[:] = False
                self._shown = None
            return
        tmin = np.where(live, self.st, np.inf).min(axis=2)
        tmax = np.where(live, self.st, -np.inf).max(axis=2)
        cand &= tmax - tmin >= MIN_SPAN_S
        wx = (self.ox + (np.arange(MEM_N) + 0.5) * MEM_CELL_M)[None, :, None]
        wy = (self.oy + (np.arange(MEM_N) + 0.5) * MEM_CELL_M)[:, None, None]
        vx, vy = self.scx - wx, self.scy - wy  # cell -> camera, per sample
        pair = np.zeros_like(cand)
        min_cos = math.cos(math.radians(CONFIRM_ANGLE_DEG))
        for a in range(MEM_K):
            for b in range(a + 1, MEM_K):
                both = live[..., a] & live[..., b]
                base = np.hypot(self.scx[..., a] - self.scx[..., b], self.scy[..., a] - self.scy[..., b])
                dot = vx[..., a] * vx[..., b] + vy[..., a] * vy[..., b]
                nn = np.hypot(vx[..., a], vy[..., a]) * np.hypot(vx[..., b], vy[..., b]) + 1e-9
                pair |= both & (base >= CONFIRM_BASE_M) & (dot / nn <= min_cos)
        good = cand & pair
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN cells are not `good`
            med = np.nanmedian(np.where(live[..., None], self.samp, np.nan), axis=2)
        med = np.nan_to_num(med).astype(np.float32)
        # the MEAN tone of the 4.5 m neighbourhood: a thing of a few cells moves it little, and a cell may differ
        # from it by at most TONE_DEV_MAX - what is remembered is the lie of the ground, not anything lying on it
        gf = good.astype(np.float32)
        num = cv2.boxFilter(med * gf[..., None], -1, (NB_CELLS, NB_CELLS), normalize=False)
        den = cv2.boxFilter(gf, -1, (NB_CELLS, NB_CELLS), normalize=False)
        nb = num / np.maximum(den, 1e-6)[..., None]
        tone = nb + np.clip(med - nb, -TONE_DEV_MAX, TONE_DEV_MAX)
        grey = tone.mean(axis=2, keepdims=True)
        tone = grey + np.clip(tone - grey, -SAT_MAX, SAT_MAX)  # no hue, also after the neighbourhood
        self.conf = np.clip(tone, 0, 255).astype(np.uint8)
        self.conf_ok = good
        self._shown = None

    def patch(self, px: float, py: float, heading_deg: float) -> tuple[U8, np.ndarray]:
        """The remembered floor tone as a heading-aligned patch around the player (same frame as the projector's),
        interpolated from the coarse cells so that it reads as ground, not tiles."""
        ph, pw = _patch_shape()
        m = cv2.invertAffineTransform(_world_to_patch(px, py, heading_deg, self.ox, self.oy))
        if self._shown is None:
            okf = self.conf_ok.astype(np.float32)
            num = cv2.boxFilter(self.conf.astype(np.float32) * okf[..., None], -1, (3, 3), normalize=False)
            den = cv2.boxFilter(okf, -1, (3, 3), normalize=False)
            # every shown cell (and a one-cell rim, for a soft edge) carries its neighbourhood's mean: smooth ground
            shown = np.clip(num / np.maximum(den, 1e-6)[..., None], 0, 255).astype(np.uint8)
            self._shown = (shown, (den >= 3.0).astype(np.float32) * (okf + (1 - okf) * 0.6))
        shown, show_ok = self._shown
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        col = cv2.warpAffine(shown, m, (pw, ph), flags=flags, borderValue=0)
        ok = cv2.warpAffine(show_ok, m, (pw, ph), flags=flags, borderValue=0) > 0.5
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
    fv = h / 2.0 / math.tan(math.radians(VIEW_VFOV_DEG) / 2.0)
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
        self._remembered_t = -np.inf
        self._card: tuple | None = None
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

    def _upright_homography(
        self, w: int, h: int, dist_m: float = FLOOR_MAX_M, rect: tuple[float, float, float, float] | None = None
    ) -> tuple[np.ndarray, int]:
        """Picture -> view for an upright plane ``dist_m`` in front of the real camera (the far screen by default; the
        own-character card at ``cam.arm_m``, i.e. at the player's place)."""
        cam, pw, phh = self.cam, self.proj.w, self.proj.h
        f = _focal(cam, pw)
        p = math.radians(cam.pitch_deg)
        u0, v_top, u1, v_bot = rect if rect is not None else (0.0, 0.0, float(pw), float(self.proj.v_far))
        src = np.array([[u0, v_top], [u1, v_top], [u0, v_bot], [u1, v_bot]], np.float32)
        xc = (src[:, 0] - pw / 2.0) / f
        yc = (src[:, 1] - phh / 2.0) / f
        zcomp = -yc * math.sin(p) + math.cos(p)  # forward (horizontal) component of the ray
        s = dist_m / zcomp
        r = s * xc
        up = cam.height_m + s * (-yc * math.cos(p) - math.sin(p))
        fwd = dist_m - cam.arm_m
        u, v = _view_project(r, np.full(4, fwd), up, w, h)
        return cv2.getPerspectiveTransform(src, np.stack([u, v], 1).astype(np.float32)), int(math.ceil(v_bot))

    def _card_mask(self, ph: int, pw: int) -> np.ndarray:
        """The own-character box minus every other hidden box (HUD, names), with soft edges (~8 px at view size)."""
        if self._card is None or self._card[0] != (ph, pw):
            x0, y0, x1, _y1 = HIDDEN_BOXES[0]
            m = np.zeros((ph, pw), np.uint8)
            y0 = min(y0, CARD_TOP)
            m[int(y0 * ph) :, int(x0 * pw) : int(math.ceil(x1 * pw))] = 255
            m[usable_mask(ph, pw, HIDDEN_BOXES[1:]) == 0] = 0
            soft = cv2.blur(cv2.erode(m, np.ones((9, 9), np.uint8)), (CARD_FEATHER_PX, CARD_FEATHER_PX))
            self._card = ((ph, pw), soft, (x0 * pw, y0 * ph, x1 * pw, float(ph)))
        return self._card[1]

    def _draw_card(self, pic: U8, seen: U8, out: U8, w: int, h: int) -> None:
        """Contract rule 4 (changed 2026-12-17): the own-character box is drawn from the CURRENT frame only, as an
        upright card at the player's place - never into the floor, never remembered."""
        ph, pw = pic.shape[:2]
        soft = self._card_mask(ph, pw)
        alpha = (soft.astype(np.float32) * (seen > 0)) / 255.0
        hc, _ = self._upright_homography(w, h, self.cam.arm_m, self._card[2])
        col = cv2.warpPerspective(pic, hc, (w, h), flags=cv2.INTER_LINEAR)
        a = cv2.warpPerspective(alpha, hc, (w, h), flags=cv2.INTER_LINEAR)[..., None]
        np.copyto(out, (out * (1.0 - a) + col * a).astype(np.uint8))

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
            # pixels blacked out before us (names; the stored video's own mask) are unknown, never "black floor"
            gray = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)
            seen = cv2.erode(cv2.threshold(gray, 3, 255, cv2.THRESH_BINARY)[1], np.ones((5, 5), np.uint8))
            cur, ok = self.proj.patch(pic, seen)
            if remember and t_s - self._remembered_t >= SAMPLE_GAP_S / 2:  # the memory samples at 2/s anyway
                self._remembered_t = t_s
                self.memory.update(cur, ok, px, py, heading_deg, t_s, self.cam.arm_m)
            patch_col = patch_col.copy()
            patch_col[ok] = cur[ok]
            patch_ok = patch_ok | ok
        hf = self._floor_homography(w, h)
        flags = cv2.INTER_LINEAR
        # unknown floor carries the background colour, so ONE warp draws the floor and its empty parts
        patch_col = patch_col if patch_col.flags.writeable and pic is not None else patch_col.copy()
        patch_col[~patch_ok] = self.bg
        out = cv2.warpPerspective(
            patch_col, hf, (w, h), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=self.bg
        )
        if pic is not None:
            hu, v_bot = self._upright_homography(w, h)
            um = (self.proj.usable & (seen > 0)).astype(np.uint8) * 255
            um[v_bot:] = 0
            # only the rows the upright screen can reach (it stands above the floor limit)
            corners = cv2.perspectiveTransform(
                np.array([[[0, 0], [pic.shape[1], 0], [0, v_bot], [pic.shape[1], v_bot]]], np.float32), hu
            )[0]
            y1 = int(min(h, max(1, math.ceil(corners[:, 1].max()) + 1)))
            ucol = cv2.warpPerspective(pic, hu, (w, y1), flags=flags)
            uok = cv2.warpPerspective(um, hu, (w, y1), flags=cv2.INTER_NEAREST)
            cv2.copyTo(ucol, uok, out[:y1])
            if CARD:
                self._draw_card(pic, seen, out, w, h)
        u, v = self.player_px(w, h)
        rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        return ScanFrame(rgb, u / w, v / h, self.memory.cells, pic is not None)
