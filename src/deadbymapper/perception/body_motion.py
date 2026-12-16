"""Is the player's body moving, and how? The picture as the judge of the keys.

    BodyMotionEstimator.update(frame, ts_ns, keys, status=..., interacting=...) -> BodyMotionSample | None

Dead reckoning moves the dot by keys x an assumed gait speed. Two things in that are lies the picture can
catch: a movement key held into a wall (no movement at all) and a speed that is not the keyed gait's
(sliding along a wall, slowed, a vault, a stagger). This module measures, per pair of analysed frames,
what the camera did once its ROTATION is taken out, and combines that with what the keys, the mouse and the
HUD already say:

* **moving / blocked / standing**: rotation-compensated parallax of the scenery beside the character, ground
  flow below it, and the radial expansion of the picture (``flow_features``). A camera that only rotates
  leaves almost no residual flow; walking leaves the ground streaming past. Keys held + a still scene =
  blocked. No keys = standing whatever the picture does (the camera orbits the character when the mouse
  moves; that parallax is not walking).
* **mode**: running / walking / crouching / crawling from the keys and the HUD status (downed), carried /
  hooked / interacting from the HUD - the picture does not re-decide what the HUD reads.
* **speed_factor**: the measured ground speed divided by the expected speed of the keyed gait, against a
  reference the estimator learns per trial from its own free runs (sprint held, picture moving): the ground
  flow's scale depends on the camera height and pitch, which are the same for every gait, so a ratio to the
  trial's own running speed is a speed ratio. ``None`` until the reference has enough evidence. **Off**
  (``SPEED_FACTOR_ENABLED``): on the owner's trials the proxy does not separate walking from running
  (docs/research/2026-12-16/odometry.md), so it publishes ``None`` until a better measurement passes.

All of it is the player's own screen and own input (docs/FAIR_PLAY.md). Pure numpy / OpenCV; tests draw their
own images. Cost: one Farneback flow at 160 px plus the band phase correlation (``motion_flow``), measured
in docs/research/2026-12-16/odometry.md.
"""

from __future__ import annotations

import enum
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from .motion_flow import HFOV_DEG, YAW_BAND, yaw_shift

WORK_W = 160
ASPECT_16_9 = 16.0 / 9.0

# Regions as fractions of the 16:9 TRIAL picture (x0, y0, x1, y1). At 16:10 the game letterboxes the trial
# picture to 16:9 (CLAUDE.md gotchas): ``trial_box`` crops it first, so these fractions hold at both setups.
CHARACTER_BOX = (0.34, 0.20, 0.66, 1.00)  # the own character (+ heart, skill check, progress label on it)
HUD_BOXES = (
    (0.00, 0.30, 0.13, 1.00),  # portraits, generator counter, items
    (0.80, 0.62, 1.00, 1.00),  # perks
    (0.00, 0.00, 1.00, 0.07),  # top bar (collapse timer), score events
    (0.88, 0.07, 1.00, 0.62),  # score / bonus pop-ups at the right edge
)
GROUND_BOXES = ((0.14, 0.62, 0.33, 0.95), (0.67, 0.62, 0.79, 0.95))  # beside the character's feet (left, right)
SIDE_BOXES = ((0.13, 0.07, 0.34, 0.58), (0.66, 0.07, 0.88, 0.58))  # scenery beside the character, above ground

TEXTURE_FULL = 6.0  # mean |Laplacian| above which the picture is fully trustworthy (motion_flow)
MAX_DT_S = 0.4


class BodyMode(enum.StrEnum):
    STANDING = "standing"  # no movement keys (the camera may turn)
    RUNNING = "running"
    WALKING = "walking"
    CROUCHING = "crouching"
    CRAWLING = "crawling"  # downed, keys held
    BLOCKED = "blocked"  # keys held, the scenery does not move (a wall, an animation lock)
    CARRIED = "carried"  # the killer moves the body
    HOOKED = "hooked"
    INTERACTING = "interacting"  # repairing, healing, ... (HUD progress label)
    UNKNOWN = "unknown"  # no usable picture


# expected speed of each keyed gait relative to running (data/game/movement.json: 4.0 / 2.26 / 1.13 m/s)
GAIT_REL = {BodyMode.RUNNING: 1.0, BodyMode.WALKING: 2.26 / 4.0, BodyMode.CROUCHING: 1.13 / 4.0}


@dataclass(frozen=True, slots=True)
class KeyState:
    """The movement keys the player holds (from the gated input snapshot) and the counted camera turn."""

    forward: bool = False
    back: bool = False
    left: bool = False
    right: bool = False
    sprint: bool = False
    crouch: bool = False
    turn_deg: float = 0.0  # counted mouse turn since the previous frame (0 when unknown)

    @property
    def moving(self) -> bool:
        return (self.forward != self.back) or (self.left != self.right)


@dataclass(frozen=True, slots=True)
class FlowFeatures:
    """One analysed frame pair. Rates are in cylinder pixels per second at ``WORK_W`` px."""

    dt_s: float
    yaw_deg: float  # camera yaw between the frames, clockwise positive; NaN = no clear peak
    yaw_resp: float
    resid: float  # median residual flow over the scenery (character + HUD masked)
    expansion: float  # mean radial residual, outward +
    ground_down: float  # mean downward residual of the ground beside the feet
    ground_mag: float  # median residual magnitude of the ground beside the feet
    side_mag: float  # median residual magnitude of the scenery beside the character
    texture: float
    vdiv: float = 0.0  # vertical divergence: residual flow away from the picture's middle row, mean (+ = forward)
    resid_v: float = 0.0  # median |vertical residual| (the camera's orbit around the character leaves ~0 here)
    resid_h: float = 0.0  # median |horizontal residual| (orbit parallax and strafing)

    def vector(self) -> np.ndarray:
        return np.array(
            [self.resid, abs(self.expansion), self.ground_mag, self.side_mag, abs(self.ground_down)], np.float64
        )


@dataclass(frozen=True, slots=True)
class BodyMotionSample:
    """What goes on the bus as the proposed ``BodyMotion`` event (see ``to_event_fields``)."""

    ts_ns: int
    mode: BodyMode
    moving: bool
    speed_factor: float | None  # measured / expected speed of the keyed gait; None = not measured
    confidence: float
    translating: float  # P(the body is translating) from the picture alone, 0..1
    features: FlowFeatures | None = None

    def to_event_fields(self) -> dict[str, object]:
        return {
            "ts_ns": self.ts_ns,
            "mode": str(self.mode),
            "moving": self.moving,
            "speed_factor": None if self.speed_factor is None else round(self.speed_factor, 3),
            "confidence": round(self.confidence, 3),
        }


def trial_box(h: int, w: int) -> tuple[int, int]:
    """Rows (r0, r1) of the 16:9 trial picture inside a frame of ``h`` x ``w`` (the whole frame at 16:9 and
    wider; the centred band at 16:10 / 4:3, where the game letterboxes the trial picture)."""
    if w / h >= ASPECT_16_9 - 0.02:
        return 0, h
    hh = round(w / ASPECT_16_9)
    r0 = (h - hh) // 2
    return r0, r0 + hh


def _logistic(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


class FlowGeometry:
    """Cylinder re-projection and region masks for one working size and field of view."""

    def __init__(self, h: int, w: int, hfov_deg: float) -> None:
        f = w / 2.0 / math.tan(math.radians(hfov_deg) / 2.0)
        self.focal = f
        phi_max = math.atan((w / 2.0 - 1.0) / f)
        wc = max(16, int(2 * phi_max * f))
        phi = np.linspace(-phi_max, phi_max, wc)
        rows = np.arange(h, dtype=np.float64) - (h - 1) / 2.0
        pp, yy = np.meshgrid(phi, rows)
        u = f * np.tan(pp)
        v = yy / np.cos(pp)
        self.mapx = (u + (w - 1) / 2.0).astype(np.float32)
        self.mapy = (v + (h - 1) / 2.0).astype(np.float32)
        valid = (self.mapy >= 0) & (self.mapy <= h - 1)
        xf, yf = self.mapx / (w - 1), self.mapy / (h - 1)

        def box(b: tuple[float, float, float, float]) -> np.ndarray:
            return (xf >= b[0]) & (xf <= b[2]) & (yf >= b[1]) & (yf <= b[3])

        masked = box(CHARACTER_BOX)
        for b in HUD_BOXES:
            masked |= box(b)
        self.keep = valid & ~masked
        self.ground = valid & (box(GROUND_BOXES[0]) | box(GROUND_BOXES[1])) & ~masked
        self.side = valid & (box(SIDE_BOXES[0]) | box(SIDE_BOXES[1])) & ~masked
        cy, cx = 0.55 * (h - 1), (wc - 1) / 2.0
        gy, gx = np.mgrid[0:h, 0:wc].astype(np.float32)
        dx, dy = gx - cx, gy - cy
        n = np.sqrt(dx * dx + dy * dy) + 1e-6
        self.rx, self.ry = (dx / n)[self.keep], (dy / n)[self.keep]
        self.vsign = np.sign(gy - cy)[self.keep]
        r0, r1 = int(YAW_BAND[0] * h), int(YAW_BAND[1] * h)
        self.band = (r0, max(r0 + 8, r1))
        self.shape = (h, w)

    def to_cylinder(self, gray: np.ndarray) -> np.ndarray:
        import cv2

        return cv2.remap(gray, self.mapx, self.mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def prepare_gray(frame: np.ndarray, width: int = WORK_W) -> np.ndarray:
    """BGR or grey frame (any size, letterboxed or not) -> the 16:9 trial picture, grey, ``width`` wide."""
    import cv2

    h0, w0 = frame.shape[:2]
    r0, r1 = trial_box(h0, w0)
    src = frame[r0:r1]
    if src.ndim == 3:
        src = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    h = max(16, round((r1 - r0) * width / w0))
    return cv2.resize(src, (width, h), interpolation=cv2.INTER_AREA)


def flow_features(geo: FlowGeometry, prev: np.ndarray, cur: np.ndarray, dt: float) -> FlowFeatures:
    """Rotation-compensated flow statistics of two cylinder frames ``dt`` seconds apart."""
    import cv2

    r0, r1 = geo.band
    sx, resp = yaw_shift(prev[r0:r1].astype(np.float32), cur[r0:r1].astype(np.float32))
    shift = sx if resp >= 0.1 else 0.0
    yaw_deg = -math.degrees(shift / geo.focal) if resp >= 0.5 else float("nan")
    hh, ww = cur.shape
    init = np.zeros((hh, ww, 2), np.float32)
    init[..., 0] = shift
    flow = cv2.calcOpticalFlowFarneback(prev, cur, init, 0.5, 3, 13, 2, 5, 1.1, cv2.OPTFLOW_USE_INITIAL_FLOW)
    fu, fv = flow[..., 0], flow[..., 1]
    u, v = fu[geo.keep], fv[geo.keep]
    mu, mv = float(np.median(u)), float(np.median(v))
    ru, rv = u - mu, v - mv
    resid = float(np.median(np.hypot(ru, rv))) / dt
    expansion = float(np.mean(ru * geo.rx + rv * geo.ry)) / dt
    gu, gv = fu[geo.ground] - mu, fv[geo.ground] - mv
    su, sv = fu[geo.side] - mu, fv[geo.side] - mv
    ground_down = float(np.mean(gv)) / dt if gv.size else 0.0
    ground_mag = float(np.median(np.hypot(gu, gv))) / dt if gu.size else 0.0
    side_mag = float(np.median(np.hypot(su, sv))) / dt if su.size else 0.0
    texture = float(np.mean(np.abs(cv2.Laplacian(cur, cv2.CV_32F))[geo.keep]))
    vdiv = float(np.mean(rv * geo.vsign)) / dt
    resid_v = float(np.median(np.abs(rv))) / dt
    resid_h = float(np.median(np.abs(ru))) / dt
    return FlowFeatures(
        dt, yaw_deg, float(resp), resid, expansion, ground_down, ground_mag, side_mag, texture, vdiv, resid_v, resid_h
    )


# ---------------------------------------------------------------------------------------------------------- model
# Logistic "the body is translating" on log1p features (``translating_features``). Fitted on the development
# sessions (keys held vs no keys, own status, no interaction); held-out numbers in the research note.
# 14 development trials (2026-11-09_222643, 225642 x2, 2026-11-10_155752, 2026-11-11_004523, 172957,
# 2026-12-14_164517 x2, 194422, 200702, 202803, 205553, 2026-12-15_192747, 201310), 35 068 frame pairs;
# reproduce with tools/bench_odometry.py fit.
TRANSLATING_W: tuple[float, ...] = (
    -0.030344, 0.42609, 0.38332, 1.4928, 0.78648, -0.46676, -0.86497, 1.8821, 0.87451,
    -0.46725, 5.1675, -0.075199, -0.91161, -2.0069, -0.32307, 0.44964, 0.4263, -4.9786,
)  # fmt: skip
TRANSLATING_MU: tuple[float, ...] = (
    2.4985, 2.0159, 2.6625, 2.4658, 1.866, 1.3918, 1.7252, 2.2251, 1.7539,
    2.4707, 1.1422, 0.80811, 1.1606, 1.1312, 0.71218, 0.56733, 0.82642, 1.0201,
)  # fmt: skip
TRANSLATING_SD: tuple[float, ...] = (
    1.1165, 1.0736, 1.204, 1.1283, 1.0583, 0.8397, 0.87746, 1.0647, 2.0552,
    0.38029, 1.4448, 1.0716, 1.4696, 1.4363, 0.95167, 0.79305, 1.09, 1.3033,
)  # fmt: skip
TRANSLATING_B = 2.2631

SMOOTH_TAU_S = 0.4  # time constant of the smoothed translating logit
KEY_SETTLE_S = 0.3  # keys must be held this long before "blocked" may be judged (start-up from standstill)
BLOCK_ON_P = 0.2  # smoothed P(translating) below this ...
BLOCK_ON_S = 0.8  # ... for this long with keys held = blocked
BLOCK_OFF_P = 0.5  # blocked ends when the smoothed P rises above this
MIN_QUALITY = 0.35  # below it (dark, fog, a wall filling the view) the picture does not judge
SPEED_REF_MIN = 40  # free-run samples before a speed reference exists
SPEED_REF_MAX = 900
SPEED_TURN_MAX_DPS = 20.0  # a speed sample needs a camera that is nearly still
SPEED_FACTOR_ENABLED = False  # held-out: walk / run ratio 0.87 measured for 0.565 expected - not a speed
FOREIGN = {"carried", "hooked", "dead", "escaped"}


def translating_features(f: FlowFeatures, turn_dps: float) -> np.ndarray:
    """Feature vector of the translating model: log1p of the flow statistics, the camera turn, and the
    interactions of the turn with the parallax terms (the camera's orbit around the character turns into
    parallax that grows with the turn rate)."""
    lt = math.log1p(abs(turn_dps))
    base = np.log1p(
        np.array(
            [
                f.resid,
                abs(f.expansion),
                f.ground_mag,
                f.side_mag,
                abs(f.ground_down),
                abs(f.vdiv),
                f.resid_v,
                f.resid_h,
            ],
            np.float64,
        )
    )
    return np.concatenate([base, [lt, math.log1p(f.texture)], base * lt / 5.0])


def translating_logit(f: FlowFeatures, turn_dps: float) -> float:
    if not TRANSLATING_W:
        return 0.0
    x = (translating_features(f, turn_dps) - np.asarray(TRANSLATING_MU)) / np.asarray(TRANSLATING_SD)
    return float(x @ np.asarray(TRANSLATING_W) + TRANSLATING_B)


def speed_proxy(f: FlowFeatures) -> float:
    """Picture speed of forward motion: the vertical divergence of the residual flow (the ground streaming
    down, the scenery above the horizon up), which the camera's orbit does not produce."""
    return max(f.vdiv, 0.0)


class BodyMotionEstimator:
    """Per analysed frame: the player's body motion, from the picture, the keys and the HUD status."""

    def __init__(self, hfov_deg: float = HFOV_DEG, *, width: int = WORK_W) -> None:
        self.hfov = float(hfov_deg)
        self.width = int(width)
        self._geo: FlowGeometry | None = None
        self._prev: np.ndarray | None = None
        self._prev_ts: int | None = None
        self._logit_s: float | None = None
        self._last_ts: int | None = None
        self._keys_since: int | None = None
        self._low_since: int | None = None
        self.blocked = False
        self._speed_s: float | None = None
        self._ref: deque[float] = deque(maxlen=SPEED_REF_MAX)
        self.last: BodyMotionSample | None = None

    def reset(self) -> None:
        """A new trial (or a jump in time): forget the frames, keep the trial's speed reference only if asked."""
        self._prev = self._prev_ts = None
        self._logit_s = self._last_ts = None
        self._keys_since = self._low_since = None
        self.blocked = False
        self._speed_s = None
        self._ref.clear()
        self.last = None

    @property
    def speed_reference(self) -> float | None:
        return float(np.median(self._ref)) if len(self._ref) >= SPEED_REF_MIN else None

    def update(
        self,
        frame: np.ndarray,
        ts_ns: int,
        keys: KeyState,
        *,
        status: str = "healthy",
        interacting: bool = False,
    ) -> BodyMotionSample | None:
        g = prepare_gray(frame, self.width)
        if self._geo is None or self._geo.shape != g.shape:
            self._geo = FlowGeometry(g.shape[0], g.shape[1], self.hfov)
            self._prev = None
        cyl = self._geo.to_cylinder(g)
        prev, prev_ts = self._prev, self._prev_ts
        self._prev, self._prev_ts = cyl, ts_ns
        if prev is None or prev_ts is None or not (0 < ts_ns - prev_ts <= int(MAX_DT_S * 1e9)):
            self._logit_s = None
            return None
        dt = (ts_ns - prev_ts) / 1e9
        f = flow_features(self._geo, prev, cyl, dt)
        return self.judge(f, ts_ns, keys, status=status, interacting=interacting)

    def judge(
        self,
        f: FlowFeatures,
        ts_ns: int,
        keys: KeyState,
        *,
        status: str = "healthy",
        interacting: bool = False,
    ) -> BodyMotionSample:
        """The decision on measured features (separate from ``update`` so that replays and tests can feed
        stored features)."""
        turn = (
            abs(keys.turn_deg) / f.dt_s
            if keys.turn_deg
            else (abs(f.yaw_deg) / f.dt_s if math.isfinite(f.yaw_deg) else 0.0)
        )
        quality = min(1.0, f.texture / TEXTURE_FULL)
        z = translating_logit(f, turn) * quality
        if self._logit_s is None or self._last_ts is None:
            self._logit_s = z
        else:
            a = 1.0 - math.exp(-max(ts_ns - self._last_ts, 0) / 1e9 / SMOOTH_TAU_S)
            self._logit_s += a * (z - self._logit_s)
        self._last_ts = ts_ns
        p = _logistic(self._logit_s)
        st = str(status)
        sample: BodyMotionSample
        if st in FOREIGN or interacting:
            self._keys_since = self._low_since = None
            self.blocked = False
            mode = {"carried": BodyMode.CARRIED, "hooked": BodyMode.HOOKED}.get(
                st, BodyMode.INTERACTING if interacting and st not in FOREIGN else BodyMode.UNKNOWN
            )
            moving = mode == BodyMode.CARRIED
            sample = BodyMotionSample(ts_ns, mode, moving, None, 0.9 if mode != BodyMode.UNKNOWN else 0.3, p, f)
        elif not keys.moving:
            self._keys_since = self._low_since = None
            self.blocked = False
            sample = BodyMotionSample(ts_ns, BodyMode.STANDING, False, 0.0, 0.95, p, f)
        else:
            if self._keys_since is None:
                self._keys_since = ts_ns
            settled = (ts_ns - self._keys_since) / 1e9 >= KEY_SETTLE_S
            judged = quality >= MIN_QUALITY and settled
            if judged and p < BLOCK_ON_P:
                if self._low_since is None:
                    self._low_since = ts_ns
                if (ts_ns - self._low_since) / 1e9 >= BLOCK_ON_S:
                    self.blocked = True
            else:
                self._low_since = None
                if self.blocked and (not judged or p > BLOCK_OFF_P):
                    self.blocked = False
            gait = (
                BodyMode.CRAWLING
                if st == "downed"
                else BodyMode.CROUCHING
                if keys.crouch
                else BodyMode.RUNNING
                if keys.sprint
                else BodyMode.WALKING
            )
            if self.blocked:
                sample = BodyMotionSample(ts_ns, BodyMode.BLOCKED, False, 0.0, round(quality * (1.0 - p), 3), p, f)
            else:
                factor = self._speed(f, ts_ns, keys, gait, turn, quality, p)
                conf = quality * (p if judged else 0.5)
                sample = BodyMotionSample(ts_ns, gait, True, factor, round(conf, 3), p, f)
        self.last = sample
        return sample

    def _speed(
        self, f: FlowFeatures, ts_ns: int, keys: KeyState, gait: BodyMode, turn: float, quality: float, p: float
    ) -> float | None:
        forward_only = keys.forward and not keys.back and not keys.left and not keys.right
        if not SPEED_FACTOR_ENABLED or not forward_only or gait not in GAIT_REL or quality < MIN_QUALITY:
            self._speed_s = None
            return None
        v = speed_proxy(f)
        self._speed_s = v if self._speed_s is None else self._speed_s + 0.3 * (v - self._speed_s)
        if gait == BodyMode.RUNNING and turn < SPEED_TURN_MAX_DPS and p > 0.8:
            self._ref.append(v)
        ref = self.speed_reference
        if ref is None or ref <= 1e-6:
            return None
        return float(min(3.0, self._speed_s / (ref * GAIT_REL[gait])))
