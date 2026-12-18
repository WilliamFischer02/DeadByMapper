"""picture_fov (vision): the trial picture's real horizontal field of view per setup, measured in the opening swing.

Why: the ini's ``FieldOfView`` is not what the laptop draws. At ``FieldOfView=87`` on 2560x1600 the 16:9 trial picture
is
about 96 deg wide (docs/research/2026-12-17/scripted.md, A2: 96.1 deg over 50 trials, and 94.1 deg from the player's own
turns), so a conversion of laptop pixels to degrees with the ini value may be about 10 % off. The desktop measured 95.4
at an ini value of 95. (The second round found those medians move by several degrees with the pair rule: Status.)

How (pure functions below, tested on drawn frames): every trial that BEGINS ON SCREEN starts with the game's scripted
camera swing (about 160 deg in 5.9 s, the same in every trial; the player's mouse does not move it). A camera that turns
about its centre maps far scenery by H = K R K^-1; with the principal point at the picture's centre, a turn about the
vertical axis gives f = sqrt(-H[0,2] / H[2,0]) whatever the angle. Per frame pair (3, 5 and 8 frames apart, 0.8-5.8 s
after the trial's first frame) the RANSAC homography of matched points outside the own character, the title, the
HUD corners and the black name column gives one focal length, kept only when

* the pair turned at least ``MIN_TURN_DEG``,
* the homography is a pure ROTATION at that focal length (Kabsch fit of the matched bearings: median residual at most
  ``MAX_ROT_RESID_PX``) - the camera orbits the character, and a wall a metre away moves like a translation, not a turn
  (that is how a near wall made the research measure read "standing still"); the learner's own evidence, no label.

A trial gives a value when at least ``MIN_PAIRS`` pairs passed; its spread (IQR) is kept with it. Nothing of the picture
is kept: per trial the focal length, the field of view, the pair counts and the frame window used.

``aggregate`` pools trials per SETUP: the session's own recorded settings (resolution, ini ``FieldOfView``; HUD scale
does not move the camera and is left out of the key - a key that records less pools ONE WAY into fuller keys, as
mouse_yaw does). A setup's value is the median of its trials with a robust standard error (the uncertainty of the value
handed out) and the trial-to-trial spread; it is ``published`` only with at least ``MIN_TRIALS`` trials, a standard
error
of at most ``MAX_SIGMA_DEG`` and a value inside ``FOV_PLAUSIBLE``. Otherwise the app keeps the ini value and the
section says so (``learned_fov`` returns None).

Status: UNREGISTERED - see the note at ``LEARNERS``. The pure functions stay for the research and the next attempt
(an orbit model with depth, or far points only).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ...gamelink.game_config import field_of_view
from ..learner import LearnerContext, breathe
from ..session import SessionData

NAME = "picture_fov"

WINDOW_S = (0.8, 5.8)  # inside the swing on every recorded trial (it runs ~0.5-6.35 s after the cut)
GAPS = (3, 5, 8)  # frames between the two pictures of a pair (15 fps: about 6-30 deg of swing)
WORK_W = 1280  # the analysis width; the focal length is in pixels of this width
N_FEATURES = 2000
RATIO = 0.7
MIN_MATCHES = 30
RANSAC_PX = 1.5
MIN_INLIERS = 20
MIN_TURN_DEG = 5.0  # a smaller turn does not separate H[0,2] from noise
MAX_ROT_RESID_PX = 1.0  # median rotation-only residual of the inliers (the homography's own threshold is 1.5 px)
MIN_PAIRS = 30  # pairs per trial before it gives a value (A2: "n >= 30")
FOV_PAIR_RANGE = (40.0, 150.0)  # a single pair outside this is a failed fit, not a measurement

MIN_TRIALS = 5  # trials of one setup before its value is published (fixed before the reproduction run)
MAX_SIGMA_DEG = 1.5  # standard error of a published value
SIGMA_FLOOR_DEG = 0.5  # no number of trials pins the value better than this
FOV_PLAUSIBLE = (70.0, 120.0)  # horizontal degrees of a 16:9 picture that a player can set up
MIN_FRAME_SHARE = 0.6  # of the recorded frame rate inside the window: fewer means a starved recording (no value)
START_TOL_NS = 500_000_000  # the trial's start must be an "intro" screen reading (the trial began on screen)

# The own character, the map title, the HUD corners (fractions of the 16:9 trial picture; scripted.md A1).
MASK_BOXES = (
    (0.36, 0.12, 0.64, 1.0),
    (0.0, 0.72, 0.45, 1.0),
    (0.78, 0.0, 1.0, 0.12),
    (0.0, 0.0, 0.14, 1.0),
    (0.80, 0.72, 1.0, 1.0),
)
CHECK_EVERY = 10  # frames between two checkpoints


# ----------------------------------------------------------------------------------------- pure geometry
def fov_of_focal(f: float, w: int = WORK_W) -> float:
    return 2.0 * math.degrees(math.atan(w / 2.0 / f))


def focal_of_fov(fov_deg: float, w: int = WORK_W) -> float:
    return w / 2.0 / math.tan(math.radians(fov_deg) / 2.0)


def box_rows(h: int, w: int) -> tuple[int, int]:
    """Rows of the 16:9 trial picture inside a frame (the game letterboxes it at 16:10)."""
    if w / h >= 16 / 9 - 0.02:
        return 0, h
    hh = round(w * 9 / 16)
    r0 = (h - hh) // 2
    return r0, r0 + hh


def prepare(img: np.ndarray) -> np.ndarray:
    """A BGR or grey frame -> the grey 16:9 trial picture at ``WORK_W``."""
    import cv2

    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    r0, r1 = box_rows(*g.shape[:2])
    g = g[r0:r1]
    if g.shape[1] != WORK_W:
        g = cv2.resize(g, (WORK_W, round(g.shape[0] * WORK_W / g.shape[1])), interpolation=cv2.INTER_AREA)
    return g


def feature_mask(gray: np.ndarray) -> np.ndarray:
    import cv2

    h, w = gray.shape
    m = np.full((h, w), 255, np.uint8)
    for x0, y0, x1, y1 in MASK_BOXES:
        m[int(y0 * h) : int(y1 * h), int(x0 * w) : int(x1 * w)] = 0
    black = cv2.dilate((gray <= 2).astype(np.uint8), np.ones((15, 15), np.uint8))  # the stored name column
    m[black > 0] = 0
    return m


def rotation_residual_px(p0: np.ndarray, p1: np.ndarray, f: float) -> tuple[float, float]:
    """Best pure rotation between the bearings of centred points at focal length ``f`` (Kabsch): its median residual in
    pixels and its angle in degrees."""
    b0 = np.column_stack([p0 / f, np.ones(len(p0))])
    b1 = np.column_stack([p1 / f, np.ones(len(p1))])
    b0 /= np.linalg.norm(b0, axis=1, keepdims=True)
    b1 /= np.linalg.norm(b1, axis=1, keepdims=True)
    u, _s, vt = np.linalg.svd(b1.T @ b0)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, 1.0, d]) @ vt
    q = b0 @ r.T
    ang = np.arctan2(np.linalg.norm(np.cross(q, b1), axis=1), np.sum(q * b1, axis=1))
    turn = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(r)) - 1.0) / 2.0))))
    return float(np.median(ang) * f), turn


def pair_focal(p0: np.ndarray, p1: np.ndarray, detail: list | None = None) -> tuple[float | None, str]:
    """One focal length (pixels at ``WORK_W``) from matched, CENTRED points of two frames, or (None, why not).
    ``detail`` (diagnostics only) gets (focal, rotation residual px, turn deg) of every pair that came that far."""
    import cv2

    if len(p0) < MIN_MATCHES:
        return None, "matches"
    hmat, inl = cv2.findHomography(p0.astype(np.float32), p1.astype(np.float32), cv2.RANSAC, RANSAC_PX)
    if hmat is None or inl is None or int(inl.sum()) < MIN_INLIERS or abs(hmat[2, 2]) < 1e-9:
        return None, "homography"
    hmat = hmat / hmat[2, 2]
    if hmat[2, 0] == 0 or -hmat[0, 2] / hmat[2, 0] <= 0:
        return None, "not a turn"
    f = math.sqrt(-hmat[0, 2] / hmat[2, 0])
    fov = fov_of_focal(f)
    if not FOV_PAIR_RANGE[0] <= fov <= FOV_PAIR_RANGE[1]:
        return None, "range"
    sel = inl.ravel() > 0
    resid, turn = rotation_residual_px(p0[sel].astype(np.float64), p1[sel].astype(np.float64), f)
    if detail is not None:
        detail.append((f, resid, turn))
    if turn < MIN_TURN_DEG:
        return None, "small turn"
    if resid > MAX_ROT_RESID_PX:
        return None, "not a pure turn"
    return f, "ok"


def focal_from_frames(frames: list[np.ndarray], checkpoint: Any = None, detail: list | None = None) -> dict[str, Any]:
    """Per-pair focal lengths from a run of consecutive frames (any size; BGR or grey). Returns counts per reason, the
    accepted focal lengths and, with at least ``MIN_PAIRS`` of them, the trial's value."""
    import cv2

    sift = cv2.SIFT_create(nfeatures=N_FEATURES)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    feats = []
    centre = None
    for n, img in enumerate(frames):
        if checkpoint is not None and n % CHECK_EVERY == 0:
            checkpoint()
        g = prepare(img)
        if centre is None:
            centre = np.array([(g.shape[1] - 1) / 2.0, (g.shape[0] - 1) / 2.0])
        feats.append(sift.detectAndCompute(g, feature_mask(g)))
    reasons: dict[str, int] = {}
    fs: list[float] = []
    for gap in GAPS:
        for i in range(len(feats) - gap):
            if checkpoint is not None and i % CHECK_EVERY == 0:
                checkpoint()
            (k0, d0), (k1, d1) = feats[i], feats[i + gap]
            if d0 is None or d1 is None or len(k0) < MIN_MATCHES or len(k1) < MIN_MATCHES:
                reasons["features"] = reasons.get("features", 0) + 1
                continue
            good = [
                a for a, b in (m for m in bf.knnMatch(d0, d1, k=2) if len(m) == 2) if a.distance < RATIO * b.distance
            ]
            p0 = np.array([k0[q.queryIdx].pt for q in good], np.float64).reshape(-1, 2) - centre
            p1 = np.array([k1[q.trainIdx].pt for q in good], np.float64).reshape(-1, 2) - centre
            f, why = pair_focal(p0, p1, detail)
            reasons[why] = reasons.get(why, 0) + 1
            if f is not None:
                fs.append(f)
    out: dict[str, Any] = {"pairs": int(sum(reasons.values())), "accepted": len(fs), "reasons": reasons}
    if len(fs) >= MIN_PAIRS:
        f = float(np.median(fs))
        q25, q75 = (float(v) for v in np.percentile(fs, [25, 75]))
        out.update(
            focal_px=round(f, 2),
            fov_deg=round(fov_of_focal(f), 3),
            fov_iqr_deg=round(fov_of_focal(q25) - fov_of_focal(q75), 3),
        )
    return out


# ----------------------------------------------------------------------------------------- setups
def setup_fields(game_settings: dict[str, str]) -> dict[str, str]:
    fov = field_of_view(game_settings)
    x, y = game_settings.get("ResolutionSizeX"), game_settings.get("ResolutionSizeY")
    res = f"{int(x)}x{int(y)}" if str(x).isdigit() and str(y).isdigit() else "?"
    return {"FieldOfView": f"{fov:g}" if fov is not None else "?", "Resolution": res}


def setup_key(game_settings: dict[str, str]) -> str:
    f = setup_fields(game_settings)
    return f"FieldOfView={f['FieldOfView']}|Resolution={f['Resolution']}"


def parse_setup_key(key: str) -> dict[str, str] | None:
    try:
        out = dict(part.split("=", 1) for part in key.split("|"))
    except ValueError:
        return None
    return out if set(out) == {"FieldOfView", "Resolution"} else None


def pools_into(src_key: str, dst_key: str) -> bool:
    """A trial filed under ``src_key`` counts for ``dst_key``: the same key, or one that records LESS ("?" where the
    other has a value, equal elsewhere). One way only."""
    if src_key == dst_key:
        return True
    src, dst = parse_setup_key(src_key), parse_setup_key(dst_key)
    if src is None or dst is None:
        return False
    return all(src[k] in (dst[k], "?") for k in src) and "?" not in dst.values()


def combine(values: list[float]) -> dict[str, Any]:
    """Median of a setup's trial values, its robust standard error (floored) and the trial-to-trial spread."""
    v = np.sort(np.asarray(values, float))
    med = float(np.median(v))
    spread = float(np.median(np.abs(v - med)) * 1.4826) if len(v) > 1 else float("nan")
    se = 1.2533 * spread / math.sqrt(len(v)) if len(v) >= 3 and spread > 0 else float("inf")
    return {
        "fov_deg": round(med, 2),
        "sigma_deg": round(max(SIGMA_FLOOR_DEG, se), 2) if math.isfinite(se) else None,
        "trial_sd_deg": round(spread, 2) if math.isfinite(spread) else None,
        "trials": len(v),
    }


def aggregate_fov(evidence: list[dict[str, Any]]) -> dict[str, Any]:
    trials = [e for e in evidence if e.get("kind") == "fov" and isinstance(e.get("fov_deg"), int | float)]
    keys = sorted({str(e.get("setup", "")) for e in trials})
    by_setup: dict[str, Any] = {}
    for key in keys:
        if parse_setup_key(key) is None or "?" in (parse_setup_key(key) or {}).values():
            continue  # a key that records less never gets its own entry: it only feeds fuller keys
        vals = [float(e["fov_deg"]) for e in trials if pools_into(str(e.get("setup", "")), key)]
        entry = combine(vals)
        ini = parse_setup_key(key)["FieldOfView"]  # type: ignore[index]
        entry["ini_fov_deg"] = float(ini) if ini != "?" else None
        reasons = []
        if entry["trials"] < MIN_TRIALS:
            reasons.append(f"{entry['trials']} of {MIN_TRIALS} trials")
        if entry["sigma_deg"] is None or entry["sigma_deg"] > MAX_SIGMA_DEG:
            reasons.append("too uncertain")
        if not FOV_PLAUSIBLE[0] <= entry["fov_deg"] <= FOV_PLAUSIBLE[1]:
            reasons.append("implausible")
        entry["published"] = not reasons
        entry["why_not"] = ", ".join(reasons)
        by_setup[key] = entry
        breathe()
    return {
        "by_setup": by_setup,
        "trials": len(trials),
        "min_trials": MIN_TRIALS,
        "note": "the ini FieldOfView is used where no setup is published",
    }


def learned_fov(knowledge: dict[str, Any], game_settings: dict[str, str]) -> tuple[float, float] | None:
    """(horizontal field of view of the 16:9 trial picture, its 1-sigma) for these game settings, or None: then the
    caller keeps the ini value. Never an unpublished or implausible entry."""
    entry = (knowledge.get("by_setup") or {}).get(setup_key(game_settings))
    if not isinstance(entry, dict) or not entry.get("published"):
        return None
    fov, sig = entry.get("fov_deg"), entry.get("sigma_deg")
    if not isinstance(fov, int | float) or not FOV_PLAUSIBLE[0] <= float(fov) <= FOV_PLAUSIBLE[1]:
        return None
    if not isinstance(sig, int | float) or not 0.0 < float(sig) <= MAX_SIGMA_DEG:
        return None
    return float(fov), float(sig)


# ----------------------------------------------------------------------------------------- the learner
def swing_starts(timeline: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """(trial index, start_ns) of survivor trials that began ON SCREEN: an "intro" reading at the trial's start, after a
    loading screen (straight from the scoreboard is spectating somebody else's camera)."""
    states = sorted((int(i["t_ns"]), str(i.get("state"))) for i in timeline if i.get("kind") == "state")
    out = []
    for it in timeline:
        if it.get("kind") != "trial" or it.get("role", "survivor") != "survivor":
            continue
        a = int(it["start_ns"])
        intro = any(s == "intro" and abs(t - a) <= START_TOL_NS for t, s in states)
        before = [s for t, s in states if t < a - START_TOL_NS]
        if intro and before and before[-1] in ("loading", "lobby"):
            out.append((int(it.get("index", len(out))), a))
    return out


class PictureFovLearner:
    name = NAME
    title = "Field of view of the picture"
    version = 1
    requires: tuple[str, ...] = ("trial_timeline",)
    needs_media = True

    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        if not session.has_video:
            return []
        import cv2

        cv2.setNumThreads(1)
        setup = setup_key(session.game_settings)
        items: list[dict[str, Any]] = []
        for index, a in swing_starts(ctx.evidence_of("trial_timeline")):
            lo, hi = a + int(WINDOW_S[0] * 1e9), a + int(WINDOW_S[1] * 1e9)
            frames: list[np.ndarray] = []
            times: list[int] = []
            for n, (ts, img) in enumerate(session.iter_frames(lo, hi)):
                if n % CHECK_EVERY == 0:
                    ctx.checkpoint()
                frames.append(img)
                times.append(ts)
            session.close()
            fps = float((session.meta.get("media") or {}).get("video_fps") or 15.0)
            if len(frames) < MIN_FRAME_SHARE * fps * (WINDOW_S[1] - WINDOW_S[0]):
                res: dict[str, Any] = {"pairs": 0, "accepted": 0, "reasons": {"starved": 1}}
            else:
                res = focal_from_frames(frames, ctx.checkpoint)
            frames.clear()
            item: dict[str, Any] = {
                "kind": "fov" if "fov_deg" in res else "none",
                "trial": index,
                "start_ns": a,
                "setup": setup,
                "ini_fov_deg": field_of_view(session.game_settings),
                "frames": len(times),
                "window_ns": [times[0] - a, times[-1] - a] if times else None,
                **res,
            }
            items.append(item)
        return items

    def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
        return aggregate_fov(evidence)

    def evaluate(self, evidence: list[dict[str, Any]], knowledge: dict[str, Any]) -> dict[str, float]:
        """Leave one SESSION out: each session's trials against the value its setup gets from all other sessions."""
        trials = [e for e in evidence if e.get("kind") == "fov" and isinstance(e.get("fov_deg"), int | float)]
        sessions = sorted({str(e.get("_session", "")) for e in trials})
        errs: list[float] = []
        inside = 0
        for s in sessions:
            rest = aggregate_fov([e for e in trials if str(e.get("_session", "")) != s])["by_setup"]
            for e in trials:
                if str(e.get("_session", "")) != s:
                    continue
                entry = rest.get(str(e.get("setup", "")))
                if not entry or not entry.get("published"):
                    continue
                err = float(e["fov_deg"]) - float(entry["fov_deg"])
                errs.append(abs(err))
                sd = entry.get("trial_sd_deg") or 0.0
                inside += int(abs(err) <= 2.0 * math.hypot(float(sd), float(entry["sigma_deg"])))
            breathe()
        pub = [v for v in (knowledge.get("by_setup") or {}).values() if v.get("published")]
        return {
            "setups_published": float(len(pub)),
            "trials": float(len(trials)),
            "loso_n": float(len(errs)),
            "loso_median_abs_err_deg": float(np.median(errs)) if errs else float("nan"),
            "loso_within_2sd": float(inside / len(errs)) if errs else float("nan"),
        }

    def describe(self, knowledge: dict[str, Any]) -> list[str]:
        lines = []
        for key, e in sorted((knowledge.get("by_setup") or {}).items()):
            f = parse_setup_key(key) or {}
            what = f"{f.get('Resolution', '?')}, game setting {f.get('FieldOfView', '?')}"
            if e.get("published"):
                lines.append(
                    f"Picture {e['fov_deg']:.1f} deg wide +- {e['sigma_deg']:.1f} ({what}; {e['trials']} trials)"
                )
            else:
                lines.append(f"Picture width not learned yet ({what}: {e.get('why_not')}); using the game setting")
        return lines

    def level(self, knowledge: dict[str, Any]) -> float:
        pub = [v for v in (knowledge.get("by_setup") or {}).values() if v.get("published")]
        return 1.0 if pub else min(1.0, int(knowledge.get("trials", 0)) / (2.0 * MIN_TRIALS))


# UNREGISTERED (m21, scripted.md "A2, second round"): reproduced through this learner on the 58 measured trials, one
# trial's value spreads 89-117 deg and a setup's value moves with the pair rule (laptop: 93.4 / 94.7 / 95.4 / 96.8 /
# 98.2 / 98.5 deg at residual gates 0.75 / 1 / 1.25 / 1.5 / 2 px / off; desktop: 90.3-95.8 at an ini value of 95). A
# scene at one middle distance passes the rotation check and reads too wide (drawn: 10 m -> 102.6 at a true 96), so
# the formal sigma (1.1-1.8 deg) is not the error. Not a number to steer the app with.
LEARNERS: list[PictureFovLearner] = []
