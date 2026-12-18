"""Exit-gate switch auras, research reader v2 (m21, scripted.md part B, second round). NOT app code.

v1 (``gates_common.py``) accepted a teammate's white shirt in 2 frames and white generator pistons in 5 (B2). v2 adds,
under the fair-play reviewer's conditions (scripted.md "B, second round"):

* a PEOPLE / OBJECT test: the switch aura is a filled, upright white BOX inside a ROUND dark vignette. A shirt, a
  piston or a person is an irregular white shape (low ``fill``), and what is around it is not a uniform ring (high
  ``ring_spread``: the darkness differs from one side to the other - vest, arm, background). Both must hold.
* time and camera gates are the caller's (only power .. +15 s, own trial, healthy / injured), and ``colour_ok`` keeps
  the reader off for any ``ColorBlindMode`` other than 0 or an unknown one.
* what leaves this module: per ACCEPTED icon (x, h) only; a rejected blob leaves nothing, not even its features
  (``read_frame`` returns the accepted list and a count per reason).
* a frame with more than two accepted icons is dropped whole (two gates exist).

``python gates_v2.py selftest`` draws a switch aura, a teammate in a white shirt with a dark vest, a yellow teammate
aura, a red killer aura and generator-like white bars, and checks that only the switch is accepted.
"""

from __future__ import annotations

import math
import sys

import cv2
import gates_common as v1
import numpy as np

FILL_MIN = 0.55  # v1: 0.5. Dev switches (n 970, b4_people.py): p1 0.556, p2 0.62
# the 9 v1 false accepts on development / no-power material: 0.506-0.529 and one 0.606
RING_SPREAD_MAX = 0.45  # dev switches: p50 0.14, p95 0.41, p98 0.49 (keeps ~96 %)
# the 9 false accepts: 0.33-0.79; the one with fill 0.606: 0.469
MAX_ICONS = 2  # per frame; more -> the frame is dropped


def colour_ok(game_settings: dict) -> bool:
    """The reader runs only at ColorBlindMode 0; unknown -> off."""
    v = str(game_settings.get("ColorBlindMode", "")).strip()
    return v == "0"


def ring_spread(img_bgr: np.ndarray, c: v1.Cand) -> float:
    """Spread of the ring's darkness between 8 sectors around the blob (the top sector, where the lamps are, left out),
    relative to the blob's brightness: a vignette is the same dark all round, a shirt's surroundings are not."""
    v = img_bgr.max(axis=2).astype(np.float32)
    H, W = v.shape
    D = max(c.w, c.h)
    R = int(math.ceil(0.85 * D)) + 1
    xa, xb = max(0, int(c.x) - R), min(W, int(c.x) + R + 1)
    ya, yb = max(0, int(c.y) - R), min(H, int(c.y) + R + 1)
    yy, xx = np.mgrid[ya:yb, xa:xb]
    d = np.hypot(xx - c.x, yy - c.y)
    ang = (np.degrees(np.arctan2(xx - c.x, c.y - yy)) + 360.0) % 360.0  # 0 = up, clockwise
    ring = (d >= 0.62 * D) & (d <= 0.85 * D)
    meds = []
    for k in range(8):
        lo, hi = 22.5 + 45 * k, 22.5 + 45 * (k + 1)
        if k == 7:
            continue  # 337.5 .. 22.5 is the top: lamps
        m = ring & (ang >= lo) & (ang < hi)
        vals = v[ya:yb, xa:xb][m]
        if vals.size >= 6:
            meds.append(float(np.median(vals)))
    if len(meds) < 5:
        return float("inf")  # cut by the picture's edge: no ring to judge
    return float((max(meds) - min(meds)) / max(1.0, c.white_v))


def judge(img_bgr: np.ndarray, c: v1.Cand) -> str:
    """'' when a v1-accepted blob also passes the v2 tests, else the reason."""
    if not c.ok:
        return c.why or "v1"
    if c.fill < FILL_MIN:
        return "not a box"
    if ring_spread(img_bgr, c) > RING_SPREAD_MAX:
        return "no round vignette"
    return ""


def read_frame(img: np.ndarray) -> tuple[list[tuple[float, int]], dict[str, int]]:
    """(accepted icons as (x, h) in px of the 1280-wide 16:9 picture, count per rejection reason). Nothing else."""
    box = v1.box16x9(img)
    acc: list[tuple[float, int]] = []
    why: dict[str, int] = {}
    for c in v1.candidates(box):
        r = judge(box, c)
        if r:
            key = r.split(",")[0]
            why[key] = why.get(key, 0) + 1
        else:
            acc.append((float(c.x), int(c.h)))
    if len(acc) > MAX_ICONS:
        why["too many icons"] = why.get("too many icons", 0) + len(acc)
        acc = []
    return acc, why


# ----------------------------------------------------------------------------------- drawn self-test
def _scene(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.integers(40, 110, (720, 1280, 3), np.uint8), (0, 0), 3)
    return img


def draw_switch(img: np.ndarray, cx: int, cy: int, h: int = 60) -> None:
    w = int(h * 0.75)
    cv2.circle(img, (cx, cy), int(h * 0.95), (25, 25, 25), -1)  # the vignette
    cv2.rectangle(img, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), (235, 235, 235), -1)
    for k in (-1, 0, 1):  # lamps on top
        cv2.circle(img, (cx + k * w // 4, cy - h // 2 - 4), 4, (40, 60, 240), -1)


def draw_teammate(img: np.ndarray, cx: int, cy: int, s: float = 1.0) -> None:
    """A standing person close to the camera: dark vest over a white shirt, dark trousers, skin head, a lamp-coloured
    detail (a red bandana) above the shirt."""
    sc = lambda v: int(v * s)  # noqa: E731
    cv2.ellipse(img, (cx, cy - sc(95)), (sc(18), sc(22)), 0, 0, 360, (120, 150, 200), -1)  # head
    cv2.rectangle(img, (cx - sc(12), cy - sc(76)), (cx + sc(12), cy - sc(70)), (40, 50, 230), -1)  # bandana
    pts = np.array([[cx - sc(40), cy - sc(70)], [cx + sc(40), cy - sc(70)], [cx + sc(30), cy + sc(40)],
                    [cx - sc(30), cy + sc(40)]], np.int32)  # fmt: skip
    cv2.fillPoly(img, [pts], (230, 232, 235))  # white shirt
    cv2.rectangle(img, (cx - sc(40), cy - sc(70)), (cx - sc(18), cy + sc(40)), (30, 30, 35), -1)  # vest, left
    cv2.rectangle(img, (cx + sc(18), cy - sc(70)), (cx + sc(40), cy + sc(40)), (30, 30, 35), -1)  # vest, right
    cv2.line(img, (cx - sc(45), cy - sc(60)), (cx - sc(70), cy + sc(10)), (120, 150, 200), sc(12))  # arm
    cv2.rectangle(img, (cx - sc(28), cy + sc(40)), (cx + sc(28), cy + sc(130)), (60, 50, 40), -1)  # trousers


def draw_aura_figure(img: np.ndarray, cx: int, cy: int, bgr: tuple[int, int, int]) -> None:
    cv2.ellipse(img, (cx, cy - 60), (12, 15), 0, 0, 360, bgr, -1)
    cv2.rectangle(img, (cx - 20, cy - 45), (cx + 20, cy + 30), bgr, -1)
    cv2.rectangle(img, (cx - 18, cy + 30), (cx + 18, cy + 90), bgr, -1)


def selftest() -> int:
    fails = []
    img = _scene(1)
    draw_switch(img, 300, 250)
    acc, _ = read_frame(img)
    if len(acc) != 1 or abs(acc[0][0] - 300) > 3:
        fails.append(f"switch alone: {acc}")
    cases = {
        "teammate in a white shirt": lambda im: draw_teammate(im, 1000, 330, 1.0),
        "teammate close up": lambda im: draw_teammate(im, 1000, 300, 1.6),
        "yellow teammate aura": lambda im: draw_aura_figure(im, 1050, 300, (40, 220, 240)),
        "red killer aura": lambda im: draw_aura_figure(im, 1100, 300, (30, 30, 230)),
        "white generator pistons": lambda im: [
            cv2.rectangle(im, (950 + 22 * k, 260), (962 + 22 * k, 330), (225, 225, 225), -1) for k in range(4)
        ],
    }
    for name, draw in cases.items():
        im = _scene(2)
        draw(im)
        acc, why = read_frame(im)
        if acc:
            fails.append(f"{name}: accepted {acc} ({why})")
        im2 = _scene(3)
        draw_switch(im2, 300, 250)
        draw(im2)
        acc2, why2 = read_frame(im2)
        if [round(a[0]) for a in acc2] != [300]:
            fails.append(f"{name} beside a switch: {acc2} ({why2})")
    im = _scene(4)
    for x, y in ((200, 250), (1000, 250), (640, 110)):  # the middle one above the own character's box
        draw_switch(im, x, y)
    acc, why = read_frame(im)
    if acc or not why.get("too many icons"):
        fails.append(f"three icons kept: {acc}")
    if colour_ok({"ColorBlindMode": "1"}) or colour_ok({}) or not colour_ok({"ColorBlindMode": "0"}):
        fails.append("colour gate")
    for f in fails:
        print("FAIL", f)
    print("selftest:", "ok" if not fails else f"{len(fails)} failures")
    return 1 if fails else 0


if __name__ == "__main__" and sys.argv[1:2] == ["selftest"]:
    sys.exit(selftest())
