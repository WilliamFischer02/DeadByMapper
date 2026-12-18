# ruff: noqa
# Research script of lane m21/compass (2026-12-18). NOT app code; nothing here is imported by src/.
"""Shared helpers for the hooked-teammate-aura compass research (docs/research/2026-12-18/compass.md).

Data lives OUTSIDE the repository: ``COMPASS_SCRATCH`` (default: the lane's scratch folder) holds ``user/knowledge``
(a COPY of the owner's knowledge folder without sound and pictures) and every output. Recordings are only READ, and
only inside ``playback.safe_video_windows`` (the player's own trial picture), name column blacked out again.
Run with the worktree's ``uv run`` and ``PYTHONPATH=<this folder>``; ``DBM_USER_DIR`` must point at the scratch copy.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

LOCAL = Path(os.environ.get("LOCALAPPDATA", "C:/Users/wills/AppData/Local"))
SCRATCH = Path(os.environ.get("COMPASS_SCRATCH", LOCAL / "Temp/claude/s/936678127403/scratchpad/m21/compass"))
USER = Path(os.environ.get("DBM_USER_DIR", SCRATCH / "user"))
KNOW = USER / "knowledge"
RECS = LOCAL / "DeadByMapper" / "recordings"  # READ ONLY
ODO = SCRATCH.parent.parent / "m20" / "odometry" / "pairs"  # the odometry lane's per-trial health (read only)
OUT = SCRATCH / "out"

MEASURED_FOV = {"desktop": 95.4, "laptop": 96.1}  # docs/research/2026-12-17/scripted.md A2 (RULES.md C)
OWN = ("healthy", "injured")
STARVED = {"2026-11-10_183932", "2026-11-10_224642", "2026-11-10_231840"}  # odometry.md: left out of everything

# The split (written into the note BEFORE any measurement). Keyframed trials: the odometry lane's split (Q4).
KEYED_DEV = ["2026-12-15_212701", "2026-12-16_103224", "2026-12-16_164926", "2026-12-16_225158", "2026-12-17_112007"]
KEYED_HELD = [
    "2026-12-15_221311",
    "2026-12-16_130138",
    "2026-12-16_222953",
    "2026-12-17_104951",
    "2026-12-17_113232",
    "2026-12-17_115841",
]
SPLIT_SEED = 20261218


def gate() -> None:
    """RULES.md B: the game check is a gate at the start of every command that decodes."""
    out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, check=False).stdout
    if "deadbydaylight-win64" in out.lower():
        print("GAME", flush=True)
        sys.exit(9)


def below_normal() -> None:
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    import cv2

    cv2.setNumThreads(2)


def machine(session: str) -> str:
    return "laptop" if session.startswith("2026-12") else "desktop"


def hfov(session: str) -> float:
    return MEASURED_FOV[machine(session)]


@lru_cache(maxsize=256)
def evidence(learner: str, session: str) -> tuple:
    p = KNOW / "evidence" / learner / f"{session}.json"
    if not p.exists():
        return ()
    return tuple(json.loads(p.read_text(encoding="utf-8")).get("items", []))


def sessions_with(learner: str) -> list[str]:
    return sorted(p.stem for p in (KNOW / "evidence" / learner).glob("*.json"))


def has_video(session: str) -> bool:
    return any((RECS / session).glob("frames_*.mp4"))


def starved(session: str, trial: int) -> bool:
    if session in STARVED:
        return True
    p = ODO / f"{session}_t{trial:02d}.json"
    if p.exists():
        try:
            return float(json.loads(p.read_text(encoding="utf-8")).get("starved_frac") or 0.0) > 0.1
        except ValueError:
            return True
    return False  # not in the odometry table (newer session): judged from the frame rate in the span scan


def trial_list() -> list[dict]:
    """Every survivor trial of the copied timeline with its safe video windows, own statuses and teammate hook cues."""
    from deadbymapper.ui.playback import safe_video_windows

    out = []
    for s in sessions_with("trial_timeline"):
        items = [i for i in evidence("trial_timeline", s) if isinstance(i, dict)]
        for tr in (i for i in items if i.get("kind") == "trial"):
            if tr.get("role", "survivor") != "survivor":
                continue
            a, b = int(tr["start_ns"]), int(tr["end_ns"])
            win = safe_video_windows(items, a, b, samples=None)  # samples=None: after an Esc menu it stays CLOSED
            st = sorted(
                (int(i["t_ns"]), str(i["status"]))
                for i in items
                if i.get("kind") == "status" and a - int(5e9) <= int(i.get("t_ns", 0)) <= b
            )
            hooks = []
            for i in items:
                if i.get("kind") == "cue" and i.get("cue") == "survivor_hooked" and a <= int(i["t_ns"]) <= b:
                    d = str(i.get("detail") or "")
                    hooks.append(
                        {
                            "t_ns": int(i["t_ns"]),
                            "slot": int(d.split()[-1]) if d.startswith("slot") else None,
                            "source": i.get("source", ""),
                        }
                    )
            inter = [
                (int(i["t0_ns"]), int(i["t1_ns"]), i.get("what"))
                for i in items
                if i.get("kind") == "interaction" and a <= int(i["t0_ns"]) <= b
            ]
            out.append(
                {
                    "session": s,
                    "trial": int(tr.get("index", 0)),
                    "map_id": tr.get("map_id"),
                    "start_ns": a,
                    "end_ns": b,
                    "windows": win,
                    "statuses": st,
                    "hooks": sorted(hooks, key=lambda h: h["t_ns"]),
                    "inter": inter,
                    "video": has_video(s),
                    "starved": starved(s, int(tr.get("index", 0))),
                }
            )
    return out


def own_status_at(statuses: list, t_ns: int) -> str:
    cur = "unknown"
    for ts, st in statuses:
        if ts <= t_ns:
            cur = st
        else:
            break
    return cur


def in_windows(windows, t_ns: int) -> bool:
    return any(a <= t_ns <= b for a, b in windows)


def hud_scale_of(session: str) -> float:
    from deadbymapper.gamelink.game_config import hud_scale
    from deadbymapper.learning.session import SessionData

    try:
        return float(hud_scale(SessionData(RECS / session).game_settings) or 1.0)
    except Exception:
        return 1.0


def box16x9(img: np.ndarray, width: int = 1280) -> np.ndarray:
    """The game's own 16:9 trial picture (16:10 frames carry the game's letterbox), at ``width``."""
    import cv2

    h, w = img.shape[:2]
    if w / h < 16 / 9 - 0.02:
        hh = round(w * 9 / 16)
        r0 = (h - hh) // 2
        img = img[r0 : r0 + hh]
    if img.shape[1] != width:
        img = cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA)
    return img


def mask_names(box: np.ndarray, hud: float) -> np.ndarray:
    """Black out the HUD name column again (R4), on the 16:9 box (the trial HUD at 16:10 is the 16:9 'box' model)."""
    from deadbymapper.ui.playback import blacken, name_mask_rects

    h, w = box.shape[:2]
    rects = name_mask_rects(w, h, (hud,))
    if not rects:
        box[:] = 0  # fails closed
        return box
    return blacken(box, rects)


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    tmp.replace(p)


def read_json(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def wrap(a):
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0


def rel_bearing(x_px: float, width: int, fov_deg: float) -> float:
    """Horizontal bearing (deg, + = right) of a picture column through a pinhole of horizontal FOV ``fov_deg``."""
    u = (2.0 * x_px / width) - 1.0
    return float(np.degrees(np.arctan(u * np.tan(np.radians(fov_deg) / 2.0))))
