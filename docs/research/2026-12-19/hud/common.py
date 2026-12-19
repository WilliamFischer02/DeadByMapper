# ruff: noqa
# Research script of lane m22/hud (2026-12-19), from lane m21/hud (docs/research/2026-12-18/hud/). NOT app code.
"""Shared helpers for the HUD portrait-status measurement (docs/research/2026-12-18/hud.md).

Data lives OUTSIDE the repository: ``HUD_SCRATCH`` (default: the lane's scratch folder) holds ``user/knowledge`` (a COPY
of the owner's knowledge folder without sound and pictures), ``user/calibration`` (a copy) and every output. Recordings
are only READ, and only inside ``playback.safe_video_windows`` (the player's own trial picture). Portrait crops are kept
in scratch only (deleted at the end); the name column is never cropped (the portrait crop stops left of it) and is
blacked out again on every picture looked at.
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
SCRATCH = Path(os.environ.get("HUD_SCRATCH", LOCAL / "Temp/claude/s/936678127403/scratchpad/m22/hud"))
USER = Path(os.environ.get("DBM_USER_DIR", SCRATCH / "user"))
KNOW = USER / "knowledge"
RECS = LOCAL / "DeadByMapper" / "recordings"  # READ ONLY
ODO = SCRATCH.parent.parent / "m20" / "odometry" / "pairs"  # the odometry lane's per-trial health (read only)
OUT = SCRATCH / "out"

STARVED = {"2026-11-10_183932", "2026-11-10_224642", "2026-11-10_231840"}  # odometry.md: left out of everything
# The split of lane m21/compass (its held-out half was never read): same keyframed lists, same seed, same rule.
KEYED_DEV = ["2026-12-15_212701", "2026-12-16_103224", "2026-12-16_164926", "2026-12-16_225158", "2026-12-17_112007"]
KEYED_HELD = [
    "2026-12-15_221311",
    "2026-12-16_130138",
    "2026-12-16_222953",
    "2026-12-17_104951",
    "2026-12-17_113232",
    "2026-12-17_115841",
]
SPLIT_SEED = 20261218  # the compass split (sessions with a teammate hook cue)
SPLIT_SEED_REST = 20261219  # sessions the compass split did not hold (no teammate hook cue)
READ_S = 0.5  # the pipeline's portrait cadence (pipeline.py: >= 500 ms between reads)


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
    return False


def trial_list() -> list[dict]:
    """Every survivor trial of the copied timeline with its safe video windows, in_match spans and timeline items."""
    from deadbymapper.ui.playback import safe_video_windows

    out = []
    for s in sessions_with("trial_timeline"):
        items = [i for i in evidence("trial_timeline", s) if isinstance(i, dict)]
        for tr in (i for i in items if i.get("kind") == "trial"):
            if tr.get("role", "survivor") != "survivor":
                continue
            a, b = int(tr["start_ns"]), int(tr["end_ns"])
            win = safe_video_windows(items, a, b, samples=None)
            st = sorted(
                (int(i["t_ns"]), str(i["status"]), float(i.get("conf", 0)))
                for i in items
                if i.get("kind") == "status" and a - int(5e9) <= int(i.get("t_ns", 0)) <= b + int(30e9)
            )
            cues = sorted(
                (int(i["t_ns"]), str(i["cue"]), str(i.get("detail") or ""))
                for i in items
                if i.get("kind") == "cue" and a <= int(i.get("t_ns", 0)) <= b
            )
            states = sorted((int(i["t_ns"]), str(i["state"])) for i in items if i.get("kind") == "state")
            out.append(
                {
                    "session": s,
                    "trial": int(tr.get("index", 0)),
                    "map_id": tr.get("map_id"),
                    "outcome": tr.get("outcome", ""),
                    "start_ns": a,
                    "end_ns": b,
                    "windows": win,
                    "statuses": st,
                    "cues": cues,
                    "states": states,
                    "video": has_video(s),
                    "starved": starved(s, int(tr.get("index", 0))),
                    "machine": machine(s),
                }
            )
    return out


def in_windows(windows, t_ns: int) -> bool:
    return any(a <= t_ns <= b for a, b in windows)


def state_at(states: list, t_ns: int) -> str:
    cur = "unknown"
    for ts, st in states:
        if ts <= t_ns:
            cur = st
        else:
            break
    return cur


def session_settings(session: str) -> dict:
    from deadbymapper.learning.session import SessionData

    sd = SessionData(RECS / session)
    try:
        return dict(sd.game_settings)
    finally:
        sd.close()


def write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    tmp.replace(p)


def read_json(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# --- lane m22/hud (2026-12-19) -------------------------------------------------------------------------------------
# Development = every survivor trial recorded BEFORE 2026-12-18 (both halves of lane m21/hud: the held-out half is
# used up as a test set). The fresh test set = the six public survivor matches of 2026-12-19 (laptop, installed build,
# v6 reader live), scored ONCE under the stop rules committed before any reader output of them was computed.
# Sessions of 2026-12-18 are in neither set.
DEV_BEFORE = "2026-12-18"
NEW_SET = [
    "2026-12-19_022714",
    "2026-12-19_024729",
    "2026-12-19_030115",
    "2026-12-19_031406",
    "2026-12-19_032435",
    "2026-12-19_033908",
]


def group_sessions(group: str) -> set[str]:
    if group == "new":
        return set(NEW_SET)
    every = set(sessions_with("trial_timeline"))
    dev = {s for s in every if s[:10] < DEV_BEFORE}
    if group == "dev":
        return dev
    if group == "all":
        return dev | set(NEW_SET)
    return {group}  # one session by name
