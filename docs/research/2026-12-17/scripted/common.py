"""Shared helpers for the m20/scripted research (docs/research/2026-12-17/scripted.md).

Data lives OUTSIDE the repository: ``SCRIPTED_SCRATCH`` (default: the lane's scratch folder) holds ``knowledge/`` (a
COPY of the owner's knowledge folder, no sound, no pictures); ``ODO_PAIRS`` points at the m20/odometry lane's per-
pair tables (read-only). Recordings are only READ. Run with the repository's ``uv run`` and ``PYTHONPATH=<this
folder>``."""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

LOCAL = Path(os.environ.get("LOCALAPPDATA", "C:/Users/wills/AppData/Local"))
SCRATCH = Path(os.environ.get("SCRIPTED_SCRATCH", LOCAL / "Temp/claude/s/936678127403/scratchpad/m20/scripted"))
KNOW = SCRATCH / "knowledge"
ODO_PAIRS = Path(os.environ.get("ODO_PAIRS", SCRATCH.parent / "odometry" / "pairs"))
RECS = LOCAL / "DeadByMapper" / "recordings"


def game_running() -> bool:
    out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, check=False).stdout
    return "deadbydaylight-win64" in out.lower()


def below_normal() -> None:
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)


def evidence(learner: str, session: str) -> list[dict]:
    p = KNOW / "evidence" / learner / f"{session}.json"
    if not p.exists():
        return []
    return json.loads(p.read_text(encoding="utf-8")).get("items", [])


def sessions_with(learner: str) -> list[str]:
    return sorted(p.stem for p in (KNOW / "evidence" / learner).glob("*.json"))


def trials(session: str) -> list[dict]:
    return [i for i in evidence("trial_timeline", session) if i.get("kind") == "trial"]


def timeline_in(session: str, a: int, b: int) -> list[dict]:
    out = []
    for i in evidence("trial_timeline", session):
        t = i.get("t_ns", i.get("t0_ns"))
        if t is not None and a <= int(t) <= b:
            out.append(i)
    return out


def meta(session: str) -> dict:
    p = RECS / session / "meta.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def has_video(session: str) -> bool:
    return any((RECS / session).glob("frames_*.mp4"))


def odo_pairs(session: str, trial: int) -> dict | None:
    p = ODO_PAIRS / f"{session}_t{trial:02d}.npz"
    if not p.exists():
        return None
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def md_table(head: list[str], rows: list[list]) -> str:
    def f(v):
        if isinstance(v, float):
            return "-" if not np.isfinite(v) else (f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}")
        return str(v)

    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(f(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)
