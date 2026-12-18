"""Shared loading for the m20/odometry analyses (docs/research/2026-12-17/odometry.md).

Data lives OUTSIDE the repository: set ``ODO_SCRATCH`` to a folder holding ``pairs/`` (written by extract_pairs.py) and
``user/knowledge/`` (a COPY of the owner's knowledge folder). Run with the repository's ``uv run`` and
``PYTHONPATH=<this folder>``.
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")

import json  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

SCRATCH = Path(os.environ.get("ODO_SCRATCH", Path(__file__).resolve().parent.parent))
PAIRS = SCRATCH / "pairs"
KNOW = SCRATCH / "user" / "knowledge"

F_MOVE, F_STRAFE, F_FWD, F_SPRINT, F_CROUCH, F_M1, F_NOCTL = 1, 2, 4, 8, 16, 32, 64
OWN_STATUS = (0, 1, 9)


@dataclass
class Trial:
    name: str
    ctx: dict
    z: dict

    @property
    def session(self) -> str:
        return self.ctx["session"]

    @property
    def machine(self) -> str:
        return "desktop" if float(self.ctx.get("hfov") or 95) >= 94 else "laptop"

    @property
    def day(self) -> str:
        return self.session[:10]

    def own(self) -> np.ndarray:
        z = self.z
        return (
            (z["foreign"] == 0)
            & (z["starved"] == 0)
            & (z["stalled"] == 0)
            & ((z["flags"] & F_NOCTL) == 0)
            & np.isin(z["status"], OWN_STATUS)
        )


def load_trials(skip_starved: bool = True, max_starved: float = 0.1) -> list[Trial]:
    out = []
    for p in sorted(PAIRS.glob("*_t??.npz")):
        ctx = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        if skip_starved and float(ctx.get("starved_frac") or 0.0) > max_starved:
            continue
        with np.load(p) as z:
            d = {k: z[k] for k in z.files}
        for k in ("yaw_deg", "counts", "counts0", "t_ms", "dt_ms"):
            d[k] = d[k].astype(np.float64)
        out.append(Trial(p.stem, ctx, d))
    return out


def track(name: str) -> dict | None:
    p = PAIRS / f"{name}_track.npz"
    if not p.exists():
        return None
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def closures() -> dict[str, list[float]]:
    """session -> accepted closure deg/count values (mouse_yaw evidence)."""
    out: dict[str, list[float]] = {}
    for p in sorted((KNOW / "evidence" / "mouse_yaw").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        for it in d.get("items", []):
            v = it.get("closure_deg_per_count")
            if v and it.get("method") == "closure":
                out.setdefault(p.stem, []).append(float(v))
    return out


def mouse_yaw_items() -> dict[str, dict]:
    out = {}
    for p in sorted((KNOW / "evidence" / "mouse_yaw").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        for it in d.get("items", []):
            out[f"{p.stem}_t{int(it.get('trial', 0)):02d}"] = it
    return out


def slope0(y: np.ndarray, x: np.ndarray, iters: int = 3) -> tuple[float, int]:
    """Robust slope through the origin (trim residuals beyond 3 MAD, a few rounds)."""
    m = np.isfinite(y) & np.isfinite(x)
    y, x = y[m], x[m]
    if len(x) < 10:
        return float("nan"), len(x)
    keep = np.ones(len(x), bool)
    g = float("nan")
    for _ in range(iters):
        xx, yy = x[keep], y[keep]
        if len(xx) < 10 or float(np.sum(xx * xx)) <= 0:
            return float("nan"), int(keep.sum())
        g = float(np.sum(xx * yy) / np.sum(xx * xx))
        r = y - g * x
        mad = float(np.median(np.abs(r[keep]))) * 1.4826 + 1e-9
        keep = np.abs(r) <= 3 * mad + 0.5
    return g, int(keep.sum())


def md_table(head: list[str], rows: list[list]) -> str:
    def f(v):
        if isinstance(v, float):
            return "-" if not np.isfinite(v) else (f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}")
        return str(v)

    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(f(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)
