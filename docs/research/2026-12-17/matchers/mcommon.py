# ruff: noqa
# Research helpers of lane m18/matchers (2026-12-17): not shipped, not wired; reads the owner's recordings read-only, writes to the lane's scratch only.
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import sys, json, subprocess, time
from pathlib import Path
WT = Path(__file__).resolve().parents[4]  # repo root
sys.path.insert(0, str(WT / "src"))
import ctypes
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)  # below normal
S = 1_000_000_000
SCR = Path(os.environ["DBM_SCRATCH"])  # the lanes' shared scratchpad
OUT = SCR / "m18" / "match"
REC = Path(os.environ["LOCALAPPDATA"]) / "DeadByMapper" / "recordings"
EVID = Path(os.environ["LOCALAPPDATA"]) / "DeadByMapper" / "knowledge" / "evidence"
LM = SCR / "m14" / "landmarks"
LK = SCR / "m15" / "links"
FX = SCR / "m17" / "fixed"
MODELS = SCR / "models"
W, H = 640, 360
# fractions of the 16:9 trial picture where no keypoint counts (HUD, name column, own character, perks, heart) - the landmarks lane's MASK_RECTS + m17 EXTRA
MASK_RECTS = [(0.0, 0.28, 0.27, 1.0), (0.36, 0.28, 0.72, 1.0), (0.80, 0.62, 1.0, 1.0), (0.80, 0.0, 1.0, 0.10),
              (0.92, 0.38, 1.0, 0.62), (0.0, 0.0, 1.0, 0.02), (0.0, 0.98, 1.0, 1.0), (0.78, 0.0, 1.0, 0.17)]
_last = [0.0, False]
def game_running(every_s=20.0):
    now = time.time()
    if now - _last[0] < every_s:
        return _last[1]
    r = subprocess.run(["tasklist", "/FO", "CSV", "/NH", "/FI", "IMAGENAME eq DeadByDaylight-Win64-Shipping.exe"], capture_output=True, text=True)
    _last[0] = now; _last[1] = "deadbydaylight-win64-shipping.exe" in r.stdout.lower()
    return _last[1]
def guard():
    if game_running():
        print("GAME RUNNING - stopping", flush=True); sys.exit(75)
def keep_xy(xy, w=W, h=H):
    """True for points (pixel coords in a w x h 16:9 frame) outside every mask rect."""
    import numpy as np
    k = np.ones(len(xy), bool)
    for x0, y0, x1, y1 in MASK_RECTS:
        k &= ~((xy[:, 0] >= x0 * w) & (xy[:, 0] <= x1 * w) & (xy[:, 1] >= y0 * h) & (xy[:, 1] <= y1 * h))
    return k
def spread(xy, w=W, h=H, gx=8, gy=4):
    """Occupied share of a gx x gy grid over the picture (0..1) - m15 two_view-like spread."""
    import numpy as np
    if len(xy) == 0: return 0.0
    cx = np.clip((xy[:, 0] / w * gx).astype(int), 0, gx - 1); cy = np.clip((xy[:, 1] / h * gy).astype(int), 0, gy - 1)
    return len(set((cx * gy + cy).tolist())) / (gx * gy)
