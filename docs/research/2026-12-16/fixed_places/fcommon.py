# ruff: noqa
# Research script of lane m17/fixed (2026-12-16): not shipped, not wired; reads recordings read-only, writes to the lane's scratch only.
"""lane m17/fixed scratch helpers (never committed)."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "3"
import sys, json
from pathlib import Path
WT = Path(r"C:\dev\DeadByMapper\.claude\worktrees\agent-a3b8da18a32df933c")
sys.path.insert(0, str(WT / "src"))
import cv2  # noqa
cv2.setNumThreads(int(os.environ.get("CVT","3")))
import ctypes
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
import subprocess
S = 1_000_000_000
REC = Path(r"C:\Users\wills\AppData\Local\DeadByMapper\recordings")
EVID = Path(r"C:\Users\wills\AppData\Local\DeadByMapper\knowledge\evidence")
LM = Path(r"C:\Users\wills\AppData\Local\Temp\claude\s\936678127403\scratchpad\m14\landmarks")
LK = Path(r"C:\Users\wills\AppData\Local\Temp\claude\s\936678127403\scratchpad\m15\links")
OUT = Path(r"C:\Users\wills\AppData\Local\Temp\claude\s\936678127403\scratchpad\m17\fixed")
def game_running():
    r = subprocess.run(["tasklist", "/FO", "CSV", "/NH", "/FI", "IMAGENAME eq DeadByDaylight-Win64-Shipping.exe"], capture_output=True, text=True)
    return "deadbydaylight-win64-shipping.exe" in r.stdout.lower()
