# ruff: noqa
# Research script of lane m20/landmarks (2026-12-17). Not shipped, not wired; reads the lane's scratch copy only.
# Lane m20/landmarks research helpers (scratch only, not shipped). Thread caps BEFORE numpy, below-normal priority, game guard.
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "2"
import sys, json, time, subprocess, ctypes, zipfile
from pathlib import Path
import numpy as np
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
SCR = Path(os.environ["DBM_SCRATCH"])  # the lanes' shared scratchpad
L = SCR / "m20" / "landmarks"
M18 = SCR / "m18" / "match"
INV = json.loads((L / "inventory.json").read_text())
BYKEY = {r["key"]: r for r in INV}
FEAT = L / "feat"; FEAT.mkdir(exist_ok=True)
# fractions of the 16:9 trial picture that carry the HUD / own character / perks / heart (m18 MASK_RECTS, unchanged)
MASK_RECTS = [(0.0, 0.28, 0.27, 1.0), (0.36, 0.28, 0.72, 1.0), (0.80, 0.62, 1.0, 1.0), (0.80, 0.0, 1.0, 0.10),
              (0.92, 0.38, 1.0, 0.62), (0.0, 0.0, 1.0, 0.02), (0.0, 0.98, 1.0, 1.0), (0.78, 0.0, 1.0, 0.17)]
BANDS = [(0.0, 0.0, 1.0, 0.30), (0.0, 0.80, 1.0, 1.0)]  # sky / ceiling band, ground band (the light / floor trap control)
_last = [0.0, False]
def game_running(every_s=25.0):
    now = time.time()
    if now - _last[0] < every_s:
        return _last[1]
    r = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True)
    _last[0] = now; _last[1] = "deadbydaylight-win64" in r.stdout.lower()
    return _last[1]
def guard():
    if game_running():
        print("GAME RUNNING - stopping", flush=True); sys.exit(75)
def trial_box(img):
    """16:9 trial box of a kept picture (the laptop's 640x400 carries the game's own 20-row letterbox)."""
    h, w = img.shape[:2]
    hh = round(w * 9 / 16)
    if h > hh:
        o = (h - hh) // 2
        img = img[o:o + hh]
    return img
def pictures(key):
    import cv2
    with zipfile.ZipFile(BYKEY[key]["zip"]) as z:
        for name in sorted(z.namelist()):
            img = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                yield int(name.split(".", 1)[0]) / 1000.0, trial_box(img)
def fk(key): return key.replace("#", "-")
def load_feat(key, kind="masked"):
    z = np.load(FEAT / f"{fk(key)}.npz"); return z["t"], z[kind].astype(np.float32)
