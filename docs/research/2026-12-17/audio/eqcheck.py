# ruff: noqa
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "2"
import sys, glob, importlib.util
from pathlib import Path
import numpy as np

repo, S = sys.argv[1], sys.argv[2]
sys.path.insert(0, repo + "/src")
from deadbymapper.audio import cues as new

spec = importlib.util.spec_from_file_location("deadbymapper.audio.cues_orig", S + "/ref/cues_orig.py")
old = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = old
spec.loader.exec_module(old)
from deadbymapper.learning.learners.audio_cues import from_pcm16

files = sorted(glob.glob(S + "/user/knowledge/evidence/audio_cues/2026-12-1*/*.npy"))[:400]
bad = 0
sts = []
for f in files:
    st = new.steps_of(from_pcm16(np.load(f)))
    sts.append(st)
    for p, b in ((10, 20), (15, 20), (20, 30), (3, 20)):
        xa, ia = new.patches(st, p, b, range(st.shape[0]))
        xb, ib = old.patches(st, p, b, range(st.shape[0]))
        if not (np.array_equal(ia, ib) and np.array_equal(xa, xb)):
            bad += 1
    tab, val = new._rise_table(st, 20)
    for s in range(st.shape[0]):
        r = old._rise_bands(st, s, 20)
        if (r is None) != (not val[s]) or (r is not None and not np.array_equal(r, tab[s])):
            bad += 1
            break
    w = np.random.default_rng(0).random(24)
    ws = new._rises_weighed(st, 0, st.shape[0] - 1, 20, w)
    wo = np.array([old._rise(st, s, 20, w) for s in range(st.shape[0])])
    if not np.array_equal(ws, wo):
        bad += 1
        print("weigh differs", f, np.nanmax(np.abs(ws - wo)))
print("files", len(files), "bad", bad)
# silence / dropout case
y = np.zeros(16000 * 20, np.float32)
rng = np.random.default_rng(1)
y[16000 * 5 :] = rng.normal(0, 0.05, y.size - 16000 * 5)
y[16000 * 12 : 16000 * 13] *= 0.001
st = new.steps_of(y)
for p, b in ((10, 20), (20, 30)):
    xa, ia = new.patches(st, p, b, range(st.shape[0]))
    xb, ib = old.patches(st, p, b, range(st.shape[0]))
    print("silence case equal", np.array_equal(ia, ib) and np.array_equal(xa, xb), len(ia))
