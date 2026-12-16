"""The "around you" view draws nothing outside its canvas at 200 % (docs/UI_DESIGN.md "Around you").

The software scene graph did not hold the canvas clip at 150 / 200 %: the trail, a generator and a gate line were
drawn over the header. The view now cuts its own geometry; this renders the QA scenes at scale 2 in a separate
process (the scale must be set before Qt starts) and compares the pane with and without the view outside the
canvas rectangle (`qa_scenes.around_bleed`): not one pixel may differ.
"""

from __future__ import annotations

import os
import subprocess
import sys


def test_around_view_draws_nothing_over_the_header_at_scale_2(tmp_path):
    env = dict(os.environ)
    env.update(
        QT_SCALE_FACTOR="2",
        QT_QPA_PLATFORM="offscreen",
        QT_QUICK_BACKEND="software",
        DBM_USER_DIR=str(tmp_path / "user"),
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
    )
    scenes = ["around_2d", "around_3d", "around_hook_2d"]
    proc = subprocess.run(
        [sys.executable, "-m", "deadbymapper.ui.qa_scenes", "--out", str(tmp_path / "png"), "--fast", "--scenes",
         *scenes, "--pane-size", "360", "--around-bleed"],
        env=env, capture_output=True, text=True, timeout=540, check=False,
    )  # fmt: skip
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("bleed ")]
    assert [ln.split(":")[0] for ln in lines] == [f"bleed {s}" for s in scenes], proc.stdout + proc.stderr
    assert all(ln.endswith(": 0") for ln in lines), lines
    assert proc.returncode == 0, proc.stderr[-2000:]
