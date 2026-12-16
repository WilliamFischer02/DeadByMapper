"""The entry point caps the BLAS thread pool before numpy is loaded (a pool of one thread per core reserved 757 MB
of commit in every process, 2026-12-16)."""

from __future__ import annotations

import json
import os
import subprocess
import sys

PROBE = """
import json, os, sys
import deadbymapper.__main__
early = "numpy" in sys.modules
print(json.dumps({"early": early, "blas": os.environ.get("OPENBLAS_NUM_THREADS")}))
"""


def _probe(**env: str) -> dict:
    base = {k: v for k, v in os.environ.items() if not k.endswith("_NUM_THREADS")}
    out = subprocess.run([sys.executable, "-c", PROBE], env={**base, **env}, capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_the_cap_is_set_before_numpy_is_imported():
    got = _probe()
    assert got == {"early": False, "blas": "2"}


def test_a_value_set_from_outside_wins():
    assert _probe(OPENBLAS_NUM_THREADS="5")["blas"] == "5"
