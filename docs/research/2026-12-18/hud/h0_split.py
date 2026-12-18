# ruff: noqa
# Research script of lane m21/hud (2026-12-18). NOT app code.
"""The split by SESSION, written before any measurement of the reader.

    uv run python h0_split.py

Material: survivor trials of the copied timeline with video, safe video windows and not starved. Sessions with at least
one teammate hook cue are split EXACTLY as lane m21/compass did (keyframed lists + numpy default_rng(20261218)
permutation, first half development) so that its never-read held-out half stays held out; the remaining sessions get
their own permutation (seed 20261219), first half development. Nothing of the portrait reader is looked at here except
the presence of a hook cue (the compass rule).
"""

from __future__ import annotations

import sys

import common
import numpy as np


def main() -> int:
    T = [t for t in common.trial_list() if t["video"] and t["windows"] and not t["starved"]]
    with_hook = sorted({t["session"] for t in T if any(c[1] == "survivor_hooked" for c in t["cues"])})
    keyed = set(common.KEYED_DEV + common.KEYED_HELD)
    # digested after the compass split was made (evidence written 23:53 / 23:59, its split 23:58 on 73 sessions):
    # they join the sessions the compass never held
    late = {"2026-12-17_231806", "2026-12-17_232952"}
    rest = [s for s in with_hook if s not in keyed and s not in late]
    perm = np.random.default_rng(common.SPLIT_SEED).permutation(len(rest))
    half = (len(rest) + 1) // 2
    dev = [rest[i] for i in perm[:half]] + [s for s in common.KEYED_DEV if s in with_hook]
    held = [rest[i] for i in perm[half:]] + [s for s in common.KEYED_HELD if s in with_hook]
    other = sorted(({t["session"] for t in T} - set(with_hook)) | (late & set(with_hook)))
    p2 = np.random.default_rng(common.SPLIT_SEED_REST).permutation(len(other))
    h2 = (len(other) + 1) // 2
    dev += [other[i] for i in p2[:h2]]
    held += [other[i] for i in p2[h2:]]
    dev, held = sorted(dev), sorted(held)
    res = {"seed": common.SPLIT_SEED, "seed_rest": common.SPLIT_SEED_REST, "dev": dev, "held": held}
    common.write_json(common.OUT / "split.json", res)
    for name, ss in (("dev", dev), ("held", held)):
        tt = [t for t in T if t["session"] in ss]
        print(
            name,
            len(ss),
            "sessions",
            len(tt),
            "trials;",
            "desktop sessions",
            sum(common.machine(s) == "desktop" for s in ss),
            "trials",
            sum(t["machine"] == "desktop" for t in tt),
        )
        print("  ", " ".join(ss))
    return 0


if __name__ == "__main__":
    sys.exit(main())
