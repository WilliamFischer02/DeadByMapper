"""Registry of learners (auto-discovered, so lanes never edit a shared file).

Every module in this package that defines a module-level ``LEARNERS`` list contributes its learners.
Extraction order comes from each learner's ``requires``, not from the order here.

| module | lane | learns |
|---|---|---|
| ``sessions`` | lead | play time and trial counts (also the reference implementation of the contract) |
| ``trial_timeline`` | vision | what happened when in a recorded trial (states, map, HUD counter, interactions) |
| ``audio_cues`` | audio | what the game's trial-wide sound cues sound like on this PC |
| ``mouse_yaw`` | localization | degrees of camera turn per mouse count |
| ``trial_tracks`` | localization | the routes walked and where the player stopped to interact |
| ``trial_pictures`` | lead | small pictures of every trial, kept after the full video is deleted |
| ``camera_motion`` | lead | the camera's turn and the scenery's movement, per stored frame pair (raw numbers) |
| ``leg_review`` | localization | why the counted path missed the generators the player moved (Routes page) |
| ``leg_footage`` | localization | the stored picture of the stretches ``leg_review`` found wrong (evidence) |
"""

from __future__ import annotations

import importlib
import logging
import pkgutil

from ..learner import Learner

log = logging.getLogger(__name__)


def all_learners() -> list[Learner]:
    out: list[Learner] = []
    for info in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        try:
            module = importlib.import_module(f"{__name__}.{info.name}")
        except Exception:  # a broken optional learner must not take the others down
            log.exception("learner module %s failed to import", info.name)
            continue
        out.extend(getattr(module, "LEARNERS", []))
    return out
