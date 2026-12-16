"""Mouse turn rate PRIOR: a sane deg/count with an honest sigma from the first second of the first trial.

Pure functions (no numpy, no I/O except ``load_seed``). The learner ``mouse_yaw`` measures deg/count per
*settings key*; this module decides which number the live app starts a trial with when the player's
current settings have no learned entry of their own:

  learned      an entry learned for these settings (also an older entry whose smoothing / frame cap
               were not recorded - "?" - with a small allowance for the cap)
  carried      an entry learned for OTHER settings, transferred across the difference with extra
               uncertainty (FOV, slider, smoothing, frame cap - models below)
  seed         the shipped seed (data/game/turn_rate_seed.json: measured on the owner's recordings),
               transferred the same way
  placeholder  nothing is known (no config file, or every candidate is too uncertain): the localizer's
               uncalibrated default, and the UI says so

Transfer models (docs/LOCALIZATION.md "Turn-rate prior"; none of them is verified against the game):

* FieldOfView. Three hypotheses, equal weight, until a measurement decides: (1) the engine's FOV
  scaling is on and the key is the survivor camera's FOV -> deg/count x FOV_new / FOV_old; (2) FOV
  scaling is off -> unchanged; (3) the key is not the survivor camera's FOV at all (the game's FOV
  slider, 7.5.0, range 87-103, is described as a first-person killer option) -> unchanged. In
  log(deg/count) that is a two-point mixture with weight 1/3 on the scaled value: mean shift
  log(r) / 3, extra variance (1/3)(2/3) log(r)^2.
  FIRST REAL TEST (2026-12-14): the owner's knowledge at FOV 95 (0.1087, desktop) carried to FOV 87 (the
  laptop) as 0.1056 +- 8 %; the laptop then measured 0.132 (two picture closures, and independently two
  returns to a marked generator) - 25 % ABOVE the carried value, 2.7 of its sigmas, and in the direction
  none of the three hypotheses allows. Something else differs between two setups than this module knows
  (nobody knows what; Windows pointer speed and the mouse were not it as far as could be checked). So a
  value carried across a FOV difference - the only sign of "another setup" in the key - is widened by
  OTHER_SETUP_REL, the size of that one measured miss.
* Slider (SurvivorMouseSensitivity). No formula from the game's makers. One independent open-source
  overlay (isJeffu/dbd-clock-overlay, GPL-3.0; only the comment of its scripts/Compass.ps1 was read,
  no code taken) states "3344 mouse counts per full turn at survivor mouse sensitivity 50, and the
  slider scales linearly" (counts per turn = 3344 x 50 / sensitivity). UNVERIFIED by us, so: scaled
  proportionally (deg/count x s_new / s_old) with SLIDER_SPREAD x |log r| of extra sigma (an offset in
  the real mapping, or the claim being wrong, grows with the distance from the measured slider).
* Mouse smoothing / frame cap. A known change costs SMOOTHING_CHANGE_REL / CAP_CHANGE_REL (in
  quadrature); a change from or to "unknown" / "game default" costs half; "unknown" vs "game default"
  costs nothing (the old evidence was most likely recorded without an Input.ini as well).

Every candidate keeps its own (predictive) sigma; the transfers add in quadrature. The tightest result
wins within a source class; "learned" always beats the rest. Results wider than MAX_REL_SIGMA_USABLE
(the widest sigma the app hands the localizer) are handed out AT that sigma (``capped``), as the
learner does for disagreeing measurements - a wide value beats the 0.04 placeholder - up to
MAX_REL_SIGMA_CAPPABLE; beyond that they are no value.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

SLIDER = "SurvivorMouseSensitivity"
FOV = "FieldOfView"
SMOOTHING = "MouseSmoothing"  # "on" | "off" (Input.ini says) | "default" (no such key: the game's default) | "?"
FRAME_CAP = "FrameRateCap"  # frames per second | "none" (unlimited) | "?"
PRIMARY_KEYS = (SLIDER, FOV)  # the settings key of mouse_yaw v1-v5 (old evidence has only these)
REGIME_KEYS = (SMOOTHING, FRAME_CAP)  # added in round 4 (m10); "?" in old keys
KEY_FIELDS = (*PRIMARY_KEYS, *REGIME_KEYS)
UNKNOWN = "?"
DEFAULT = "default"

# Mirrors of learning/learners/mouse_yaw.py (no numpy import here; a test pins that they agree).
DPC_PLAUSIBLE = (0.002, 1.0)
MAX_REL_SIGMA_USABLE = 0.25
MAX_REL_SIGMA_CAPPABLE = 1.0

OTHER_SETUP_REL = 0.20  # one measured miss of a value carried across setups (see "FIRST REAL TEST")
FOV_SCALING_WEIGHT = 1.0 / 3.0  # weight of "deg/count follows the FOV key" among three hypotheses
SLIDER_SHIFT = 1.0  # deg/count proportional to the slider (one unverified outside source, see above)
SLIDER_SPREAD = 0.25  # extra sd per |log ratio| because that claim is unverified: 4.6 % for 50 -> 60
SMOOTHING_CHANGE_REL = 0.12  # R4 simulation of UE SmoothMouse: fast-flick gain ~0.87 (13 %) - UNVERIFIED
CAP_CHANGE_REL = 0.05  # frame-rate dependence of survivor yaw: speculation (R4 section 2C)

SOURCES = ("learned", "carried", "seed", "placeholder")


# --------------------------------------------------------------------------- settings key
def mouse_smoothing(gs: dict[str, str]) -> str:
    v = str(gs.get("bEnableMouseSmoothing", "")).strip().lower()
    if v in ("true", "1"):
        return "on"
    if v in ("false", "0"):
        return "off"
    if gs.get("ini.Input") in ("absent", "present"):
        return DEFAULT  # the file was looked at and does not set it: whatever the game ships with
    return UNKNOWN  # a session recorded before Input.ini was read, or the file was unreadable


def frame_cap(gs: dict[str, str]) -> str:
    for key in ("FrameRateLimit", "FPSLimitMode"):
        try:
            f = float(str(gs.get(key, "")).strip().rstrip("fF"))
        except ValueError:
            continue
        if not math.isfinite(f):
            continue
        if f > 0:
            return f"{f:g}"
        if key == "FrameRateLimit" and f == 0:
            return "none"
    return UNKNOWN


def regime(gs: dict[str, str]) -> dict[str, str]:
    """The fields of the settings key for these game settings."""
    out = {k: str(gs.get(k, UNKNOWN)) for k in PRIMARY_KEYS}
    out[SMOOTHING] = mouse_smoothing(gs)
    out[FRAME_CAP] = frame_cap(gs)
    return out


def key_of(fields: dict[str, str]) -> str:
    return "|".join(f"{k}={fields.get(k, UNKNOWN)}" for k in KEY_FIELDS)


def settings_key(gs: dict[str, str]) -> str:
    """mouse_yaw's settings key: ``SurvivorMouseSensitivity=50|FieldOfView=87|MouseSmoothing=default|
    FrameRateCap=60``. The first two fields are spelled exactly as before (old keys stay comparable)."""
    return key_of(regime(gs))


def parse_key(key: str) -> dict[str, str] | None:
    """Fields of a settings key; fields an older key does not have are "?". None when it is not a
    ``k=v|k=v`` key at all."""
    out: dict[str, str] = {}
    for part in str(key).split("|"):
        k, sep, v = part.partition("=")
        if not sep or not k:
            return None
        out[k] = v
    if not any(k in out for k in KEY_FIELDS):
        return None
    for k in KEY_FIELDS:
        out.setdefault(k, UNKNOWN)
    return out


def _num(v: str) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _same(a: str, b: str) -> bool:
    na, nb = _num(a), _num(b)
    return (na is not None and nb is not None and na == nb) or a == b


# --------------------------------------------------------------------------- transfer
@dataclass(frozen=True, slots=True)
class Transfer:
    log_shift: float  # added to log(deg/count)
    var: float  # added to the relative variance
    notes: tuple[str, ...]
    only_unknown: bool  # no known difference: the candidate counts as "learned for these settings"


def transfer(src: dict[str, str], dst: dict[str, str]) -> Transfer | None:
    """How a deg/count measured under ``src`` carries to ``dst``; None when it cannot (a primary field
    unknown on one side only, or not a positive number)."""
    shift = var = 0.0
    notes: list[str] = []
    known_diff = False
    for k in PRIMARY_KEYS:
        a, b = src.get(k, UNKNOWN), dst.get(k, UNKNOWN)
        if _same(a, b):
            continue
        na, nb = _num(a), _num(b)
        if na is None or nb is None or na <= 0 or nb <= 0:
            return None
        lr = math.log(nb / na)
        known_diff = True
        if k == FOV:
            w = FOV_SCALING_WEIGHT
            shift += w * lr
            var += w * (1.0 - w) * lr * lr + OTHER_SETUP_REL**2
            notes.append(f"FOV {a} -> {b} (whether the turn rate follows this key is unknown; widened)")
        else:
            shift += SLIDER_SHIFT * lr
            var += (SLIDER_SPREAD * lr) ** 2
            notes.append(f"sensitivity {a} -> {b} (scaled linearly - unverified - and widened)")
    for k, pen in ((SMOOTHING, SMOOTHING_CHANGE_REL), (FRAME_CAP, CAP_CHANGE_REL)):
        a, b = src.get(k, UNKNOWN), dst.get(k, UNKNOWN)
        if _same(a, b):
            continue
        soft = {a, b}
        if soft == {UNKNOWN, DEFAULT}:
            continue
        label = "smoothing" if k == SMOOTHING else "frame cap"
        if UNKNOWN in soft or DEFAULT in soft:
            var += (0.5 * pen) ** 2
            if UNKNOWN not in soft:
                known_diff = True  # e.g. Input.ini now sets a value the old regime left at the default
            notes.append(f"{label} {a} -> {b}")
        else:
            var += pen * pen
            known_diff = True
            notes.append(f"{label} {a} -> {b}")
    return Transfer(shift, var, tuple(notes), not known_diff)


# --------------------------------------------------------------------------- the prior
@dataclass(frozen=True, slots=True)
class TurnRatePrior:
    deg_per_count: float | None  # None = placeholder (the localizer's uncalibrated default)
    rel_sigma: float | None  # what the localizer gets (<= MAX_REL_SIGMA_USABLE)
    source: str  # learned | carried | seed | placeholder
    detail: str = ""  # one human line: where the number comes from and what was assumed
    from_key: str = ""  # the knowledge / seed settings key it came from
    rel_sigma_raw: float | None = None  # before the cap
    capped: bool = False
    settled: bool = False  # only a learned entry can be settled
    trials: int = 0  # the player's own trials behind it (0 for seed / placeholder)


PLACEHOLDER = TurnRatePrior(None, None, "placeholder", "nothing is known for these settings")


def plausible(v: Any) -> bool:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f) and DPC_PLAUSIBLE[0] <= f <= DPC_PLAUSIBLE[1]


def usable_entry(entry: Any) -> tuple[float, float] | None:
    """(deg/count, relative sigma) of a learned ``by_settings`` entry the app may use, else None."""
    if not isinstance(entry, dict) or not entry.get("usable") or not plausible(entry.get("deg_per_count")):
        return None
    rel = entry.get("rel_sigma")
    if not isinstance(rel, int | float) or not 0.0 < float(rel) <= MAX_REL_SIGMA_USABLE:
        return None
    return float(entry["deg_per_count"]), float(rel)


@dataclass(frozen=True, slots=True)
class _Cand:
    value: float
    rel_raw: float
    t: Transfer
    key: str
    entry: dict[str, Any]


def _candidate(value: float, rel: float, t: Transfer, extra_rel: float, key: str, entry: dict) -> _Cand | None:
    v = value * math.exp(t.log_shift)
    rel_raw = math.sqrt(rel * rel + t.var + extra_rel * extra_rel)
    if not plausible(v) or rel_raw > MAX_REL_SIGMA_CAPPABLE:
        return None
    return _Cand(v, rel_raw, t, key, entry)


def find_learned_entry(by_settings: dict[str, Any], gs: dict[str, str]) -> tuple[str, dict[str, Any]] | None:
    """The knowledge entry learned for these settings: the exact key, else one that differs only in
    fields the older key did not record ("?"). The tightest usable one; None when there is none."""
    return find_learned_entry_for_key(by_settings, settings_key(gs))


def find_learned_entry_for_key(by_settings: dict[str, Any], want: str) -> tuple[str, dict[str, Any]] | None:
    """``find_learned_entry`` for a stored settings key (a route stores the key it was recorded under)."""
    dst = parse_key(want) or {}
    exact = by_settings.get(want)
    if not dst and usable_entry(exact) is not None:
        return want, exact  # type: ignore[return-value]
    # the exact key competes like any other (transfer of a key to itself adds nothing): the TIGHTEST
    # wins, as in ``select_prior`` - an older entry may be better than a fresh exact one (review 8)
    best: tuple[float, bool, str, dict[str, Any]] | None = None
    for key, entry in by_settings.items():
        got = usable_entry(entry)
        src = parse_key(key)
        if got is None or src is None:
            continue
        t = transfer(src, dst)
        if t is None or not t.only_unknown or t.log_shift != 0.0:
            continue
        rank = (math.sqrt(got[1] ** 2 + t.var), key != want)  # ties: the exact key
        if best is None or rank < best[:2]:
            best = (*rank, key, entry)
    return (best[2], best[3]) if best else None


def select_prior(
    by_settings: dict[str, Any] | None, gs: dict[str, str], seed: dict[str, Any] | None = None
) -> TurnRatePrior:
    """The turn rate to start a trial with for game settings ``gs`` (see the module docstring)."""
    dst = regime(gs)
    learned: list[_Cand] = []
    carried: list[_Cand] = []
    for key, entry in (by_settings or {}).items():
        got = usable_entry(entry)
        src = parse_key(key)
        if got is None or src is None:
            continue
        t = transfer(src, dst)
        if t is None:
            continue
        c = _candidate(got[0], got[1], t, 0.0, key, entry)
        if c is not None:
            (learned if t.only_unknown else carried).append(c)
    seeds: list[_Cand] = []
    if seed is not None:
        src = {k: str(seed.get("settings", {}).get(k, UNKNOWN)) for k in KEY_FIELDS}
        t = transfer(src, dst)
        if t is not None:
            c = _candidate(
                float(seed["deg_per_count"]),
                float(seed["rel_sigma"]),
                t,
                float(seed.get("transfer_rel_sigma", 0.0)),
                key_of(src),
                {},
            )
            if c is not None:
                seeds.append(c)
    if learned:
        best, source = min(learned, key=lambda c: c.rel_raw), "learned"
    elif carried or seeds:
        pool = [(c.rel_raw, 0, c) for c in carried] + [(c.rel_raw, 1, c) for c in seeds]
        _r, kind, best = min(pool, key=lambda x: (x[0], x[1]))
        source = "carried" if kind == 0 else "seed"
    else:
        return PLACEHOLDER
    rel = min(best.rel_raw, MAX_REL_SIGMA_USABLE)
    trials = int(best.entry.get("trials", 0) or 0) if source != "seed" else 0
    return TurnRatePrior(
        deg_per_count=best.value,
        rel_sigma=rel,
        source=source,
        detail=_detail(source, best, trials),
        from_key=best.key,
        rel_sigma_raw=best.rel_raw,
        capped=best.rel_raw > MAX_REL_SIGMA_USABLE,
        settled=source == "learned" and bool(best.entry.get("settled")),
        trials=trials,
    )


def _detail(source: str, c: _Cand, trials: int) -> str:
    how = "; ".join(c.t.notes)
    if source == "learned":
        base = f"learned from {trials} trial{'s' if trials != 1 else ''} with these settings"
        return f"{base} ({how})" if how else base
    if source == "carried":
        return f"carried from other settings: {how}"
    return f"shipped seed (measured on the developer's recordings){': ' + how if how else ''}"


# --------------------------------------------------------------------------- the shipped seed
def seed_path() -> Path:
    from ..config.paths import data_dir

    return data_dir() / "game" / "turn_rate_seed.json"


def load_seed(path: Path | None = None) -> dict[str, Any] | None:
    """The shipped seed, validated; None when the file is missing or implausible (never raises)."""
    p = path or seed_path()
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        log.warning("turn-rate seed %s unreadable - no seed", p)
        return None
    try:
        ok = (
            plausible(doc["deg_per_count"])
            and 0.0 < float(doc["rel_sigma"]) <= MAX_REL_SIGMA_USABLE
            and 0.0 <= float(doc.get("transfer_rel_sigma", 0.0)) <= MAX_REL_SIGMA_USABLE
            and isinstance(doc.get("settings"), dict)
        )
    except (KeyError, TypeError, ValueError):
        ok = False
    if not ok:
        log.warning("turn-rate seed %s is not plausible - no seed", p)
        return None
    return doc
