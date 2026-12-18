"""Audio lane learner: what the game's trial-wide sound cues sound like on this PC.

    extract   per labelled cue moment (HUD generator counter, hook/sacrifice portraits, manual labels):
              a 16 kHz snippet around it; plus background snippets from the rest of the trial
    aggregate per cue: align the examples, fit a shrinkage-LDA template (audio/cues.py), choose its
              threshold from held-out example scores vs background scores; write models.npz
    evaluate  held-out detection rate, detection time relative to the HUD, false alarms per hour

Labels come from the vision ``trial_timeline`` evidence (``requires``) and from manual labels
(knowledge/labels/<session>.json). A label teaches only if its sound confirms it (unless its reader is
trusted), and a cue publishes only if it passes the held-out bar (``PUBLISH_MIN_*``).

Evidence sidecars are short snippets of the game's own audio (what the player heard), stored only in
the local knowledge directory - never in the repository.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ...audio import cues as cuelib
from ...audio.training import audio16k, cue_moments, from_pcm16, timeline_of, to_pcm16, trial_spans
from ...core.events import TrialCue
from ..learner import LearnerContext, breathe
from ..session import SessionData

log = logging.getLogger(__name__)

NEG_SNIPPET_S = 6.0
NEG_EVERY_S = 12.0  # one background snippet per 12 s of eligible trial audio ...
NEG_MAX_S = 180.0  # ... up to 3 minutes per session
MAX_NEG_ROWS = 20000  # cap on background patches per cue model (subsampled evenly)
CUE_TITLES = {
    TrialCue.GENERATOR_COMPLETED: "Generator done sound",
    TrialCue.EXIT_GATES_POWERED: "Exit gates powered sound",
    TrialCue.EXIT_GATE_OPENED: "Exit gate opening sound",
    TrialCue.SURVIVOR_HOOKED: "Hook scream",
    TrialCue.SURVIVOR_SACRIFICED: "Sacrifice sound",
}
TARGET_EXAMPLES = 10  # examples per cue at which a topic counts as well established
# Publishing bar (data honesty): a cue sends events only when, tested on sessions it did not learn from,
# it found at least half of the labelled moments and at least 80 % of what it would have published was
# real. Precision is estimated from the held-out detection rate, the labelled moments per trial-hour and
# the UPPER bound of the held-out false alarms per hour of background (``evaluate_cue``, rule of three).
PUBLISH_MIN_PRECISION = 0.8
# Labels at or above this reader confidence are trusted (the HUD generator counter reports 0.9; the hook /
# sacrifice portrait reader 0.6 - it reported 20 hooks in one trial): only untrusted labels must be
# confirmed by their sound.
TRUSTED_LABEL_CONF = 0.8
PUBLISH_MIN_DETECTION = 0.5
PUBLISH_MIN_TESTED = 3


@dataclass
class _Data:
    positives: dict[TrialCue, list[cuelib.PositiveExample]]
    negatives: list[np.ndarray]  # step arrays
    negatives_by_session: dict[str, list[np.ndarray]]
    background_s: float
    trials: int
    trial_s: float = 0.0


class AudioCuesLearner:
    name = "audio_cues"
    # 2: labels delivered twice (timeline + manual file) are counted once
    # 3: snippets with missing audio blocks are not extracted (starved recordings); examples must be
    #    confirmed by their sound; silence / dropout backgrounds are not scored; publish needs held-out
    #    precision (PUBLISH_MIN_*)
    version = 3
    game_audio_only = True  # the digest purges this learner's evidence for sessions that are not game-only
    requires: tuple[str, ...] = ("trial_timeline",)  # its HUD-derived moments label the sounds
    needs_media = True
    title = "Trial sounds"

    def __init__(self) -> None:
        self._cache: tuple[tuple, _Data] | None = None
        self._quality: dict[TrialCue, dict[str, float] | None] = {}
        self.held_out_quality = True  # False (benches only): skip the held-out test; nothing publishes

    # ------------------------------------------------------------------ extract
    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        if not session.has_audio or not getattr(session, "audio_game_only", True):
            return []  # never learn from (or keep snippets of) sound that may contain other apps
        timeline = timeline_of(session, ctx)
        spans = trial_spans(session, timeline)
        moments = cue_moments(timeline, spans)
        out_dir = ctx.sidecar_dir or ctx.store.evidence_dir(self.name, session.id)
        items: list[dict[str, Any]] = []
        busy: list[tuple[int, int]] = []
        for k, m in enumerate(moments):
            spec = cuelib.CUE_SPECS.get(m.cue)
            if spec is None:
                continue
            lo, hi = spec.snippet_window()
            a, b = m.t_ns + int(lo * 1e9), m.t_ns + int(hi * 1e9)
            busy.append((a - int(2e9), b + int(2e9)))
            got = audio16k(session, a, b)
            if got is None:
                continue
            y, first_ns = got
            fname = f"pos_{k:03d}_{m.cue.value}.npy"
            np.save(out_dir / fname, to_pcm16(y))
            items.append(
                {
                    "kind": "positive",
                    "cue": m.cue.value,
                    "t_ns": m.t_ns,
                    "label_s": round((m.t_ns - first_ns) / 1e9, 4),
                    "file": fname,
                    "sr": 16000,
                    "label_source": m.source,
                    "conf": m.conf,
                    "trial": next((i for i, (s, e) in enumerate(spans) if s <= m.t_ns <= e), -1),
                }
            )
        # background: evenly spread snippets of in-trial audio away from every labelled moment
        trial_s = sum((e - s) / 1e9 for s, e in spans)
        eligible = _subtract(spans, busy)
        total = sum((e - s) / 1e9 for s, e in eligible if (e - s) / 1e9 >= NEG_SNIPPET_S)
        n_neg = int(min(NEG_MAX_S, total / NEG_EVERY_S * NEG_SNIPPET_S) // NEG_SNIPPET_S)
        starts = _spread(eligible, n_neg, NEG_SNIPPET_S)
        neg_s = 0.0
        for k, s in enumerate(starts):
            got = audio16k(session, s, s + int(NEG_SNIPPET_S * 1e9))
            if got is None:
                continue
            y, first_ns = got
            fname = f"neg_{k:03d}.npy"
            np.save(out_dir / fname, to_pcm16(y))
            neg_s += y.size / 16000
            items.append({"kind": "negative", "file": fname, "start_ns": first_ns, "sr": 16000})
        items.append(
            {
                "kind": "summary",
                "trials": len(spans),
                "trial_s": round(trial_s, 1),
                "background_s": round(neg_s, 1),
                "moments": {c.value: sum(1 for m in moments if m.cue == c) for c in TrialCue},
                "game_volume": session.game_settings.get("MainVolume"),
            }
        )
        return items

    # ------------------------------------------------------------------ data loading (cached)
    def _load(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> _Data:
        key = tuple((e.get("_session"), e.get("file"), e.get("kind")) for e in evidence)
        if self._cache is not None and self._cache[0] == key:
            return self._cache[1]
        pos: dict[TrialCue, list[cuelib.PositiveExample]] = {}
        negs: list[np.ndarray] = []
        by_sess: dict[str, list[np.ndarray]] = {}
        bg_s = 0.0
        trials = 0
        trial_s = 0.0
        wanted: dict[str, list[str]] = {}
        for e in evidence:
            if e.get("kind") in ("positive", "negative"):
                wanted.setdefault(str(e.get("_session", "")), []).append(str(e.get("file", "")))
        steps_of_session = {
            sess: SessionSteps.load(Path(ctx.store.evidence_dir(self.name, sess)), files)
            for sess, files in wanted.items()
        }
        for e in evidence:
            sess = str(e.get("_session", ""))
            if e.get("kind") == "summary":
                trials += int(e.get("trials", 0))
                trial_s += float(e.get("trial_s", 0.0))
                continue
            if e.get("kind") not in ("positive", "negative"):
                continue
            got = steps_of_session[sess].get(str(e.get("file", "")))
            if got is None:
                continue
            steps, n_samples = got
            if e["kind"] == "positive":
                try:
                    cue = TrialCue(e["cue"])
                except (KeyError, ValueError):
                    continue
                trusted = e.get("label_source") == "manual" or float(e.get("conf", 0.0)) >= TRUSTED_LABEL_CONF
                pe = cuelib.PositiveExample(steps, float(e["label_s"]) / cuelib.STEP_S, sess, trusted)
                pos.setdefault(cue, []).append(pe)
            else:
                negs.append(steps)
                by_sess.setdefault(sess, []).append(steps)
                bg_s += n_samples / 16000
        for cache in steps_of_session.values():
            cache.save()  # only where something was (re)computed
        data = _Data(pos, negs, by_sess, bg_s, trials, trial_s)
        self._cache = (key, data)
        return data

    # ------------------------------------------------------------------ aggregate
    def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]:
        data = self._load(evidence, ctx)
        self._quality = {}  # never report a cue's quality from an earlier aggregate
        models: list[cuelib.CueModel] = []
        cues: dict[str, Any] = {}
        not_learned: dict[str, str] = {}
        for cue, examples in data.positives.items():
            spec = cuelib.CUE_SPECS.get(cue)
            if spec is None:
                continue
            stride = _neg_stride(data, examples, spec)
            try:
                model, rep = cuelib.fit_cue_model(spec, examples, data.negatives, neg_stride=stride)
            except ValueError as exc:
                log.info("audio_cues: %s not learned: %s", cue.value, exc)
                not_learned[cue.value] = str(exc)
                cuelib.clear_row_cache()
                continue
            confirmed = [examples[i] for i in rep.accepted]  # unconfirmed labels are neither taught nor tested
            quality = (
                evaluate_cue(spec, confirmed, data.negatives_by_session, data.trial_s, neg_stride=stride)
                if self.held_out_quality
                else None
            )
            self._quality[cue] = quality
            withheld = _withhold_reason(quality, len(rep.accepted), data.trial_s)
            if model.publish and withheld:
                model.publish = False
                model.withheld = withheld
            models.append(model)
            cues[cue.value] = {
                **cuelib.model_meta(model),
                "rejected": {str(i): r for i, r in sorted(rep.rejected.items())},
                "held_out_precision": (quality or {}).get("precision_est"),
                "held_out_scores": [round(s, 3) for s in rep.pos_scores],
                "held_out": rep.held_out,
                "background_q999": round(rep.neg_q999, 3),
                "onsets_s": [round(o, 2) for o in rep.onsets_s],
            }
            cuelib.clear_row_cache()  # per cue: the memo holds one cue's background patches at a time
        directory = ctx.store.section_dir(cuelib.SECTION)
        models_id = cuelib.save_models(models, directory) if models else ""
        return {
            "cues": cues,
            "models_file": cuelib.MODELS_FILE,
            "models_id": models_id,
            "examples": {c.value: len(data.positives.get(c, [])) for c in cuelib.CUE_SPECS},  # labelled
            "not_learned": not_learned,
            "trials": data.trials,
            "background_s": round(data.background_s, 1),
            "feature": {"bands": 24, "step_s": cuelib.STEP_S, "kind": "log bands 60-7000 Hz, 16 kHz stream"},
            "calibrated": any(m.calibrated for m in models),
        }

    # ------------------------------------------------------------------ evaluate
    def evaluate(self, evidence: list[dict[str, Any]], knowledge: dict[str, Any]) -> dict[str, float]:
        """Held-out quality per cue: each example is detected by a model fitted WITHOUT it (and without
        its session when there are several); false alarms are counted on background audio with a model
        fitted without that session's background (in-sample when there is only one session)."""
        if self._cache is None:
            return {}
        data = self._cache[1]
        metrics: dict[str, float] = {"background_s": data.background_s}
        for cue, examples in data.positives.items():
            spec = cuelib.CUE_SPECS.get(cue)
            if spec is None:
                continue
            if cue in self._quality:
                r = self._quality[cue]
            else:
                r = evaluate_cue(spec, examples, data.negatives_by_session, data.trial_s)
            if r is None:
                continue
            metrics.update({f"{cue.value}.{k}": v for k, v in r.items()})
        return metrics

    # ------------------------------------------------------------------ player-facing
    def describe(self, knowledge: dict[str, Any]) -> list[str]:
        out = []
        examples = knowledge.get("examples", {})
        cues = knowledge.get("cues", {})
        not_learned = knowledge.get("not_learned", {})
        for cue, title in CUE_TITLES.items():
            n = int(examples.get(cue.value, 0))
            if n == 0:
                continue
            meta = cues.get(cue.value)
            if meta is None:  # the fit failed: nothing trained, nothing is listened for
                why = not_learned.get(cue.value, "not learned yet")
                out.append(f"{title}: {_n(n, 'labelled moment')}, nothing learned ({why})")
                continue
            used = int(meta.get("examples", 0))  # the CONFIRMED examples the model was trained on
            sessions = int(meta.get("sessions", 1))
            line = f"{title}: trained on {_n(used, 'example')} from {_n(sessions, 'session')}"
            if used != n:
                line += f" ({n - used} of {n} labelled moments not confirmed by their sound)"
            if meta.get("publish"):
                line += " - in use"
            elif meta.get("withheld"):
                line += f" - not used yet: {meta['withheld']}"
            else:
                line += f" - not used yet: needs {cuelib.CUE_SPECS[cue].min_examples} confirmed examples"
            out.append(line)
        return out

    def level(self, knowledge: dict[str, Any]) -> float:
        cues = knowledge.get("cues", {})  # what TRAINED counts, not what was labelled
        vals = [min(1.0, int(cues.get(c.value, {}).get("examples", 0)) / TARGET_EXAMPLES) for c in cuelib.CUE_SPECS]
        return float(np.mean(vals)) if vals else 0.0


# --------------------------------------------------------------------------- per-session feature cache
STEPS_CACHE = "steps_cache.npz"
# Bump when ``cuelib.steps_of`` (the 16 kHz -> 100 ms band steps front end) changes: every cache is then rebuilt.
STEPS_CACHE_VERSION = 1


class SessionSteps:
    """The band steps of one session's snippets, kept beside them (``<evidence>/audio_cues/<session>/steps_cache.npz``).

    Computing the steps of ~3000 snippets (one file open, one FFT pass each) was a third of the aggregate; read from
    one file per session it is a second. The cache is extracted data like the snippets: it lives in the session's
    sidecar folder, so a re-extraction or a purge (which delete that folder) takes it along, and it counts against
    the extracted-data budget (about 10 % of the snippets). Each entry is checked against its snippet's size and
    modification time on every read; whatever does not match is computed from the snippet again. The file is
    written whole (temporary file, then replaced): a process that ends at any line leaves the old cache or none,
    never a wrong one. A cache that cannot be read or written is only slower."""

    def __init__(self, folder: Path, entries: dict[str, tuple[int, int, int, np.ndarray]]) -> None:
        self.folder = folder
        self.entries = entries  # file -> (size, mtime_ns, samples, steps)
        self.dirty = False

    @classmethod
    def load(cls, folder: Path, files: list[str]) -> SessionSteps:
        entries: dict[str, tuple[int, int, int, np.ndarray]] = {}
        try:
            with np.load(folder / STEPS_CACHE) as z:
                meta = json.loads(bytes(z["meta"]).decode())
                if meta.get("version") == STEPS_CACHE_VERSION:
                    for name, (size, mtime, samples, key) in meta["files"].items():
                        entries[name] = (int(size), int(mtime), int(samples), z[key])
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            entries = {}  # none yet, or unreadable: computed again
        me = cls(folder, {})
        for name in files:
            me._fill(name, entries.get(name))
        return me

    def _fill(self, name: str, cached: tuple[int, int, int, np.ndarray] | None) -> None:
        path = self.folder / name
        try:
            st = path.stat()
        except OSError:
            log.warning("audio_cues: missing sidecar %s", path)
            return
        if cached is not None and (cached[0], cached[1]) == (st.st_size, st.st_mtime_ns):
            self.entries[name] = cached
            return
        try:
            y = from_pcm16(np.load(path))
        except (OSError, ValueError):
            log.warning("audio_cues: missing sidecar %s", path)
            return
        self.entries[name] = (st.st_size, st.st_mtime_ns, int(y.size), cuelib.steps_of(y))
        self.dirty = True

    def get(self, name: str) -> tuple[np.ndarray, int] | None:
        e = self.entries.get(name)
        return None if e is None else (e[3], e[2])

    def save(self) -> None:
        if not self.dirty or not self.entries:
            return
        arrays = {f"s{k}": e[3] for k, e in enumerate(self.entries.values())}
        files = {name: [e[0], e[1], e[2], f"s{k}"] for k, (name, e) in enumerate(self.entries.items())}
        meta = json.dumps({"version": STEPS_CACHE_VERSION, "files": files}).encode()
        tmp = self.folder / (STEPS_CACHE + ".tmp.npz")
        try:
            np.savez(tmp, meta=np.frombuffer(meta, dtype=np.uint8), **arrays)
            os.replace(tmp, self.folder / STEPS_CACHE)
            self.dirty = False
        except OSError:
            log.info("audio_cues: could not keep the band steps of %s (only slower next time)", self.folder.name)
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)


# --------------------------------------------------------------------------- helpers
def _subtract(spans: list[tuple[int, int]], busy: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out = []
    for a, b in spans:
        cur = [(a, b)]
        for x, y in busy:
            nxt = []
            for s, e in cur:
                if y <= s or x >= e:
                    nxt.append((s, e))
                    continue
                if x > s:
                    nxt.append((s, x))
                if y < e:
                    nxt.append((y, e))
            cur = nxt
        out.extend(cur)
    return out


def _spread(spans: list[tuple[int, int]], n: int, length_s: float) -> list[int]:
    """``n`` snippet starts spread evenly over the usable parts of ``spans``."""
    L = int(length_s * 1e9)
    usable = [(a, b - L) for a, b in spans if b - a >= L]
    total = sum(b - a for a, b in usable)
    if n <= 0 or not usable:
        return []
    out = []
    for k in range(n):
        pos = (k + 0.5) / n * total
        for a, b in usable:
            if pos <= b - a:
                out.append(int(a + pos))
                break
            pos -= b - a
    return out


def _neg_stride(data: _Data, examples: list[cuelib.PositiveExample], spec: cuelib.CueSpec) -> int:
    rows = sum(max(0, st.shape[0] - spec.pattern_steps - spec.bg_steps) for st in data.negatives)
    rows += sum(max(0, pe.steps.shape[0] - spec.pattern_steps - spec.bg_steps) for pe in examples)
    return max(1, int(np.ceil(rows / MAX_NEG_ROWS)))


def evaluate_cue(
    spec: cuelib.CueSpec,
    examples: list[cuelib.PositiveExample],
    negatives_by_session: dict[str, list[np.ndarray]],
    trial_s: float = 0.0,
    neg_stride: int = 1,
) -> dict[str, float] | None:
    """Held-out detection of each example + false alarms per hour on background audio.

    With examples from two or more sessions the test is leave-one-SESSION-out: ONE model per session,
    fitted without anything from it, scores that session's examples and its background. That is at most
    one fit per session and cue (the digest aggregates after every session, next to the game: v3's first
    per-example version fitted ~80 hook models and ran for half an hour). A single session falls back to
    leave-one-example-out for the detection and an in-sample false-alarm count (``fa_in_sample``)."""
    sessions = sorted({pe.session for pe in examples} | set(negatives_by_session))
    by_session = len({pe.session for pe in examples}) >= 2
    all_neg = [st for v in negatives_by_session.values() for st in v]
    refr = int(round(spec.refractory_s / cuelib.STEP_S))
    hits, lat = 0, []
    tested = 0
    fa, hours = 0, 0.0

    def detect(model: cuelib.CueModel, pe: cuelib.PositiveExample) -> None:
        nonlocal hits, tested
        tested += 1
        sc = model.score_steps(pe.steps)
        lo = int(np.floor(pe.label_step + spec.search[0] / cuelib.STEP_S)) - 3
        hi = int(np.ceil(pe.label_step + spec.search[1] / cuelib.STEP_S)) + 3
        win = sc[max(lo, 0) : max(hi + 1, 0)]
        above = np.where(np.nan_to_num(win, nan=-np.inf) >= model.threshold)[0]
        if len(above):
            hits += 1
            s0 = max(lo, 0) + int(above[0])
            # decision time = end of the pattern (+ one step to complete), relative to the label
            lat.append((s0 + spec.pattern_steps - pe.label_step) * cuelib.STEP_S)

    def count_fa(model: cuelib.CueModel, negs_s: list[np.ndarray]) -> None:
        nonlocal fa, hours
        for st in negs_s:
            fa += _crossings(model.score_steps(st), model.threshold, refr)
            valid = st.shape[0] - spec.pattern_steps - spec.bg_steps + 1
            hours += max(valid, 0) * cuelib.STEP_S / 3600.0

    if by_session:
        for s in sessions:
            breathe()
            train = [x for x in examples if x.session != s]
            other = [st for t, v in negatives_by_session.items() if t != s for st in v]
            if not train or not other:
                continue
            try:
                model, _ = cuelib.fit_cue_model(spec, train, other, loo=False, neg_stride=neg_stride, confirm=False)
            except ValueError:
                continue
            for pe in examples:
                if pe.session == s:
                    detect(model, pe)
            count_fa(model, negatives_by_session.get(s, []))
    else:
        for i, pe in enumerate(examples):
            breathe()
            train = [x for j, x in enumerate(examples) if j != i]
            if not train or not all_neg:
                continue
            try:
                model, _ = cuelib.fit_cue_model(spec, train, all_neg, loo=False, neg_stride=neg_stride, confirm=False)
            except ValueError:
                continue
            detect(model, pe)
        if all_neg:
            try:
                model, _ = cuelib.fit_cue_model(
                    spec, examples, all_neg, loo=False, neg_stride=neg_stride, confirm=False
                )
                count_fa(model, all_neg)
            except ValueError:
                pass
    if tested == 0 and hours == 0:
        return None
    out = {
        "examples": float(len(examples)),
        "held_out_tested": float(tested),
        "detection_rate": hits / tested if tested else float("nan"),
        "false_alarms": float(fa),
        "background_h": round(hours, 4),
        "fa_per_hour": fa / hours if hours else float("nan"),
        "fa_in_sample": float(not by_session),
    }
    if lat:
        out["latency_vs_hud_s_median"] = float(np.median(lat))
    if tested and hours and by_session and trial_s > 0:
        # what share of the published cues would be real: expected true detections per trial-hour
        # against held-out false alarms per hour (background is in-trial audio)
        # The false-alarm rate is the UPPER end of what the background allows (rule of three: no alarm
        # in h hours still allows ~3/h): 0 alarms in the 5-13 minutes of background a cue has today is
        # not evidence of precision (it made sacrifice "100 %" on 4.5 minutes).
        per_h = len(examples) / (trial_s / 3600.0)
        tp = out["detection_rate"] * per_h
        fa_hi = (fa + 3.0) / hours
        out["fa_per_hour_upper"] = round(fa_hi, 2)
        out["precision_est"] = round(tp / (tp + fa_hi), 3) if tp + fa_hi > 0 else 0.0
    return out


def _n(k: int, word: str) -> str:
    return f"{k} {word}{'' if k == 1 else 's'}"


def _withhold_reason(quality: dict[str, float] | None, confirmed: int, trial_s: float) -> str:
    """Why a cue with enough examples must still not publish ("" = it may). Never publishes a number
    that was not measured: no held-out test means no publishing."""
    if not quality or quality.get("held_out_tested", 0) < PUBLISH_MIN_TESTED:
        return "not tested on enough held-out examples"
    det = float(quality.get("detection_rate", 0.0))
    if not det >= PUBLISH_MIN_DETECTION:
        return f"held-out detection {det:.0%} < {PUBLISH_MIN_DETECTION:.0%}"
    prec = quality.get("precision_est")
    if prec is None:
        return "held-out precision not measured (needs examples from 2 sessions)"
    if not prec >= PUBLISH_MIN_PRECISION:
        return f"held-out precision {prec:.0%} < {PUBLISH_MIN_PRECISION:.0%}"
    return ""


def _crossings(scores: np.ndarray, thr: float, refractory_steps: int) -> int:
    n, last = 0, -(10**9)
    for k, s in enumerate(scores):
        if not np.isnan(s) and s >= thr and k - last >= refractory_steps:
            n += 1
            last = k
    return n


LEARNERS = [AudioCuesLearner()]
